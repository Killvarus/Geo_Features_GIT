"""Спектроскопия 6П, CV1: четыре отбора и оценка персептроном SGD."""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from multiprocessing import get_context
from pathlib import Path
from shutil import copyfile

import numpy as np
import pandas as pd

from run_6p_linear_selection_per_ion import N_TRAIN, N_VALID, OLP_CONFIG, TARGETS
from run_6p_normalization_followup import ALPHA, CV, FULL, KS, STEP, checked_ranking, ensure_caches, load, run_jobs
from run_6p_selector_comparison import RFE_REFRESH_EVERY, SEEDS, SELECTORS, measurements, rank, root, tune, write_json
from src.models.neural_network import OLP


SPLIT = "cv1"
MODE = "max_rayleigh_7nm"
EXPERIMENT = "6p_sgd_cv1_rayleigh_7nm_rfe_step1"
ALL = "all_channels"
KEY = ["split", "selection", "model", "ion", "k", "seed"]
METRICS = ("mae_valid", "mae_test", "r2_valid", "r2_test")
CONFIG = OLP_CONFIG | {"optimizer_type": "sgd", "learning_rate": .003, "momentum": .9,
                       "scale_inputs": False, "patience": 600}
PLAN = [(selector, ion, (FULL,) if selector == ALL else KS)
        for selector in (*SELECTORS, ALL) for ion in TARGETS]


def plot_results(project, scores, ranks, out, *, selectors=SELECTORS, label_overrides=None,
                 ranking_sources=None, ranked_features=None, sizes=KS, ions=TARGETS, color_overrides=None):
    from analyze_6p_selector_comparison import COLORS, ION_NAMES, SELECTION_NAMES, draw_selection_frequency, format_ax
    from src.visualization.eem_selection import mean_train_matrix
    import matplotlib.pyplot as plt

    labels = SELECTION_NAMES | (label_overrides or {})
    colors = COLORS | (color_overrides or {})
    ranking_sources = ranking_sources or {}
    full_grid = ranked_features is None
    ranked_features = ranked_features or {}
    plots = out / "curves"
    plots.mkdir(exist_ok=True)
    for metric in (*METRICS, "training_seconds", "total_seconds"):
        single = len(ions) == 1
        fig, axes = (plt.subplots(1, 1, figsize=(8.6, 5), squeeze=False) if single
                     else plt.subplots(2, 3, figsize=(12, 7)))
        for ax, ion in zip(axes.flat, ions):
            points = scores[scores["ion"].eq(ion)]
            reference = points[points["selection"].eq(ALL)]
            ax.set_title(ION_NAMES[ion])
            for selector in selectors:
                values = points[points["selection"].eq(selector)].sort_values("k")
                if full_grid and (metric in METRICS or metric == "training_seconds"):
                    values = pd.concat([values, reference])
                ax.errorbar(values["k"], values[metric],
                            yerr=values[f"{metric}_std"] if metric in METRICS else None,
                            fmt="o-", color=colors.get(selector, "#bd4529"), label=labels[selector], capsize=3)
            if metric in METRICS:
                ax.axhline(reference[metric].iloc[0], color="#666", ls="--", lw=.9, zorder=0)
            ax.set_xscale("log")
            ticks = (*sizes, FULL) if full_grid and metric != "total_seconds" else sizes
            ax.set_xticks(ticks, labels=ticks, rotation=55, ha="right", fontsize=8)
            ax.minorticks_off()
            format_ax(ax)
        handles, legend_labels = axes.flat[0].get_legend_handles_labels()
        fig.legend(handles, legend_labels, loc="lower center", ncol=2 if single else 4, frameon=False)
        sample = "тест" if metric.endswith("test") else "валидация"
        title = {"training_seconds": "Обучение", "total_seconds": "Отбор и обучение"}.get(
            metric, f"{sample} · ± SD по двум запускам")
        fig.suptitle(f"Персептрон SGD · CV1 · {title}")
        fig.supxlabel("Число каналов", y=.125 if single else .07)
        fig.supylabel("MAE, мМ" if metric.startswith("mae") else "R²" if metric.startswith("r2") else "Время, с")
        fig.subplots_adjust(left=.13 if single else .09, right=.98, bottom=.25 if single else .19,
                            top=.84 if single else .88, hspace=.58, wspace=.28)
        fig.savefig(plots / f"{metric}.png", dpi=150)
        plt.close(fig)

    duration = ranks.groupby("selection")["selection_seconds"].median().reindex(selectors)
    fig, ax = plt.subplots(figsize=(8, 3.5), constrained_layout=True)
    ax.barh([labels[m] for m in selectors], duration, color=[colors.get(m, "#bd4529") for m in selectors])
    title = ION_NAMES[ions[0]] if len(ions) == 1 else "Медиана по шести ионам"
    ax.set(xlabel="Время построения рейтинга, с", title=f"{title} · CV1", xscale="log")
    fig.savefig(plots / "selection_seconds.png", dpi=150)
    plt.close(fig)

    frames = {(SPLIT, ion, selector): checked_ranking(
        ranking_sources.get(selector, out) / SPLIT / "rankings" / selector / ion / "ranking.csv",
        features=ranked_features.get((selector, ion)))
        for selector in selectors for ion in ions}
    X, _ = load(project, SPLIT, ions[0], MODE)
    draw_selection_frequency(frames, mean_train_matrix(X.to_numpy()), output=out,
                             scopes={SPLIT: ((SPLIT,), sizes)}, selectors=selectors, ions=ions)


def fit(job_root, destination, selector, ion, ks, features=None):
    X, y = load(job_root, SPLIT, ion, MODE)
    if selector == ALL:
        order = X.columns
    else:
        path = destination / SPLIT / "rankings" / selector / ion / "ranking.csv"
        order = checked_ranking(path, features=features).sort_values("Individual_Rank")["Feature"]
    border = N_TRAIN + N_VALID
    y = y.to_frame()
    target = y.iloc[:N_TRAIN], y.iloc[N_TRAIN:border], y.iloc[border:]
    for k in ks:
        x = X.loc[:, X.columns.isin(order[:k])]
        if x.shape[1] != k:
            raise ValueError(f"{SPLIT} {selector} {ion}: ожидалось {k} каналов, получено {x.shape[1]}")
        train, valid, test = x.iloc[:N_TRAIN], x.iloc[N_TRAIN:border], x.iloc[border:]
        for seed in SEEDS:
            folder = destination / SPLIT / "models" / selector / ion / f"k{k}" / f"seed{seed}"
            point = folder / "point.json"
            if point.is_file() and (folder / "learning.npz").is_file():
                continue
            folder.mkdir(parents=True, exist_ok=True)
            *_, history = OLP(
                train, target[0], valid, target[1], test, target[2], input_dim=k,
                random_state=seed, log_file=str(folder / "training.log"), **CONFIG,
            )
            train_loss, valid_loss = history["train_losses"], history["val_losses"]
            if not np.isfinite(train_loss).all() or not np.isfinite(valid_loss).all():
                raise ValueError(f"{SPLIT} {selector} {ion} k={k} seed={seed}: нечисловая MSE")
            valid_pred, test_pred = history["valid_pred"].ravel(), history["test_pred"].ravel()
            row = measurements(
                target[1].to_numpy().ravel(), target[2].to_numpy().ravel(), valid_pred, test_pred,
                history["total_time"], seed, epochs=history["stopped_epoch"], best_epoch=history["best_epoch"] + 1,
            )
            np.savez_compressed(folder / "learning.npz", train=train_loss, valid=valid_loss,
                                valid_pred=valid_pred, test_pred=test_pred)
            write_json(point, {"split": SPLIT, "selection": selector, "model": "perceptron", "ion": ion,
                               "k": k, **row})
            print(f"{SPLIT} {selector} {ion} k={k} seed={seed}: готово", flush=True)


def prepare_rankings(project, out, pool):
    source = root(project, MODE)
    protocol = source / "protocol.json"
    previous = json.loads(protocol.read_text(encoding="utf-8")) if protocol.is_file() else {}
    compatible = all(previous.get(key) == value for key, value in {
        "spectrum_norm": MODE, "rayleigh_zeroed_on_input": True, "channel_norm": "raw",
        "rayleigh_half_width_nm": [7, 7], "ridge_alpha": ALPHA, "bsbs_cv": CV,
        "bsbs_step": STEP, "seeds": list(SEEDS),
    }.items())
    pending, tuning = [], []
    for selector in SELECTORS:
        for ion in TARGETS:
            relative = Path(SPLIT) / "rankings" / selector / ion
            target = out / relative
            result = target / "selection.json"
            if compatible and selector != "rfe" and not result.exists():
                prior = source / relative
                if (prior / "selection.json").is_file() and (prior / "ranking.csv").is_file():
                    checked_ranking(prior / "ranking.csv")
                    target.mkdir(parents=True, exist_ok=True)
                    copyfile(prior / "ranking.csv", target / "ranking.csv")
                    write_json(result, json.loads((prior / "selection.json").read_text(encoding="utf-8")) |
                               {"reused_from": relative.as_posix(), "source_experiment": source.name})
            if selector == "gb_importance":
                tuned = Path(SPLIT) / "tuning" / ion / "best.json"
                if compatible and (source / tuned).is_file() and not (out / tuned).is_file():
                    write_json(out / tuned, json.loads((source / tuned).read_text(encoding="utf-8")) |
                               {"source_experiment": source.name})
                if not result.is_file() and not (out / tuned).is_file():
                    tuning.append((project, SPLIT, ion))
            pending.append((project, SPLIT, selector, ion))

    if tuning:
        run_jobs(pool, partial(tune, mode=MODE, destination=out), tuning, "CV1 · подбор XGBoost для отбора")
    run_jobs(pool, partial(rank, mode=MODE, destination=out, network_config=CONFIG), pending, "CV1 · рейтинги")

    results = []
    for selector, ion, _ in PLAN:
        if selector == ALL:
            continue
        folder = out / SPLIT / "rankings" / selector / ion
        details = json.loads((folder / "selection.json").read_text(encoding="utf-8"))
        if selector == "rfe":
            history = pd.read_csv(folder / "history.csv")
            if details.get("step") != 1 or not history["dropped"].eq(1).all() or len(history) != FULL:
                raise ValueError(f"{folder}: история RFE не подтверждает пошаговое исключение")
        tuning_file = out / SPLIT / "tuning" / ion / "best.json"
        tuning_seconds = 0.0
        if selector == "gb_importance" and tuning_file.is_file():
            tuning_seconds = json.loads(tuning_file.read_text(encoding="utf-8"))["tuning_seconds"]
        results.append({"split": SPLIT, "selection": selector, "ion": ion,
                        "tuning_seconds": tuning_seconds, **details})
    return pd.DataFrame(results)


def summarize(rows, ranks):
    runs = pd.DataFrame(rows)
    expected = {(SPLIT, method, "perceptron", ion, k, seed) for method, ion, ks in PLAN
                for k in ks for seed in SEEDS}
    if len(runs) != len(expected) or set(runs[KEY].itertuples(index=False, name=None)) != expected:
        raise ValueError("Набор завершённых запусков SGD не соответствует плану CV1")
    rank_keys = ["split", "selection", "ion"]
    scores = runs.groupby(KEY[:-1], as_index=False).agg(
        **{metric: (metric, "mean") for metric in METRICS},
        **{f"{metric}_std": (metric, "std") for metric in METRICS},
        training_seconds=("training_seconds", "sum"),
    ).merge(ranks[[*rank_keys, "selection_seconds", "tuning_seconds"]],
            on=rank_keys, how="left", validate="many_to_one")
    time_columns = ["selection_seconds", "tuning_seconds"]
    scores.loc[scores["selection"].eq(ALL), time_columns] = 0.
    if scores[time_columns].isna().any().any():
        raise ValueError("Для части итоговых точек нет времени построения рейтинга или подбора")
    scores["total_seconds"] = scores["training_seconds"] + scores["selection_seconds"]
    scores["total_with_tuning_seconds"] = scores["total_seconds"] + scores["tuning_seconds"]
    return runs, scores


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, choices=range(1, 7), default=4)
    parser.add_argument("--status", action="store_true")
    args = parser.parse_args()
    project = Path(__file__).resolve().parent
    out = project / "experiments" / EXPERIMENT
    paths = "cv1/models/*/*/k*/seed*/point.json"
    if args.status:
        completed = sum((p.parent / "learning.npz").is_file() for p in out.glob(paths))
        rankings = sum(1 for _ in out.glob("cv1/rankings/*/*/selection.json"))
        expected = sum(len(ks) for _, _, ks in PLAN) * len(SEEDS)
        print(f"CV1: рейтинги {rankings}/24, обучения SGD {completed}/{expected}")
        return
    ensure_caches(project, (SPLIT,))
    protocol = {"split": SPLIT, "spectrum_norm": MODE, "channel_norm": "raw", "sgd": CONFIG,
                "dampening": 0, "nesterov": False, "weight_decay": 0, "seeds": list(SEEDS),
                "ridge_alpha": ALPHA, "bsbs_step": STEP, "bsbs_cv": CV, "rfe_step": 1,
                "rfe_refresh_every": RFE_REFRESH_EVERY, "sizes": [*KS, FULL]}
    manifest = out / "protocol.json"
    if manifest.is_file() and json.loads(manifest.read_text(encoding="utf-8")) != protocol:
        raise ValueError(f"Сохранённые результаты рассчитаны с другими параметрами: {out}")
    write_json(manifest, protocol)
    with ProcessPoolExecutor(max_workers=args.workers, mp_context=get_context("spawn")) as workers:
        ranks = prepare_rankings(project, out, workers)
        ranks.to_csv(out / "rankings.csv", index=False, encoding="utf-8-sig")
        run_jobs(workers, fit, ((project, out, *point) for point in PLAN), "CV1 · SGD")
    rows = [json.loads(p.read_text(encoding="utf-8")) for p in sorted(out.glob(paths))]
    runs, scores = summarize(rows, ranks)
    runs.to_csv(out / "runs.csv", index=False, encoding="utf-8-sig")
    scores.to_csv(out / "metrics.csv", index=False, encoding="utf-8-sig")
    plot_results(project, scores, ranks, out)
    print(f"Готово: {len(runs)} запусков SGD. {out}", flush=True)


if __name__ == "__main__":
    main()
