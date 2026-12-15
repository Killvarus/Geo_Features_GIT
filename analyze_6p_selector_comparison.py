"""Проверка архива и сравнение качества, времени и состава каналов на 6P."""

import argparse
import itertools
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from run_6p_linear_selection_per_ion import N_TRAIN, N_VALID, TARGETS
from run_6p_normalization_followup import KS, cache_file, checked_ranking
from src.visualization.eem_selection import (
    EM_NM, EXC_NM, mean_train_matrix, parts_matrix, save_frequency_grid, save_selection_grid, top_features,
)


BASE = Path(__file__).resolve().parent
ROOT = BASE / "experiments" / "6p_selector_comparison"
OUT = ROOT / "analysis"
SPLITS = ("cv1", "cv2", "cv3")
COMMON = (100, 500, 3000)
SELECTORS = ("gb_importance", "rfe", "bsbs", "nn_weights")
MODELS = ("ridge", "xgboost", "perceptron")
SELECTION_NAMES = dict(zip(SELECTORS, ("Важности XGBoost", "RFE", "BSBS", "Веса МСП")))
MODEL_NAMES = dict(zip(MODELS, ("Ridge", "XGBoost", "Персептрон")))
COLORS = dict(zip(SELECTORS, ("#a65c0d", "#21734b", "#2166ac", "#863d89")))
ION_NAMES = dict(zip(TARGETS, ("Cu²⁺", "Ni²⁺", "Al³⁺", "Co²⁺", "Cr³⁺", "NO₃⁻")))
SAMPLES = ("test", "valid")
METRICS = [f"{metric}_{sample}" for sample in SAMPLES for metric in ("mae", "r2")]
KEY = ["split", "selection", "model", "ion", "k"]
FULL = 5427
ALL = "all_channels"


def audit():
    points, runs, rankings, tuning = (pd.read_csv(ROOT / f"{name}.csv")
                                      for name in ("metrics", "runs", "rankings", "tuning"))
    expected = {(split, method, model, ion, k) for split in SPLITS for method in (*SELECTORS, ALL)
                for model in MODELS for ion in TARGETS
                for k in ((FULL,) if method == ALL else KS if split == "cv1" else COMMON)}
    assert set(points[KEY].itertuples(index=False, name=None)) == expected
    assert not points.duplicated(KEY).any()
    assert len(rankings) == 72 and not rankings.duplicated(["split", "selection", "ion"]).any()
    assert len(tuning) == 18 and set(tuning["trials"]) == {30}
    assert not tuning.duplicated(["split", "ion"]).any()
    assert set(points["n_runs"]) == {1, 2}
    assert points["n_runs"].sum() == len(runs)
    runs["seed"] = runs["seed"].fillna(-1).astype(int)
    assert not runs.duplicated([*KEY, "seed"]).any()
    scores = runs.set_index([*KEY, "seed"])
    truths = {}
    for split in SPLITS:
        with np.load(cache_file(BASE, split)) as data:
            y = data["y"]
        boundary = N_TRAIN + N_VALID
        truths[split] = {"valid": y[N_TRAIN:boundary], "test": y[boundary:]}
    constant = []
    for row in points.itertuples(index=False):
        key = tuple(getattr(row, name) for name in KEY)
        path = ROOT / row.split / "models" / row.model / row.selection / row.ion / f"k{row.k}" / "predictions.npz"
        with np.load(path) as saved:
            seeds = saved["seeds"].tolist()
            assert seeds == ([42, 43] if row.model == "perceptron" else [42] if row.model == "xgboost" else [-1])
            assert row.n_runs == len(seeds)
            records = scores.loc[[(*key, seed) for seed in seeds]]
            for sample in SAMPLES:
                pred = saved[sample].astype(float)
                truth = truths[row.split][sample][:, TARGETS.index(row.ion)]
                assert pred.shape == (len(seeds), len(truth))
                error = truth - pred
                per_run = {
                    f"mae_{sample}": np.abs(error).mean(axis=1),
                    f"r2_{sample}": 1 - np.sum(error**2, axis=1) / np.sum((truth - truth.mean())**2),
                }
                for metric, values in per_run.items():
                    np.testing.assert_allclose(records[metric], values, atol=1e-9)
                    np.testing.assert_allclose(getattr(row, metric), values.mean(), atol=1e-9)
                    if len(seeds) > 1:
                        np.testing.assert_allclose(getattr(row, f"{metric}_std"), values.std(ddof=1), atol=1e-9)
            constant.append(int(np.sum(saved["test"].astype(float).std(axis=1) <= 1e-6)))
            np.testing.assert_allclose(row.training_seconds, records["training_seconds"].sum())
    points["constant_runs"] = constant
    np.testing.assert_allclose(points["selection_seconds"] + points["training_seconds"], points["total_seconds"])
    np.testing.assert_allclose(points["tuning_seconds"] + points["total_seconds"], points["total_with_tuning_seconds"])
    return points, runs, rankings, tuning


def reference_metrics(points):
    full = points[points["selection"].eq(ALL)]
    reference = full[full["model"].eq("perceptron")]
    result = points.merge(full[["split", "ion", "model", *METRICS]], on=["split", "ion", "model"],
                          suffixes=("", "_own_full"), validate="many_to_one")
    result = result.merge(reference[["split", "ion", *METRICS]], on=["split", "ion"],
                          suffixes=("", "_mlp_full"), validate="many_to_one")
    for sample in SAMPLES:
        mae = f"mae_{sample}"
        result[f"delta_own_{sample}_pct"] = 100 * (result[mae] / result[f"{mae}_own_full"] - 1)
        result[f"delta_mlp_{sample}_pct"] = 100 * (result[mae] / result[f"{mae}_mlp_full"] - 1)
    return result


def csv(path, data):
    data.to_csv(OUT / path, index=False, encoding="utf-8-sig")


def load_rankings():
    return {(split, ion, method): checked_ranking(ROOT / split / "rankings" / method / ion / "ranking.csv")
            for split, ion, method in itertools.product(SPLITS, TARGETS, SELECTORS)}


def draw_selection_frequency(frames, spectrum, *, output=None, scopes=None, selectors=SELECTORS, ions=TARGETS):
    """Число итоговых наборов, содержащих каждый канал, при фиксированных ионе и k."""
    rank_matrices = {
        key: parts_matrix(dict(zip(frame["Feature"], frame["Individual_Rank"])))
        for key, frame in frames.items()
    }
    coordinates = pd.DataFrame(itertools.product(EXC_NM, EM_NM), columns=["excitation_nm", "emission_nm"])
    if scopes is None:
        scopes = {
            "cv1": (("cv1",), KS),
            "cv2": (("cv2",), COMMON),
            "cv3": (("cv3",), COMMON),
            "cv1_cv2_cv3": (SPLITS, COMMON),
        }
    for scope, (splits, sizes) in scopes.items():
        out = (OUT if output is None else output) / "selection_frequency" / scope
        max_count = len(splits) * len(selectors)
        rankings = {ion: np.stack([rank_matrices[split, ion, method]
                                  for split, method in itertools.product(splits, selectors)])
                    for ion in ions}
        split_label = f"{splits[0].upper()}–{splits[-1].upper()}" if len(splits) > 1 else splits[0].upper()
        for k in sizes:
            counts = {ion: ((ranks > 0) & (ranks <= k)).sum(axis=0) for ion, ranks in rankings.items()}
            if any(matrix.sum() != max_count * k for matrix in counts.values()):
                raise ValueError(f"{scope}, k={k}: число попаданий не равно числу каналов во всех наборах")
            save_frequency_grid(
                spectrum,
                [(ION_NAMES[ion], counts[ion]) for ion in ions],
                f"Частота отбора каналов · {split_label} · топ-{k}", out / f"top{k}.png", max_count,
            )
            table = coordinates.assign(**{ion: matrix.ravel() for ion, matrix in counts.items()})
            table.to_csv(out / f"top{k}.csv", index=False, encoding="utf-8-sig")


def rank_comparisons():
    frames = load_rankings()
    with np.load(cache_file(BASE, "cv1")) as data:
        spectrum = mean_train_matrix(data["X"])
    all_overlap, stability = [], []
    for k in (10, 100, 500, 3000):
        lists = {key: top_features(frame, k) for key, frame in frames.items()}
        sets = {key: set(features) for key, features in lists.items()}
        assert all(len(value) == k for value in sets.values())
        for split, ion in itertools.product(SPLITS, TARGETS):
            for left, right in itertools.combinations(SELECTORS, 2):
                count = len(sets[split, ion, left] & sets[split, ion, right])
                all_overlap.append((split, ion, k, left, right, count, 100 * count / k))
        for ion, method in itertools.product(TARGETS, SELECTORS):
            for left, right in itertools.combinations(SPLITS, 2):
                count = len(sets[left, ion, method] & sets[right, ion, method])
                stability.append((ion, method, k, left, right, count, 100 * count / k))
        if k in (100, 500):
            for ion in TARGETS:
                save_selection_grid(
                    spectrum, [(SELECTION_NAMES[method], lists["cv1", ion, method]) for method in SELECTORS],
                    f"{ION_NAMES[ion]} · топ-{k} · CV1", OUT / "maps" / ion / f"top{k}.png", ncols=2,
                )
    overlap = pd.DataFrame(all_overlap, columns=["split", "ion", "k", "left", "right", "common", "pct"])
    stable = pd.DataFrame(stability, columns=["ion", "selection", "k", "left_split", "right_split", "common", "pct"])
    csv("ranking_overlap.csv", overlap)
    csv("ranking_stability.csv", stable)
    draw_selection_frequency(frames, spectrum)
    return overlap, stable


def format_ax(ax):
    ax.grid(axis="y", alpha=.24)
    ax.spines[["top", "right"]].set_visible(False)


def draw_curves(scores, runs):
    cohorts = (
        ("CV1", scores[scores["split"].eq("cv1")], (*KS, FULL)),
        ("CV1–CV3", scores[scores["k"].isin((*COMMON, FULL))], (*COMMON, FULL)),
    )
    for cohort, cohort_scores, ks in cohorts:
        output = OUT / "curves" / ("cv1" if cohort == "CV1" else "three_splits")
        output.mkdir(parents=True, exist_ok=True)
        for model, sample, metric in itertools.product(MODELS, SAMPLES, ("mae", "r2")):
            data = cohort_scores[cohort_scores["model"].eq(model)]
            label = "MAE, мМ" if metric == "mae" else "R²"
            field = f"{metric}_{sample}"
            errors = None
            if model == "perceptron":
                individual = runs[(runs["model"].eq(model)) & runs["split"].isin(cohort_scores["split"].unique())]
                averaged = individual.groupby(["ion", "selection", "k", "seed"])[field].mean()
                errors = averaged.groupby(level=["ion", "selection", "k"]).std(ddof=1)
            fig, axes = plt.subplots(2, 3, figsize=(11.8, 7.2))
            for ion, ax in zip(TARGETS, axes.flat):
                sub = data[data["ion"].eq(ion)]
                full = sub.loc[sub["selection"].eq(ALL), field].mean()
                for method in SELECTORS:
                    values = sub[sub["selection"].eq(method)].groupby("k")[field].mean().reindex(ks)
                    values.loc[FULL] = full
                    spread = None
                    if errors is not None:
                        spread = errors.loc[ion, method].reindex(ks)
                        spread.loc[FULL] = errors.loc[ion, ALL, FULL]
                    ax.errorbar(ks, values, yerr=spread, fmt="o-", color=COLORS[method],
                                label=SELECTION_NAMES[method], markersize=3.8, linewidth=1.5,
                                elinewidth=1.8, capsize=3.5, capthick=1.5)
                ax.axhline(full, color="#5a5a5a", linestyle="--", linewidth=1.05, zorder=1)
                ax.set_title(ION_NAMES[ion])
                ax.set_xscale("log")
                ax.set_xticks(ks, ks, rotation=63, ha="right", fontsize=8)
                ax.minorticks_off()
                format_ax(ax)
            handles, labels = axes.flat[0].get_legend_handles_labels()
            fig.legend(handles, labels, loc="lower center", ncols=len(SELECTORS), frameon=False, fontsize=9)
            part = "тест" if sample == "test" else "валидация"
            spread_note = " · ± SD по двум seed" if model == "perceptron" else ""
            fig.suptitle(f"{MODEL_NAMES[model]} · {part} · {cohort}{spread_note}")
            fig.supxlabel("Число каналов", y=.105)
            fig.supylabel(label)
            fig.subplots_adjust(left=.09, right=.98, bottom=.19, top=.9, hspace=.48, wspace=.30)
            fig.savefig(output / f"{model}_{metric}_{sample}.png", dpi=140)
            plt.close(fig)


def best_curves(scores, *, output=None, selectors=SELECTORS, sizes=KS, ions=TARGETS,
                selection_names=None, selection_colors=None, include_full=True, model_names=None):
    """Фиксируем одну комбинацию на всю кривую по среднему MAE CV1 validation."""
    cv1 = scores[scores["split"].eq("cv1")]
    validation = (cv1[cv1["selection"].isin(selectors)]
                  .groupby(["ion", "model", "selection"], as_index=False)
                  .agg(points=("k", "nunique"), mae_valid_mean=("mae_valid", "mean"),
                       mae_test_mean=("mae_test", "mean")))
    if not validation["points"].eq(len(sizes)).all():
        raise ValueError("Для сравнения кривых нужна одинаковая сетка CV1")
    validation = validation.sort_values(["mae_valid_mean", "model", "selection"])
    destination = (OUT if output is None else output) / "best_curves"
    model_colors = dict(zip(MODELS, ("#39649b", "#ae5516", "#187356")))
    model_names = MODEL_NAMES | (model_names or {})
    selection_names = SELECTION_NAMES | (selection_names or {})
    selection_colors = COLORS | (selection_colors or {})
    curve_selections = (ALL,) if include_full else ()
    plot_sizes = (*sizes, FULL) if include_full else sizes
    choices = []
    for group, name, order, colors in (
        ("model", "by_model", MODELS, model_colors),
        ("selection", "by_selection", selectors, selection_colors),
    ):
        selected = validation.drop_duplicates(["ion", group])
        choices.append(selected.assign(comparison=name))
        for metric, axis_label in (("mae_test", "MAE, мМ"), ("r2_test", "R²")):
            folder = destination / name / metric.removesuffix("_test")
            folder.mkdir(parents=True, exist_ok=True)
            for ion in ions:
                fig, ax = plt.subplots(figsize=(8.6, 5.1), layout="constrained")
                local = cv1[cv1["ion"].eq(ion)]
                configs = selected[selected["ion"].eq(ion)].set_index(group).loc[list(order)].reset_index()
                for row, marker in zip(configs.itertuples(index=False), ("o", "s", "^", "v")):
                    color = colors[getattr(row, group)]
                    matches = local["model"].eq(row.model) & local["selection"].isin((row.selection, *curve_selections))
                    line = local[matches].set_index("k").loc[list(plot_sizes)]
                    label = f"{model_names[row.model]} · {selection_names[row.selection]}"
                    error = line[f"{metric}_std"] if row.model == "perceptron" else None
                    ax.errorbar(plot_sizes, line[metric], yerr=error, fmt=f"{marker}-", color=color, label=label,
                                markersize=5, linewidth=1.75, elinewidth=1.5, capsize=3)
                ax.set(xscale="log", xlabel="Число каналов", ylabel=axis_label,
                       title=f"{ION_NAMES[ion]} · CV1, тест")
                ax.set_xticks(plot_sizes, plot_sizes, rotation=45, ha="right")
                ax.xaxis.set_minor_locator(matplotlib.ticker.NullLocator())
                format_ax(ax)
                ax.legend(frameon=False)
                fig.savefig(folder / f"{ion}.png", dpi=165)
                plt.close(fig)
    pd.concat(choices, ignore_index=True).to_csv(destination / "choices.csv", index=False, encoding="utf-8-sig")


def performance_maps(scores):
    subsets = scores[scores["k"].isin(COMMON)]
    pairs = ("delta_mlp_test_pct", "delta_mlp_valid_pct")
    median = subsets.groupby(["k", "model", "selection"])[list(pairs)].mean()
    minimum, maximum = float(median.min().min()), float(median.max().max())
    low, high, colors = ((0., maximum, "Blues") if minimum >= 0
                         else (-max(-minimum, maximum), max(-minimum, maximum), "RdBu_r"))
    for metric in pairs:
        fig, axes = plt.subplots(1, 3, figsize=(12, 4), layout="constrained")
        for k, ax in zip(COMMON, axes):
            data = median.loc[k, metric].unstack("selection").reindex(index=MODELS, columns=SELECTORS).to_numpy()
            pic = ax.imshow(data, vmin=low, vmax=high, cmap=colors, aspect="auto")
            for (i, j), value in np.ndenumerate(data):
                ax.text(j, i, f"{value:+.1f}%", ha="center", va="center", fontsize=8,
                        color="white" if abs(value) > .7 * high else "#202020")
            ax.set_xticks(range(4), list(SELECTION_NAMES.values()), rotation=45, ha="right", fontsize=8)
            ax.set_yticks(range(3), list(MODEL_NAMES.values()), fontsize=8)
            ax.set_title(f"{k} каналов")
        fig.colorbar(pic, ax=axes, shrink=.73, label="Изменение MAE к МСП на 5427 каналах, %")
        split = "test" if "test" in metric else "valid"
        sample = "тест" if split == "test" else "валидация"
        fig.suptitle(f"Сравнение 12 комбинаций · {sample} · среднее по 6 ионам и 3 разбиениям")
        fig.savefig(OUT / f"comparison_{split}.png", dpi=150)
        plt.close(fig)


def time_figures(scores, ranks, tuning):
    by_model = scores[scores["split"].eq("cv1")].groupby(["model", "k"])["training_seconds"].median()
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.6, 4.6), layout="constrained")
    duration = ranks.groupby("selection")["selection_seconds"].median().reindex(SELECTORS)
    ax1.barh(list(SELECTION_NAMES.values()), duration, color=[COLORS[m] for m in SELECTORS])
    for i, sec in enumerate(duration):
        ax1.text(sec + 8, i, f"{sec:.0f} с", va="center", fontsize=9)
    ax1.set(xlim=(0, duration.max() * 1.22), xlabel="Секунды на рейтинг",
            title="Медианное время отбора (CV1–CV3)")
    ks = (*KS, FULL)
    for model, color in zip(MODELS, ("#2166ac", "#a65c0d", "#21734b")):
        ax2.plot(ks, by_model.loc[model].reindex(ks), "o-", color=color, label=MODEL_NAMES[model])
    ax2.set(xscale="log", yscale="log", xlabel="Число каналов", ylabel="Секунды на точку",
            title="Медианное время обучения (CV1)")
    ax2.set_xticks(ks, ks, rotation=55, ha="right", fontsize=8)
    ax2.xaxis.set_minor_locator(matplotlib.ticker.NullLocator())
    ax2.legend(frameon=False)
    format_ax(ax2)
    fig.savefig(OUT / "timing.png", dpi=155)
    plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.7))
    shapes = dict(zip(MODELS, ("o", "s", "^")))
    for k, ax in zip((500, 3000), axes):
        quality = scores[scores["k"].eq(k)].groupby(["model", "selection"]).agg(
            time=("total_seconds", "median"), penalty=("delta_mlp_test_pct", "mean"))
        for (model, method), item in quality.iterrows():
            ax.scatter(item["time"], item["penalty"], marker=shapes[model], s=65,
                       color=COLORS[method], label=SELECTION_NAMES[method] if model == "ridge" else None)
        ax.set(xscale="log", xlabel="Отбор + обучение, с", title=f"{k} каналов")
        format_ax(ax)
    axes[0].set_ylabel("Изменение тестового MAE к МСП на 5427, %")
    handles, labels = axes[0].get_legend_handles_labels()
    model_handles = [plt.Line2D([0], [0], marker=shapes[m], color="#444", linestyle="", label=MODEL_NAMES[m])
                     for m in MODELS]
    fig.legend(handles + model_handles, labels + list(MODEL_NAMES.values()), loc="lower center",
               ncols=4, frameon=False, fontsize=8)
    fig.suptitle("Качество и время · CV1–CV3 · время подбора XGBoost отдельно")
    fig.subplots_adjust(left=.11, right=.97, top=.86, bottom=.23, wspace=.26)
    fig.savefig(OUT / "quality_time.png", dpi=155)
    plt.close(fig)
    summary = pd.DataFrame({
        "stage": ["tuning", "selection", "training"],
        "seconds": [tuning["tuning_seconds"].sum(), ranks["selection_seconds"].sum(),
                    scores["training_seconds"].sum()],
    })
    csv("time_by_stage.csv", summary)


def main():
    global ROOT, OUT
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--max-only", dest="mode", action="store_const", const="max_only",
                       help="максимум вне полос Рэлея")
    modes.add_argument("--max-including-rayleigh", dest="mode", action="store_const", const="max_all",
                       help="максимум по всей матрице")
    modes.add_argument("--max-excluding-raman", dest="mode", action="store_const", const="max_no_raman",
                       help="максимум вне полос Рэлея и КР воды")
    modes.add_argument("--max-rayleigh-7nm", dest="mode", action="store_const", const="max_rayleigh_7nm",
                       help="зануление полос Рэлея ±7 нм и деление на максимум")
    args = parser.parse_args()
    if args.mode:
        ROOT = BASE / "experiments" / f"6p_selector_comparison_{args.mode}"
        OUT = ROOT / "analysis"
    OUT.mkdir(exist_ok=True)
    points, runs, ranks, tuning = audit()
    scores = reference_metrics(points)
    csv("paired_points.csv", scores)
    stats = scores.groupby(["model", "selection", "k"], as_index=False).agg(
        points=("ion", "size"), mae_test_relative_to_own_full=("delta_own_test_pct", "mean"),
        mae_test_relative_to_full_mlp=("delta_mlp_test_pct", "mean"),
        mae_valid_relative_to_full_mlp=("delta_mlp_valid_pct", "mean"),
        r2_test=("r2_test", "mean"), r2_valid=("r2_valid", "mean"),
        median_training_seconds=("training_seconds", "median"), median_total_seconds=("total_seconds", "median"),
    )
    csv("summary_by_k.csv", stats)
    overlap, stable = rank_comparisons()
    draw_curves(scores, runs)
    best_curves(scores)
    performance_maps(scores)
    time_figures(scores, ranks, tuning)
    print(f"Verified {len(points)} points, {len(runs)} fits, {len(ranks)} rankings.")
    print("Constant test predictions:", int(points["constant_runs"].sum()))
    print("Top-100 between selectors:\n", overlap.query("k==100").groupby(["left", "right"])["pct"].mean())
    print("Top-100 between splits:\n", stable.query("k==100").groupby("selection")["pct"].mean())


if __name__ == "__main__":
    main()
