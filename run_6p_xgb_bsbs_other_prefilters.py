"""BSBS с XGBoost после трёх оставшихся методов отбора на NO3 и Cu."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from multiprocessing import get_context
from pathlib import Path

import pandas as pd

import run_6p_sgd_comparison as sgd
import run_6p_xgb_bsbs as xgb
from run_6p_normalization_followup import checked_ranking, run_jobs
from run_6p_selector_comparison import write_json


EXPERIMENT = "6p_xgb_bsbs_other_prefilters"
IONS = ("NO3", "Cu")
REFERENCE_PREFILTER = "gb_importance"
PREFILTERS = ("rfe", "bsbs", "nn_weights")


def selector_name(prefilter):
    return f"{xgb.SELECTOR}_{prefilter}"


def show_status(project, ion):
    out = project / "experiments" / EXPERIMENT / ion
    print(ion, flush=True)
    for prefilter in PREFILTERS:
        selector = selector_name(prefilter)
        folder = out / sgd.SPLIT / "rankings" / selector / ion
        iterations = sorted((folder / "progress").glob("step_*"))
        if (folder / "selection.json").is_file():
            rank = "рейтинг готов"
        elif iterations:
            rank = f"{iterations[-1].name}, порций: {len(list(iterations[-1].glob('batch_*.json')))}"
        else:
            rank = "ожидает запуска"
        models = out / sgd.SPLIT / "models" / selector / ion
        finished = sum((p.parent / "learning.npz").is_file() for p in models.glob("k*/seed*/point.json"))
        print(f"  {prefilter}: {rank} · SGD {finished}/{len(xgb.SIZES) * len(xgb.SEEDS)}")


def draw_comparisons(project, source, reference, out, ion, scores, ranks, candidates):
    from analyze_6p_selector_comparison import COLORS, SELECTION_NAMES

    baseline = pd.read_csv(source / "metrics.csv").query("split == @sgd.SPLIT and model == 'perceptron' and ion == @ion")
    prior_ranks = pd.read_csv(source / "rankings.csv").query("split == @sgd.SPLIT and ion == @ion")
    control = baseline.loc[baseline["selection"].eq(sgd.ALL)]
    previous = pd.read_csv(reference / "metrics.csv").query("split == @sgd.SPLIT and ion == @ion")
    previous_ranks = pd.read_csv(reference / "rankings.csv").query("split == @sgd.SPLIT and ion == @ion")
    if len(control) != 1 or len(previous) != len(xgb.SIZES) or len(previous_ranks) != 1:
        raise ValueError(f"{ion}: неполны сравнимые результаты прежних экспериментов")
    labels = {selector_name(m): f"{SELECTION_NAMES[m]} → BSBS" for m in PREFILTERS}
    labels[xgb.SELECTOR] = f"{SELECTION_NAMES[REFERENCE_PREFILTER]} → BSBS"
    colors = {selector_name(m): COLORS[m] for m in PREFILTERS}
    colors[xgb.SELECTOR] = COLORS[REFERENCE_PREFILTER]
    allowed = {(selector_name(m), ion): candidates[m] for m in PREFILTERS}
    allowed[xgb.SELECTOR, ion] = candidates[REFERENCE_PREFILTER]

    combined = pd.concat([scores, previous.assign(prefilter=REFERENCE_PREFILTER), control], ignore_index=True)
    combined.to_csv(out / "comparison_refinements.csv", index=False, encoding="utf-8-sig")
    sgd.plot_results(
        project, combined, pd.concat([ranks, previous_ranks], ignore_index=True), out,
        selectors=(xgb.SELECTOR, *(selector_name(m) for m in PREFILTERS)), label_overrides=labels,
        color_overrides=colors, ranking_sources={xgb.SELECTOR: reference},
        ranked_features=allowed, sizes=xgb.SIZES, ions=(ion,),
    )
    for prefilter in PREFILTERS:
        selector = selector_name(prefilter)
        original = baseline.loc[baseline["selection"].eq(prefilter) & baseline["k"].le(xgb.N_CANDIDATES)]
        refined = scores.loc[scores["selection"].eq(selector)]
        pair = pd.concat([original, refined, control], ignore_index=True)
        destination = out / "vs_prefilter" / prefilter
        destination.mkdir(parents=True, exist_ok=True)
        pair.to_csv(destination / "metrics.csv", index=False, encoding="utf-8-sig")
        sgd.plot_results(
            project, pair, pd.concat([prior_ranks, ranks], ignore_index=True), destination,
            selectors=(prefilter, selector), label_overrides=labels, ranking_sources={prefilter: source, selector: out},
            ranked_features=allowed, sizes=xgb.SIZES, ions=(ion,),
        )


def run(project, ion, workers):
    source = project / "experiments" / sgd.EXPERIMENT
    reference = project / "experiments" / xgb.EXPERIMENT
    out = project / "experiments" / EXPERIMENT / ion
    original = xgb.read_json(source / "protocol.json")
    previous = xgb.read_json(reference / "protocol.json")
    if (original["sgd"] != sgd.CONFIG or original["spectrum_norm"] != sgd.MODE or original["split"] != sgd.SPLIT
            or previous["spectral_protocol"] != original or previous["prefilter_selection"] != REFERENCE_PREFILTER
            or previous["sizes"] != list(xgb.SIZES) or previous["step"] != xgb.STEP
            or previous["holdout_fraction"] != xgb.HOLDOUT_FRACTION or previous["holdout_seed"] != xgb.HOLDOUT_SEED):
        raise ValueError("Исходные эксперименты не соответствуют протоколу повторного ранжирования")
    for experiment in (source, reference):
        if not (experiment / "metrics.csv").is_file() or not (experiment / "rankings.csv").is_file():
            raise FileNotFoundError(f"Не найден завершённый эксперимент: {experiment}")

    prior = xgb.read_json(reference / "tuning" / ion / "parameters.json")
    parameters = prior["parameters"]
    candidates = {}
    for method in (*PREFILTERS, REFERENCE_PREFILTER):
        path = source / sgd.SPLIT / "rankings" / method / ion / "ranking.csv"
        candidates[method] = checked_ranking(path).sort_values("Individual_Rank")["Feature"].head(xgb.N_CANDIDATES).tolist()
    if candidates[REFERENCE_PREFILTER] != previous["candidates"][ion]:
        raise ValueError(f"{ion}: изменился исходный рейтинг для уже рассчитанного BSBS с XGBoost")
    checked_ranking(reference / sgd.SPLIT / "rankings" / xgb.SELECTOR / ion / "ranking.csv",
                    features=candidates[REFERENCE_PREFILTER])
    manifest = {"ion": ion, "prefilters": list(PREFILTERS), "candidates": candidates, "sizes": list(xgb.SIZES),
                "seed_runs": list(xgb.SEEDS), "spectral_protocol": original, "xgboost_parameters": parameters,
                "step": xgb.STEP, "holdout_fraction": xgb.HOLDOUT_FRACTION, "holdout_seed": xgb.HOLDOUT_SEED,
                "batch_size": xgb.CHUNK, "reference_experiment": xgb.EXPERIMENT}
    path = out / "protocol.json"
    if path.is_file() and xgb.read_json(path) != manifest:
        raise ValueError(f"Протокол расчёта изменился: {out}")
    write_json(path, manifest)

    prior_times = pd.read_csv(source / "rankings.csv").query("split == @sgd.SPLIT and ion == @ion")
    prior_times = prior_times.set_index("selection")["selection_seconds"]
    rows = []
    for method in PREFILTERS:
        selector = selector_name(method)
        print(f"{ion} · {method} → BSBS с XGBoost", flush=True)
        info = xgb.make_ranking(project, ion, parameters, workers, out, candidates[method], selector=selector)
        rows.append({"split": sgd.SPLIT, "selection": selector, "prefilter": method, "ion": ion,
                     "prefilter_seconds": float(prior_times[method]), "tuning_seconds": prior["tuning_seconds"], **info})
        pd.DataFrame(rows).to_csv(out / "rankings.csv", index=False, encoding="utf-8-sig")
    with ProcessPoolExecutor(max_workers=workers, mp_context=get_context("spawn")) as pool:
        jobs = ((selector_name(m), ion, xgb.SIZES, tuple(candidates[m])) for m in PREFILTERS)
        run_jobs(pool, partial(sgd.fit, project, out), jobs, f"{ion} · SGD")
    ranks = pd.DataFrame(rows)
    runs, scores = xgb.summarize_refinements(out, ranks, ((selector_name(m), ion) for m in PREFILTERS))
    runs["prefilter"] = runs["selection"].map({selector_name(m): m for m in PREFILTERS})
    runs.to_csv(out / "runs.csv", index=False, encoding="utf-8-sig")
    scores.to_csv(out / "metrics.csv", index=False, encoding="utf-8-sig")
    draw_comparisons(project, source, reference, out, ion, scores, ranks, candidates)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, choices=range(1, 7), default=4)
    parser.add_argument("--ion", choices=IONS)
    parser.add_argument("--status", action="store_true")
    args = parser.parse_args()
    project = Path(__file__).resolve().parent
    if args.status:
        for ion in ((args.ion,) if args.ion else IONS):
            show_status(project, ion)
    elif args.ion:
        run(project, args.ion, args.workers)
    else:
        parser.error("Укажи ион или используй серверную очередь")


if __name__ == "__main__":
    main()
