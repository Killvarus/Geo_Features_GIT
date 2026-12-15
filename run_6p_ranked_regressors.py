"""Сравнение Ridge, XGBoost и SGD на готовых рейтингах NO3 и Cu."""

import argparse
import hashlib
import json
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from multiprocessing import get_context
from pathlib import Path

import numpy as np
import pandas as pd

import run_6p_sgd_comparison as sgd
import run_6p_xgb_bsbs as xgb
import run_6p_xgb_bsbs_other_prefilters as other
from run_6p_normalization_followup import checked_ranking, run_jobs
from run_6p_selector_comparison import ALPHA, evaluate, write_json


EXPERIMENT = "6p_ranked_regressors_NO3_Cu"
SCOPES = ("original", "top750")
REGRESSORS = ("ridge", "xgboost")


def point_path(out, model, selector, ion, k):
    return out / sgd.SPLIT / "models" / model / selector / ion / f"k{k}" / "point.json"


def input_plan(project, scope):
    experiments = project / "experiments"
    original = experiments / sgd.EXPERIMENT
    reference = experiments / xgb.EXPERIMENT
    jobs, groups, tuning = {}, [], {}
    for ion in other.IONS:
        tuning[ion] = xgb.read_json(reference / "tuning" / ion / "parameters.json")
        if scope == "original":
            sources = [(original, selector, None) for selector in (*sgd.SELECTORS, sgd.ALL)]
            sizes = sgd.KS
        else:
            extension = experiments / other.EXPERIMENT / ion
            sources = [(reference, xgb.SELECTOR, other.REFERENCE_PREFILTER)]
            sources.extend((extension, other.selector_name(m), m) for m in other.PREFILTERS)
            sizes = xgb.SIZES
        for folder, selector, prefilter in sources:
            protocol = xgb.read_json(folder / "protocol.json")
            spectral = protocol if scope == "original" else protocol["spectral_protocol"]
            if (spectral["split"] != sgd.SPLIT or spectral["sgd"] != sgd.CONFIG
                    or spectral["spectrum_norm"] != sgd.MODE):
                raise ValueError(f"{folder}: другой протокол обучения SGD")
            if scope == "top750" and folder != reference and protocol["xgboost_parameters"] != tuning[ion]["parameters"]:
                raise ValueError(f"{folder}: использовались другие параметры XGBoost")
            ks = (sgd.FULL,) if selector == sgd.ALL else sizes
            ranking = None
            if selector != sgd.ALL:
                features = None
                if scope == "top750":
                    features = protocol["candidates"][ion if folder == reference else prefilter]
                rank = checked_ranking(folder / sgd.SPLIT / "rankings" / selector / ion / "ranking.csv",
                                       features=features)
                ranking = rank.sort_values("Individual_Rank")["Feature"].tolist()
            points = pd.read_csv(folder / "metrics.csv")
            mask = (points["split"].eq(sgd.SPLIT) & points["model"].eq("perceptron")
                    & points["selection"].eq(selector) & points["ion"].eq(ion))
            points = points.loc[mask].sort_values("k")
            if points["k"].tolist() != list(ks) or not np.isfinite(points[list(sgd.METRICS)]).all().all():
                raise ValueError(f"{ion} {selector}: неполная сетка SGD в {folder}")
            groups.append(points)
            jobs[selector, ion] = (ks, ranking)
    return jobs, pd.concat(groups, ignore_index=True), tuning


def fit_job(project, out, jobs, tuning, model, selector, ion):
    ks, ranking = jobs[selector, ion]
    parameters = tuning[ion]["parameters"] if model == "xgboost" else None
    evaluate(project, sgd.SPLIT, selector, model, ion, ks, mode=sgd.MODE,
             destination=out, ranking=ranking, xgb_parameters=parameters)


def report(out, scope, jobs, baseline, tuning):
    from analyze_6p_selector_comparison import COLORS, SELECTION_NAMES, best_curves

    rows = []
    for (selector, ion), (ks, _) in jobs.items():
        for model in REGRESSORS:
            for k in ks:
                path = point_path(out, model, selector, ion, k)
                point = xgb.read_json(path)
                measurements, = point.pop("runs")
                if not path.with_name("predictions.npz").is_file():
                    raise ValueError(f"Нет прогнозов: {path}")
                rows.append({**point, **measurements, **{f"{name}_std": np.nan for name in sgd.METRICS}})
    rank_keys = ["ion", "selection", "k"]
    timing = baseline.reindex(columns=[*rank_keys, "selection_seconds", "pipeline_selection_seconds", "tuning_seconds"])
    timing["pipeline_selection_seconds"] = timing["pipeline_selection_seconds"].fillna(timing["selection_seconds"])
    models = pd.DataFrame(rows).merge(timing, on=rank_keys, validate="many_to_one")
    xgb_model = models["model"].eq("xgboost")
    fit_tuning = models.loc[xgb_model, "ion"].map({ion: cfg["tuning_seconds"] for ion, cfg in tuning.items()})
    models.loc[xgb_model, "tuning_seconds"] = np.maximum(models.loc[xgb_model, "tuning_seconds"], fit_tuning)
    models["total_seconds"] = models["pipeline_selection_seconds"] + models["training_seconds"]
    models["total_with_tuning_seconds"] = models["total_seconds"] + models["tuning_seconds"]
    scores = pd.concat([baseline, models], ignore_index=True)
    scores.to_csv(out / "metrics.csv", index=False, encoding="utf-8-sig")
    sizes = sgd.KS if scope == "original" else xgb.SIZES
    selectors = tuple(dict.fromkeys(selector for selector, _ in jobs if selector != sgd.ALL))
    sources = {xgb.SELECTOR: other.REFERENCE_PREFILTER,
               **{other.selector_name(m): m for m in other.PREFILTERS}}
    best_curves(scores, output=out, selectors=selectors, sizes=sizes, ions=other.IONS,
                model_names={"perceptron": "МСП (SGD)"},
                selection_names={key: f"{SELECTION_NAMES[m]} → BSBS (XGBoost)" for key, m in sources.items()},
                selection_colors={key: COLORS[m] for key, m in sources.items()}, include_full=scope == "original")


def run(project, workers):
    for scope in SCOPES:
        out = project / "experiments" / EXPERIMENT / scope
        jobs, baseline, tuning = input_plan(project, scope)
        protocol = {
            "scope": scope, "normalization": sgd.MODE, "split": sgd.SPLIT, "ridge_alpha": ALPHA,
            "xgboost": tuning, "sgd": sgd.CONFIG,
            "grids": [{"ion": ion, "selection": selector, "sizes": list(ks),
                       "ranking_sha256": hashlib.sha256(json.dumps(ranking).encode()).hexdigest()}
                      for (selector, ion), (ks, ranking) in jobs.items()],
        }
        manifest = out / "protocol.json"
        if manifest.is_file() and xgb.read_json(manifest) != protocol:
            raise ValueError(f"Протокол расчёта изменился: {out}")
        write_json(manifest, protocol)
        keys = ((model, selector, ion) for selector, ion in jobs for model in REGRESSORS)
        with ProcessPoolExecutor(max_workers=workers, mp_context=get_context("spawn")) as pool:
            run_jobs(pool, partial(fit_job, project, out, jobs, tuning), keys, f"CV1 · {scope}")
        report(out, scope, jobs, baseline, tuning)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, choices=range(1, 7), default=4)
    parser.add_argument("--status", action="store_true")
    args = parser.parse_args()
    project = Path(__file__).resolve().parent
    if args.status:
        expected = {"original": len(other.IONS) * (len(sgd.SELECTORS) * len(sgd.KS) + 1),
                    "top750": len(other.IONS) * len(sgd.SELECTORS) * len(xgb.SIZES)}
        for scope in SCOPES:
            folder = project / "experiments" / EXPERIMENT / scope / sgd.SPLIT / "models"
            for model in REGRESSORS:
                ready = sum(p.with_name("predictions.npz").is_file()
                            for p in (folder / model).glob("*/*/k*/point.json"))
                print(f"{scope} · {model}: {ready}/{expected[scope]}")
        return
    run(project, args.workers)


if __name__ == "__main__":
    main()
