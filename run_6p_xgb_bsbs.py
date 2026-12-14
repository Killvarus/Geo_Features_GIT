"""Пакетный обратный отбор с XGBoost на CV1 и проверка персептроном SGD."""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor, as_completed
from functools import partial
from multiprocessing import get_context
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
from sklearn.model_selection import KFold
from xgboost import XGBRegressor

import run_6p_sgd_comparison as sgd
from run_6p_normalization_followup import CV, FULL, KS, checked_ranking, load, run_jobs
from run_6p_selector_comparison import SEEDS, TARGETS, root, tune, write_json
from src.models.linear_selection import _ordered, _ranks, packet_size


EXPERIMENT = "6p_xgb_bsbs_cv1_step20"
SELECTOR = "xgb_bsbs"
STEP = .20
CHUNK = 8
FOLD_SEED = 0
FOLDS = ()
PARAMETERS = {}


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def initialize_worker(project, ion, parameters):
    global FOLDS, PARAMETERS
    x, y = load(project, sgd.SPLIT, ion, sgd.MODE)
    values = x.iloc[:sgd.N_TRAIN].to_numpy(dtype=np.float32)
    target = y.iloc[:sgd.N_TRAIN].to_numpy(dtype=np.float64)
    folds = KFold(n_splits=CV, shuffle=True, random_state=FOLD_SEED)
    FOLDS = tuple((values[fit], target[fit], values[valid], target[valid]) for fit, valid in folds.split(values))
    PARAMETERS = parameters


def score_batch(active, candidates):
    """-1 обозначает модель на всех активных каналах."""
    started = perf_counter()
    errors = []
    for channel in candidates:
        selected = active if channel == -1 else active[active != channel]
        sse = 0.
        for x_fit, y_fit, x_valid, y_valid in FOLDS:
            if selected.size:
                model = XGBRegressor(**PARAMETERS).fit(x_fit[:, selected], y_fit)
                prediction = model.predict(x_valid[:, selected])
            else:
                prediction = y_fit.mean()
            residual = y_valid - prediction
            sse += float(residual @ residual)
        if not np.isfinite(sse):
            raise ValueError(f"Неконечная ошибка при исключении канала {channel}")
        errors.append(sse)
    return {"sse": errors, "worker_seconds": perf_counter() - started}


def score_iteration(pool, remaining, checkpoint, label):
    batches = [(-1,), *(tuple(remaining[i:i + CHUNK]) for i in range(0, len(remaining), CHUNK))]
    results, futures = {}, {}
    started = perf_counter()
    for i, batch in enumerate(batches):
        path = checkpoint / f"batch_{i:04d}.json"
        if path.is_file():
            saved = read_json(path)
            if saved["channels"] != [int(j) for j in batch] or len(saved["sse"]) != len(batch):
                raise ValueError(f"Сохранённая порция не соответствует текущим каналам: {path}")
            results[i] = saved
        else:
            futures[pool.submit(score_batch, remaining, batch)] = (i, path)
    if futures:
        print(f"{label} · порций готово {len(results)}/{len(batches)}", flush=True)
    try:
        for future in as_completed(futures):
            i, path = futures[future]
            result = future.result()
            now = perf_counter()
            saved = {"channels": [int(j) for j in batches[i]], "wall_seconds": now - started, **result}
            write_json(path, saved)
            results[i] = saved
            started = now
            if len(results) % 8 == 0 or len(results) == len(batches):
                print(f"{label} · порций готово {len(results)}/{len(batches)}", flush=True)
    except BaseException:
        for pending in futures:
            pending.cancel()
        raise
    return results[0]["sse"][0], np.array([sse for i in range(1, len(batches)) for sse in results[i]["sse"]]), {
        name: sum(item[name] for item in results.values()) for name in ("wall_seconds", "worker_seconds")
    }


def make_ranking(project, ion, parameters, workers, out):
    directory = out / sgd.SPLIT / "rankings" / SELECTOR / ion
    result = directory / "selection.json"
    if result.is_file():
        checked_ranking(directory / "ranking.csv")
        return read_json(result)
    x, _ = load(project, sgd.SPLIT, ion, sgd.MODE)
    names = list(x.columns)
    del x
    remaining = np.arange(len(names))
    scores, packets, history = {}, [], []
    with ProcessPoolExecutor(max_workers=workers, mp_context=get_context("spawn"),
                             initializer=initialize_worker, initargs=(project, ion, parameters)) as pool:
        while remaining.size:
            iteration = len(packets) + 1
            base, sse, duration = score_iteration(pool, remaining, directory / "progress" / f"step_{iteration:03d}",
                                                  f"{ion} · шаг {iteration} · {len(remaining)} каналов")
            delta = (sse - base) / sgd.N_TRAIN
            count = packet_size(len(remaining), STEP)
            removed = _ordered(remaining, delta, names, descending=False)[:count]
            packet = remaining[removed].tolist()
            scores.update(zip(packet, delta[removed]))
            packets.append(packet)
            history.append({"iteration": iteration, "n_features": len(remaining), "dropped": count,
                            "mse_full": base / sgd.N_TRAIN, "fits": CV * (len(remaining) + 1)
                            if len(remaining) > 1 else CV, **duration})
            remaining = np.delete(remaining, removed)
    _ranks(names, packets, scores).to_csv(directory / "ranking.csv", index=False)
    steps = pd.DataFrame(history)
    steps.to_csv(directory / "history.csv", index=False)
    info = {"selection_seconds": float(steps["wall_seconds"].sum()),
            "selection_worker_seconds": float(steps["worker_seconds"].sum()),
            "xgboost_fits": int(steps["fits"].sum()), "iterations": len(steps)}
    write_json(result, info)
    return info


def get_parameters(project, source, out, ion):
    path = out / "tuning" / ion / "parameters.json"
    if path.is_file():
        return read_json(path)
    relative = Path(sgd.SPLIT) / "tuning" / ion / "best.json"
    tuning = source / relative
    if not tuning.is_file():
        tune(project, sgd.SPLIT, ion, mode=sgd.MODE, destination=out)
        tuning = out / relative
    result = read_json(tuning)
    parameters = {"parameters": result["parameters"] | {"n_jobs": 1},
                  "tuning_seconds": result["tuning_seconds"], "source": str(tuning.relative_to(project))}
    write_json(path, parameters)
    return parameters


def benchmark(project, ion, parameters):
    initialize_worker(project, ion, parameters)
    for width in (500, 3000, FULL):
        remaining = np.linspace(0, FULL - 1, num=width, dtype=int)
        timing = score_batch(remaining, (int(remaining[width // 2]),))
        print(f"{ion} · {width} каналов · 1 исключение, {CV} обучений: "
              f"{timing['worker_seconds']:.2f} с", flush=True)


def export_results(project, source, out, ranks):
    rank_keys = ["split", "selection", "ion"]
    paths = sorted(out.glob(f"cv1/models/{SELECTOR}/*/k*/seed*/point.json"))
    runs = pd.DataFrame([read_json(path) for path in paths])
    expected = {(sgd.SPLIT, SELECTOR, "perceptron", ion, k, seed) for ion in TARGETS for k in KS for seed in SEEDS}
    if len(runs) != len(expected) or set(runs[sgd.KEY].itertuples(index=False, name=None)) != expected:
        raise ValueError("Набор завершённых запусков SGD не соответствует плану")
    scores = runs.groupby(sgd.KEY[:-1], as_index=False).agg(
        **{metric: (metric, "mean") for metric in sgd.METRICS},
        **{f"{metric}_std": (metric, "std") for metric in sgd.METRICS},
        training_seconds=("training_seconds", "sum"),
    ).merge(ranks, on=rank_keys, validate="many_to_one")
    scores["total_seconds"] = scores["training_seconds"] + scores["selection_seconds"]
    scores["total_with_tuning_seconds"] = scores["total_seconds"] + scores["tuning_seconds"]
    baseline = pd.read_csv(source / "metrics.csv")
    baseline = baseline[baseline["selection"].isin(("bsbs", sgd.ALL))]
    combined = pd.concat([baseline, scores], ignore_index=True)
    runs.to_csv(out / "runs.csv", index=False, encoding="utf-8-sig")
    scores.to_csv(out / "metrics.csv", index=False, encoding="utf-8-sig")
    combined.to_csv(out / "comparison_with_ridge_bsbs.csv", index=False, encoding="utf-8-sig")
    ridge_ranks = pd.read_csv(source / "rankings.csv")
    sgd.plot_results(project, combined, pd.concat([ridge_ranks, ranks], ignore_index=True), out,
                     extra_selector=(SELECTOR, "BSBS · XGBoost · 20%"),
                     ranking_sources={"bsbs": source})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, choices=range(1, 7), default=4)
    action = parser.add_mutually_exclusive_group()
    action.add_argument("--status", action="store_true")
    action.add_argument("--benchmark", choices=TARGETS, metavar="ИОН")
    args = parser.parse_args()
    project = Path(__file__).resolve().parent
    out = project / "experiments" / EXPERIMENT
    source = project / "experiments" / sgd.EXPERIMENT
    if args.status:
        for ion in TARGETS:
            folder = out / "cv1" / "rankings" / SELECTOR / ion
            iterations = sorted((folder / "progress").glob("step_*"))
            if (folder / "selection.json").is_file():
                print(f"{ion}: рейтинг готов")
            elif iterations:
                print(f"{ion}: {iterations[-1].name}, порций сохранено: {len(list(iterations[-1].glob('batch_*.json')))}")
            else:
                print(f"{ion}: рейтинг ожидает запуска")
        finished = sum((p.parent / "learning.npz").is_file() for p in out.glob("cv1/models/*/*/k*/seed*/point.json"))
        print(f"Обучения SGD: {finished}/{len(TARGETS) * len(KS) * len(SEEDS)}")
        return
    if not ((source / "metrics.csv").is_file() and (project / f"{sgd.EXPERIMENT}_results.tar.gz").is_file()):
        parser.error("Сначала завершите очередь CV1 · SGD и дождитесь её архива")
    protocol = read_json(source / "protocol.json")
    if protocol.get("sgd") != sgd.CONFIG or protocol.get("spectrum_norm") != sgd.MODE or protocol.get("split") != sgd.SPLIT:
        raise ValueError(f"Первый эксперимент использовал другой протокол: {source}")
    if args.benchmark:
        parameters = get_parameters(project, source, out, args.benchmark)
        benchmark(project, args.benchmark, parameters["parameters"])
        return
    widths = []
    p = FULL
    while p:
        widths.append(p)
        p -= packet_size(p, STEP)
    fits = CV * (sum(p + 1 for p in widths) - 1)
    manifest = {"split": sgd.SPLIT, "spectral_protocol": protocol, "step": STEP,
                "metric": "pooled_cv_mse", "folds": CV, "fold_seed": FOLD_SEED,
                "sizes": list(KS), "planned_xgboost_fits_per_ion": fits, "batch_size": CHUNK,
                "baseline_experiment": sgd.EXPERIMENT}
    path = out / "protocol.json"
    if path.is_file() and read_json(path) != manifest:
        raise ValueError(f"Протокол расчёта изменился: {out}")
    write_json(path, manifest)
    print(f"CV1 · {len(widths)} итераций и {fits} обучений XGBoost на ион", flush=True)
    rows = []
    for ion in TARGETS:
        tuned = get_parameters(project, source, out, ion)
        info = make_ranking(project, ion, tuned["parameters"], args.workers, out)
        rows.append({"split": sgd.SPLIT, "selection": SELECTOR, "ion": ion,
                     "tuning_seconds": tuned["tuning_seconds"], **info})
        pd.DataFrame(rows).to_csv(out / "rankings.csv", index=False, encoding="utf-8-sig")
    with ProcessPoolExecutor(max_workers=args.workers, mp_context=get_context("spawn")) as workers:
        run_jobs(workers, partial(sgd.fit, project, out), ((SELECTOR, ion, KS) for ion in TARGETS), "CV1 · SGD")
    export_results(project, source, out, pd.DataFrame(rows))


if __name__ == "__main__":
    main()
