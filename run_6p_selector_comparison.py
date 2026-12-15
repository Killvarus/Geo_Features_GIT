"""Сравнение четырёх методов отбора и трёх регрессоров на спектрах 6P."""

import argparse
import csv
import json
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from multiprocessing import get_context
from pathlib import Path
from time import perf_counter

import numpy as np
import optuna
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from xgboost import XGBRegressor

from run_6p_linear_selection_per_ion import N_TRAIN, N_VALID, OLP_CONFIG, TARGETS
from run_6p_normalization_followup import ALPHA, CV, FULL, KS, STEP, checked_ranking, ensure_caches, load, run_jobs
from src.models.feature_selection import boosting_importance
from src.models.linear_selection import LinearPPOP, LinearRFE
from src.models.neural_network import OLP
from src.preprocessing.spectrum_norm import LAB_RAYLEIGH_HALF_WIDTH_NM, WATER_RAMAN_SHIFT_CM_INV


SIZES = {"cv1": KS, "cv2": (100, 500, 3000), "cv3": (100, 500, 3000)}
SPECTRUM_BY_MODE = {
    "zscore": "max", "max_only": "max", "max_all": "max_all",
    "max_no_raman": "max_no_raman", "max_rayleigh_7nm": "max_rayleigh_7nm",
}
SELECTORS = ("gb_importance", "rfe", "bsbs", "nn_weights")
MODELS = ("ridge", "xgboost", "perceptron")
SEEDS = (42, 43)
TRIALS = 30
MAX_TREES = 800
MAX_TREES_RAYLEIGH_7NM = 1600
STOP_ROUNDS = 40
RFE_REFRESH_EVERY = 256
METRICS = ("mae_valid", "mae_test", "r2_valid", "r2_test")
XGB_OPTIONS = {"objective": "reg:squarederror", "importance_type": "gain",
               "tree_method": "hist", "max_bin": 128, "n_jobs": 1, "random_state": SEEDS[0]}
XGB_ANCHOR = {"max_depth": 5, "learning_rate": .3, "subsample": 1.0, "colsample_bytree": 1.0,
              "min_child_weight": 1, "reg_lambda": 1.0}
XGB_RAYLEIGH_7NM_ANCHOR = {"max_depth": 3, "learning_rate": .075, "subsample": .85,
                          "colsample_bytree": .8, "min_child_weight": 4, "reg_lambda": 4.0}


def root(project, mode="zscore"):
    name = "6p_selector_comparison" if mode == "zscore" else f"6p_selector_comparison_{mode}"
    return project / "experiments" / name


def rfe_step(mode):
    return 1 if mode == "max_rayleigh_7nm" else STEP


def rank_path(project, split, selector, ion, mode="zscore"):
    return root(project, mode) / split / "rankings" / selector / ion


def tuning_path(project, split, ion, mode="zscore"):
    return root(project, mode) / split / "tuning" / ion


def model_path(project, split, selector, evaluator, ion, k, mode="zscore"):
    return root(project, mode) / split / "models" / evaluator / selector / ion / f"k{k}"


def write_json(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(data, indent=2, allow_nan=False), encoding="utf-8")
    temporary.replace(path)


def inner_partition(x, y):
    return train_test_split(x, y, test_size=.2, random_state=SEEDS[0])


def tune(project, split, ion, *, mode="zscore", destination=None):
    directory = tuning_path(project, split, ion, mode) if destination is None else destination / split / "tuning" / ion
    result = directory / "best.json"
    if result.is_file():
        return
    directory.mkdir(parents=True, exist_ok=True)
    X, y = load(project, split, ion, SPECTRUM_BY_MODE[mode])
    x_fit, x_valid, y_fit, y_valid = inner_partition(X.iloc[:N_TRAIN], y.iloc[:N_TRAIN])
    if mode == "zscore":
        scaler = StandardScaler().fit(x_fit)
        x_fit, x_valid = scaler.transform(x_fit), scaler.transform(x_valid)
    x_fit, x_valid = x_fit.astype(np.float32), x_valid.astype(np.float32)
    max_trees = MAX_TREES_RAYLEIGH_7NM if mode == "max_rayleigh_7nm" else MAX_TREES

    def objective(trial):
        params = {
            "max_depth": trial.suggest_int("max_depth", 2, 6),
            "learning_rate": trial.suggest_float("learning_rate", .02, .3, log=True),
            "subsample": trial.suggest_float("subsample", .65, 1.0),
            "colsample_bytree": trial.suggest_float("colsample_bytree", .3, 1.0),
            "min_child_weight": trial.suggest_int("min_child_weight", 1, 16, log=True),
            "reg_lambda": trial.suggest_float("reg_lambda", .1, 30., log=True),
        }
        model = XGBRegressor(**XGB_OPTIONS, **params, n_estimators=max_trees, eval_metric="mae",
                             early_stopping_rounds=STOP_ROUNDS)
        model.fit(x_fit, y_fit, eval_set=[(x_valid, y_valid)], verbose=False)
        trial.set_user_attr("n_estimators", model.best_iteration + 1)
        return float(model.best_score)

    storage = optuna.storages.RDBStorage(f"sqlite:///{(directory / 'trials.db').as_posix()}")
    try:
        study = optuna.create_study(study_name="xgboost_mae", direction="minimize",
                                    sampler=optuna.samplers.TPESampler(seed=SEEDS[0]),
                                    storage=storage, load_if_exists=True)
        if not study.trials:
            anchor = XGB_RAYLEIGH_7NM_ANCHOR if mode == "max_rayleigh_7nm" else XGB_ANCHOR
            study.enqueue_trial(anchor)
        completed = study.get_trials(states=(optuna.trial.TrialState.COMPLETE,))
        study.optimize(objective, n_trials=max(0, TRIALS - len(completed)))
        completed = study.get_trials(states=(optuna.trial.TrialState.COMPLETE,))
        best = study.best_trial
        study.trials_dataframe().to_csv(directory / "trials.csv", index=False)
    finally:
        storage.remove_session()
        storage.engine.dispose()
    write_json(result, {
        "parameters": {**XGB_OPTIONS, **best.params, "n_estimators": best.user_attrs["n_estimators"]},
        "inner_mae": best.value, "trials": len(completed),
        "tuning_seconds": sum(trial.duration.total_seconds() for trial in completed),
    })


def read_tuning(project, split, ion, mode="zscore"):
    return json.loads((tuning_path(project, split, ion, mode) / "best.json").read_text(encoding="utf-8"))


def olp_fit(x_train, y_train, x_valid, y_valid, x_test, y_test, seed, log_file, *, weights=False, mode="zscore"):
    *_, history = OLP(
        x_train, y_train.to_frame(), x_valid, y_valid.to_frame(), x_test, y_test.to_frame(),
        input_dim=x_train.shape[1], random_state=seed, log_file=str(log_file),
        return_feature_importance=weights, scale_inputs=mode == "zscore", **OLP_CONFIG,
    )
    return history


def ranking_from_scores(columns, scores):
    # Порядок при равных важностях фиксируется независимо от значений.
    tie_order = np.random.default_rng(SEEDS[0]).permutation(len(columns))
    order = np.lexsort((tie_order, -scores))
    return pd.DataFrame({"Feature": columns[order], "Individual_Rank": np.arange(1, len(columns) + 1),
                         "Importance": scores[order]})


def rank(project, split, selector, ion, *, mode="zscore", destination=None, network_config=None):
    destination = root(project, mode) if destination is None else destination
    directory = destination / split / "rankings" / selector / ion
    result = directory / "selection.json"
    if result.is_file():
        checked_ranking(directory / "ranking.csv")
        return
    directory.mkdir(parents=True, exist_ok=True)
    X, y = load(project, split, ion, SPECTRUM_BY_MODE[mode])
    x_train, y_train = X.iloc[:N_TRAIN], y.iloc[:N_TRAIN]
    started = perf_counter()
    detail = {}
    if selector in ("rfe", "bsbs"):
        # "center" сохраняет масштаб входов и учитывает свободный член Ridge.
        scaling = "center" if mode != "zscore" else "zscore"
        estimator = (LinearPPOP(alpha=ALPHA, step=STEP, cv=CV, scaling=scaling) if selector == "bsbs"
                     else LinearRFE(alpha=ALPHA, step=rfe_step(mode), scaling=scaling,
                                    refresh_every=RFE_REFRESH_EVERY))
        estimator.fit(x_train, y_train)
        ranking = estimator.ranking_frame()
    elif selector == "gb_importance":
        x_fit = x_train if mode != "zscore" else StandardScaler().fit_transform(x_train)
        x_fit = x_fit.astype(np.float32)
        tuned = json.loads((destination / split / "tuning" / ion / "best.json").read_text(encoding="utf-8"))
        estimator = XGBRegressor(**tuned["parameters"]).fit(x_fit, y_train)
        scores = boosting_importance(estimator, X.columns).to_numpy()
        ranking = ranking_from_scores(X.columns, scores)
        detail["nonzero_importance"] = int(np.count_nonzero(scores))
    else:
        x_fit, x_valid, y_fit, y_valid = inner_partition(x_train, y_train)
        histories = []
        for seed in SEEDS:
            log_file = directory / f"network_{seed}.log"
            if network_config is None:
                history = olp_fit(x_fit, y_fit, x_valid, y_valid, x_valid, y_valid, seed,
                                  log_file, weights=True, mode=mode)
            else:
                *_, history = OLP(
                    x_fit, y_fit.to_frame(), x_valid, y_valid.to_frame(), x_valid, y_valid.to_frame(),
                    input_dim=x_fit.shape[1], random_state=seed, log_file=str(log_file),
                    return_feature_importance=True, **network_config,
                )
            histories.append(history)
        detail["network_optimizer"] = "adam" if network_config is None else network_config["optimizer_type"]
        scores = np.mean([item["feature_importance"] for item in histories], axis=0)
        ranking = ranking_from_scores(X.columns, scores)
        detail["network_runs"] = [{"seed": seed, "epochs": item["stopped_epoch"],
                                   "training_seconds": item["total_time"]}
                                  for seed, item in zip(SEEDS, histories)]
    seconds = perf_counter() - started
    ranking.to_csv(directory / "ranking.csv", index=False)
    if selector == "rfe":
        detail["step"] = rfe_step(mode)
        if rfe_step(mode) == 1:
            estimator.history_.to_csv(directory / "history.csv", index=False)
    write_json(result, {"selection_seconds": seconds, **detail})


def measurements(y_valid, y_test, valid, test, seconds, seed, **detail):
    return {"seed": seed, "training_seconds": seconds,
            "mae_valid": float(mean_absolute_error(y_valid, valid)),
            "mae_test": float(mean_absolute_error(y_test, test)),
            "r2_valid": float(r2_score(y_valid, valid)), "r2_test": float(r2_score(y_test, test)),
            **detail}


def evaluate(project, split, selector, evaluator, ion, ks, *, mode="zscore",
             destination=None, ranking=None, xgb_parameters=None):
    X, y = load(project, split, ion, SPECTRUM_BY_MODE[mode])
    if selector == "all_channels":
        ranking = X.columns.tolist()
    elif ranking is None:
        directory = rank_path(project, split, selector, ion, mode)
        ranking = checked_ranking(directory / "ranking.csv").sort_values("Individual_Rank")["Feature"].tolist()
    border = N_TRAIN + N_VALID
    y_train, y_valid, y_test = y.iloc[:N_TRAIN], y.iloc[N_TRAIN:border], y.iloc[border:]
    if evaluator == "xgboost" and xgb_parameters is None:
        xgb_parameters = read_tuning(project, split, ion, mode)["parameters"]
    for k in ks:
        directory = (model_path(project, split, selector, evaluator, ion, k, mode) if destination is None
                     else destination / split / "models" / evaluator / selector / ion / f"k{k}")
        result = directory / "point.json"
        if result.is_file() and (directory / "predictions.npz").is_file():
            continue
        directory.mkdir(parents=True, exist_ok=True)
        # Сеть получает каналы в исходном порядке для любого выбранного подмножества.
        columns = X.columns[X.columns.isin(ranking[:k])]
        if len(columns) != k:
            raise ValueError(f"{split} {selector} {ion}: ожидалось {k} каналов, получено {len(columns)}")
        matrix = X[columns]
        x_train, x_valid, x_test = matrix.iloc[:N_TRAIN], matrix.iloc[N_TRAIN:border], matrix.iloc[border:]
        runs, val_predictions, test_predictions = [], [], []
        if evaluator == "perceptron":
            for seed in SEEDS:
                h = olp_fit(x_train, y_train, x_valid, y_valid, x_test, y_test, seed,
                            directory / f"training_{seed}.log", mode=mode)
                valid, test = np.ravel(h["valid_pred"]), np.ravel(h["test_pred"])
                runs.append(measurements(y_valid, y_test, valid, test, h["total_time"], seed,
                                         epochs=h["stopped_epoch"], best_epoch=h["best_epoch"] + 1))
                val_predictions.append(valid)
                test_predictions.append(test)
                np.savez_compressed(directory / f"learning_{seed}.npz",
                                    train=h["train_losses"], valid=h["val_losses"])
        else:
            x_fit, x_val, x_eval = x_train, x_valid, x_test
            if mode == "zscore":
                scaler = StandardScaler().fit(x_train)
                x_fit, x_val, x_eval = (scaler.transform(part) for part in (x_train, x_valid, x_test))
            model = Ridge(alpha=ALPHA) if evaluator == "ridge" else XGBRegressor(**xgb_parameters)
            if evaluator == "xgboost":
                x_fit, x_val, x_eval = (part.astype(np.float32) for part in (x_fit, x_val, x_eval))
            start = perf_counter()
            model.fit(x_fit, y_train)
            seconds = perf_counter() - start
            valid, test = model.predict(x_val), model.predict(x_eval)
            runs.append(measurements(y_valid, y_test, valid, test, seconds, SEEDS[0] if evaluator == "xgboost" else None))
            val_predictions.append(valid)
            test_predictions.append(test)
        np.savez_compressed(directory / "predictions.npz", valid=np.stack(val_predictions),
                            test=np.stack(test_predictions),
                            seeds=[run["seed"] if run["seed"] is not None else -1 for run in runs])
        write_json(result, {"split": split, "selection": selector, "model": evaluator, "ion": ion,
                            "k": k, "runs": runs})
        print(f"{split} {ion} {selector}/{evaluator} k={k} · точка готова", flush=True)


def write_csv(path, rows):
    if rows:
        path.parent.mkdir(parents=True, exist_ok=True)
        temporary = path.with_suffix(".tmp")
        keys = list(dict.fromkeys(key for row in rows for key in row))
        with temporary.open("w", encoding="utf-8-sig", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=keys)
            writer.writeheader()
            writer.writerows(rows)
        temporary.replace(path)


def export(project, mode="zscore"):
    destination = root(project, mode)
    selections, tunings, points, runs = {}, {}, [], []
    for path in sorted(destination.glob("cv*/rankings/*/*/selection.json")):
        split, _, selector, ion, _ = path.relative_to(destination).parts
        data = json.loads(path.read_text(encoding="utf-8"))
        selections[split, selector, ion] = {
            "split": split, "selection": selector, "ion": ion,
            "selection_seconds": data["selection_seconds"], "nonzero_importance": data.get("nonzero_importance"),
        }
    for path in sorted(destination.glob("cv*/tuning/*/best.json")):
        split, _, ion, _ = path.relative_to(destination).parts
        data = json.loads(path.read_text(encoding="utf-8"))
        params = data.pop("parameters")
        tunings[split, ion] = {"split": split, "ion": ion, **data, **params}
    for path in sorted(destination.glob("cv*/models/*/*/*/k*/point.json")):
        point = json.loads(path.read_text(encoding="utf-8"))
        individual = point.pop("runs")
        selection_key = point["split"], point["selection"], point["ion"]
        selector = selections[selection_key] if point["selection"] != "all_channels" else {}
        selection_s = selector.get("selection_seconds", 0.)
        training_s = sum(run["training_seconds"] for run in individual)
        uses_boosting = point["selection"] == "gb_importance" or point["model"] == "xgboost"
        tuning_s = tunings[point["split"], point["ion"]]["tuning_seconds"] if uses_boosting else 0.
        points.append({**point, "n_runs": len(individual), "selection_seconds": selection_s,
                       "training_seconds": training_s, "total_seconds": selection_s + training_s,
                       "tuning_seconds": tuning_s, "total_with_tuning_seconds": tuning_s + selection_s + training_s,
                       "nonzero_importance": selector.get("nonzero_importance"),
                       **{name: float(np.mean([run[name] for run in individual])) for name in METRICS},
                       **{f"{name}_std": float(np.std([run[name] for run in individual], ddof=1))
                          if len(individual) > 1 else None for name in METRICS}})
        runs.extend({**point, **run} for run in individual)
    write_csv(destination / "metrics.csv", points)
    write_csv(destination / "runs.csv", runs)
    write_csv(destination / "rankings.csv", list(selections.values()))
    write_csv(destination / "tuning.csv", list(tunings.values()))


def run(project, splits, workers, *, mode="zscore"):
    ensure_caches(project, splits)
    destination = root(project, mode)
    protocol = destination / "protocol.json"
    if mode == "max_rayleigh_7nm" and any(destination.glob("cv[123]")):
        previous = json.loads(protocol.read_text(encoding="utf-8")) if protocol.is_file() else {}
        if previous.get("rfe_step") != 1:
            raise ValueError(f"{destination}: сохранённые результаты рассчитаны без подтверждения RFE с шагом 1")
    write_json(protocol, {
        "spectrum_norm": SPECTRUM_BY_MODE[mode], "rayleigh_in_maximum": mode == "max_all",
        "rayleigh_half_width_nm": [LAB_RAYLEIGH_HALF_WIDTH_NM] * 2 if mode == "max_rayleigh_7nm" else None,
        "rayleigh_zeroed_on_input": mode == "max_rayleigh_7nm",
        "excluded_raman_shift_cm_inv": WATER_RAMAN_SHIFT_CM_INV if mode == "max_no_raman" else None,
        "channel_norm": "raw" if mode != "zscore" else "zscore",
        "ridge_fit_intercept": True, "ridge_alpha": ALPHA, "bsbs_cv": CV,
        "step": STEP, "bsbs_step": STEP, "rfe_step": rfe_step(mode), "rfe_refresh_every": RFE_REFRESH_EVERY,
        "seeds": SEEDS, "sizes": SIZES, "xgboost_trials": TRIALS,
        "xgboost_max_trees": MAX_TREES_RAYLEIGH_7NM if mode == "max_rayleigh_7nm" else MAX_TREES,
        "xgboost_early_stopping_rounds": STOP_ROUNDS,
    })
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    with ProcessPoolExecutor(max_workers=workers, mp_context=get_context("spawn")) as pool:
        for split in splits:
            run_jobs(pool, partial(tune, mode=mode),
                     ((project, split, ion) for ion in TARGETS), f"{split} · подбор XGBoost")
            run_jobs(pool, partial(rank, mode=mode),
                     ((project, split, selector, ion) for selector in SELECTORS for ion in TARGETS),
                     f"{split} · ранжирования")
            export(project, mode)
            for model in MODELS:
                jobs = [(project, split, selector, model, ion, SIZES[split])
                        for selector in SELECTORS for ion in TARGETS]
                jobs += [(project, split, "all_channels", model, ion, (FULL,)) for ion in TARGETS]
                run_jobs(pool, partial(evaluate, mode=mode), jobs, f"{split} · {model}")
                export(project, mode)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project", type=Path, default=Path.cwd())
    parser.add_argument("--splits", choices=tuple(SIZES), nargs="+", default=list(SIZES))
    parser.add_argument("--workers", type=int, choices=range(1, 7), default=6)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--max-only", dest="mode", action="store_const", const="max_only",
                       help="максимум вне полос Рэлея, без масштабирования каналов")
    modes.add_argument("--max-including-rayleigh", dest="mode", action="store_const", const="max_all",
                       help="максимум по всей матрице, без масштабирования каналов")
    modes.add_argument("--max-excluding-raman", dest="mode", action="store_const", const="max_no_raman",
                       help="максимум вне полос Рэлея и КР воды, без масштабирования каналов")
    modes.add_argument("--max-rayleigh-7nm", dest="mode", action="store_const", const="max_rayleigh_7nm",
                       help="занулить полосы Рэлея ±7 нм и поделить спектр на оставшийся максимум")
    parser.set_defaults(mode="zscore")
    parser.add_argument("--status", action="store_true")
    args = parser.parse_args()
    project = args.project.resolve()
    if args.status:
        for split in dict.fromkeys(args.splits):
            folder = root(project, args.mode) / split
            n_points = sum(1 for _ in folder.glob("models/*/*/*/k*/point.json"))
            n_ranks = sum(1 for _ in folder.glob("rankings/*/*/selection.json"))
            n_tunings = sum(1 for _ in folder.glob("tuning/*/best.json"))
            expected = (len(SELECTORS) * len(SIZES[split]) + 1) * len(MODELS) * len(TARGETS)
            print(f"{split}: точек {n_points}/{expected}, рейтингов {n_ranks}/24, подборов {n_tunings}/6")
        return
    run(project, tuple(dict.fromkeys(args.splits)), args.workers, mode=args.mode)


if __name__ == "__main__":
    main()
