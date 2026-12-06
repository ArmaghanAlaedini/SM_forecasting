#!/usr/bin/env python3
"""
08_tune_and_validate_ml_models.py

Tune the hyperparameters of every candidate ML base model on 2020-2023, then
predict every 2024 artificial gap of 07 with the tuned models.

Parameters and hyperparameters
    Parameters are learned from the data in every fit: the split points and
    leaf values of the trees, and the weights of the neural network.
    Hyperparameters are chosen before a fit: the number of trees, their depth
    and leaf size, the learning rate, the regularization, the layer sizes, and
    so on. This script chooses the hyperparameters; every fit then learns its
    parameters.

How the hyperparameters are chosen (settings in 00_config.py)
    Candidates    CANDIDATE_ML_MODELS (random forest, extra trees, HistGBDT,
                  XGBoost, feed-forward neural network), each on every predictor
                  group of ML_TUNING_FEATURE_GROUPS (20 model-group pairs).
    Search        a random search: ML_TUNING_ITERATIONS[model] distinct
                  combinations drawn with a seed from ML_SEARCH_SPACE[model].
                  The seed depends only on the model, so every predictor group
                  tries the same combinations and the groups compare fairly.
    Score         leave-one-year-out cross-validation inside 2020-2023: train
                  on three years, score the fourth, four times. The combination
                  with the lowest mean RMSE over the four held-out years wins.
                  MAE, bias, unbiased RMSE, and R-squared are recorded too.
    Reference     the settings of the earlier paper (ML_REFERENCE_SETTINGS) get
                  the same cross-validation, so the gain from tuning is
                  reported. They also count as a candidate: when no drawn
                  combination beats them, they are kept.
    2024          the winning combination and the reference settings are refit
                  on all training rows and predict every 2024 target pixel.

Assumptions and constraints
    - One model for AM and PM together. The groups with space and time
      predictors include the pass indicator (pass_pm), the others do not.
    - The ML models use no same-day SMAP. A pixel's prediction therefore does
      not depend on which other pixels a holdout design hid, so every design's
      targets are scored with the same predictions. 07's whole_field design
      holds every observed 2024 pixel, so the predictions also cover the
      random cell, spatial block, and swath cut targets.
    - Training rows: the same MAX_ML_TRAIN_ROWS observed 2020-2023 pixels (drawn
      once with RANDOM_SEED) for every candidate, fold, and later stage.
      Every observed pixel counts, whatever its quality flag.
    - Missing predictor values are replaced by the training median inside each
      fit, so a held-out year never informs its own filling. The neural network
      also standardizes its inputs inside the fit.
    - Neighboring days of one year are strongly correlated, so folds are whole
      years; a random row split would score the models on near-copies of their
      training rows and favor overfitting.
    - 2024 and 2025 are never used for tuning.

Reusing finished work (important on Nova)
    tune        combinations whose four folds are already in
                tuning/cv_results/<model>-<group>.csv are skipped, so a task
                that ran out of time is simply resubmitted. A side file
                <model>-<group>.training_sample.txt records which training
                sample the folds used; a different sample stops the task with
                a message, because the folds would mix two samples.
                The refit and 2024 predictions are skipped when the stored
                predictions cover exactly the current 2024 targets and come
                from the same winning combination.
    summarize   checks that every target of every design has ML predictions
                and stops with a message when one does not.

Stages (each can run by itself; on Nova they are separate Slurm jobs)
    prepare     reads the complete tables once: the training sample and the
                predictors of every distinct 2024 target pixel
    tune        one model on one predictor group (cross-validation, refit, 2024)
    summarize   merges all tasks, scores 2024 per design, figure, report
    all         prepare, every tune task, and summarize, one after the other

Inputs
    03_full_smap_iem_data/<pass>/complete/*.csv          (from 03)
    07_holdout_manifests/holdouts_validation_2024_*.csv  (from 07)

Outputs (08_ml_tuning_and_validation/)
    data/ml_training_sample_2020_2023.parquet   training rows (the same in every stage)
    data/validation_2024_targets.parquet        predictors of every distinct 2024 target pixel
    data/training_sample_summary.csv            rows per year and pass, missing share per predictor
    tuning/cv_results/<model>-<group>.csv       every combination, one row per held-out year
    tuning/best_parameters/<model>-<group>.json winning and reference settings with their scores
    tuning/ml_tuning_summary.csv                every combination: mean and spread over the folds
    predictions_by_configuration/<model>-<group>.parquet   2024 predictions, tuned and reference
    ml_best_hyperparameters.csv                 winner per model and group, gain over the reference
    ml_validation_predictions_2024.parquet      every 2024 target pixel, every configuration
    ml_validation_metrics_2024.csv              2024 metrics per design, pass, model, group, setting
    ml_tuning_report.txt                        the results in words and tables
    figures/cv_rmse_tuning.png/.pdf             cross-validation RMSE, tuned and reference settings

Run (from the project root)
    python src/code/smap_gap_filling/08_tune_and_validate_ml_models.py --stage prepare
    python src/code/smap_gap_filling/08_tune_and_validate_ml_models.py --stage tune --task-index 0
    python src/code/smap_gap_filling/08_tune_and_validate_ml_models.py --stage tune --model xgboost --feature-group selected_iem_pta
    python src/code/smap_gap_filling/08_tune_and_validate_ml_models.py --stage summarize
    python src/code/smap_gap_filling/08_tune_and_validate_ml_models.py --stage all
    The task index runs over the models (outer) and predictor groups (inner):
    index = model position * number of groups + group position, 0 to 19.
    For a quick local test set SMAP_ML_TUNING_ITERATIONS_CAP=2 and
    SMAP_MAX_ML_TRAIN_ROWS=20000.
"""

from __future__ import annotations

import argparse
import itertools
import json
import time
import warnings
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import matplotlib

# Nova has no display. The Agg backend draws figures straight to files; it has
# to be chosen before pyplot is imported.
matplotlib.use(backend="Agg")

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from sklearn.exceptions import ConvergenceWarning  # noqa: E402

from gapfill_workflow_common import (  # noqa: E402
    FEATURE_GROUP_LABELS,
    FIGURE_WIDTH_IN,
    HOLDOUT_MODE_LABELS,
    ML_MODEL_LABELS,
    accuracy_metrics,
    apply_figure_style,
    build_ml_model,
    cfg,
    journal_style,
    list_complete_files,
    predict_in_chunks,
    read_complete_file,
    read_target_pixels,
    save_figure,
    stable_seed,
    training_sample_fingerprint,
    viridis_colors,
)


# =============================================================================
# Settings of this script
# =============================================================================

OUT_DIR = cfg.ML_VALIDATION_DIR
DATA_DIR = OUT_DIR / "data"
FIG_DIR = OUT_DIR / "figures"
TRAINING_SUMMARY_PATH = DATA_DIR / "training_sample_summary.csv"
REPORT_PATH = OUT_DIR / "ml_tuning_report.txt"

# Basic columns kept with every row besides the predictors.
ID_COLUMNS = ["date", "year", "pass", "file_id", cfg.KEY]


# =============================================================================
# Candidates and models
# =============================================================================

def tuning_tasks() -> list[tuple[str, str]]:
    """Every (model, predictor group) pair, in task-index order."""
    return [(model_name, group) for model_name in cfg.CANDIDATE_ML_MODELS for group in cfg.ML_TUNING_FEATURE_GROUPS]


def number_of_iterations(model_name: str) -> int:
    """Combinations tried for one model (ML_TUNING_ITERATIONS, capped for quick tests)."""
    iterations = cfg.ML_TUNING_ITERATIONS[model_name]
    if cfg.ML_TUNING_ITERATIONS_CAP is not None:
        iterations = min(iterations, cfg.ML_TUNING_ITERATIONS_CAP)
    return iterations


def draw_candidates(model_name: str) -> list[dict]:
    """The combinations tried for one model, in the order they are evaluated.

    Every combination of the search space is listed, and the requested number
    is drawn without replacement with a seed that depends only on the model,
    so every predictor group tries the same combinations.
    """
    space = cfg.ML_SEARCH_SPACE[model_name]
    names = sorted(space)
    combinations = list(itertools.product(*(space[name] for name in names)))
    generator = np.random.default_rng(seed=stable_seed("ml_tuning", model_name))
    n_draws = min(number_of_iterations(model_name=model_name), len(combinations))
    picks = generator.choice(a=len(combinations), size=n_draws, replace=False)
    return [dict(zip(names, combinations[index])) for index in picks]


def parameters_to_text(parameters: dict) -> str:
    """One combination as sorted JSON text, the key under which it is stored."""
    return json.dumps(obj={key: (list(value) if isinstance(value, tuple) else value) for key, value in sorted(parameters.items())})


# =============================================================================
# Stage 1: prepare
# =============================================================================

def predictor_columns() -> list[str]:
    """Every predictor of every tuned group, each once."""
    columns: list[str] = []
    for group in cfg.ML_TUNING_FEATURE_GROUPS:
        columns += [column for column in cfg.ML_FEATURE_GROUPS[group] if column not in columns]
    return columns


def read_observed_rows(task: tuple[str, str]) -> pd.DataFrame:
    """Observed pixels of one complete table with the predictors (runs in a worker process)."""
    pass_name, path_text = task
    columns = [cfg.KEY, cfg.TARGET, "smap_status", "x", "y", *cfg.ALL_IEM_PTA_FEATURES]
    frame = read_complete_file(pass_name=pass_name, path=Path(path_text), usecols=columns)
    frame[cfg.TARGET] = pd.to_numeric(arg=frame[cfg.TARGET], errors="coerce")
    observed = np.isfinite(frame[cfg.TARGET].to_numpy(dtype=float))
    if "smap_status" in frame.columns:
        observed &= (frame["smap_status"].astype(dtype=str) == "observed").to_numpy()
    keep = [column for column in [*ID_COLUMNS, cfg.TARGET, *predictor_columns()] if column in frame.columns]
    return frame.loc[observed, keep]


def check_predictors(frame: pd.DataFrame, where: str) -> None:
    """Stop when the complete tables lack a predictor column."""
    missing = [column for column in predictor_columns() if column not in frame.columns]
    if missing:
        raise ValueError(f"The complete tables ({where}) lack predictor columns {missing}. Rerun 03 with the IEM columns of 02.")


def load_validation_manifests(holdout_modes: list[str] | None = None) -> pd.DataFrame:
    """The 2024 targets of every design (or of holdout_modes) from 07."""
    parts = []
    for holdout_mode in holdout_modes or cfg.HOLDOUT_MODES:
        path = cfg.get_holdout_manifest_path(split="validation", holdout_mode=holdout_mode)
        if not path.is_file():
            raise FileNotFoundError(f"Missing {path}. Run 07 first.")
        parts.append(pd.read_csv(filepath_or_buffer=path, dtype={cfg.KEY: str},
                                 usecols=["holdout_mode", "date", "pass", "file_id", cfg.KEY, "observed"]))
    return pd.concat(objs=parts, ignore_index=True)


def stage_prepare() -> None:
    """Write the training sample and the predictors of every distinct 2024 target pixel."""
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    workers = max(1, min(cfg.N_CPUS, 16))

    files = list_complete_files(years=cfg.TRAIN_YEARS)
    print(f"Reading the observed pixels of {len(files):,} complete tables of {cfg.TRAIN_YEARS} ({workers} processes) ...")
    tasks = [(pass_name, str(path)) for pass_name, path in files]
    # map keeps the order of the files, so the sample below is reproducible.
    with ProcessPoolExecutor(max_workers=workers) as pool:
        frames = list(pool.map(read_observed_rows, tasks, chunksize=8))
    observed = pd.concat(objs=frames, ignore_index=True)
    check_predictors(frame=observed, where="2020-2023")
    print(f"  {len(observed):,} observed pixels")

    n_rows = len(observed) if cfg.MAX_ML_TRAIN_ROWS is None else min(cfg.MAX_ML_TRAIN_ROWS, len(observed))
    generator = np.random.default_rng(seed=cfg.RANDOM_SEED)
    picks = np.sort(a=generator.choice(a=len(observed), size=n_rows, replace=False))
    sample = observed.iloc[picks].reset_index(drop=True)
    sample["date"] = pd.to_datetime(arg=sample["date"])
    sample.to_parquet(path=cfg.ML_TRAINING_SAMPLE_PATH, index=False)
    print(f"  training sample: {len(sample):,} rows -> {cfg.ML_TRAINING_SAMPLE_PATH}")

    counts = sample.groupby(by=["year", "pass"]).size().rename(index="n_rows").reset_index()
    missing = pd.DataFrame(
        data={"predictor": predictor_columns(), "missing_share": [float(sample[column].isna().mean()) for column in predictor_columns()]}
    )
    with TRAINING_SUMMARY_PATH.open(mode="w", encoding="utf-8") as handle:
        handle.write(f"# observed 2020-2023 pixels: {len(observed)}; training sample: {len(sample)} (seed {cfg.RANDOM_SEED})\n")
        counts.to_csv(path_or_buf=handle, index=False)
        handle.write("\n")
        missing.to_csv(path_or_buf=handle, index=False)

    # Every distinct target pixel of every design, once (designs share pixels).
    manifests = load_validation_manifests()
    targets = manifests[["file_id", "pass", cfg.KEY]].drop_duplicates()
    print(f"Reading the predictors of {len(targets):,} distinct 2024 target pixels ...")
    # read_target_pixels sorts by field and pixel, so the file is identical whenever the targets are.
    target_rows = read_target_pixels(targets=targets, columns=[cfg.TARGET, "x", "y", *cfg.ALL_IEM_PTA_FEATURES], workers=workers)
    keep = [column for column in [*ID_COLUMNS, cfg.TARGET, *predictor_columns()] if column in target_rows.columns]
    target_rows = target_rows[keep].rename(columns={cfg.TARGET: "observed"})
    check_predictors(frame=target_rows, where="2024")
    target_rows["date"] = pd.to_datetime(arg=target_rows["date"])
    target_rows.to_parquet(path=cfg.ML_VALIDATION_TARGETS_PATH, index=False)
    print(f"  {len(target_rows):,} target pixels -> {cfg.ML_VALIDATION_TARGETS_PATH}")


# =============================================================================
# Stage 2: tune one model on one predictor group
# =============================================================================

def check_training_sample(results_path: Path, fingerprint: str) -> None:
    """Make sure resumed cross-validation rows were made with the current training sample.

    The side file is written with the first cross-validation rows. Rows from an
    earlier version of this script have no side file; they are assumed to come
    from the same sample (prepare draws it the same way from the same inputs)
    and the side file is written now.
    """
    side_path = results_path.with_suffix(suffix=".training_sample.txt")
    if side_path.is_file():
        stored = side_path.read_text(encoding="utf-8").strip()
        if stored != fingerprint:
            raise RuntimeError(
                f"{results_path.name} was made with another training sample ({stored}, now {fingerprint}). "
                "Move the folder tuning/cv_results aside and run the tune tasks again, so the folds do not mix two samples."
            )
        return
    if results_path.is_file():
        print(f"  note: {results_path.name} has no training-sample record; assuming it used the current sample {fingerprint}")
    side_path.write_text(data=fingerprint + "\n", encoding="utf-8")


def finished_candidates(path: Path) -> set[str]:
    """Candidates whose every held-out year is already in the results file."""
    if not path.is_file():
        return set()
    done = pd.read_csv(filepath_or_buffer=path, usecols=["candidate_id", "held_out_year"])
    n_folds = done.groupby(by="candidate_id")["held_out_year"].nunique()
    return set(n_folds[n_folds == len(cfg.TRAIN_YEARS)].index)


def append_rows(path: Path, rows: list[dict]) -> None:
    """Add rows to a CSV, writing the header only when the file is new (so a stopped task loses at most one combination)."""
    frame = pd.DataFrame(data=rows)
    frame.to_csv(path_or_buf=path, mode="a", header=not path.is_file(), index=False)


def cross_validate(model_name: str, parameters: dict, features: pd.DataFrame, target: np.ndarray, years: np.ndarray) -> list[dict]:
    """Leave-one-year-out scores of one combination."""
    rows = []
    for held_out_year in cfg.TRAIN_YEARS:
        test = years == held_out_year
        if not test.any() or test.all():
            continue
        model = build_ml_model(model_name=model_name, parameters=parameters, n_jobs=cfg.N_CPUS)
        start = time.perf_counter()
        model.fit(X=features.loc[~test], y=target[~test])
        fit_seconds = time.perf_counter() - start
        predicted = predict_in_chunks(model=model, features=features.loc[test])
        rows.append({"held_out_year": held_out_year, **accuracy_metrics(observed=target[test], predicted=predicted), "fit_seconds": round(fit_seconds, 2)})
    return rows


def predictions_are_current(prediction_path: Path, record_path: Path, targets: pd.DataFrame, best_parameters: dict) -> bool:
    """True when the stored 2024 predictions cover exactly the current targets and come from the current winner."""
    if not prediction_path.is_file() or not record_path.is_file():
        return False
    record = json.loads(s=record_path.read_text(encoding="utf-8"))
    if record.get("best_parameters") != best_parameters:
        return False
    stored = pd.read_parquet(path=prediction_path, columns=["file_id", cfg.KEY])
    return stored.reset_index(drop=True).equals(other=targets[["file_id", cfg.KEY]].reset_index(drop=True))


def stage_tune(model_name: str, feature_group: str) -> None:
    """Cross-validate every combination of one model on one group, then refit the winner and predict 2024."""
    for folder in [cfg.ML_TUNING_DIR / "cv_results", cfg.ML_TUNING_DIR / "best_parameters", OUT_DIR / "predictions_by_configuration"]:
        folder.mkdir(parents=True, exist_ok=True)
    for path in [cfg.ML_TRAINING_SAMPLE_PATH, cfg.ML_VALIDATION_TARGETS_PATH]:
        if not path.is_file():
            raise FileNotFoundError(f"Missing {path}. Run --stage prepare first.")

    features_used = cfg.ML_FEATURE_GROUPS[feature_group]
    sample = pd.read_parquet(path=cfg.ML_TRAINING_SAMPLE_PATH)
    features = sample[features_used]
    target = sample[cfg.TARGET].to_numpy(dtype=float)
    years = sample["year"].to_numpy(dtype=int)

    results_path = cfg.get_tuning_cv_results_path(model_name=model_name, feature_group=feature_group)
    check_training_sample(results_path=results_path, fingerprint=training_sample_fingerprint(sample=sample))
    done = finished_candidates(path=results_path)
    candidates = [("reference", 0, cfg.ML_REFERENCE_SETTINGS[model_name])]
    candidates += [(f"c{order:03d}", order, parameters) for order, parameters in enumerate(draw_candidates(model_name=model_name), start=1)]

    print(f"08 tune: {ML_MODEL_LABELS[model_name]} on {FEATURE_GROUP_LABELS.get(feature_group, feature_group)} "
          f"({len(features_used)} predictors, {len(sample):,} rows, {cfg.N_CPUS} cores)")
    print(f"  {len(candidates) - 1} combinations + the reference settings; {len(done)} already finished")
    task_start = time.perf_counter()
    for candidate_id, order, parameters in candidates:
        if candidate_id in done:
            continue
        start = time.perf_counter()
        fold_rows = cross_validate(model_name=model_name, parameters=parameters, features=features, target=target, years=years)
        text = parameters_to_text(parameters=parameters)
        append_rows(
            path=results_path,
            rows=[
                {"model": model_name, "feature_group": feature_group, "candidate_id": candidate_id, "candidate_order": order,
                 "is_reference": candidate_id == "reference", "parameters": text, **row}
                for row in fold_rows
            ],
        )
        mean_rmse = np.mean(a=[row["rmse"] for row in fold_rows]) if fold_rows else np.nan
        print(f"  {candidate_id:>9}  mean RMSE {mean_rmse:.5f}  ({time.perf_counter() - start:6.1f} s)  {text}")

    # Only the candidates of the current search count (the results file may hold
    # more when the search was larger before), each with all of its folds.
    current_ids = {candidate_id for candidate_id, _, _ in candidates}
    results = pd.read_csv(filepath_or_buffer=results_path)
    results = results[results["candidate_id"].isin(values=current_ids)]
    summary = (
        results.groupby(by=["candidate_id", "candidate_order", "is_reference", "parameters"])
        .agg(cv_rmse_mean=("rmse", "mean"), cv_rmse_std=("rmse", "std"), cv_mae_mean=("mae", "mean"),
             cv_bias_mean=("bias", "mean"), cv_ubrmse_mean=("ubrmse", "mean"), cv_r2_mean=("r2", "mean"), n_folds=("rmse", "size"))
        .reset_index()
    )
    summary = summary[summary["n_folds"] == len(cfg.TRAIN_YEARS)]
    # The reference settings are one of the candidates: when no drawn combination
    # beats them, they are kept, so tuning never makes a model worse. Ties go to
    # the earlier candidate.
    ranked = summary.sort_values(by=["cv_rmse_mean", "candidate_order"])
    best = ranked.iloc[0]
    reference = summary[summary["is_reference"]].iloc[0]
    tuned = summary[~summary["is_reference"]]
    best_parameters = json.loads(s=best["parameters"])

    prediction_path = cfg.get_ml_validation_prediction_path(model_name=model_name, feature_group=feature_group)
    record_path = cfg.get_tuning_result_path(model_name=model_name, feature_group=feature_group)
    targets = pd.read_parquet(path=cfg.ML_VALIDATION_TARGETS_PATH)
    if predictions_are_current(prediction_path=prediction_path, record_path=record_path, targets=targets, best_parameters=best_parameters):
        print(f"  best {best['candidate_id']} (mean CV RMSE {best['cv_rmse_mean']:.5f}); "
              "the stored 2024 predictions are current, refit skipped")
        return

    # Refit the winner and the reference settings on all training rows and predict 2024.
    predictions = targets[["file_id", cfg.KEY]].copy()
    fit_seconds = {}
    for setting, parameters_text in [("tuned", best["parameters"]), ("reference", reference["parameters"])]:
        model = build_ml_model(model_name=model_name, parameters=json.loads(s=parameters_text), n_jobs=cfg.N_CPUS)
        start = time.perf_counter()
        model.fit(X=features, y=target)
        fit_seconds[setting] = round(time.perf_counter() - start, 2)
        predictions[setting] = predict_in_chunks(model=model, features=targets[features_used]).astype(dtype=np.float32)
    predictions.to_parquet(path=prediction_path, index=False)

    record = {
        "model": model_name,
        "feature_group": feature_group,
        "features": features_used,
        "n_training_rows": int(len(sample)),
        "n_candidates": int(len(tuned)),
        "best_candidate_id": best["candidate_id"],
        "best_is_reference": bool(best["is_reference"]),
        "best_parameters": best_parameters,
        "best_cv_rmse_mean": float(best["cv_rmse_mean"]),
        "best_cv_rmse_std": float(best["cv_rmse_std"]),
        "reference_parameters": json.loads(s=reference["parameters"]),
        "reference_cv_rmse_mean": float(reference["cv_rmse_mean"]),
        "reference_cv_rmse_std": float(reference["cv_rmse_std"]),
        "fixed_settings": {key: value for key, value in cfg.ML_FIXED_SETTINGS[model_name].items()},
        "refit_seconds": fit_seconds,
        "task_minutes": round((time.perf_counter() - task_start) / 60.0, 1),
    }
    record_path.write_text(data=json.dumps(obj=record, indent=2, default=str), encoding="utf-8")
    print(f"  best {best['candidate_id']}: mean CV RMSE {best['cv_rmse_mean']:.5f} "
          f"(reference {reference['cv_rmse_mean']:.5f}); 2024 predictions written for {len(predictions):,} pixels")


# =============================================================================
# Stage 3: summarize
# =============================================================================

def read_all_results() -> tuple[pd.DataFrame, pd.DataFrame, list[dict]]:
    """Fold rows, per-combination summary, and winner records of every finished task."""
    parts, records = [], []
    for model_name, group in tuning_tasks():
        path = cfg.get_tuning_cv_results_path(model_name=model_name, feature_group=group)
        record_path = cfg.get_tuning_result_path(model_name=model_name, feature_group=group)
        if not path.is_file() or not record_path.is_file():
            print(f"  missing tuning results of {model_name} on {group} (task not finished)")
            continue
        parts.append(pd.read_csv(filepath_or_buffer=path))
        records.append(json.loads(s=record_path.read_text(encoding="utf-8")))
    if not parts:
        raise FileNotFoundError("No finished tuning task. Run --stage tune first.")
    folds = pd.concat(objs=parts, ignore_index=True)
    summary = (
        folds.groupby(by=["model", "feature_group", "candidate_id", "candidate_order", "is_reference", "parameters"])
        .agg(cv_rmse_mean=("rmse", "mean"), cv_rmse_std=("rmse", "std"), cv_mae_mean=("mae", "mean"),
             cv_bias_mean=("bias", "mean"), cv_ubrmse_mean=("ubrmse", "mean"), cv_r2_mean=("r2", "mean"),
             mean_fit_seconds=("fit_seconds", "mean"), n_folds=("rmse", "size"))
        .reset_index()
    )
    summary["rank"] = summary.groupby(by=["model", "feature_group"])["cv_rmse_mean"].rank(method="first")
    return folds, summary, records


def best_table(records: list[dict]) -> pd.DataFrame:
    """One row per model and group: the winning combination, its score, and the gain over the reference."""
    rows = []
    for record in records:
        rows.append(
            {
                "model": record["model"],
                "feature_group": record["feature_group"],
                "n_predictors": len(record["features"]),
                "n_training_rows": record["n_training_rows"],
                "n_candidates": record["n_candidates"],
                "best_candidate_id": record["best_candidate_id"],
                "best_is_reference": record.get("best_is_reference", False),
                "best_cv_rmse": record["best_cv_rmse_mean"],
                "best_cv_rmse_std": record["best_cv_rmse_std"],
                "reference_cv_rmse": record["reference_cv_rmse_mean"],
                "cv_rmse_gain_percent": 100.0 * (record["reference_cv_rmse_mean"] - record["best_cv_rmse_mean"]) / record["reference_cv_rmse_mean"],
                "best_parameters": json.dumps(obj=record["best_parameters"], sort_keys=True),
                **{f"best_{key}": (json.dumps(obj=value) if isinstance(value, list) else value) for key, value in sorted(record["best_parameters"].items())},
                "refit_seconds_tuned": record["refit_seconds"].get("tuned"),
                "task_minutes": record["task_minutes"],
            }
        )
    return pd.DataFrame(data=rows)


def merge_predictions(records: list[dict]) -> pd.DataFrame:
    """Every 2024 target pixel with the prediction of every configuration and setting."""
    targets = pd.read_parquet(path=cfg.ML_VALIDATION_TARGETS_PATH, columns=["file_id", "date", "pass", cfg.KEY, "x", "y", "observed"])
    for record in records:
        name = cfg.ml_configuration_name(model_name=record["model"], feature_group=record["feature_group"])
        predictions = pd.read_parquet(path=cfg.get_ml_validation_prediction_path(model_name=record["model"], feature_group=record["feature_group"]))
        predictions = predictions.rename(columns={"tuned": f"tuned-{name}", "reference": f"reference-{name}"})
        targets = targets.merge(right=predictions, on=["file_id", cfg.KEY], how="left")
    return targets


def check_coverage(wide: pd.DataFrame, manifests: pd.DataFrame) -> pd.DataFrame:
    """Share of every design's targets with an ML prediction; stops when a target has none.

    A target without a prediction means 07 changed its targets after 08 prepared
    them (for example a design without whole_field); prepare and tune must then
    run again.
    """
    prediction_columns = [column for column in wide.columns if column.startswith(("tuned-", "reference-"))]
    keyed = wide.set_index(keys=["file_id", cfg.KEY])[prediction_columns]
    rows = []
    for holdout_mode, manifest in manifests.groupby(by="holdout_mode", sort=False):
        joined = manifest.join(other=keyed, on=["file_id", cfg.KEY])
        share = float(np.isfinite(joined[prediction_columns].to_numpy(dtype=float)).all(axis=1).mean()) if len(joined) else np.nan
        rows.append({"holdout_mode": holdout_mode, "n_targets": len(joined), "share_with_every_prediction": share})
    coverage = pd.DataFrame(data=rows)
    incomplete = coverage[coverage["share_with_every_prediction"] < 1.0]
    if not incomplete.empty:
        raise RuntimeError(
            "Some 2024 targets have no ML prediction:\n" + incomplete.to_string(index=False)
            + "\nRun 08 --stage prepare and the tune tasks again (finished cross-validation is reused)."
        )
    return coverage


def validation_metrics(wide: pd.DataFrame, manifests: pd.DataFrame) -> pd.DataFrame:
    """2024 metrics per design, pass (all, am, pm), model, group, and setting."""
    rows = []
    prediction_columns = [column for column in wide.columns if column.startswith(("tuned-", "reference-"))]
    keyed = wide.set_index(keys=["file_id", cfg.KEY])[prediction_columns]
    for holdout_mode, manifest in manifests.groupby(by="holdout_mode", sort=False):
        joined = manifest.join(other=keyed, on=["file_id", cfg.KEY])
        for pass_label, subset in [("all", joined), *[(name, joined[joined["pass"] == name]) for name in cfg.PASSES]]:
            observed = subset["observed"].to_numpy(dtype=float)
            for column in prediction_columns:
                # Column names are "<setting>-<model>-<group>"; the group may contain
                # underscores but no hyphen, so two splits are enough.
                setting, model_name, group = column.split(sep="-", maxsplit=2)
                rows.append(
                    {"holdout_mode": holdout_mode, "pass": pass_label, "model": model_name, "feature_group": group,
                     "setting": setting, **accuracy_metrics(observed=observed, predicted=subset[column].to_numpy(dtype=float))}
                )
    return pd.DataFrame(data=rows)


# --- figure -----------------------------------------------------------------

def plot_cv_rmse(best: pd.DataFrame) -> list[Path]:
    """Mean cross-validation RMSE of every model and group: winner (filled) and reference settings (open).

    Answers two questions at once: how much tuning gained, and which model and
    predictor group fit 2020-2023 best.
    """
    models = [model for model in cfg.CANDIDATE_ML_MODELS if model in set(best["model"])]
    groups = [group for group in cfg.ML_TUNING_FEATURE_GROUPS if group in set(best["feature_group"])]
    colors = dict(zip(groups, viridis_colors(n=len(groups), start=0.0, stop=0.8)))
    offsets = dict(zip(groups, np.linspace(start=-0.27, stop=0.27, num=len(groups))))

    with plt.rc_context(rc=journal_style()):
        figure, axis = plt.subplots(figsize=(FIGURE_WIDTH_IN, 0.42 * len(models) + 1.0))
        for row in best.itertuples(index=False):
            if row.model not in models or row.feature_group not in groups:
                continue
            y = models.index(row.model) + offsets[row.feature_group]
            color = colors[row.feature_group]
            reference, tuned = 1000.0 * row.reference_cv_rmse, 1000.0 * row.best_cv_rmse
            axis.plot([reference, tuned], [y, y], color=color, linewidth=0.8, zorder=2)
            axis.plot([reference], [y], marker="o", markersize=4.0, markerfacecolor="white", markeredgecolor=color, markeredgewidth=1.0, linestyle="none", zorder=3)
            axis.plot([tuned], [y], marker="o", markersize=4.0, color=color, linestyle="none", zorder=4)
        axis.set_yticks(ticks=range(len(models)), labels=[ML_MODEL_LABELS[model] for model in models])
        axis.invert_yaxis()
        axis.set_xlabel(xlabel=r"Mean cross-validation RMSE, 2020-2023 (10$^{-3}$ m$^3$ m$^{-3}$)")
        axis.grid(visible=True, axis="x", alpha=0.25)
        axis.grid(visible=False, axis="y")

        handles = [Line2D(xdata=[], ydata=[], marker="o", markersize=4.0, color=colors[group], linestyle="none", label=FEATURE_GROUP_LABELS.get(group, group))
                   for group in groups]
        handles += [
            Line2D(xdata=[], ydata=[], marker="o", markersize=4.0, color="0.3", linestyle="none", label="Tuned"),
            Line2D(xdata=[], ydata=[], marker="o", markersize=4.0, markerfacecolor="white", markeredgecolor="0.3", linestyle="none", label="Earlier settings"),
        ]
        figure.tight_layout()
        figure.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, 0.0), ncol=len(handles), frameon=False, handletextpad=0.3, columnspacing=1.2)
        return save_figure(figure=figure, output_stem=FIG_DIR / "cv_rmse_tuning")


# --- report -----------------------------------------------------------------

def write_report(best: pd.DataFrame, folds: pd.DataFrame, metrics: pd.DataFrame, coverage: pd.DataFrame) -> None:
    """Write ml_tuning_report.txt."""
    lines = ["08 ML hyperparameter tuning (2020-2023) and 2024 validation", "=" * 78, ""]
    lines += [
        "1. Settings",
        "-" * 78,
        f"    training rows            {int(best['n_training_rows'].iloc[0]):,} observed 2020-2023 pixels (seed {cfg.RANDOM_SEED})",
        f"    cross-validation         leave one year out ({', '.join(str(year) for year in cfg.TRAIN_YEARS)})",
        "    combinations per model   " + ", ".join(f"{ML_MODEL_LABELS[model]} {number_of_iterations(model_name=model)}" for model in cfg.CANDIDATE_ML_MODELS),
        "",
        "2. Winner per model and predictor group (mean CV RMSE over the four held-out years, m3/m3)",
        "-" * 78,
    ]
    table = best[["model", "feature_group", "best_cv_rmse", "best_cv_rmse_std", "reference_cv_rmse", "cv_rmse_gain_percent", "best_candidate_id"]].copy()
    table = table.sort_values(by=["best_cv_rmse"]).rename(columns={
        "best_cv_rmse": "cv_rmse", "best_cv_rmse_std": "sd_over_years", "reference_cv_rmse": "earlier_settings",
        "cv_rmse_gain_percent": "gain_%", "best_candidate_id": "winner",
    })
    lines += ["    " + line for line in table.round(decimals={"cv_rmse": 5, "sd_over_years": 5, "earlier_settings": 5, "gain_%": 1}).to_string(index=False).splitlines()]
    lines += ["    winner 'reference' means no drawn combination beat the earlier settings.", ""]

    lines += ["3. RMSE of the winner in each held-out year (m3/m3)", "-" * 78]
    winners = folds.merge(right=best[["model", "feature_group", "best_candidate_id"]], left_on=["model", "feature_group", "candidate_id"],
                          right_on=["model", "feature_group", "best_candidate_id"])
    by_year = winners.pivot_table(index=["model", "feature_group"], columns="held_out_year", values="rmse")
    lines += ["    " + line for line in by_year.round(decimals=5).to_string().splitlines()]
    lines.append("")

    lines += ["4. Winning hyperparameters", "-" * 78]
    for record in best.sort_values(by=["model", "feature_group"]).itertuples(index=False):
        lines.append(f"    {record.model:<14} {record.feature_group:<28} {record.best_parameters}")
    lines.append("")

    lines += ["5. 2024 RMSE of the tuned models per design (all target pixels, AM and PM together, m3/m3)", "-" * 78]
    pivot = metrics[(metrics["pass"] == "all") & (metrics["setting"] == "tuned")].pivot_table(
        index=["feature_group", "model"], columns="holdout_mode", values="rmse"
    )
    pivot = pivot.reindex(columns=[mode for mode in cfg.HOLDOUT_MODES if mode in pivot.columns])
    lines += ["    " + line for line in pivot.round(decimals=5).to_string().splitlines()]
    lines += [
        "    The ML predictions of a pixel are the same in every design; designs differ only in which pixels",
        "    they score. The comparison with the GI learners on common support is made by 10.",
        "",
        "6. 2024 targets per design (every target has a prediction of every configuration)",
        "-" * 78,
    ]
    coverage = coverage.assign(design=coverage["holdout_mode"].map(HOLDOUT_MODE_LABELS)).set_index(keys="design")[["n_targets"]]
    lines += ["    " + line for line in coverage.to_string().splitlines()]
    REPORT_PATH.write_text(data="\n".join(lines) + "\n", encoding="utf-8")


def stage_summarize() -> None:
    """Merge every task, score every 2024 design, draw the figure, and write the report."""
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    apply_figure_style()
    folds, summary, records = read_all_results()
    summary.to_csv(path_or_buf=cfg.ML_TUNING_SUMMARY_PATH, index=False)
    best = best_table(records=records)
    best.to_csv(path_or_buf=cfg.ML_BEST_HYPERPARAMETERS_PATH, index=False)

    print("Merging the 2024 predictions ...")
    wide = merge_predictions(records=records)
    manifests = load_validation_manifests()
    coverage = check_coverage(wide=wide, manifests=manifests)
    wide.to_parquet(path=cfg.ML_VALIDATION_PREDICTION_PATH, index=False)
    metrics = validation_metrics(wide=wide, manifests=manifests)
    metrics.to_csv(path_or_buf=cfg.ML_VALIDATION_METRICS_PATH, index=False)

    print("Drawing the figure ...")
    written = plot_cv_rmse(best=best)
    write_report(best=best, folds=folds, metrics=metrics, coverage=coverage)
    for path in [cfg.ML_TUNING_SUMMARY_PATH, cfg.ML_BEST_HYPERPARAMETERS_PATH, cfg.ML_VALIDATION_PREDICTION_PATH,
                 cfg.ML_VALIDATION_METRICS_PATH, REPORT_PATH, *written]:
        print(f"  {path}")
    print()
    print(REPORT_PATH.read_text(encoding="utf-8"))


# =============================================================================
# Main
# =============================================================================

def parse_arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--stage", required=True, choices=["prepare", "tune", "summarize", "all"])
    parser.add_argument("--task-index", type=int, default=None, help="tune: index into (model, predictor group) pairs, 0 to 19")
    parser.add_argument("--model", choices=cfg.CANDIDATE_ML_MODELS, default=None)
    parser.add_argument("--feature-group", choices=list(cfg.ML_FEATURE_GROUPS), default=None)
    return parser.parse_args()


def main() -> None:
    # The neural network warns when early stopping ends before convergence, and
    # scikit-learn warns about feature names when predicting chunks; neither
    # changes a result.
    warnings.filterwarnings(action="ignore", category=ConvergenceWarning)
    warnings.filterwarnings(action="ignore", category=UserWarning, module="sklearn")
    arguments = parse_arguments()
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    if arguments.stage in {"prepare", "all"}:
        stage_prepare()
    if arguments.stage == "tune":
        if arguments.task_index is not None:
            tasks = tuning_tasks()
            if not 0 <= arguments.task_index < len(tasks):
                raise ValueError(f"--task-index must be 0 to {len(tasks) - 1}.")
            model_name, group = tasks[arguments.task_index]
        elif arguments.model and arguments.feature_group:
            model_name, group = arguments.model, arguments.feature_group
        else:
            raise ValueError("--stage tune needs --task-index, or --model and --feature-group.")
        stage_tune(model_name=model_name, feature_group=group)
    if arguments.stage == "all":
        for model_name, group in tuning_tasks():
            stage_tune(model_name=model_name, feature_group=group)
    if arguments.stage in {"summarize", "all"}:
        stage_summarize()


if __name__ == "__main__":
    main()
