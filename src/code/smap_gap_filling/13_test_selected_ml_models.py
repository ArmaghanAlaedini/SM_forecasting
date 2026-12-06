#!/usr/bin/env python3
"""
13_test_selected_ml_models.py

Fit the ML base learners selected by 10 on 2020-2023 and predict every 2025
artificial gap of 07 (the independent test year).

What is fitted
    The NUMBER_OF_SELECTED_ML_MODELS models of the selected predictor group, with
    the hyperparameters 08 tuned, on the same 2020-2023 training sample that 08
    used (ml_training_sample_2020_2023.parquet). These are the models whose 2024
    predictions trained the meta-models (11, 12), so the meta-models see the
    same kind of inputs in 2025. Each fitted model is stored with its ordered
    predictors and settings, and production reuses it.

Assumptions and constraints
    - The ML models use no same-day SMAP, so a pixel's prediction is the same in
      every design. Every distinct 2025 target pixel is predicted once; the
      whole_field design holds every observed 2025 pixel, so the random cell,
      spatial block, and swath cut targets are covered too.
    - Nothing from 2024 or 2025 enters the fit: the training rows are 2020-2023
      and the hyperparameters were tuned on 2020-2023 (08).
    - The script stops when the selection of 10 no longer matches the tuning of
      08 (08 tuned again after 10 ran), when the training sample changed after a
      model was stored, or when a 2025 target gets no prediction.

Reusing finished work
    A stored model is reused when its record (fitted_models/<model>.json, written
    after the model) names the same predictors, settings, and training sample;
    otherwise the model is fitted again. The predictors of the 2025 targets are
    read again only when the 2025 targets of 07 changed.

Inputs
    10_validation_comparison/selected_base_models.json                (from 10)
    08_ml_tuning_and_validation/data/ml_training_sample_2020_2023.parquet,
        tuning/best_parameters/<model>-<group>.json                   (from 08)
    07_holdout_manifests/holdouts_test_2025_<design>.csv              (from 07)
    03_full_smap_iem_data/<pass>/complete/*.csv                       (from 03)

Outputs (13_ml_test/)
    data/test_2025_targets.parquet       predictors of every distinct 2025 target pixel
    fitted_models/<model>.joblib         fitted model with its predictors and settings
    fitted_models/<model>.json           the same record without the model (readable)
    ml_test_predictions_2025.parquet     every 2025 target pixel: observed and pred_<model> (read by 15)
    ml_test_metrics_2025.csv             metrics per design, pass, and model
    ml_test_report.txt                   the results in words and tables

Run (from the project root)
    python src/code/smap_gap_filling/13_test_selected_ml_models.py
"""

from __future__ import annotations

import json
import os
import time
import warnings
from datetime import datetime
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.exceptions import ConvergenceWarning

from gapfill_workflow_common import (
    FEATURE_GROUP_LABELS,
    HOLDOUT_MODE_LABELS,
    ML_MODEL_LABELS,
    accuracy_metrics,
    build_ml_model,
    cfg,
    load_base_model_selection,
    predict_in_chunks,
    prediction_column,
    read_target_pixels,
    training_sample_fingerprint,
)


# =============================================================================
# Settings of this script
# =============================================================================

OUT_DIR = cfg.ML_TEST_DIR
METRICS_PATH = OUT_DIR / "ml_test_metrics_2025.csv"
REPORT_PATH = OUT_DIR / "ml_test_report.txt"

ID_COLUMNS = ["file_id", "date", "year", "pass", cfg.KEY]


# =============================================================================
# Inputs
# =============================================================================

def check_selection_against_tuning(selection: dict) -> None:
    """Stop when the settings in the selection of 10 differ from the tuning records of 08."""
    group = selection["predictor_group"]
    for entry in selection["ml_models"]:
        path = cfg.get_tuning_result_path(model_name=entry["model"], feature_group=group)
        if not path.is_file():
            raise FileNotFoundError(f"Missing {path}. Run 08 (tune) first.")
        record = json.loads(s=path.read_text(encoding="utf-8"))
        if record.get("best_parameters") != entry["hyperparameters"] or record.get("features") != selection["features"]:
            raise RuntimeError(f"The settings of {entry['model']} in {cfg.BASE_MODEL_SELECTION_PATH.name} differ from 08's tuning "
                               f"({path.name}). Run 10 again, then 11 onward.")


def read_test_manifests() -> pd.DataFrame:
    """The 2025 targets of every design (07)."""
    parts = []
    for holdout_mode in cfg.HOLDOUT_MODES:
        path = cfg.get_holdout_manifest_path(split="test", holdout_mode=holdout_mode)
        if not path.is_file():
            raise FileNotFoundError(f"Missing {path}. Run 07 first.")
        parts.append(pd.read_csv(filepath_or_buffer=path, dtype={cfg.KEY: str}, usecols=["holdout_mode", "date", "pass", "file_id", cfg.KEY, "observed"]))
    return pd.concat(objs=parts, ignore_index=True)


def load_targets(manifests: pd.DataFrame, features: list[str]) -> pd.DataFrame:
    """Predictors of every distinct 2025 target pixel, read again only when the targets changed."""
    distinct = manifests[["file_id", "pass", cfg.KEY]].drop_duplicates().sort_values(by=["file_id", cfg.KEY]).reset_index(drop=True)
    path = cfg.ML_TEST_TARGETS_PATH
    if path.is_file():
        stored = pd.read_parquet(path=path)
        same_targets = stored[["file_id", cfg.KEY]].reset_index(drop=True).equals(other=distinct[["file_id", cfg.KEY]])
        if same_targets and all(column in stored.columns for column in features):
            print(f"  2025 target predictors reused ({len(stored):,} pixels, {path.name})")
            return stored
    workers = max(1, min(cfg.N_CPUS, 16))
    print(f"  reading the predictors of {len(distinct):,} distinct 2025 target pixels ({workers} processes) ...")
    targets = read_target_pixels(targets=distinct, columns=[cfg.TARGET, "x", "y", *cfg.ALL_IEM_PTA_FEATURES], workers=workers)
    keep = list(dict.fromkeys([*ID_COLUMNS, cfg.TARGET, "x", "y", *features]))
    missing = [column for column in keep if column not in targets.columns]
    if missing:
        raise RuntimeError(f"The 2025 complete tables lack {missing}. Rerun 03 with the IEM columns of 02.")
    targets = targets[keep].rename(columns={cfg.TARGET: "observed"})
    targets["date"] = pd.to_datetime(arg=targets["date"])
    path.parent.mkdir(parents=True, exist_ok=True)
    targets.to_parquet(path=path, index=False)
    return targets


# =============================================================================
# Fitting and predicting
# =============================================================================

def record_path(model_name: str) -> Path:
    return cfg.get_fitted_ml_model_path(model_name=model_name).with_suffix(suffix=".json")


def write_atomically(path: Path, write) -> None:
    """Write a file under a temporary name and rename it, so a stopped job never leaves half a file."""
    temporary = path.with_name(name=f"{path.name}.{os.getpid()}.partial")
    write(target=temporary)
    os.replace(src=temporary, dst=path)


def fitted_model(entry: dict, selection: dict, sample: pd.DataFrame, fingerprint: str) -> dict:
    """The fitted model of one selected entry: loaded when the stored one is current, fitted otherwise."""
    model_name = entry["model"]
    features = list(selection["features"])
    record = {
        "model": model_name,
        "predictor_group": selection["predictor_group"],
        "features": features,
        "hyperparameters": entry["hyperparameters"],
        "fixed_settings": dict(cfg.ML_FIXED_SETTINGS[model_name]),
        "training_sample_fingerprint": fingerprint,
        "n_training_rows": int(len(sample)),
        "training_years": list(cfg.TRAIN_YEARS),
        "random_seed": cfg.RANDOM_SEED,
    }
    model_path = cfg.get_fitted_ml_model_path(model_name=model_name)
    stored = json.loads(s=record_path(model_name=model_name).read_text(encoding="utf-8")) if record_path(model_name=model_name).is_file() else {}
    if model_path.is_file() and all(stored.get(key) == value for key, value in record.items()):
        print(f"  {ML_MODEL_LABELS[model_name]:<15} stored model is current ({model_path.name})")
        return {**joblib.load(filename=model_path), "rank": entry["rank"]}

    start = time.perf_counter()
    pipeline = build_ml_model(model_name=model_name, parameters=entry["hyperparameters"], n_jobs=cfg.N_CPUS)
    pipeline.fit(X=sample[features], y=sample[cfg.TARGET].to_numpy(dtype=float))
    record["fit_seconds"] = round(time.perf_counter() - start, 1)
    record["sklearn_version"] = sklearn.__version__
    record["created"] = datetime.now().isoformat(timespec="seconds")
    bundle = {"pipeline": pipeline, **record}
    # compress=3 keeps the tree ensembles a few times smaller on disk.
    write_atomically(path=model_path, write=lambda target: joblib.dump(value=bundle, filename=target, compress=3))
    write_atomically(path=record_path(model_name=model_name),
                     write=lambda target: target.write_text(data=json.dumps(obj=record, indent=2, default=str), encoding="utf-8"))
    size_mb = model_path.stat().st_size / 1e6
    print(f"  {ML_MODEL_LABELS[model_name]:<15} fitted on {len(sample):,} rows in {record['fit_seconds']:.0f} s ({size_mb:,.0f} MB on disk)")
    return {**bundle, "rank": entry["rank"]}


# =============================================================================
# Metrics and report
# =============================================================================

def test_metrics(predictions: pd.DataFrame, manifests: pd.DataFrame, models: list[str]) -> pd.DataFrame:
    """Metrics per design, pass (all, am, pm), and model."""
    keyed = predictions.set_index(keys=["file_id", cfg.KEY])[[prediction_column(learner=model) for model in models]]
    rows = []
    for holdout_mode, manifest in manifests.groupby(by="holdout_mode", sort=False):
        joined = manifest.join(other=keyed, on=["file_id", cfg.KEY])
        for pass_label, subset in [("all", joined), *[(name, joined[joined["pass"] == name]) for name in cfg.PASSES]]:
            for model in models:
                rows.append({"holdout_mode": holdout_mode, "pass": pass_label, "model": model,
                             **accuracy_metrics(observed=subset["observed"], predicted=subset[prediction_column(learner=model)])})
    return pd.DataFrame(data=rows)


def write_report(metrics: pd.DataFrame, selection: dict, bundles: list[dict]) -> None:
    """Write ml_test_report.txt."""
    lines = ["13 Selected ML base learners on the 2025 artificial gaps", "=" * 78, ""]
    lines += [
        f"Predictor group   {FEATURE_GROUP_LABELS.get(selection['predictor_group'], selection['predictor_group'])} "
        f"({len(selection['features'])} predictors), selected on {cfg.SELECTION_HOLDOUT_MODE}",
        f"Training          {bundles[0]['n_training_rows']:,} observed 2020-2023 pixels (the 08 sample)",
        "",
        "1. Models and settings",
        "-" * 78,
    ]
    for bundle in bundles:
        lines.append(f"    {bundle['rank']}. {ML_MODEL_LABELS[bundle['model']]:<15} {json.dumps(obj=bundle['hyperparameters'], sort_keys=True)}")
    lines += ["", "2. 2025 RMSE per design (m3/m3), AM and PM together", "-" * 78]
    pivot = metrics[metrics["pass"] == "all"].pivot(index="model", columns="holdout_mode", values="rmse")
    pivot = pivot.reindex(index=[bundle["model"] for bundle in bundles], columns=[mode for mode in cfg.HOLDOUT_MODES if mode in pivot.columns])
    pivot.columns = [HOLDOUT_MODE_LABELS[mode] for mode in pivot.columns]
    lines += ["    " + line for line in pivot.round(decimals=5).to_string().splitlines()]
    lines += [
        "",
        "    The ML prediction of a pixel is the same in every design; designs differ only in which pixels",
        "    they score. 15 compares these models with the GI learners and the stacks on common support.",
    ]
    REPORT_PATH.write_text(data="\n".join(lines) + "\n", encoding="utf-8")


# =============================================================================
# Main
# =============================================================================

def main() -> None:
    # The neural network warns when early stopping ends before convergence, and
    # scikit-learn warns about feature names when predicting chunks; neither
    # changes a result.
    warnings.filterwarnings(action="ignore", category=ConvergenceWarning)
    warnings.filterwarnings(action="ignore", category=UserWarning, module="sklearn")
    cfg.FITTED_ML_MODEL_DIR.mkdir(parents=True, exist_ok=True)
    print(f"13: selected ML base learners, fitted on {cfg.TRAIN_YEARS}, tested on {cfg.TEST_YEAR} ({cfg.N_CPUS} cores)")

    selection = load_base_model_selection()
    check_selection_against_tuning(selection=selection)
    if not cfg.ML_TRAINING_SAMPLE_PATH.is_file():
        raise FileNotFoundError(f"Missing {cfg.ML_TRAINING_SAMPLE_PATH}. Run 08 (prepare) first.")
    sample = pd.read_parquet(path=cfg.ML_TRAINING_SAMPLE_PATH)
    if not set(sample["year"]) <= set(cfg.TRAIN_YEARS):
        raise RuntimeError("The training sample holds rows outside the training years. Run 08 (prepare) again.")
    fingerprint = training_sample_fingerprint(sample=sample)

    manifests = read_test_manifests()
    targets = load_targets(manifests=manifests, features=selection["features"])
    predictions = targets[[*ID_COLUMNS, "x", "y", "observed"]].copy()
    bundles = []
    for entry in selection["ml_models"]:
        bundle = fitted_model(entry=entry, selection=selection, sample=sample, fingerprint=fingerprint)
        column = prediction_column(learner=entry["model"])
        predictions[column] = predict_in_chunks(model=bundle["pipeline"], features=targets[bundle["features"]])
        if not np.isfinite(predictions[column].to_numpy(dtype=float)).all():
            raise RuntimeError(f"{entry['model']} gave a missing prediction for some 2025 targets.")
        bundles.append({key: value for key, value in bundle.items() if key != "pipeline"})

    # Every target of every design must have predictions (they all come from the
    # same pixels), and its observed value must match the manifest of 07.
    joined = manifests.merge(right=predictions[["file_id", cfg.KEY, "observed"]], on=["file_id", cfg.KEY], how="left",
                             suffixes=("", "_13"), indicator=True)
    if (joined["_merge"] != "both").any():
        raise RuntimeError("Some 2025 targets have no ML prediction. Delete data/test_2025_targets.parquet and run 13 again.")
    difference = np.abs(joined["observed"].to_numpy(dtype=float) - joined["observed_13"].to_numpy(dtype=float))
    if not (difference <= 1e-9).all():
        raise RuntimeError("The observed values in the complete tables differ from the 07 manifests. Run 07 again after 03.")

    predictions.to_parquet(path=cfg.ML_TEST_PREDICTION_PATH, index=False)
    models = [entry["model"] for entry in selection["ml_models"]]
    metrics = test_metrics(predictions=predictions, manifests=manifests, models=models)
    metrics.to_csv(path_or_buf=METRICS_PATH, index=False)
    write_report(metrics=metrics, selection=selection, bundles=bundles)
    for path in [cfg.ML_TEST_PREDICTION_PATH, METRICS_PATH, REPORT_PATH]:
        print(f"  {path}")
    print()
    print(REPORT_PATH.read_text(encoding="utf-8"))


if __name__ == "__main__":
    main()
