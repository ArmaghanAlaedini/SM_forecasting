#!/usr/bin/env python3
"""
11_generate_stacking_meta_features.py

Build the 2024 table the meta-models learn from: one row per artificial gap
pixel of SELECTION_HOLDOUT_MODE, with its observed SMAP value, the prediction
of every selected base learner, and the context predictors.

What goes into each row
    observed                 the hidden 2024 SMAP value (the target of the meta-models)
    pred_<GI learner>        ordinary kriging, regression kriging, and nearest
                             neighbor, each with the settings 09 tuned on
                             SELECTION_HOLDOUT_MODE (from 09 validate)
    pred_<ML model>          the NUMBER_OF_SELECTED_ML_MODELS models chosen by 10,
                             on the chosen predictor group, with their tuned
                             settings (from 08)
    x, y, sin_doy, cos_doy, pass_pm
                             the context predictors (META_CONTEXT_FEATURES)
    full_inputs_finite, reduced_inputs_finite, gate_open
                             which stack can use the row; gate_open means both
                             kriging predictions are finite and inside the
                             audit interval

Assumptions and constraints
    - Every base prediction in the table was made without the pixel's own
      value: the GI learners used only the source pixels of the field (the
      targets were hidden), and the ML models were trained on 2020-2023. So the
      meta-models learn how to combine predictions as they look on new gaps.
    - Base predictions are never imputed. A kriging learner that failed on a
      field leaves its prediction missing; 12 decides which rows each stack is
      fitted on (FIT_FULL_STACK_ONLY_WHERE_GATE_IS_OPEN and
      FIT_REDUCED_STACK_ON_ALL_REDUCED_ROWS in 00_config.py).
    - The context predictors are computed with the same function as the ML
      predictors (add_context_columns), and x and y are the pixel centroids of
      the complete tables, as for the ML models.
    - The script stops, rather than writing a table that mixes runs, when
      the selection of 10 was made for another design than SELECTION_HOLDOUT_MODE,
      when 09 predicted the design with other GI settings than those in the
      selection (09 select ran again after 09 validate), when a target is
      missing from the ML or GI predictions, or when the observed values of
      07, 08, and 09 disagree.

Inputs
    10_validation_comparison/selected_base_models.json                    (from 10)
    07_holdout_manifests/holdouts_validation_2024_<design>.csv            (from 07)
    08_ml_tuning_and_validation/ml_validation_predictions_2024.parquet    (from 08)
    09_interpolation_validation/predictions/gi_validation_predictions_2024_<pass>.csv,
        gi_validation_fit_log_2024_<pass>.csv                             (from 09)

Outputs (11_stacking_meta_features/)
    meta_training_table_2024.parquet   one row per target pixel (read by 12)
    meta_feature_report.txt            rows, fields, and how many rows each stack can use

Run (from the project root)
    python src/code/smap_gap_filling/11_generate_stacking_meta_features.py
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from gapfill_workflow_common import (
    GI_LEARNER_LABELS,
    ML_MODEL_LABELS,
    add_context_columns,
    cfg,
    finite_rows,
    gate_is_open,
    in_audit_interval,
    load_base_model_selection,
    prediction_column,
    selected_ml_models,
    stack_input_columns,
)


# =============================================================================
# Settings of this script
# =============================================================================

OUT_DIR = cfg.META_FEATURE_DIR
REPORT_PATH = OUT_DIR / "meta_feature_report.txt"

# Observed values read from different files must agree to this precision
# (CSV text keeps about 15 significant digits).
OBSERVED_TOLERANCE = 1e-9

ROW_KEYS = ["file_id", cfg.KEY]


# =============================================================================
# Reading and checking
# =============================================================================

def read_manifest() -> pd.DataFrame:
    """The 2024 targets of SELECTION_HOLDOUT_MODE (07)."""
    path = cfg.get_holdout_manifest_path(split="validation", holdout_mode=cfg.SELECTION_HOLDOUT_MODE)
    if not path.is_file():
        raise FileNotFoundError(f"Missing {path}. Run 07 first.")
    manifest = pd.read_csv(
        filepath_or_buffer=path,
        dtype={cfg.KEY: str},
        usecols=["holdout_mode", "date", "year", "pass", "file_id", cfg.KEY, "observed", "distance_to_nearest_source_km"],
    )
    if manifest.duplicated(subset=ROW_KEYS).any():
        raise RuntimeError(f"{path.name} lists a pixel twice in one field. Run 07 again.")
    return manifest


def read_ml_predictions(selection: dict) -> pd.DataFrame:
    """The 2024 predictions of the selected ML models (tuned settings), renamed to pred_<model>."""
    if not cfg.ML_VALIDATION_PREDICTION_PATH.is_file():
        raise FileNotFoundError(f"Missing {cfg.ML_VALIDATION_PREDICTION_PATH}. Run 08 (summarize) first.")
    group = selection["predictor_group"]
    source_columns = {f"tuned-{cfg.ml_configuration_name(model_name=model, feature_group=group)}": prediction_column(learner=model)
                      for model in selected_ml_models(selection=selection)}
    try:
        ml = pd.read_parquet(path=cfg.ML_VALIDATION_PREDICTION_PATH, columns=[*ROW_KEYS, "x", "y", "observed", *source_columns])
    except Exception as error:  # the parquet engines raise different errors for a missing column
        raise RuntimeError(f"{cfg.ML_VALIDATION_PREDICTION_PATH.name} lacks the columns {list(source_columns)} ({error}). "
                           "Run 08 (tune and summarize) and 10 again.") from error
    return ml.rename(columns={**source_columns, "observed": "observed_08"})


def read_gi_predictions() -> tuple[pd.DataFrame, pd.DataFrame]:
    """The 2024 GI predictions of SELECTION_HOLDOUT_MODE (tuned settings) and the fit log of 09."""
    parts, logs = [], []
    for pass_name in cfg.PASSES:
        path = cfg.get_gi_validation_prediction_path(pass_name=pass_name)
        log_path = path.with_name(cfg.GI_VALIDATION_FIT_LOG_TEMPLATE.format(pass_name=pass_name))
        for needed in [path, log_path]:
            if not needed.is_file():
                raise FileNotFoundError(f"Missing {needed}. Run 09 (validate) first.")
        table = pd.read_csv(filepath_or_buffer=path, dtype={cfg.KEY: str})
        parts.append(table[table["holdout_mode"] == cfg.SELECTION_HOLDOUT_MODE])
        log = pd.read_csv(filepath_or_buffer=log_path, keep_default_na=False)
        logs.append(log[log["holdout_mode"] == cfg.SELECTION_HOLDOUT_MODE])
    gi = pd.concat(objs=parts, ignore_index=True)
    missing = [learner for learner in cfg.GI_BASE_LEARNERS if learner not in gi.columns]
    if missing:
        raise RuntimeError(f"The 09 predictions have no column {missing}. Run 09 (validate) again.")
    gi = gi[[*ROW_KEYS, "observed", *cfg.GI_BASE_LEARNERS]].rename(
        columns={"observed": "observed_09", **{learner: prediction_column(learner=learner) for learner in cfg.GI_BASE_LEARNERS}}
    )
    return gi, pd.concat(objs=logs, ignore_index=True)


def check_gi_settings(fit_log: pd.DataFrame, selection: dict) -> None:
    """Stop when 09 predicted the design with other GI settings than those in the selection of 10."""
    expected = {entry["learner"]: entry["config_id"] for entry in selection["gi_learners"]}
    tuned = fit_log[(fit_log["setting"] == "tuned") & fit_log["learner"].isin(values=list(expected))]
    used = tuned.groupby(by="learner")["config_id"].unique()
    for learner, config_id in expected.items():
        found = sorted(used.get(learner, []))
        if found != [config_id]:
            raise RuntimeError(
                f"09 predicted {learner} on {cfg.SELECTION_HOLDOUT_MODE} with {found}, but the selection of 10 says {config_id}. "
                "Run 09 (validate) and 10 again."
            )


def merge_one_to_one(left: pd.DataFrame, right: pd.DataFrame, what: str) -> pd.DataFrame:
    """Join on field and pixel; every target must be found exactly once."""
    if right.duplicated(subset=ROW_KEYS).any():
        raise RuntimeError(f"The {what} list a target pixel twice.")
    merged = left.merge(right=right, on=ROW_KEYS, how="left", validate="one_to_one", indicator=True)
    not_found = int((merged["_merge"] != "both").sum())
    if not_found:
        raise RuntimeError(f"{not_found} target pixels of {cfg.SELECTION_HOLDOUT_MODE} have no {what}. Run that step again after 07.")
    return merged.drop(columns="_merge")


def check_observed(table: pd.DataFrame) -> None:
    """The observed value of every target must be the same in 07, 08, and 09."""
    for column, step in [("observed_08", "08"), ("observed_09", "09")]:
        difference = np.abs(table["observed"].to_numpy(dtype=float) - table[column].to_numpy(dtype=float))
        if not (difference <= OBSERVED_TOLERANCE).all():
            raise RuntimeError(f"The observed values of {step} differ from 07 for {int((~(difference <= OBSERVED_TOLERANCE)).sum())} targets. "
                               f"Run {step} again after 07.")


# =============================================================================
# Report
# =============================================================================

def write_report(table: pd.DataFrame, selection: dict, inputs: dict[str, list[str]]) -> None:
    """Write meta_feature_report.txt."""
    lines = ["11 Aligned 2024 table for the meta-models", "=" * 78, ""]
    lines += [
        f"Design                    {cfg.SELECTION_HOLDOUT_MODE} (SELECTION_HOLDOUT_MODE)",
        f"Predictor group of ML     {selection['predictor_group']}",
        "ML base learners          " + ", ".join(ML_MODEL_LABELS[model] for model in selected_ml_models(selection=selection)),
        "GI base learners          " + "; ".join(f"{GI_LEARNER_LABELS[entry['learner']]} {entry['config_id']}" for entry in selection["gi_learners"]),
        f"Audit interval            [{cfg.SOIL_MOISTURE_AUDIT_MIN}, {cfg.SOIL_MOISTURE_AUDIT_MAX}] m3/m3",
        "",
        "Full stack inputs         " + ", ".join(inputs["full"]),
        "Reduced stack inputs      " + ", ".join(inputs["reduced"]),
        "",
        "1. Rows (target pixels) and fields",
        "-" * 78,
    ]
    rows = []
    for pass_label, part in [("all", table), *[(name, table[table["pass"] == name]) for name in cfg.PASSES]]:
        rows.append({
            "pass": pass_label,
            "targets": len(part),
            "fields": part["file_id"].nunique(),
            "full_inputs_finite": int(part["full_inputs_finite"].sum()),
            "gate_open": int(part["gate_open"].sum()),
            "reduced_inputs_finite": int(part["reduced_inputs_finite"].sum()),
        })
    lines += ["    " + line for line in pd.DataFrame(data=rows).to_string(index=False).splitlines()]
    lines += ["", "2. Base predictions per learner (share of targets)", "-" * 78]
    rows = []
    for column in [*[prediction_column(learner=learner) for learner in cfg.GI_BASE_LEARNERS],
                   *[prediction_column(learner=model) for model in selected_ml_models(selection=selection)]]:
        values = table[column].to_numpy(dtype=float)
        rows.append({
            "prediction": column,
            "finite": round(float(np.isfinite(values).mean()), 4),
            "outside_audit_interval": int((np.isfinite(values) & ~in_audit_interval(values=values)).sum()),
            "rmse": round(float(np.sqrt(np.nanmean(a=(values - table["observed"].to_numpy(dtype=float)) ** 2))), 5),
        })
    lines += ["    " + line for line in pd.DataFrame(data=rows).to_string(index=False).splitlines()]
    lines += [
        "",
        "    rmse is on each learner's own finite rows; 10 compares the learners on common support.",
        "    A row whose kriging prediction is missing or outside the audit interval closes the gate:",
        "    the gated stack sends it to the reduced stack.",
    ]
    REPORT_PATH.write_text(data="\n".join(lines) + "\n", encoding="utf-8")


# =============================================================================
# Main
# =============================================================================

def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    print(f"11: aligned 2024 meta-feature table for {cfg.SELECTION_HOLDOUT_MODE}")
    selection = load_base_model_selection()
    inputs = stack_input_columns(selection=selection)

    manifest = read_manifest()
    ml = read_ml_predictions(selection=selection)
    gi, fit_log = read_gi_predictions()
    check_gi_settings(fit_log=fit_log, selection=selection)

    # Every target of the design, with its ML and GI predictions, joined on field and pixel.
    table = merge_one_to_one(left=manifest, right=ml, what="ML predictions (08)")
    table = merge_one_to_one(left=table, right=gi, what="GI predictions (09)")
    check_observed(table=table)
    if not finite_rows(frame=table, columns=["x", "y"]).all():
        raise RuntimeError("Some targets have no pixel coordinates in the 08 predictions. Run 08 (prepare) again.")
    ml_columns = [prediction_column(learner=model) for model in selected_ml_models(selection=selection)]
    if not finite_rows(frame=table, columns=ml_columns).all():
        raise RuntimeError("Some targets have no ML prediction. Run 08 (tune and summarize) again.")

    table = add_context_columns(frame=table)
    table["date"] = pd.to_datetime(arg=table["date"])
    table["full_inputs_finite"] = finite_rows(frame=table, columns=inputs["full"])
    table["reduced_inputs_finite"] = finite_rows(frame=table, columns=inputs["reduced"])
    table["gate_open"] = gate_is_open(frame=table)

    ordered = ["file_id", "date", "year", "pass", cfg.KEY, "holdout_mode", "observed", "distance_to_nearest_source_km",
               *dict.fromkeys(inputs["full"]), "full_inputs_finite", "reduced_inputs_finite", "gate_open"]
    table = table[ordered].sort_values(by=["file_id", cfg.KEY]).reset_index(drop=True)
    table.to_parquet(path=cfg.META_TRAINING_TABLE_PATH, index=False)
    write_report(table=table, selection=selection, inputs=inputs)

    print(f"  {len(table):,} targets in {table['file_id'].nunique()} fields -> {cfg.META_TRAINING_TABLE_PATH}")
    print(f"  {REPORT_PATH}")
    print()
    print(REPORT_PATH.read_text(encoding="utf-8"))


if __name__ == "__main__":
    main()
