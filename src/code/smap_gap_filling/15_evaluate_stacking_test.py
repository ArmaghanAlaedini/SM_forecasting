#!/usr/bin/env python3
"""
15_evaluate_stacking_test.py

Apply the meta-models fitted on 2024 (12) to the 2025 artificial gaps and
compare the stacks with every base learner, design by design. This is the
independent test: nothing from 2025 chose or fitted anything.

What is predicted on every 2025 target
    base learners   the three GI learners with the settings tuned on
                    SELECTION_HOLDOUT_MODE (14) and the selected ML models
                    fitted on 2020-2023 (13)
    stacks          the full and the reduced stack of every meta-model family,
                    wherever their inputs are all finite
    frameworks      every family under "full", "reduced", and "gated" routing
                    (see PRODUCTION_STACKING_FRAMEWORK in 00_config.py): values
                    outside the audit interval are rejected, never clipped, and
                    the next route is tried, down to the fallback base predictions.
                    The family chosen by 12 under PRODUCTION_STACKING_FRAMEWORK
                    is the method of the paper ("the stack").

Designs
    random_cell, spatial_block, and every swath cut: GI and ML learners and the
    stacks. whole_field: no same-day SMAP is left, so no GI learner and no
    stack can run, and every framework falls back to the best ML model, which
    is how completely missing fields are filled in production.

Supports
    all      every target of the design; a base learner that failed on some
             targets is scored on the targets it predicted (share_with_value
             says how many)
    common   targets where every learner available in the design and every
             stack has a value, so all are scored on the same pixels

Assumptions and constraints
    - The script stops when any input belongs to another selection: the
      stacking selection of 12 must match the base-model selection of 10, the
      2025 GI predictions must use the settings in it, the ML models of 13 the
      settings in it, and the meta-models the current audit interval.
    - The meta-models see the inputs in the stored column order, and scikit-
      learn checks the column names against the fit.

Inputs
    12_stacking_meta_models/stacking_selection.json, models/*.joblib        (from 12)
    10_validation_comparison/selected_base_models.json                     (from 10)
    13_ml_test/ml_test_predictions_2025.parquet, fitted_models/*.json      (from 13)
    14_interpolation_test/gi_test_predictions_2025_<pass>.csv,
        gi_test_fit_log_2025_<pass>.csv                                    (from 14)
    07_holdout_manifests/holdouts_test_2025_<design>.csv                   (from 07)

Outputs (15_stacking_test/)
    stacking_test_predictions_2025.parquet   one row per design and target: observed, distance to
                                             the nearest source, every base prediction, the raw
                                             output of every stack, and the value and route of
                                             the chosen family under each framework (read by 16)
    stacking_test_metrics_2025.csv           design x support x pass x learner or family|framework:
                                             RMSE, MAE, bias, unbiased RMSE, R-squared, n, routes
    stacking_test_report.txt                 the results in words and tables

Run (from the project root)
    python src/code/smap_gap_filling/15_evaluate_stacking_test.py
"""

from __future__ import annotations

import json
import warnings

import numpy as np
import pandas as pd

from gapfill_workflow_common import (
    FRAMEWORK_LABELS,
    FRAMEWORK_NAMES,
    GI_LEARNER_LABELS,
    HOLDOUT_MODE_LABELS,
    META_MODEL_LABELS,
    ML_MODEL_LABELS,
    ROUTE_FULL,
    ROUTE_NONE,
    ROUTE_REDUCED,
    STACK_NAMES,
    accuracy_metrics,
    add_context_columns,
    cfg,
    choose_values,
    fallback_columns,
    load_base_model_selection,
    load_meta_model,
    predict_stack,
    prediction_column,
    selected_ml_models,
    stack_input_columns,
)


# =============================================================================
# Settings of this script
# =============================================================================

OUT_DIR = cfg.STACKING_TEST_DIR
METRICS_PATH = OUT_DIR / "stacking_test_metrics_2025.csv"
REPORT_PATH = OUT_DIR / "stacking_test_report.txt"

ROW_KEYS = ["holdout_mode", "file_id", cfg.KEY]

# Observed values read from different files must agree to this precision.
OBSERVED_TOLERANCE = 1e-9


# =============================================================================
# Reading and checking
# =============================================================================

def read_stacking_selection(selection: dict) -> dict:
    """The stacking selection of 12, checked against the base-model selection and 00_config.py."""
    path = cfg.STACKING_SELECTION_PATH
    if not path.is_file():
        raise FileNotFoundError(f"Missing {path}. Run 12 (select) first.")
    stacking = json.loads(s=path.read_text(encoding="utf-8"))
    problems = []
    if stacking.get("selection_holdout_mode") != cfg.SELECTION_HOLDOUT_MODE:
        problems.append(f"it was made for {stacking.get('selection_holdout_mode')}, not SELECTION_HOLDOUT_MODE = {cfg.SELECTION_HOLDOUT_MODE}")
    if stacking.get("input_columns") != stack_input_columns(selection=selection):
        problems.append("its stack inputs differ from the base-model selection of 10")
    if stacking.get("framework") != cfg.PRODUCTION_STACKING_FRAMEWORK:
        problems.append(f"its framework is {stacking.get('framework')}, not PRODUCTION_STACKING_FRAMEWORK = {cfg.PRODUCTION_STACKING_FRAMEWORK}")
    if stacking.get("audit_interval") != [cfg.SOIL_MOISTURE_AUDIT_MIN, cfg.SOIL_MOISTURE_AUDIT_MAX]:
        problems.append("its audit interval differs from 00_config.py")
    if stacking.get("fallback_columns") != fallback_columns(selection=selection):
        problems.append("its fallback order differs from FALLBACK_GI_ORDER and the selected ML models")
    if problems:
        raise RuntimeError(f"{path.name} does not match the current settings ({'; '.join(problems)}). Run 11 and 12 again.")
    return stacking


def read_manifests() -> pd.DataFrame:
    """The 2025 targets of every design (07)."""
    parts = []
    for holdout_mode in cfg.HOLDOUT_MODES:
        path = cfg.get_holdout_manifest_path(split="test", holdout_mode=holdout_mode)
        if not path.is_file():
            raise FileNotFoundError(f"Missing {path}. Run 07 first.")
        parts.append(pd.read_csv(filepath_or_buffer=path, dtype={cfg.KEY: str},
                                 usecols=["holdout_mode", "date", "year", "pass", "file_id", cfg.KEY, "observed", "distance_to_nearest_source_km"]))
    return pd.concat(objs=parts, ignore_index=True)


def read_ml(selection: dict) -> pd.DataFrame:
    """2025 ML predictions of 13, checked to come from the models in the selection."""
    if not cfg.ML_TEST_PREDICTION_PATH.is_file():
        raise FileNotFoundError(f"Missing {cfg.ML_TEST_PREDICTION_PATH}. Run 13 first.")
    for entry in selection["ml_models"]:
        record_path = cfg.get_fitted_ml_model_path(model_name=entry["model"]).with_suffix(suffix=".json")
        record = json.loads(s=record_path.read_text(encoding="utf-8")) if record_path.is_file() else {}
        if record.get("hyperparameters") != entry["hyperparameters"] or record.get("features") != selection["features"]:
            raise RuntimeError(f"The 2025 {entry['model']} predictions of 13 do not come from the selected settings. Run 13 again.")
    columns = [prediction_column(learner=model) for model in selected_ml_models(selection=selection)]
    ml = pd.read_parquet(path=cfg.ML_TEST_PREDICTION_PATH)
    missing = [column for column in columns if column not in ml.columns]
    if missing:
        raise RuntimeError(f"{cfg.ML_TEST_PREDICTION_PATH.name} lacks {missing}. Run 13 again.")
    return ml[["file_id", cfg.KEY, "x", "y", "observed", *columns]].rename(columns={"observed": "observed_13"})


def read_gi(selection: dict) -> pd.DataFrame:
    """2025 GI predictions of 14, checked to use the settings in the selection."""
    expected = {entry["learner"]: entry["config_id"] for entry in selection["gi_learners"]}
    parts = []
    for pass_name in cfg.PASSES:
        path, log_path = cfg.get_gi_test_prediction_path(pass_name=pass_name), cfg.get_gi_test_fit_log_path(pass_name=pass_name)
        for needed in [path, log_path]:
            if not needed.is_file():
                raise FileNotFoundError(f"Missing {needed}. Run 14 first.")
        log = pd.read_csv(filepath_or_buffer=log_path, keep_default_na=False)
        log = log[log["learner"] != ""]
        for learner, config_id in expected.items():
            used = sorted(set(log.loc[log["learner"] == learner, "config_id"]))
            if used != [config_id]:
                raise RuntimeError(f"14 predicted {learner} ({pass_name.upper()}) with {used}, but the selection says {config_id}. Run 14 again.")
        parts.append(pd.read_csv(filepath_or_buffer=path, dtype={cfg.KEY: str}))
    gi = pd.concat(objs=parts, ignore_index=True)
    missing_designs = sorted(set(cfg.GI_HOLDOUT_MODES) - set(gi["holdout_mode"]))
    if missing_designs:
        raise RuntimeError(f"The 2025 GI predictions have no {missing_designs}. Run 14 again after 07.")
    renamed = {learner: prediction_column(learner=learner) for learner in cfg.GI_BASE_LEARNERS}
    return gi[[*ROW_KEYS, "observed", *cfg.GI_BASE_LEARNERS]].rename(columns={**renamed, "observed": "observed_14"})


def build_table(manifests: pd.DataFrame, ml: pd.DataFrame, gi: pd.DataFrame) -> pd.DataFrame:
    """Every 2025 target of every design with its base predictions and context predictors."""
    table = manifests.merge(right=ml, on=["file_id", cfg.KEY], how="left", validate="many_to_one", indicator="ml_found")
    if (table["ml_found"] != "both").any():
        raise RuntimeError("Some 2025 targets have no ML prediction. Run 13 again after 07.")
    table = table.merge(right=gi, on=ROW_KEYS, how="left", validate="one_to_one", indicator="gi_found")
    in_gi_design = table["holdout_mode"].isin(values=cfg.GI_HOLDOUT_MODES).to_numpy()
    if (table.loc[in_gi_design, "gi_found"] != "both").any():
        raise RuntimeError("Some 2025 targets of a GI design have no row in the GI predictions. Run 14 again after 07.")
    for column, step in [("observed_13", "13"), ("observed_14", "14")]:
        rows = in_gi_design if step == "14" else np.ones(shape=len(table), dtype=bool)
        difference = np.abs(table.loc[rows, "observed"].to_numpy(dtype=float) - table.loc[rows, column].to_numpy(dtype=float))
        if not (difference <= OBSERVED_TOLERANCE).all():
            raise RuntimeError(f"The observed values of {step} differ from the 07 manifests. Run {step} again after 07.")
    table = table.drop(columns=["ml_found", "gi_found", "observed_13", "observed_14"])
    table["date"] = pd.to_datetime(arg=table["date"])
    return add_context_columns(frame=table)


# =============================================================================
# Stacks, frameworks, and metrics
# =============================================================================

def apply_stacks(table: pd.DataFrame, inputs: dict[str, list[str]]) -> pd.DataFrame:
    """Raw output of the full and reduced stack of every family (missing where an input is missing)."""
    out = table.copy()
    for meta_model in cfg.META_MODEL_CANDIDATES:
        for stack in STACK_NAMES:
            bundle = load_meta_model(framework=stack, meta_model=meta_model, input_columns=inputs[stack])
            out[f"{stack}_{meta_model}"] = predict_stack(bundle=bundle, frame=out)
    return out


def all_values(table: pd.DataFrame, selection: dict) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray]]:
    """Values of every base learner and of every family under every framework, with the routes."""
    fallback = fallback_columns(selection=selection)
    values, routes = {}, {}
    for learner in [*cfg.GI_BASE_LEARNERS, *selected_ml_models(selection=selection)]:
        values[learner] = table[prediction_column(learner=learner)].to_numpy(dtype=float)
    for meta_model in cfg.META_MODEL_CANDIDATES:
        for framework in FRAMEWORK_NAMES:
            name = f"{meta_model}|{framework}"
            values[name], routes[name] = choose_values(framework=framework, frame=table,
                                                       full_prediction=table[f"full_{meta_model}"].to_numpy(dtype=float),
                                                       reduced_prediction=table[f"reduced_{meta_model}"].to_numpy(dtype=float),
                                                       fallback=fallback)
    return values, routes


def common_support(table: pd.DataFrame, values: dict[str, np.ndarray]) -> np.ndarray:
    """Per design: targets where every learner available in the design and every stack value is finite.

    A learner is available in a design when it predicted at least one of its
    targets (the GI learners are not available in whole_field).
    """
    common = np.zeros(shape=len(table), dtype=bool)
    observed_finite = np.isfinite(table["observed"].to_numpy(dtype=float))
    for holdout_mode in table["holdout_mode"].unique():
        rows = (table["holdout_mode"] == holdout_mode).to_numpy()
        available = [value[rows] for value in values.values() if np.isfinite(value[rows]).any()]
        common[rows] = np.column_stack(tup=[np.isfinite(value) for value in available]).all(axis=1) & observed_finite[rows]
    return common


def test_metrics(table: pd.DataFrame, values: dict[str, np.ndarray], routes: dict[str, np.ndarray], common: np.ndarray) -> pd.DataFrame:
    """Metrics per design, support, pass, and learner or family|framework."""
    observed = table["observed"].to_numpy(dtype=float)
    rows = []
    for holdout_mode in [mode for mode in cfg.HOLDOUT_MODES if mode in set(table["holdout_mode"])]:
        in_design = (table["holdout_mode"] == holdout_mode).to_numpy()
        for support, support_mask in [("all", in_design), ("common", in_design & common)]:
            for pass_label in ["all", *cfg.PASSES]:
                mask = support_mask & ((table["pass"] == pass_label).to_numpy() if pass_label != "all" else True)
                if not mask.any():
                    continue
                for name, value in values.items():
                    if not np.isfinite(value[in_design]).any():
                        continue
                    meta_model, framework = name.split(sep="|") if "|" in name else ("", "")
                    row = {"holdout_mode": holdout_mode, "support": support, "pass": pass_label, "kind": "stack" if framework else "base",
                           "name": name, "meta_model": meta_model, "framework": framework, "n_targets": int(mask.sum()),
                           "n_fields": int(table.loc[mask, "file_id"].nunique()),
                           "share_with_value": float(np.isfinite(value[mask]).mean()),
                           **accuracy_metrics(observed=observed[mask], predicted=value[mask])}
                    if name in routes:
                        part = routes[name][mask].astype(dtype=str)
                        row["share_full_stack"] = float(np.mean(a=part == ROUTE_FULL))
                        row["share_reduced_stack"] = float(np.mean(a=part == ROUTE_REDUCED))
                        row["share_fallback"] = float(np.mean(a=np.char.startswith(part, "fallback_")))
                        row["share_none"] = float(np.mean(a=part == ROUTE_NONE))
                    rows.append(row)
    return pd.DataFrame(data=rows)


# =============================================================================
# Report
# =============================================================================

def name_label(name: str) -> str:
    """Readable name of a base learner or a "family|framework" entry."""
    if "|" in name:
        meta_model, framework = name.split(sep="|")
        return f"{META_MODEL_LABELS[meta_model]}, {FRAMEWORK_LABELS[framework].lower()}"
    return GI_LEARNER_LABELS.get(name, ML_MODEL_LABELS.get(name, name))


def design_pivot(metrics: pd.DataFrame, names: list[str], support: str, value: str = "rmse") -> pd.DataFrame:
    """One metric of the listed names (rows) in every design (columns), AM and PM together."""
    part = metrics[(metrics["support"] == support) & (metrics["pass"] == "all") & metrics["name"].isin(values=names)]
    pivot = part.pivot(index="name", columns="holdout_mode", values=value)
    pivot = pivot.reindex(index=[name for name in names if name in pivot.index], columns=[mode for mode in cfg.HOLDOUT_MODES if mode in pivot.columns])
    pivot.index = [name_label(name=name) for name in pivot.index]
    pivot.columns = [HOLDOUT_MODE_LABELS[mode].replace("Swath cut ", "Swath ") for mode in pivot.columns]
    return pivot


def write_report(metrics: pd.DataFrame, stacking: dict, selection: dict) -> None:
    """Write stacking_test_report.txt."""
    chosen, framework = stacking["meta_model"], stacking["framework"]
    stack_name = f"{chosen}|{framework}"
    base_names = [*cfg.GI_BASE_LEARNERS, *selected_ml_models(selection=selection)]
    indent = lambda frame: ["    " + line for line in frame.to_string().splitlines()]  # noqa: E731

    lines = ["15 Independent 2025 test of the stacks (meta-models fitted on 2024)", "=" * 78, ""]
    lines += [
        f"The stack           {META_MODEL_LABELS[chosen]}, {FRAMEWORK_LABELS[framework].lower()} (chosen by 12 on 2024, "
        f"out-of-fold RMSE {stacking['oof_rmse_2024']:.5f} on {cfg.SELECTION_HOLDOUT_MODE})",
        f"Audit interval      [{cfg.SOIL_MOISTURE_AUDIT_MIN}, {cfg.SOIL_MOISTURE_AUDIT_MAX}] m3/m3; values outside are rejected, never clipped",
        "",
        "1. RMSE on common support (m3/m3): base learners and the chosen family under each framework",
        "-" * 78,
    ]
    rmse = design_pivot(metrics=metrics, names=[*base_names, *[f"{chosen}|{name}" for name in FRAMEWORK_NAMES]], support="common")
    # Text cells, so the counts can sit under the RMSEs in the same table ("-" where a learner cannot run).
    shown = pd.DataFrame(data={column: ["-" if pd.isna(obj=value) else f"{value:.5f}" for value in rmse[column]] for column in rmse.columns},
                         index=rmse.index)
    for value, label in [("n_targets", "targets"), ("n_fields", "fields")]:
        counts = design_pivot(metrics=metrics, names=[stack_name], support="common", value=value)
        shown.loc[label] = [f"{int(count):,}" for count in counts.iloc[0]]
    lines += indent(frame=shown)
    lines += [
        "",
        "    whole_field has no GI learner and no stack: every framework uses the best ML model there.",
        "",
        "2. The stack on all targets: RMSE, share of targets filled, and the routes",
        "-" * 78,
    ]
    part = metrics[(metrics["support"] == "all") & (metrics["pass"] == "all") & (metrics["name"] == stack_name)].set_index(keys="holdout_mode")
    routes = part[["rmse", "share_with_value", "share_full_stack", "share_reduced_stack", "share_fallback", "share_none"]]
    lines += indent(frame=routes.reindex(index=[mode for mode in cfg.HOLDOUT_MODES if mode in routes.index]).round(decimals=5))
    lines += ["", f"3. Every family under the {framework} framework, RMSE on common support (does the 2024 choice hold?)", "-" * 78]
    lines += indent(frame=design_pivot(metrics=metrics, names=[f"{meta_model}|{framework}" for meta_model in cfg.META_MODEL_CANDIDATES],
                                       support="common").round(decimals=5))
    lines += ["", "4. AM and PM, RMSE on common support", "-" * 78]
    by_pass = metrics[(metrics["support"] == "common") & (metrics["pass"] != "all") & metrics["name"].isin(values=[*base_names, stack_name])]
    pivot = by_pass.pivot_table(index=["holdout_mode", "name"], columns="pass", values="rmse")
    pivot = pivot.reindex(index=[(mode, name) for mode in cfg.HOLDOUT_MODES for name in [*base_names, stack_name] if (mode, name) in pivot.index])
    pivot.index = [f"{HOLDOUT_MODE_LABELS[mode]:<16} {name_label(name=name)}" for mode, name in pivot.index]
    pivot.columns = [name.upper() for name in pivot.columns]
    lines += indent(frame=pivot.round(decimals=5))
    lines += ["", "16 adds field-level intervals and paired tests of the stack against every base learner."]
    REPORT_PATH.write_text(data="\n".join(lines) + "\n", encoding="utf-8")


# =============================================================================
# Main
# =============================================================================

def main() -> None:
    # scikit-learn warns about feature names when predicting chunks; this changes no result.
    warnings.filterwarnings(action="ignore", category=UserWarning, module="sklearn")
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    print("15: independent 2025 test of the stacks")
    selection = load_base_model_selection()
    stacking = read_stacking_selection(selection=selection)
    inputs = stack_input_columns(selection=selection)

    table = build_table(manifests=read_manifests(), ml=read_ml(selection=selection), gi=read_gi(selection=selection))
    print(f"  {len(table):,} targets over {table['holdout_mode'].nunique()} designs; applying {len(cfg.META_MODEL_CANDIDATES)} families x 2 stacks ...")
    table = apply_stacks(table=table, inputs=inputs)
    values, routes = all_values(table=table, selection=selection)
    common = common_support(table=table, values=values)
    metrics = test_metrics(table=table, values=values, routes=routes, common=common)

    chosen = stacking["meta_model"]
    for framework in FRAMEWORK_NAMES:
        table[f"value_{framework}"] = values[f"{chosen}|{framework}"]
        table[f"route_{framework}"] = routes[f"{chosen}|{framework}"].astype(dtype=str)
    table["common_support"] = common
    table = table.sort_values(by=[*ROW_KEYS]).reset_index(drop=True)
    table.to_parquet(path=cfg.STACKING_TEST_PREDICTION_PATH, index=False)
    metrics.to_csv(path_or_buf=METRICS_PATH, index=False)
    write_report(metrics=metrics, stacking=stacking, selection=selection)

    unfilled = int((routes[f"{chosen}|{stacking['framework']}"] == ROUTE_NONE).sum())
    if unfilled:
        print(f"  note: {unfilled:,} targets got no accepted value from any route (see share_none in the metrics)")
    for path in [cfg.STACKING_TEST_PREDICTION_PATH, METRICS_PATH, REPORT_PATH]:
        print(f"  {path}")
    print()
    print(REPORT_PATH.read_text(encoding="utf-8"))


if __name__ == "__main__":
    main()
