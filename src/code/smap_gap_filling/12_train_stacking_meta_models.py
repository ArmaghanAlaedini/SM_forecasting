#!/usr/bin/env python3
"""
12_train_stacking_meta_models.py

Tune and fit the meta-models of the full and the reduced stack on the 2024
table of 11, and choose the meta-model family used for the 2025 test and
production.

The stacks (input columns from 11; the exact lists are stored with every model)
    full      the three GI predictions, the selected ML predictions, and the
              context predictors (x, y, sin_doy, cos_doy, pass_pm)
    reduced   the same without the two kriging predictions, for pixels where
              kriging failed or gave a value outside the audit interval

Meta-model families (META_MODEL_CANDIDATES)
    ridge, LASSO, and Elastic Net on standardized inputs (the scaler is part of
    the fitted model), HistGBDT, and random forest.

How each family is tuned and fitted (stage tune, one family per task)
    Rows      full stack: rows whose full inputs are finite, and only those
              where the gate is open when FIT_FULL_STACK_ONLY_WHERE_GATE_IS_OPEN;
              reduced stack: rows whose reduced inputs are finite (all of them
              when FIT_REDUCED_STACK_ON_ALL_REDUCED_ROWS, otherwise only rows
              where the full inputs are finite too).
    Folds     META_CV_FOLDS folds of whole date-pass fields (GroupKFold on the
              field), made once from the whole table and shared by both stacks
              and every family, so every candidate is scored on the same
              held-out fields.
    Search    META_TUNING_ITERATIONS[family] distinct combinations from
              META_SEARCH_SPACE[family], drawn without replacement with a seed
              that depends only on the family, so both stacks try the same
              combinations. The combination with the lowest pooled RMSE over
              all held-out rows wins (ties go to the earlier one).
    Out of fold  the winner is fitted again on four folds and predicts the
              fifth, five times, for every row whose inputs are finite (also
              rows outside its training rows, for example rows where the gate
              is closed). These predictions are never made by a model that saw
              the row's field.
    Final     the winner is fitted on all its rows and saved with its ordered
              input columns, settings, and the fingerprint of the table.

How the family is chosen (stage select)
    For every family, the out-of-fold predictions of both stacks go through the
    routing of PRODUCTION_STACKING_FRAMEWORK ("gated": the full stack when the
    gate is open and its value is inside the audit interval, otherwise the
    reduced stack when its value is inside it, otherwise the fallback base
    predictions). The family with the lowest RMSE over all 2024 targets wins.
    Values outside the audit interval are rejected, never clipped. The full and
    reduced frameworks and the base learners are reported on the same targets,
    and on common support (targets where every base prediction is finite) with
    95% intervals from resampling whole fields.

Assumptions and constraints
    - Choosing the family on the same out-of-fold predictions that chose its
      hyperparameters favors every family a little, about equally. The 2025
      test (15, 16) is the unbiased check of the chosen stack.
    - Base predictions are never imputed: a stack only predicts rows whose
      inputs are all finite.
    - Fields of the same date (AM and PM) can fall in different folds. Their
      base predictions were made separately, so the meta-model does not see
      the held-out values, only a similar day.

Reusing finished work (important on Nova)
    tune writes the scores of every candidate and fold to
    tuning/<stack>_<family>.csv with the fingerprint of the table it used;
    candidates already scored on the current table are skipped, so a task that
    ran out of time is simply resubmitted. When 11 writes a different table (for
    example after SELECTION_HOLDOUT_MODE changed), the earlier scores no longer
    count and every candidate runs again. The out-of-fold predictions and the
    final fit of a stack are skipped when its record models/<stack>_<family>.json
    (written last, after the model and its out-of-fold predictions) names the
    current table and the current winner.

Inputs
    11_stacking_meta_features/meta_training_table_2024.parquet   (from 11)
    10_validation_comparison/selected_base_models.json           (from 10)

Outputs (12_stacking_meta_models/)
    tuning/<stack>_<family>.csv              every combination, one row per fold
    oof/<stack>_<family>.parquet             out-of-fold predictions of the winner, one row per target
    models/<stack>_<family>.joblib           fitted meta-model with its inputs and settings
    models/<stack>_<family>.json             the same record without the model (readable)
    meta_tuning_summary.csv                  every combination: pooled CV RMSE and rank
    meta_oof_predictions_2024.parquet        every target: observed, fold, out-of-fold predictions
                                             of every family, and the value and route of the chosen
                                             family under each framework
    meta_model_comparison_2024.csv           family x framework x support x pass: metrics,
                                             routes, and 95% intervals on common support
    meta_model_input_weights.csv             standardized coefficients (linear families) and
                                             impurity importances (random forest) per input
    stacking_selection.json                  the chosen family, input columns, fallback, audit
                                             interval (read by 15 and production)
    stacking_report.txt                      the results in words and tables
    figures/meta_model_comparison.png/.pdf   2024 RMSE of every family and framework and of
                                             the base learners, on common support

Run (from the project root)
    python src/code/smap_gap_filling/12_train_stacking_meta_models.py --stage tune --task-index 0
    python src/code/smap_gap_filling/12_train_stacking_meta_models.py --stage tune --meta-model random_forest
    python src/code/smap_gap_filling/12_train_stacking_meta_models.py --stage select
    python src/code/smap_gap_filling/12_train_stacking_meta_models.py --stage all
    The task index is the position in META_MODEL_CANDIDATES (0 = ridge ... 4 =
    random_forest). For a quick local test set SMAP_META_TUNING_ITERATIONS_CAP=2.
"""

from __future__ import annotations

import argparse
import hashlib
import itertools
import json
import os
import time
import warnings
from datetime import datetime
from pathlib import Path

import matplotlib

# Nova has no display. The Agg backend draws figures straight to files; it has
# to be chosen before pyplot is imported.
matplotlib.use(backend="Agg")

import joblib  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import sklearn  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from sklearn.exceptions import ConvergenceWarning  # noqa: E402
from sklearn.model_selection import GroupKFold  # noqa: E402

from gapfill_workflow_common import (  # noqa: E402
    FIGURE_WIDTH_IN,
    FRAMEWORK_LABELS,
    FRAMEWORK_NAMES,
    GI_LEARNER_LABELS,
    META_MODEL_LABELS,
    ML_MODEL_LABELS,
    ROUTE_FULL,
    ROUTE_NONE,
    ROUTE_REDUCED,
    STACK_NAMES,
    VIRIDIS,
    accuracy_metrics,
    apply_figure_style,
    build_meta_model,
    cfg,
    choose_values,
    fallback_columns,
    field_bootstrap_rmse,
    finite_rows,
    journal_style,
    load_base_model_selection,
    predict_in_chunks,
    prediction_column,
    save_figure,
    selected_ml_models,
    stable_seed,
    stack_input_columns,
)


# =============================================================================
# Settings of this script
# =============================================================================

OUT_DIR = cfg.STACKING_DIR
TUNING_DIR = OUT_DIR / "tuning"
OOF_DIR = OUT_DIR / "oof"
FIG_DIR = OUT_DIR / "figures"
TUNING_SUMMARY_PATH = OUT_DIR / "meta_tuning_summary.csv"
COMPARISON_PATH = OUT_DIR / "meta_model_comparison_2024.csv"
OOF_TABLE_PATH = OUT_DIR / "meta_oof_predictions_2024.parquet"
WEIGHTS_PATH = OUT_DIR / "meta_model_input_weights.csv"
REPORT_PATH = OUT_DIR / "stacking_report.txt"

# Resamples of whole fields for the 95% intervals.
BOOTSTRAP_RESAMPLES = 1000

LINEAR_FAMILIES = {"ridge", "lasso", "elastic_net"}

# Base learners and frameworks in the figure: one look per series.
FRAMEWORK_STYLE = {
    "full": {"color": VIRIDIS[0.00], "marker": "o"},
    "reduced": {"color": VIRIDIS[0.45], "marker": "^"},
    "gated": {"color": VIRIDIS[0.80], "marker": "s"},
}
BASE_COLOR = "0.45"


# =============================================================================
# Table, rows, folds, and candidates
# =============================================================================

def read_table(selection: dict) -> tuple[pd.DataFrame, dict[str, list[str]], str]:
    """The 2024 table of 11, its stack inputs, and its fingerprint.

    The fingerprint covers the rows, the observed values, every stack input,
    and the number of folds, so scores and models made on another table are
    recognized.
    """
    if not cfg.META_TRAINING_TABLE_PATH.is_file():
        raise FileNotFoundError(f"Missing {cfg.META_TRAINING_TABLE_PATH}. Run 11 first.")
    table = pd.read_parquet(path=cfg.META_TRAINING_TABLE_PATH)
    inputs = stack_input_columns(selection=selection)
    missing = [column for column in ["file_id", cfg.KEY, "observed", "pass", *inputs["full"]] if column not in table.columns]
    if missing:
        raise RuntimeError(f"{cfg.META_TRAINING_TABLE_PATH.name} lacks {missing}: it was made for another base-model selection. Run 11 again.")
    if not (table["holdout_mode"] == cfg.SELECTION_HOLDOUT_MODE).all():
        raise RuntimeError(f"{cfg.META_TRAINING_TABLE_PATH.name} was made for another design. Run 11 again.")
    table = table.sort_values(by=["file_id", cfg.KEY]).reset_index(drop=True)
    row_hashes = pd.util.hash_pandas_object(obj=table[["file_id", cfg.KEY, "observed", *inputs["full"]]], index=False)
    digest = hashlib.sha256(row_hashes.to_numpy().tobytes())
    digest.update(f"folds={cfg.META_CV_FOLDS}".encode(encoding="utf-8"))
    return table, inputs, digest.hexdigest()[:16]


def assign_folds(table: pd.DataFrame) -> np.ndarray:
    """Fold of every row: META_CV_FOLDS groups of whole date-pass fields, balanced in rows.

    GroupKFold is deterministic for a given row order (the table is sorted by
    field and pixel), so every stage and task gets the same folds.
    """
    n_fields = table["file_id"].nunique()
    if n_fields < cfg.META_CV_FOLDS:
        raise RuntimeError(f"The 2024 table has {n_fields} fields, fewer than META_CV_FOLDS = {cfg.META_CV_FOLDS}.")
    folds = np.full(shape=len(table), fill_value=-1, dtype=int)
    splitter = GroupKFold(n_splits=cfg.META_CV_FOLDS)
    for fold, (_, held_out) in enumerate(splitter.split(X=table[["observed"]], groups=table["file_id"])):
        folds[held_out] = fold
    return folds


def training_rows(table: pd.DataFrame, stack: str, inputs: dict[str, list[str]]) -> np.ndarray:
    """Rows a stack is fitted on (FIT_FULL_STACK_ONLY_WHERE_GATE_IS_OPEN, FIT_REDUCED_STACK_ON_ALL_REDUCED_ROWS)."""
    rows = finite_rows(frame=table, columns=inputs[stack]) & np.isfinite(table["observed"].to_numpy(dtype=float))
    if stack == "full" and cfg.FIT_FULL_STACK_ONLY_WHERE_GATE_IS_OPEN:
        rows &= table["gate_open"].to_numpy(dtype=bool)
    if stack == "reduced" and not cfg.FIT_REDUCED_STACK_ON_ALL_REDUCED_ROWS:
        rows &= finite_rows(frame=table, columns=inputs["full"])
    return rows


def training_rule(stack: str) -> str:
    """The rule of training_rows in words, stored with the model."""
    if stack == "full":
        return "full inputs finite" + (" and gate open" if cfg.FIT_FULL_STACK_ONLY_WHERE_GATE_IS_OPEN else "")
    return "reduced inputs finite" + ("" if cfg.FIT_REDUCED_STACK_ON_ALL_REDUCED_ROWS else " and full inputs finite")


def number_of_iterations(meta_model: str) -> int:
    """Combinations tried for one family (META_TUNING_ITERATIONS, capped for quick tests)."""
    iterations = cfg.META_TUNING_ITERATIONS[meta_model]
    if cfg.META_TUNING_ITERATIONS_CAP is not None:
        iterations = min(iterations, cfg.META_TUNING_ITERATIONS_CAP)
    return iterations


def draw_candidates(meta_model: str) -> list[dict]:
    """The combinations tried for one family, in the order they are evaluated (the same for both stacks)."""
    space = cfg.META_SEARCH_SPACE[meta_model]
    names = sorted(space)
    combinations = list(itertools.product(*(space[name] for name in names)))
    generator = np.random.default_rng(seed=stable_seed("meta_tuning", meta_model))
    n_draws = min(number_of_iterations(meta_model=meta_model), len(combinations))
    picks = generator.choice(a=len(combinations), size=n_draws, replace=False)
    return [dict(zip(names, combinations[index])) for index in picks]


def parameters_to_text(parameters: dict) -> str:
    """One combination as sorted JSON text, the key under which it is stored."""
    return json.dumps(obj=dict(sorted(parameters.items())))


# =============================================================================
# Stage: tune one family
# =============================================================================

def results_path(stack: str, meta_model: str) -> Path:
    return TUNING_DIR / f"{stack}_{meta_model}.csv"


def oof_path(stack: str, meta_model: str) -> Path:
    return OOF_DIR / f"{stack}_{meta_model}.parquet"


def record_path(stack: str, meta_model: str) -> Path:
    return cfg.get_meta_model_path(framework=stack, meta_model=meta_model).with_suffix(suffix=".json")


def read_record(stack: str, meta_model: str) -> dict:
    """The readable record of a fitted stack ({} when there is none)."""
    path = record_path(stack=stack, meta_model=meta_model)
    return json.loads(s=path.read_text(encoding="utf-8")) if path.is_file() else {}


def model_is_current(stack: str, meta_model: str, fingerprint: str, parameters: dict) -> bool:
    """True when the stored model and out-of-fold predictions of this stack come from the current table and winner.

    The record is written last, so a task stopped while writing the model or the
    predictions leaves no current record and the stack is fitted again.
    """
    record = read_record(stack=stack, meta_model=meta_model)
    return (record.get("table_fingerprint") == fingerprint and record.get("hyperparameters") == parameters
            and cfg.get_meta_model_path(framework=stack, meta_model=meta_model).is_file() and oof_path(stack=stack, meta_model=meta_model).is_file())


def write_atomically(path: Path, write) -> None:
    """Write a file under a temporary name and rename it, so a stopped job never leaves half a file."""
    temporary = path.with_name(name=f"{path.name}.{os.getpid()}.partial")
    write(target=temporary)
    os.replace(src=temporary, dst=path)


def finished_candidates(path: Path, fingerprint: str) -> set[str]:
    """Candidates whose every fold was scored on the current table."""
    if not path.is_file():
        return set()
    done = pd.read_csv(filepath_or_buffer=path, usecols=["candidate_id", "fold", "table_fingerprint"])
    done = done[done["table_fingerprint"] == fingerprint]
    n_folds = done.groupby(by="candidate_id")["fold"].nunique()
    return set(n_folds[n_folds == cfg.META_CV_FOLDS].index)


def fit_and_predict(meta_model: str, parameters: dict, train_x: pd.DataFrame, train_y: np.ndarray, predict_x: pd.DataFrame) -> tuple[np.ndarray, float]:
    """Fit one candidate and predict other rows; returns the predictions and the fit time in seconds."""
    model = build_meta_model(meta_model=meta_model, parameters=parameters, n_jobs=cfg.N_CPUS)
    start = time.perf_counter()
    model.fit(X=train_x, y=train_y)
    seconds = time.perf_counter() - start
    return predict_in_chunks(model=model, features=predict_x), seconds


def cross_validate(meta_model: str, parameters: dict, x: pd.DataFrame, y: np.ndarray, folds: np.ndarray) -> list[dict]:
    """Scores of one candidate on each held-out fold (training rows only)."""
    rows = []
    for fold in range(cfg.META_CV_FOLDS):
        held_out = folds == fold
        predicted, seconds = fit_and_predict(meta_model=meta_model, parameters=parameters, train_x=x.loc[~held_out], train_y=y[~held_out],
                                             predict_x=x.loc[held_out])
        error = predicted - y[held_out]
        rows.append({"fold": fold, **accuracy_metrics(observed=y[held_out], predicted=predicted),
                     "sse": float(np.sum(a=error ** 2)), "fit_seconds": round(seconds, 2)})
    return rows


def summarize_candidates(path: Path, fingerprint: str, candidate_ids: set[str]) -> pd.DataFrame:
    """Pooled CV RMSE (all held-out rows together) of every current candidate, best first."""
    results = pd.read_csv(filepath_or_buffer=path)
    results = results[(results["table_fingerprint"] == fingerprint) & results["candidate_id"].isin(values=candidate_ids)]
    # A combination scored twice (for example after a file was cut short) counts once, with its latest scores.
    results = results.drop_duplicates(subset=["candidate_id", "fold"], keep="last")
    summary = (
        results.groupby(by=["stack", "meta_model", "candidate_id", "candidate_order", "parameters"])
        .agg(sse=("sse", "sum"), n=("n", "sum"), cv_rmse_fold_mean=("rmse", "mean"), cv_rmse_fold_sd=("rmse", "std"),
             cv_bias=("bias", "mean"), n_folds=("fold", "nunique"), mean_fit_seconds=("fit_seconds", "mean"))
        .reset_index()
    )
    summary = summary[summary["n_folds"] == cfg.META_CV_FOLDS].copy()
    summary["cv_rmse"] = np.sqrt(summary["sse"] / summary["n"])
    summary = summary.sort_values(by=["cv_rmse", "candidate_order"]).reset_index(drop=True)
    summary["rank"] = np.arange(start=1, stop=len(summary) + 1)
    return summary.drop(columns=["sse"])


def stage_tune(meta_model: str) -> None:
    """Tune, cross-predict, and fit both stacks of one family."""
    for folder in [TUNING_DIR, OOF_DIR, cfg.META_MODEL_DIR]:
        folder.mkdir(parents=True, exist_ok=True)
    selection = load_base_model_selection()
    table, inputs, fingerprint = read_table(selection=selection)
    folds = assign_folds(table=table)
    observed = table["observed"].to_numpy(dtype=float)
    candidates = [(f"c{order:03d}", order, parameters) for order, parameters in enumerate(draw_candidates(meta_model=meta_model), start=1)]
    print(f"12 tune: {META_MODEL_LABELS[meta_model]} ({len(candidates)} combinations, {cfg.META_CV_FOLDS} folds, "
          f"{len(table):,} rows in {table['file_id'].nunique()} fields, {cfg.N_CPUS} cores, table {fingerprint})")

    for stack in STACK_NAMES:
        rows = training_rows(table=table, stack=stack, inputs=inputs)
        if rows.sum() == 0:
            raise RuntimeError(f"No 2024 row can train the {stack} stack.")
        x = table.loc[rows, inputs[stack]].reset_index(drop=True)
        y = observed[rows]
        stack_folds = folds[rows]
        if len(np.unique(ar=stack_folds)) < cfg.META_CV_FOLDS:
            raise RuntimeError(f"The {stack} stack has training rows in fewer than {cfg.META_CV_FOLDS} folds.")

        path = results_path(stack=stack, meta_model=meta_model)
        done = finished_candidates(path=path, fingerprint=fingerprint) & {candidate[0] for candidate in candidates}
        print(f"  {stack} stack: {rows.sum():,} training rows ({training_rule(stack=stack)}); {len(done)} combinations already scored")
        for candidate_id, order, parameters in candidates:
            if candidate_id in done:
                continue
            start = time.perf_counter()
            fold_rows = cross_validate(meta_model=meta_model, parameters=parameters, x=x, y=y, folds=stack_folds)
            text = parameters_to_text(parameters=parameters)
            frame = pd.DataFrame(data=[{"stack": stack, "meta_model": meta_model, "candidate_id": candidate_id, "candidate_order": order,
                                        "parameters": text, "table_fingerprint": fingerprint, **row} for row in fold_rows])
            # Appending one combination at a time means a stopped task loses at most one.
            frame.to_csv(path_or_buf=path, mode="a", header=not path.is_file(), index=False)
            pooled = np.sqrt(sum(row["sse"] for row in fold_rows) / sum(row["n"] for row in fold_rows))
            print(f"    {candidate_id}  CV RMSE {pooled:.5f}  ({time.perf_counter() - start:6.1f} s)  {text}")

        summary = summarize_candidates(path=path, fingerprint=fingerprint, candidate_ids={candidate[0] for candidate in candidates})
        best = summary.iloc[0]
        best_parameters = json.loads(s=best["parameters"])
        if model_is_current(stack=stack, meta_model=meta_model, fingerprint=fingerprint, parameters=best_parameters):
            print(f"  {stack} stack: best {best['candidate_id']} (CV RMSE {best['cv_rmse']:.5f}); the stored model is current")
            continue

        # Out-of-fold predictions of the winner for every row whose inputs are
        # finite, also rows it is not trained on (for example where the gate is
        # closed): each fold's rows are predicted by a model fitted without them.
        predictable = finite_rows(frame=table, columns=inputs[stack])
        oof_values = np.full(shape=len(table), fill_value=np.nan)
        for fold in range(cfg.META_CV_FOLDS):
            train = rows & (folds != fold)
            target = predictable & (folds == fold)
            if target.any():
                predicted, _ = fit_and_predict(meta_model=meta_model, parameters=best_parameters, train_x=table.loc[train, inputs[stack]],
                                               train_y=observed[train], predict_x=table.loc[target, inputs[stack]])
                oof_values[target] = predicted
        oof = table[["file_id", cfg.KEY]].assign(fold=folds, prediction=oof_values)

        # Final fit on every training row, stored with everything needed to use it later.
        model = build_meta_model(meta_model=meta_model, parameters=best_parameters, n_jobs=cfg.N_CPUS)
        start = time.perf_counter()
        model.fit(X=x, y=y)
        record = {
            "framework": stack,
            "meta_model": meta_model,
            "input_columns": list(inputs[stack]),
            "hyperparameters": best_parameters,
            "fixed_settings": dict(cfg.META_FIXED_SETTINGS[meta_model]),
            "cv_rmse_2024": float(best["cv_rmse"]),
            "audit_interval": [cfg.SOIL_MOISTURE_AUDIT_MIN, cfg.SOIL_MOISTURE_AUDIT_MAX],
            "training_rows": training_rule(stack=stack),
            "n_training_rows": int(rows.sum()),
            "n_training_fields": int(table.loc[rows, "file_id"].nunique()),
            "table_fingerprint": fingerprint,
            "selection_holdout_mode": cfg.SELECTION_HOLDOUT_MODE,
            "predictor_group": selection["predictor_group"],
            "ml_models": selected_ml_models(selection=selection),
            "gi_config_ids": {entry["learner"]: entry["config_id"] for entry in selection["gi_learners"]},
            "random_seed": cfg.RANDOM_SEED,
            "sklearn_version": sklearn.__version__,
            "created": datetime.now().isoformat(timespec="seconds"),
        }
        model_path = cfg.get_meta_model_path(framework=stack, meta_model=meta_model)
        # compress=3 keeps the forests a few times smaller on disk; loading them takes a few seconds longer.
        write_atomically(path=model_path, write=lambda target: joblib.dump(value={"pipeline": model, **record}, filename=target, compress=3))
        write_atomically(path=oof_path(stack=stack, meta_model=meta_model), write=lambda target: oof.to_parquet(path=target, index=False))
        write_atomically(path=record_path(stack=stack, meta_model=meta_model),
                         write=lambda target: target.write_text(data=json.dumps(obj=record, indent=2, default=str), encoding="utf-8"))
        print(f"  {stack} stack: best {best['candidate_id']} CV RMSE {best['cv_rmse']:.5f}; fitted on {rows.sum():,} rows "
              f"({time.perf_counter() - start:.1f} s) -> {model_path.name}")


# =============================================================================
# Stage: select the family
# =============================================================================

def read_family_results(table: pd.DataFrame, fingerprint: str) -> dict[str, dict[str, np.ndarray]]:
    """Out-of-fold predictions of both stacks of every family, checked to belong to the current table."""
    results, problems = {}, []
    for meta_model in cfg.META_MODEL_CANDIDATES:
        predictions = {}
        for stack in STACK_NAMES:
            record = read_record(stack=stack, meta_model=meta_model)
            path = oof_path(stack=stack, meta_model=meta_model)
            if record.get("table_fingerprint") != fingerprint or not path.is_file():
                break
            oof = pd.read_parquet(path=path)
            if not oof[["file_id", cfg.KEY]].equals(other=table[["file_id", cfg.KEY]]):
                break
            predictions[stack] = oof["prediction"].to_numpy(dtype=float)
        if len(predictions) == len(STACK_NAMES):
            results[meta_model] = predictions
        else:
            problems.append(meta_model)
    if problems:
        raise RuntimeError(f"Missing or outdated results for {problems}. Run --stage tune for them (after 11) first.")
    return results


def all_values(table: pd.DataFrame, oof: dict[str, dict[str, np.ndarray]], selection: dict) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray]]:
    """The value of every base learner and of every family under every framework, and the routes.

    Keys are the base learner names and "family|framework".
    """
    fallback = fallback_columns(selection=selection)
    values, routes = {}, {}
    for column in [prediction_column(learner=learner) for learner in cfg.GI_BASE_LEARNERS] + [
            prediction_column(learner=model) for model in selected_ml_models(selection=selection)]:
        values[column.removeprefix("pred_")] = table[column].to_numpy(dtype=float)
    for meta_model, predictions in oof.items():
        for framework in FRAMEWORK_NAMES:
            name = f"{meta_model}|{framework}"
            values[name], routes[name] = choose_values(framework=framework, frame=table, full_prediction=predictions["full"],
                                                       reduced_prediction=predictions["reduced"], fallback=fallback)
    return values, routes


def common_support(table: pd.DataFrame, values: dict[str, np.ndarray]) -> np.ndarray:
    """Targets where every base learner and every stack has a value."""
    return np.column_stack(tup=[np.isfinite(array) for array in values.values()]).all(axis=1) & np.isfinite(table["observed"].to_numpy(dtype=float))


def evaluate(table: pd.DataFrame, values: dict[str, np.ndarray], routes: dict[str, np.ndarray], common: np.ndarray) -> pd.DataFrame:
    """Metrics of every base learner and of every family and framework, on all targets and on common support, per pass."""
    observed = table["observed"].to_numpy(dtype=float)
    rows = []
    for name, value in values.items():
        meta_model, framework = name.split(sep="|") if "|" in name else ("", "")
        for support, support_mask in [("all", np.ones(shape=len(table), dtype=bool)), ("common", common)]:
            for pass_label in ["all", *cfg.PASSES]:
                mask = support_mask & ((table["pass"] == pass_label).to_numpy() if pass_label != "all" else True)
                row = {"support": support, "pass": pass_label, "kind": "stack" if framework else "base", "name": name,
                       "meta_model": meta_model, "framework": framework, "n_targets": int(mask.sum()),
                       "share_with_value": float(np.isfinite(value[mask]).mean()) if mask.any() else np.nan,
                       **accuracy_metrics(observed=observed[mask], predicted=value[mask])}
                if name in routes and mask.any():
                    part = routes[name][mask].astype(dtype=str)
                    row["share_full_stack"] = float(np.mean(a=part == ROUTE_FULL))
                    row["share_reduced_stack"] = float(np.mean(a=part == ROUTE_REDUCED))
                    row["share_fallback"] = float(np.mean(a=np.char.startswith(part, "fallback_")))
                    row["share_none"] = float(np.mean(a=part == ROUTE_NONE))
                rows.append(row)
    return pd.DataFrame(data=rows)


def add_intervals(comparison: pd.DataFrame, table: pd.DataFrame, values: dict[str, np.ndarray], common: np.ndarray, chosen: str) -> pd.DataFrame:
    """95% intervals (whole fields resampled) of every RMSE on common support, and of its difference to the chosen stack."""
    point, resampled, n_fields = field_bootstrap_rmse(
        observed=table.loc[common, "observed"].to_numpy(dtype=float),
        predictions={name: value[common] for name, value in values.items()},
        field_ids=table.loc[common, "file_id"].to_numpy(),
        resamples=BOOTSTRAP_RESAMPLES,
        seed=cfg.RANDOM_SEED,
    )
    reference = f"{chosen}|{cfg.PRODUCTION_STACKING_FRAMEWORK}"
    intervals = pd.DataFrame(data=[{
        "support": "common",
        "pass": "all",
        "name": name,
        "rmse_low": float(np.quantile(a=resampled[name], q=0.025)),
        "rmse_high": float(np.quantile(a=resampled[name], q=0.975)),
        "difference_to_chosen": point[name] - point[reference],
        "difference_low": float(np.quantile(a=resampled[name] - resampled[reference], q=0.025)),
        "difference_high": float(np.quantile(a=resampled[name] - resampled[reference], q=0.975)),
        "n_fields": n_fields,
    } for name in values])
    return comparison.merge(right=intervals, on=["support", "pass", "name"], how="left")


def input_weights(selection: dict) -> pd.DataFrame:
    """Standardized coefficients of the linear families and impurity importances of the random forest."""
    rows = []
    for meta_model in cfg.META_MODEL_CANDIDATES:
        if meta_model not in LINEAR_FAMILIES and meta_model != "random_forest":
            continue
        for stack in STACK_NAMES:
            bundle = joblib.load(filename=cfg.get_meta_model_path(framework=stack, meta_model=meta_model))
            estimator = bundle["pipeline"].named_steps["model"]
            if meta_model in LINEAR_FAMILIES:
                values, kind = estimator.coef_, "standardized_coefficient"
            else:
                values, kind = estimator.feature_importances_, "impurity_importance"
            for column, value in zip(bundle["input_columns"], values):
                rows.append({"meta_model": meta_model, "stack": stack, "input": column, "kind": kind, "value": float(value)})
    return pd.DataFrame(data=rows)


def name_label(name: str) -> str:
    """Readable name of a base learner or a "family|framework" entry."""
    if "|" in name:
        meta_model, framework = name.split(sep="|")
        return f"{META_MODEL_LABELS[meta_model]}, {FRAMEWORK_LABELS[framework].lower()}"
    return GI_LEARNER_LABELS.get(name, ML_MODEL_LABELS.get(name, name))


def plot_comparison(comparison: pd.DataFrame, chosen: str, base_names: list[str]) -> list[Path]:
    """2024 RMSE (common support, out of fold) of the base learners and of every family and framework.

    Answers which meta-model family is best, whether stacking beats the best
    base learner, and how much the full, reduced, and gated stacks differ.
    """
    common = comparison[(comparison["support"] == "common") & (comparison["pass"] == "all")].set_index(keys="name")
    families = list(cfg.META_MODEL_CANDIDATES)
    # Base learners on the left, then the families; a base learner and a family
    # can share a name (random_forest, hist_gbdt), so they get separate positions.
    base_positions = {name: float(index) for index, name in enumerate(base_names)}
    family_positions = {family: len(base_names) + 0.6 + index for index, family in enumerate(families)}
    offsets = dict(zip(FRAMEWORK_NAMES, [-0.22, 0.0, 0.22]))

    with plt.rc_context(rc=journal_style()):
        figure, axis = plt.subplots(figsize=(FIGURE_WIDTH_IN, 2.7))
        for name in base_names:
            row = common.loc[name]
            x = base_positions[name]
            axis.plot([x, x], [1000.0 * row["rmse_low"], 1000.0 * row["rmse_high"]], color=BASE_COLOR, linewidth=0.9)
            axis.plot([x], [1000.0 * row["rmse"]], color=BASE_COLOR, marker="D", markersize=3.5, linestyle="none")
        for family in families:
            for framework in FRAMEWORK_NAMES:
                row = common.loc[f"{family}|{framework}"]
                x = family_positions[family] + offsets[framework]
                style = FRAMEWORK_STYLE[framework]
                axis.plot([x, x], [1000.0 * row["rmse_low"], 1000.0 * row["rmse_high"]], color=style["color"], linewidth=0.9)
                axis.plot([x], [1000.0 * row["rmse"]], color=style["color"], marker=style["marker"], markersize=4.0, linestyle="none")
        best_base = min(base_names, key=lambda name: common.loc[name, "rmse"])
        axis.axhline(y=1000.0 * common.loc[best_base, "rmse"], color=BASE_COLOR, linewidth=0.6, linestyle="--", zorder=0)
        ticks = [*base_positions.values(), *family_positions.values()]
        labels = [name_label(name=name).replace(" ", "\n", 1) for name in [*base_names, *[META_MODEL_LABELS[family] for family in families]]]
        axis.set_xticks(ticks=ticks, labels=labels)
        for tick, family in zip(axis.get_xticklabels()[len(base_names):], families):
            if family == chosen:
                tick.set_fontweight(weight="bold")
        axis.axvline(x=len(base_names) - 0.2, color="0.75", linewidth=0.6)
        axis.set_ylabel(ylabel=r"2024 RMSE (10$^{-3}$ m$^3$ m$^{-3}$)")
        axis.grid(visible=True, axis="y", alpha=0.25)
        axis.grid(visible=False, axis="x")
        figure.tight_layout()
        handles = [Line2D(xdata=[], ydata=[], color=BASE_COLOR, marker="D", markersize=3.5, linestyle="none", label="Base learner")]
        handles += [Line2D(xdata=[], ydata=[], color=FRAMEWORK_STYLE[framework]["color"], marker=FRAMEWORK_STYLE[framework]["marker"],
                           markersize=4.0, linestyle="none", label=FRAMEWORK_LABELS[framework]) for framework in FRAMEWORK_NAMES]
        handles.append(Line2D(xdata=[], ydata=[], color="0.3", linewidth=0.9, label="95% interval (fields resampled)"))
        figure.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, 0.0), ncol=len(handles), frameon=False,
                      handletextpad=0.3, columnspacing=1.2)
        return save_figure(figure=figure, output_stem=FIG_DIR / "meta_model_comparison")


def write_report(summary: pd.DataFrame, comparison: pd.DataFrame, weights: pd.DataFrame, chosen: str, table: pd.DataFrame,
                 inputs: dict[str, list[str]], fallback: list[str]) -> None:
    """Write stacking_report.txt."""
    framework = cfg.PRODUCTION_STACKING_FRAMEWORK
    lines = ["12 Meta-models of the full and reduced stacks (2024, out of fold)", "=" * 78, ""]
    lines += [
        f"Design                {cfg.SELECTION_HOLDOUT_MODE}; {len(table):,} targets in {table['file_id'].nunique()} fields; "
        f"{cfg.META_CV_FOLDS} folds of whole fields",
        f"Framework             {framework} (PRODUCTION_STACKING_FRAMEWORK)",
        f"Chosen family         {META_MODEL_LABELS[chosen]} (lowest {framework} RMSE over all 2024 targets)",
        f"Audit interval        [{cfg.SOIL_MOISTURE_AUDIT_MIN}, {cfg.SOIL_MOISTURE_AUDIT_MAX}] m3/m3; values outside are rejected, never clipped",
        "Full stack inputs     " + ", ".join(inputs["full"]),
        "Reduced stack inputs  " + ", ".join(inputs["reduced"]),
        "Fallback order        " + ", ".join(fallback),
        "",
        "1. Every family and framework on all 2024 targets (RMSE in m3/m3; shares of the routes)",
        "-" * 78,
    ]
    allrows = comparison[(comparison["support"] == "all") & (comparison["pass"] == "all") & (comparison["kind"] == "stack")]
    shown = allrows[["meta_model", "framework", "rmse", "bias", "share_with_value", "share_full_stack", "share_reduced_stack", "share_fallback"]]
    lines += ["    " + line for line in shown.round(decimals=5).to_string(index=False).splitlines()]
    lines += ["", "2. Common support (every base prediction finite), with 95% intervals from resampling fields", "-" * 78]
    common = comparison[(comparison["support"] == "common") & (comparison["pass"] == "all")].sort_values(by="rmse")
    for row in common.itertuples(index=False):
        lines.append(f"    {name_label(name=row.name):<34} {row.rmse:.5f} [{row.rmse_low:.5f}, {row.rmse_high:.5f}]   "
                     f"vs chosen {row.difference_to_chosen:+.5f} [{row.difference_low:+.5f}, {row.difference_high:+.5f}]")
    lines += ["", "3. AM and PM (all targets, RMSE)", "-" * 78]
    by_pass = comparison[(comparison["support"] == "all") & (comparison["pass"] != "all")
                         & ((comparison["kind"] == "base") | (comparison["framework"] == framework))]
    pivot = by_pass.pivot(index="name", columns="pass", values="rmse").reindex(columns=cfg.PASSES)
    pivot.index = [name_label(name=name) for name in pivot.index]
    pivot.columns = [name.upper() for name in pivot.columns]
    lines += ["    " + line for line in pivot.round(decimals=5).to_string().splitlines()]
    lines += ["", "4. Winning hyperparameters (pooled CV RMSE over the held-out folds)", "-" * 78]
    winners = summary[summary["rank"] == 1].sort_values(by=["meta_model", "stack"])
    for row in winners.itertuples(index=False):
        lines.append(f"    {row.meta_model:<14} {row.stack:<8} {row.cv_rmse:.5f}  {row.parameters}")
    lines += ["", "5. How the linear stacks and the random forest weight their inputs", "-" * 78]
    if not weights.empty:
        pivot = weights.pivot_table(index="input", columns=["meta_model", "stack"], values="value").reindex(index=inputs["full"])
        lines += ["    " + line for line in pivot.round(decimals=4).to_string().splitlines()]
        lines.append("    Linear families: coefficient per standard deviation of the input. Random forest: impurity importance.")
    REPORT_PATH.write_text(data="\n".join(lines) + "\n", encoding="utf-8")


def stage_select() -> None:
    """Choose the family and write the stacking selection, tables, figure, and report."""
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    apply_figure_style()
    selection = load_base_model_selection()
    table, inputs, fingerprint = read_table(selection=selection)
    oof = read_family_results(table=table, fingerprint=fingerprint)
    fallback = fallback_columns(selection=selection)

    summaries = []
    for meta_model in cfg.META_MODEL_CANDIDATES:
        ids = {f"c{order:03d}" for order in range(1, len(draw_candidates(meta_model=meta_model)) + 1)}
        for stack in STACK_NAMES:
            summaries.append(summarize_candidates(path=results_path(stack=stack, meta_model=meta_model), fingerprint=fingerprint, candidate_ids=ids))
    summary = pd.concat(objs=summaries, ignore_index=True)

    values, routes = all_values(table=table, oof=oof, selection=selection)
    common = common_support(table=table, values=values)
    if not common.any():
        raise RuntimeError("No 2024 target has a value from every base learner and stack.")
    comparison = evaluate(table=table, values=values, routes=routes, common=common)
    production = comparison[(comparison["support"] == "all") & (comparison["pass"] == "all")
                            & (comparison["framework"] == cfg.PRODUCTION_STACKING_FRAMEWORK)].copy()
    production["order"] = [cfg.META_MODEL_CANDIDATES.index(name) for name in production["meta_model"]]
    # Ties go to the family listed first in META_MODEL_CANDIDATES.
    chosen = str(production.sort_values(by=["rmse", "order"]).iloc[0]["meta_model"])
    comparison = add_intervals(comparison=comparison, table=table, values=values, common=common, chosen=chosen)
    weights = input_weights(selection=selection)

    summary.to_csv(path_or_buf=TUNING_SUMMARY_PATH, index=False)
    comparison.to_csv(path_or_buf=COMPARISON_PATH, index=False)
    weights.to_csv(path_or_buf=WEIGHTS_PATH, index=False)
    oof_table = table[["file_id", "date", "pass", cfg.KEY, "observed", "gate_open"]].assign(fold=assign_folds(table=table))
    for meta_model, predictions in oof.items():
        for stack in STACK_NAMES:
            oof_table[f"oof_{stack}_{meta_model}"] = predictions[stack]
    for framework in FRAMEWORK_NAMES:
        oof_table[f"value_{framework}"] = values[f"{chosen}|{framework}"]
        oof_table[f"route_{framework}"] = routes[f"{chosen}|{framework}"].astype(dtype=str)
    oof_table.to_parquet(path=OOF_TABLE_PATH, index=False)

    bundles = {stack: read_record(stack=stack, meta_model=chosen) for stack in STACK_NAMES}
    chosen_row = production[production["meta_model"] == chosen].iloc[0]
    stacking_selection = {
        "created": datetime.now().isoformat(timespec="seconds"),
        "random_seed": cfg.RANDOM_SEED,
        "selection_holdout_mode": cfg.SELECTION_HOLDOUT_MODE,
        "framework": cfg.PRODUCTION_STACKING_FRAMEWORK,
        "meta_model": chosen,
        "input_columns": inputs,
        "kriging_columns": [prediction_column(learner=learner) for learner in cfg.KRIGING_BASE_LEARNERS],
        "fallback_columns": fallback,
        "audit_interval": [cfg.SOIL_MOISTURE_AUDIT_MIN, cfg.SOIL_MOISTURE_AUDIT_MAX],
        "model_files": {stack: cfg.get_meta_model_path(framework=stack, meta_model=chosen).name for stack in STACK_NAMES},
        "hyperparameters": {stack: bundles[stack]["hyperparameters"] for stack in STACK_NAMES},
        "training_rows": {stack: bundles[stack]["training_rows"] for stack in STACK_NAMES},
        "table_fingerprint": fingerprint,
        "predictor_group": selection["predictor_group"],
        "ml_models": selected_ml_models(selection=selection),
        "gi_config_ids": {entry["learner"]: entry["config_id"] for entry in selection["gi_learners"]},
        "oof_rmse_2024": float(chosen_row["rmse"]),
        "oof_rmse_2024_by_family": {row.meta_model: float(row.rmse) for row in production.itertuples(index=False)},
    }
    cfg.STACKING_SELECTION_PATH.write_text(data=json.dumps(obj=stacking_selection, indent=2, default=str), encoding="utf-8")

    base_names = [learner for learner in cfg.GI_BASE_LEARNERS] + selected_ml_models(selection=selection)
    written = plot_comparison(comparison=comparison, chosen=chosen, base_names=base_names)
    write_report(summary=summary, comparison=comparison, weights=weights, chosen=chosen, table=table, inputs=inputs, fallback=fallback)
    for path in [TUNING_SUMMARY_PATH, COMPARISON_PATH, OOF_TABLE_PATH, WEIGHTS_PATH, cfg.STACKING_SELECTION_PATH, REPORT_PATH, *written]:
        print(f"  {path}")
    print()
    print(REPORT_PATH.read_text(encoding="utf-8"))


# =============================================================================
# Main
# =============================================================================

def parse_arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--stage", required=True, choices=["tune", "select", "all"])
    parser.add_argument("--task-index", type=int, default=None, help=f"tune: position in META_MODEL_CANDIDATES, 0 to {len(cfg.META_MODEL_CANDIDATES) - 1}")
    parser.add_argument("--meta-model", choices=cfg.META_MODEL_CANDIDATES, default=None)
    return parser.parse_args()


def main() -> None:
    # Lasso and Elastic Net warn when the smallest penalties converge slowly,
    # and scikit-learn warns about feature names when predicting chunks; neither
    # changes a result.
    warnings.filterwarnings(action="ignore", category=ConvergenceWarning)
    warnings.filterwarnings(action="ignore", category=UserWarning, module="sklearn")
    arguments = parse_arguments()
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    if arguments.stage == "tune":
        if arguments.task_index is not None:
            if not 0 <= arguments.task_index < len(cfg.META_MODEL_CANDIDATES):
                raise ValueError(f"--task-index must be 0 to {len(cfg.META_MODEL_CANDIDATES) - 1}.")
            meta_model = cfg.META_MODEL_CANDIDATES[arguments.task_index]
        elif arguments.meta_model:
            meta_model = arguments.meta_model
        else:
            raise ValueError("--stage tune needs --task-index or --meta-model.")
        stage_tune(meta_model=meta_model)
    if arguments.stage == "all":
        for meta_model in cfg.META_MODEL_CANDIDATES:
            stage_tune(meta_model=meta_model)
    if arguments.stage in {"select", "all"}:
        stage_select()


if __name__ == "__main__":
    main()
