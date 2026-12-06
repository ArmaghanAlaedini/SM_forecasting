#!/usr/bin/env python3
"""Create retrieval-level statistics for the independent 2025 SMAP test.

This script reads the three large prediction files in chunks, so it does not
load them all into memory. It creates:

1. Retrieval-level metrics for every date, pass, holdout design, and method.
2. Overall, AM/PM, and seasonal performance summaries.
3. Retrieval-level bootstrap confidence intervals.
4. Paired Wilcoxon signed-rank comparisons of stacking against each base model.
5. Holm-adjusted p-values and retrieval-level win percentages.
6. A verification table comparing regenerated aggregate metrics with the
   existing stacking_selected_test_metrics.csv file.

Run from anywhere with:

    python src/code/smap_gap_filling/10i_test_statistical_analysis.py
"""

from __future__ import annotations

from collections import defaultdict
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd
from scipy.stats import rankdata, wilcoxon


# =============================================================================
# Project paths
# =============================================================================

# This file is intended to be stored at:
# src/code/smap_gap_filling/10i_test_statistical_analysis.py
PROJECT_ROOT = Path(__file__).resolve().parents[3]

TEST_ROOT = (
    PROJECT_ROOT
    / "src"
    / "data"
    / "processed"
    / "smap_gap_filling"
    / "06_selected_methods_test"
)

STACKING_PATH = (
    TEST_ROOT
    / "stacking"
    / "stacking_selected_test_predictions.csv"
)

INTERPOLATION_PATH = (
    TEST_ROOT
    / "interpolation"
    / "interpolation_selected_test_predictions.csv"
)

ML_PATH = (
    TEST_ROOT
    / "ml"
    / "ml_selected_test_predictions.csv"
)

SAVED_AGGREGATE_METRICS_PATH = (
    TEST_ROOT
    / "stacking"
    / "stacking_selected_test_metrics.csv"
)

OUT_DIR = TEST_ROOT / "statistical_analysis"
OUT_DIR.mkdir(parents=True, exist_ok=True)


# =============================================================================
# Reproducibility and numerical settings
# =============================================================================

RANDOM_SEED = 1234

# Increase this if your laptop has ample memory. Decrease it if memory is tight.
CHUNK_SIZE = 200_000

# Number of retrieval-level bootstrap samples used for confidence intervals.
N_BOOTSTRAP = 10_000

CONFIDENCE_LEVEL = 0.95

# Aggregate regenerated metrics should match the saved metrics within this
# tolerance. The CSV values are rounded, so a small tolerance is necessary.
VERIFICATION_TOLERANCE = 5e-6


# =============================================================================
# Column detection
# =============================================================================

OBSERVED_CANDIDATES = (
    "observed",
    "y_true",
    "actual",
    "target",
    "soil_moisture_observed",
)

PREDICTION_CANDIDATES = (
    "prediction",
    "pred",
    "y_pred",
    "stacking_prediction",
    "pred_stacking",
)

METHOD_CANDIDATES = (
    "method",
    "model",
)

REQUIRED_GROUP_COLUMNS = (
    "date",
    "pass",
    "holdout_mode",
)


# =============================================================================
# Sufficient-statistic accumulator
# =============================================================================

# Each dictionary value contains:
# [n, sum_error, sum_absolute_error, sum_squared_error,
#  sum_observed, sum_observed_squared]
StatsValue = list[float]
Accumulator = dict[tuple[str, str, str, str], StatsValue]


def empty_stats() -> StatsValue:
    """Return a new sufficient-statistics record."""
    return [0.0, 0.0, 0.0, 0.0, 0.0, 0.0]


def normalize_method_name(value: object) -> str:
    """Standardize method names used across the three prediction files."""
    name = str(value).strip().lower()
    name = name.replace(" ", "_").replace("-", "_")

    aliases = {
        "ridge_stacking": "stacking",
        "ridge": "stacking",
        "histogram_gradient_boosting": "hist_gbdt",
        "histgradientboosting": "hist_gbdt",
        "hist_gradient_boosting": "hist_gbdt",
        "randomforest": "random_forest",
        "extra_trees_regressor": "extra_trees",
        "nearest_neighbor": "nearest_neighbor_same_day",
        "same_day_nearest_neighbor": "nearest_neighbor_same_day",
        "ordinary_kriging": "centroid_ordinary_kriging",
    }

    return aliases.get(name, name)


def find_first(columns: Iterable[str], candidates: Iterable[str]) -> str | None:
    """Return the first candidate found in the supplied columns."""
    column_set = set(columns)
    return next((name for name in candidates if name in column_set), None)


def find_wide_prediction_columns(columns: Iterable[str]) -> list[str]:
    """Find prediction columns in a wide-format prediction table."""
    excluded = {
        "prediction",
        "prediction_status",
        "prediction_source",
    }

    result = []

    for column in columns:
        lower = column.lower()

        if lower in excluded:
            continue

        if lower.startswith("pred_"):
            result.append(column)
        elif lower.endswith("_prediction"):
            result.append(column)

    return result


def method_from_prediction_column(column: str) -> str:
    """Convert a wide prediction-column name into a method name."""
    method = column.lower()

    if method.startswith("pred_"):
        method = method[5:]

    if method.endswith("_prediction"):
        method = method[: -len("_prediction")]

    return normalize_method_name(method)


def update_accumulator(
    accumulator: Accumulator,
    frame: pd.DataFrame,
    *,
    method_values: pd.Series | str,
    observed_column: str,
    prediction_column: str,
) -> None:
    """Add one chunk of long-format predictions to the accumulator."""
    work = frame[
        [
            "date",
            "pass",
            "holdout_mode",
            observed_column,
            prediction_column,
        ]
    ].copy()

    if isinstance(method_values, str):
        work["method"] = method_values
    else:
        work["method"] = method_values.astype(str).map(normalize_method_name)

    work["date"] = pd.to_datetime(
        work["date"],
        errors="coerce",
    ).dt.strftime("%Y-%m-%d")

    work["pass"] = (
        work["pass"]
        .astype(str)
        .str.strip()
        .str.lower()
    )

    work["holdout_mode"] = (
        work["holdout_mode"]
        .astype(str)
        .str.strip()
        .str.lower()
    )

    observed = pd.to_numeric(
        work[observed_column],
        errors="coerce",
    )

    prediction = pd.to_numeric(
        work[prediction_column],
        errors="coerce",
    )

    valid = (
        work["date"].notna()
        & work["pass"].isin({"am", "pm"})
        & work["holdout_mode"].notna()
        & work["method"].notna()
        & np.isfinite(observed)
        & np.isfinite(prediction)
    )

    if not valid.any():
        return

    work = work.loc[
        valid,
        ["date", "pass", "holdout_mode", "method"],
    ].copy()

    observed = observed.loc[valid].to_numpy(dtype=float)
    prediction = prediction.loc[valid].to_numpy(dtype=float)

    error = prediction - observed

    work["n"] = 1
    work["sum_error"] = error
    work["sum_absolute_error"] = np.abs(error)
    work["sum_squared_error"] = np.square(error)
    work["sum_observed"] = observed
    work["sum_observed_squared"] = np.square(observed)

    grouped = (
        work.groupby(
            ["date", "pass", "holdout_mode", "method"],
            sort=False,
            observed=True,
        )[
            [
                "n",
                "sum_error",
                "sum_absolute_error",
                "sum_squared_error",
                "sum_observed",
                "sum_observed_squared",
            ]
        ]
        .sum()
        .reset_index()
    )

    for (
        date_value,
        pass_value,
        holdout_mode_value,
        method_value,
        n_value,
        sum_error_value,
        sum_absolute_error_value,
        sum_squared_error_value,
        sum_observed_value,
        sum_observed_squared_value,
    ) in grouped.itertuples(index=False, name=None):
        key = (
            date_value,
            pass_value,
            holdout_mode_value,
            normalize_method_name(method_value),
        )

        current = accumulator.setdefault(key, empty_stats())

        current[0] += float(n_value)
        current[1] += float(sum_error_value)
        current[2] += float(sum_absolute_error_value)
        current[3] += float(sum_squared_error_value)
        current[4] += float(sum_observed_value)
        current[5] += float(sum_observed_squared_value)


# =============================================================================
# Chunked prediction readers
# =============================================================================

def inspect_prediction_file(path: Path) -> dict[str, object]:
    """Inspect a prediction file and determine whether it is long or wide."""
    if not path.is_file():
        raise FileNotFoundError(f"Prediction file not found: {path}")

    columns = pd.read_csv(path, nrows=0).columns.tolist()

    missing_group_columns = [
        column for column in REQUIRED_GROUP_COLUMNS
        if column not in columns
    ]

    if missing_group_columns:
        raise ValueError(
            f"{path} is missing grouping columns: {missing_group_columns}"
        )

    observed_column = find_first(columns, OBSERVED_CANDIDATES)

    if observed_column is None:
        raise ValueError(
            f"Could not identify the observed-value column in {path}.\n"
            f"Columns: {columns}"
        )

    prediction_column = find_first(columns, PREDICTION_CANDIDATES)
    method_column = find_first(columns, METHOD_CANDIDATES)
    wide_prediction_columns = find_wide_prediction_columns(columns)

    return {
        "columns": columns,
        "observed_column": observed_column,
        "prediction_column": prediction_column,
        "method_column": method_column,
        "wide_prediction_columns": wide_prediction_columns,
    }


def process_long_file(
    path: Path,
    accumulator: Accumulator,
    *,
    constant_method: str | None = None,
    filter_method: str | None = None,
) -> None:
    """Process a long-format prediction file in chunks."""
    schema = inspect_prediction_file(path)

    observed_column = str(schema["observed_column"])
    prediction_column = schema["prediction_column"]
    method_column = schema["method_column"]

    if prediction_column is None:
        raise ValueError(
            f"No long-format prediction column was found in {path}."
        )

    if constant_method is None and method_column is None:
        raise ValueError(
            f"No method/model column was found in {path}."
        )

    if filter_method is not None and method_column is None:
        raise ValueError(
            f"A method filter was requested, but no method/model column "
            f"was found in {path}."
        )

    usecols = [
        "date",
        "pass",
        "holdout_mode",
        observed_column,
        str(prediction_column),
    ]

    if constant_method is None or filter_method is not None:
        usecols.append(str(method_column))

    print(f"\nReading: {path}")
    print(f"Format: long")
    print(f"Observed column: {observed_column}")
    print(f"Prediction column: {prediction_column}")
    print(
        "Method: "
        + (
            constant_method
            if constant_method is not None
            else f"values from {method_column}"
        )
    )

    if filter_method is not None:
        print(
            f"Method filter: normalized {method_column} == "
            f"{normalize_method_name(filter_method)}"
        )

    for chunk_number, chunk in enumerate(
        pd.read_csv(
            path,
            usecols=usecols,
            chunksize=CHUNK_SIZE,
            low_memory=False,
        ),
        start=1,
    ):
        if filter_method is not None:
            normalized_methods = chunk[str(method_column)].map(
                normalize_method_name
            )
            chunk = chunk.loc[
                normalized_methods.eq(
                    normalize_method_name(filter_method)
                )
            ].copy()

            if chunk.empty:
                continue

        methods: pd.Series | str

        if constant_method is not None:
            methods = normalize_method_name(constant_method)
        else:
            methods = chunk[str(method_column)]

        update_accumulator(
            accumulator,
            chunk,
            method_values=methods,
            observed_column=observed_column,
            prediction_column=str(prediction_column),
        )

        if chunk_number % 5 == 0:
            print(
                f"  processed approximately "
                f"{chunk_number * CHUNK_SIZE:,} rows"
            )


def process_wide_file(
    path: Path,
    accumulator: Accumulator,
    *,
    only_methods: set[str] | None = None,
) -> None:
    """Process a wide-format prediction file in chunks."""
    schema = inspect_prediction_file(path)

    observed_column = str(schema["observed_column"])
    prediction_columns = list(schema["wide_prediction_columns"])

    if not prediction_columns:
        raise ValueError(
            f"No wide prediction columns were found in {path}."
        )

    selected_columns = []

    for column in prediction_columns:
        method = method_from_prediction_column(column)

        if only_methods is None or method in only_methods:
            selected_columns.append(column)

    if not selected_columns:
        raise ValueError(
            f"No requested prediction columns were found in {path}."
        )

    usecols = [
        "date",
        "pass",
        "holdout_mode",
        observed_column,
        *selected_columns,
    ]

    print(f"\nReading: {path}")
    print("Format: wide")
    print(f"Observed column: {observed_column}")
    print("Prediction columns:")
    for column in selected_columns:
        print(f"  {column} -> {method_from_prediction_column(column)}")

    for chunk_number, chunk in enumerate(
        pd.read_csv(
            path,
            usecols=usecols,
            chunksize=CHUNK_SIZE,
            low_memory=False,
        ),
        start=1,
    ):
        for prediction_column in selected_columns:
            update_accumulator(
                accumulator,
                chunk,
                method_values=method_from_prediction_column(
                    prediction_column
                ),
                observed_column=observed_column,
                prediction_column=prediction_column,
            )

        if chunk_number % 5 == 0:
            print(
                f"  processed approximately "
                f"{chunk_number * CHUNK_SIZE:,} rows"
            )


def process_source_file(
    path: Path,
    accumulator: Accumulator,
    *,
    source_type: str,
) -> None:
    """Process one of the stacking, ML, or interpolation prediction files."""
    schema = inspect_prediction_file(path)

    prediction_column = schema["prediction_column"]
    method_column = schema["method_column"]
    wide_columns = schema["wide_prediction_columns"]

    if source_type == "stacking":
        # The stacking file normally contains one final `prediction` column.
        # Even if base predictions also appear as wide columns, process only
        # the final stack here to avoid duplicating base-model results.
        if prediction_column is not None:
            process_long_file(
                path,
                accumulator,
                constant_method="stacking",
                filter_method=(
                    "stacking"
                    if method_column is not None
                    else None
                ),
            )
            return

        process_wide_file(
            path,
            accumulator,
            only_methods={"stacking"},
        )
        return

    # ML and interpolation files are normally long-format tables with a
    # `model` or `method` column and one `prediction` column.
    if prediction_column is not None and method_column is not None:
        process_long_file(
            path,
            accumulator,
            constant_method=None,
            filter_method=None,
        )
        return

    if wide_columns:
        process_wide_file(
            path,
            accumulator,
        )
        return

    raise ValueError(
        f"Could not determine the prediction-table format for {path}."
    )


# =============================================================================
# Metric creation
# =============================================================================

SUFFICIENT_STAT_COLUMNS = [
    "n",
    "sum_error",
    "sum_absolute_error",
    "sum_squared_error",
    "sum_observed",
    "sum_observed_squared",
]


def accumulator_to_frame(accumulator: Accumulator) -> pd.DataFrame:
    """Convert the accumulator into a date-pass sufficient-statistics table."""
    rows = []

    for key, values in accumulator.items():
        date, pass_name, holdout_mode, method = key

        rows.append(
            {
                "date": date,
                "pass": pass_name,
                "holdout_mode": holdout_mode,
                "method": method,
                "n": int(values[0]),
                "sum_error": values[1],
                "sum_absolute_error": values[2],
                "sum_squared_error": values[3],
                "sum_observed": values[4],
                "sum_observed_squared": values[5],
            }
        )

    result = pd.DataFrame(rows)

    if result.empty:
        raise RuntimeError("No valid predictions were accumulated.")

    return result.sort_values(
        ["holdout_mode", "date", "pass", "method"]
    ).reset_index(drop=True)


def add_metrics(frame: pd.DataFrame) -> pd.DataFrame:
    """Calculate RMSE, ubRMSE, MAE, bias, absolute bias, and R-squared."""
    result = frame.copy()

    n = pd.to_numeric(result["n"], errors="coerce")
    sum_error = pd.to_numeric(result["sum_error"], errors="coerce")
    sum_absolute_error = pd.to_numeric(
        result["sum_absolute_error"],
        errors="coerce",
    )
    sum_squared_error = pd.to_numeric(
        result["sum_squared_error"],
        errors="coerce",
    )
    sum_observed = pd.to_numeric(
        result["sum_observed"],
        errors="coerce",
    )
    sum_observed_squared = pd.to_numeric(
        result["sum_observed_squared"],
        errors="coerce",
    )

    mse = sum_squared_error / n
    bias = sum_error / n

    result["rmse"] = np.sqrt(np.maximum(0.0, mse))
    result["ubrmse"] = np.sqrt(
        np.maximum(0.0, mse - np.square(bias))
    )
    result["mae"] = sum_absolute_error / n
    result["bias"] = bias
    result["absolute_bias"] = np.abs(bias)

    tss = (
        sum_observed_squared
        - np.square(sum_observed) / n
    )

    result["r2"] = np.where(
        tss > 0,
        1.0 - sum_squared_error / tss,
        np.nan,
    )

    return result


def pool_sufficient_statistics(
    frame: pd.DataFrame,
    group_columns: list[str],
) -> pd.DataFrame:
    """Pool pixel-level sufficient statistics across selected groups."""
    pooled = (
        frame.groupby(
            group_columns,
            as_index=False,
            observed=True,
        )[SUFFICIENT_STAT_COLUMNS]
        .sum()
    )

    return add_metrics(pooled)


def add_season(frame: pd.DataFrame) -> pd.DataFrame:
    """Add meteorological season based on the retrieval month."""
    result = frame.copy()

    month = pd.to_datetime(
        result["date"],
        errors="coerce",
    ).dt.month

    conditions = [
        month.isin([12, 1, 2]),
        month.isin([3, 4, 5]),
        month.isin([6, 7, 8]),
        month.isin([9, 10, 11]),
    ]

    result["season"] = np.select(
        conditions,
        ["DJF", "MAM", "JJA", "SON"],
        default="unknown",
    )

    return result


# =============================================================================
# Bootstrap confidence intervals
# =============================================================================

def bootstrap_mean_ci(
    values: np.ndarray,
    *,
    seed: int,
    n_bootstrap: int = N_BOOTSTRAP,
    confidence_level: float = CONFIDENCE_LEVEL,
) -> tuple[float, float]:
    """Return a percentile bootstrap CI for the mean retrieval-level metric."""
    clean = np.asarray(values, dtype=float)
    clean = clean[np.isfinite(clean)]

    if clean.size == 0:
        return np.nan, np.nan

    if clean.size == 1:
        value = float(clean[0])
        return value, value

    rng = np.random.default_rng(seed)
    bootstrap_means = np.empty(n_bootstrap, dtype=float)

    # Batch the bootstrap to keep memory usage low.
    batch_size = 1_000
    completed = 0

    while completed < n_bootstrap:
        current_batch = min(
            batch_size,
            n_bootstrap - completed,
        )

        indices = rng.integers(
            0,
            clean.size,
            size=(current_batch, clean.size),
        )

        bootstrap_means[
            completed : completed + current_batch
        ] = clean[indices].mean(axis=1)

        completed += current_batch

    alpha = 1.0 - confidence_level

    lower = np.quantile(
        bootstrap_means,
        alpha / 2.0,
    )
    upper = np.quantile(
        bootstrap_means,
        1.0 - alpha / 2.0,
    )

    return float(lower), float(upper)


def create_retrieval_metric_confidence_intervals(
    retrieval_metrics: pd.DataFrame,
) -> pd.DataFrame:
    """Summarize retrieval-level metrics with bootstrap confidence intervals."""
    metrics = [
        "rmse",
        "ubrmse",
        "mae",
        "bias",
        "absolute_bias",
        "r2",
    ]

    rows = []
    seed_counter = 0

    grouped = retrieval_metrics.groupby(
        ["holdout_mode", "method"],
        observed=True,
        sort=True,
    )

    for (holdout_mode, method), group in grouped:
        for metric in metrics:
            values = pd.to_numeric(
                group[metric],
                errors="coerce",
            ).to_numpy(dtype=float)

            values = values[np.isfinite(values)]

            if values.size == 0:
                continue

            lower, upper = bootstrap_mean_ci(
                values,
                seed=RANDOM_SEED + seed_counter,
            )
            seed_counter += 1

            rows.append(
                {
                    "holdout_mode": holdout_mode,
                    "method": method,
                    "metric": metric,
                    "n_retrievals": int(values.size),
                    "mean": float(np.mean(values)),
                    "median": float(np.median(values)),
                    "standard_deviation": (
                        float(np.std(values, ddof=1))
                        if values.size > 1
                        else 0.0
                    ),
                    "ci_level": CONFIDENCE_LEVEL,
                    "bootstrap_ci_lower": lower,
                    "bootstrap_ci_upper": upper,
                    "n_bootstrap": N_BOOTSTRAP,
                }
            )

    return pd.DataFrame(rows)


# =============================================================================
# Paired stacking comparisons
# =============================================================================

def holm_adjust(p_values: pd.Series) -> pd.Series:
    """Apply Holm's step-down family-wise error correction."""
    result = pd.Series(
        np.nan,
        index=p_values.index,
        dtype=float,
    )

    valid = p_values.dropna()

    if valid.empty:
        return result

    ordered = valid.sort_values()
    m = len(ordered)

    adjusted_sorted = []
    running_max = 0.0

    for rank_index, (_, p_value) in enumerate(
        ordered.items(),
        start=1,
    ):
        adjusted = (m - rank_index + 1) * float(p_value)
        running_max = max(running_max, adjusted)
        adjusted_sorted.append(min(1.0, running_max))

    for index, adjusted in zip(
        ordered.index,
        adjusted_sorted,
    ):
        result.loc[index] = adjusted

    return result


def rank_biserial_from_differences(
    differences: np.ndarray,
) -> float:
    """Calculate matched-pairs rank-biserial correlation."""
    differences = np.asarray(differences, dtype=float)
    differences = differences[
        np.isfinite(differences)
        & ~np.isclose(differences, 0.0)
    ]

    if differences.size == 0:
        return 0.0

    ranks = rankdata(np.abs(differences))
    positive = ranks[differences > 0].sum()
    negative = ranks[differences < 0].sum()
    denominator = positive + negative

    if denominator == 0:
        return 0.0

    # Positive means the base-model error metric was typically larger than
    # the stacking metric, so stacking performed better.
    return float((positive - negative) / denominator)


def create_paired_stacking_comparisons(
    retrieval_metrics: pd.DataFrame,
    *,
    include_pass: bool,
) -> pd.DataFrame:
    """Compare stacking with each base method across matched retrievals."""
    comparison_metrics = [
        "rmse",
        "ubrmse",
        "mae",
        "absolute_bias",
    ]

    group_columns = ["holdout_mode"]

    if include_pass:
        group_columns.append("pass")

    rows = []
    seed_counter = 50_000

    for group_key, group in retrieval_metrics.groupby(
        group_columns,
        observed=True,
        sort=True,
    ):
        if not isinstance(group_key, tuple):
            group_key = (group_key,)

        group_values = dict(
            zip(
                group_columns,
                group_key,
            )
        )

        stacking = group[
            group["method"].eq("stacking")
        ].copy()

        if stacking.empty:
            continue

        base_methods = sorted(
            method
            for method in group["method"].dropna().unique()
            if method != "stacking"
        )

        for base_method in base_methods:
            base = group[
                group["method"].eq(base_method)
            ].copy()

            pair_columns = ["date", "pass"]

            for metric in comparison_metrics:
                paired = stacking[
                    pair_columns + [metric]
                ].merge(
                    base[pair_columns + [metric]],
                    on=pair_columns,
                    how="inner",
                    suffixes=("_stacking", "_base"),
                    validate="one_to_one",
                )

                stack_values = pd.to_numeric(
                    paired[f"{metric}_stacking"],
                    errors="coerce",
                )

                base_values = pd.to_numeric(
                    paired[f"{metric}_base"],
                    errors="coerce",
                )

                valid = (
                    np.isfinite(stack_values)
                    & np.isfinite(base_values)
                )

                stack_values = stack_values.loc[valid].to_numpy(dtype=float)
                base_values = base_values.loc[valid].to_numpy(dtype=float)

                # Positive difference means the base method had a larger
                # error metric and stacking performed better.
                differences = base_values - stack_values

                if differences.size == 0:
                    continue

                nonzero = differences[
                    ~np.isclose(differences, 0.0)
                ]

                if nonzero.size == 0:
                    statistic = 0.0
                    p_value = 1.0
                else:
                    test = wilcoxon(
                        nonzero,
                        alternative="two-sided",
                        zero_method="wilcox",
                        method="auto",
                    )
                    statistic = float(test.statistic)
                    p_value = float(test.pvalue)

                ci_lower, ci_upper = bootstrap_mean_ci(
                    differences,
                    seed=RANDOM_SEED + seed_counter,
                )
                seed_counter += 1

                row = {
                    **group_values,
                    "metric": metric,
                    "base_method": base_method,
                    "comparison": f"stacking_vs_{base_method}",
                    "n_paired_retrievals": int(differences.size),
                    "mean_stacking": float(np.mean(stack_values)),
                    "mean_base": float(np.mean(base_values)),
                    "mean_difference_base_minus_stacking": float(
                        np.mean(differences)
                    ),
                    "median_difference_base_minus_stacking": float(
                        np.median(differences)
                    ),
                    "bootstrap_ci_lower": ci_lower,
                    "bootstrap_ci_upper": ci_upper,
                    "stacking_win_percent": float(
                        100.0 * np.mean(differences > 0)
                    ),
                    "tie_percent": float(
                        100.0
                        * np.mean(np.isclose(differences, 0.0))
                    ),
                    "base_win_percent": float(
                        100.0 * np.mean(differences < 0)
                    ),
                    "wilcoxon_statistic": statistic,
                    "p_value": p_value,
                    "rank_biserial_correlation": (
                        rank_biserial_from_differences(
                            differences
                        )
                    ),
                    "ci_level": CONFIDENCE_LEVEL,
                    "n_bootstrap": N_BOOTSTRAP,
                }

                rows.append(row)

    result = pd.DataFrame(rows)

    if result.empty:
        return result

    correction_groups = [
        "holdout_mode",
        "metric",
    ]

    if include_pass:
        correction_groups.insert(1, "pass")

    result["p_value_holm"] = (
        result.groupby(
            correction_groups,
            observed=True,
            group_keys=False,
        )["p_value"]
        .apply(holm_adjust)
    )

    result["significant_holm_0_05"] = (
        result["p_value_holm"] < 0.05
    )

    sort_columns = [
        "holdout_mode",
    ]

    if include_pass:
        sort_columns.append("pass")

    sort_columns.extend(
        [
            "metric",
            "base_method",
        ]
    )

    return result.sort_values(sort_columns).reset_index(drop=True)


# =============================================================================
# Verification against saved aggregate metrics
# =============================================================================

def create_verification_table(
    generated_overall: pd.DataFrame,
) -> pd.DataFrame:
    """Verify regenerated aggregate metrics against the saved test table."""
    if not SAVED_AGGREGATE_METRICS_PATH.is_file():
        print(
            "[warning] Saved aggregate metric table not found; "
            "verification was skipped."
        )
        return pd.DataFrame()

    saved = pd.read_csv(
        SAVED_AGGREGATE_METRICS_PATH,
        low_memory=False,
    )

    saved["method"] = saved["method"].map(
        normalize_method_name
    )

    generated = generated_overall.copy()
    generated["method"] = generated["method"].map(
        normalize_method_name
    )

    metrics = [
        "rmse",
        "mae",
        "bias",
        "r2",
        "n",
    ]

    verification = saved[
        [
            "holdout_mode",
            "method",
            *metrics,
        ]
    ].merge(
        generated[
            [
                "holdout_mode",
                "method",
                *metrics,
            ]
        ],
        on=["holdout_mode", "method"],
        how="outer",
        suffixes=("_saved", "_generated"),
        indicator=True,
    )

    for metric in metrics:
        saved_column = f"{metric}_saved"
        generated_column = f"{metric}_generated"

        verification[f"{metric}_difference"] = (
            pd.to_numeric(
                verification[generated_column],
                errors="coerce",
            )
            - pd.to_numeric(
                verification[saved_column],
                errors="coerce",
            )
        )

    numeric_metric_differences = [
        "rmse_difference",
        "mae_difference",
        "bias_difference",
        "r2_difference",
    ]

    verification["metrics_match"] = (
        verification["_merge"].eq("both")
        & verification[numeric_metric_differences]
        .abs()
        .le(VERIFICATION_TOLERANCE)
        .all(axis=1)
        & verification["n_difference"].fillna(np.inf).eq(0)
    )

    return verification.sort_values(
        ["holdout_mode", "method"]
    ).reset_index(drop=True)


# =============================================================================
# Output helpers
# =============================================================================

DISPLAY_METRIC_COLUMNS = [
    "n",
    "rmse",
    "ubrmse",
    "mae",
    "bias",
    "absolute_bias",
    "r2",
]


def save_csv(
    frame: pd.DataFrame,
    filename: str,
) -> Path:
    """Save a DataFrame and print its output path."""
    path = OUT_DIR / filename
    frame.to_csv(path, index=False)
    print(f"[saved] {path}")
    return path


def write_report(
    retrieval_metrics: pd.DataFrame,
    generated_overall: pd.DataFrame,
    verification: pd.DataFrame,
) -> Path:
    """Write a concise text report describing the generated outputs."""
    lines = [
        "Independent 2025 retrieval-level statistical analysis",
        "=" * 64,
        f"Project seed: {RANDOM_SEED}",
        f"Bootstrap samples: {N_BOOTSTRAP:,}",
        f"Confidence level: {CONFIDENCE_LEVEL:.0%}",
        "",
        f"Retrieval-level metric rows: {len(retrieval_metrics):,}",
        (
            "Unique date-pass-holdout groups: "
            f"{retrieval_metrics[['date', 'pass', 'holdout_mode']].drop_duplicates().shape[0]:,}"
        ),
        (
            "Methods: "
            + ", ".join(
                sorted(retrieval_metrics["method"].unique())
            )
        ),
        "",
        "Generated overall common-support metrics:",
        generated_overall[
            [
                "holdout_mode",
                "method",
                *DISPLAY_METRIC_COLUMNS,
            ]
        ].to_string(index=False),
        "",
    ]

    if not verification.empty:
        all_match = bool(
            verification["metrics_match"].all()
        )

        lines.extend(
            [
                "Aggregate verification:",
                (
                    "PASS: all regenerated metrics match saved metrics."
                    if all_match
                    else (
                        "FAIL: at least one regenerated metric does not "
                        "match the saved metrics."
                    )
                ),
                "",
                verification[
                    [
                        "holdout_mode",
                        "method",
                        "metrics_match",
                    ]
                ].to_string(index=False),
                "",
            ]
        )

    lines.extend(
        [
            "Important interpretation:",
            (
                "The Wilcoxon tests use the date-pass retrieval as the "
                "statistical unit rather than treating individual pixels "
                "as independent observations."
            ),
            (
                "A positive base-minus-stacking difference means stacking "
                "had the lower error metric."
            ),
        ]
    )

    path = OUT_DIR / "statistical_analysis_report.txt"
    path.write_text(
        "\n".join(lines),
        encoding="utf-8",
    )

    print(f"[saved] {path}")
    return path


# =============================================================================
# Main
# =============================================================================

def main() -> None:
    """Create all retrieval-level and inferential statistical outputs."""
    print("Independent 2025 statistical analysis")
    print("=" * 64)
    print(f"Project root: {PROJECT_ROOT}")
    print(f"Test root:    {TEST_ROOT}")
    print(f"Output:       {OUT_DIR}")

    for path in (
        STACKING_PATH,
        INTERPOLATION_PATH,
        ML_PATH,
    ):
        if not path.is_file():
            raise FileNotFoundError(
                f"Required prediction file not found: {path}"
            )

    accumulator: Accumulator = defaultdict(
        empty_stats
    )

    process_source_file(
        STACKING_PATH,
        accumulator,
        source_type="stacking",
    )

    process_source_file(
        INTERPOLATION_PATH,
        accumulator,
        source_type="interpolation",
    )

    process_source_file(
        ML_PATH,
        accumulator,
        source_type="ml",
    )

    sufficient_stats = accumulator_to_frame(
        accumulator
    )

    retrieval_metrics_full = add_metrics(
        sufficient_stats
    )

    retrieval_metrics = retrieval_metrics_full[
        [
            "date",
            "pass",
            "holdout_mode",
            "method",
            *DISPLAY_METRIC_COLUMNS,
        ]
    ].copy()

    save_csv(
        sufficient_stats,
        "test_sufficient_statistics_by_date_pass_all_methods.csv",
    )

    save_csv(
        retrieval_metrics,
        "test_metrics_by_date_pass_all_methods.csv",
    )

    generated_overall = pool_sufficient_statistics(
        sufficient_stats,
        [
            "holdout_mode",
            "method",
        ],
    )

    save_csv(
        generated_overall[
            [
                "holdout_mode",
                "method",
                *DISPLAY_METRIC_COLUMNS,
            ]
        ],
        "test_metrics_overall_all_methods.csv",
    )

    by_pass = pool_sufficient_statistics(
        sufficient_stats,
        [
            "holdout_mode",
            "pass",
            "method",
        ],
    )

    save_csv(
        by_pass[
            [
                "holdout_mode",
                "pass",
                "method",
                *DISPLAY_METRIC_COLUMNS,
            ]
        ],
        "test_metrics_by_pass_all_methods.csv",
    )

    seasonal_stats = add_season(
        sufficient_stats
    )

    by_season = pool_sufficient_statistics(
        seasonal_stats,
        [
            "holdout_mode",
            "season",
            "method",
        ],
    )

    season_order = pd.CategoricalDtype(
        categories=["DJF", "MAM", "JJA", "SON"],
        ordered=True,
    )
    by_season["season"] = by_season["season"].astype(
        season_order
    )
    by_season = by_season.sort_values(
        ["holdout_mode", "season", "method"]
    )

    save_csv(
        by_season[
            [
                "holdout_mode",
                "season",
                "method",
                *DISPLAY_METRIC_COLUMNS,
            ]
        ],
        "test_metrics_by_season_all_methods.csv",
    )

    confidence_intervals = (
        create_retrieval_metric_confidence_intervals(
            retrieval_metrics
        )
    )

    save_csv(
        confidence_intervals,
        "retrieval_metric_confidence_intervals.csv",
    )

    paired_comparisons = (
        create_paired_stacking_comparisons(
            retrieval_metrics,
            include_pass=False,
        )
    )

    save_csv(
        paired_comparisons,
        "paired_stacking_comparisons.csv",
    )

    paired_comparisons_by_pass = (
        create_paired_stacking_comparisons(
            retrieval_metrics,
            include_pass=True,
        )
    )

    save_csv(
        paired_comparisons_by_pass,
        "paired_stacking_comparisons_by_pass.csv",
    )

    verification = create_verification_table(
        generated_overall
    )

    if not verification.empty:
        save_csv(
            verification,
            "aggregate_metric_verification.csv",
        )

    write_report(
        retrieval_metrics,
        generated_overall[
            [
                "holdout_mode",
                "method",
                *DISPLAY_METRIC_COLUMNS,
            ]
        ],
        verification,
    )

    if (
        not verification.empty
        and not verification["metrics_match"].all()
    ):
        raise RuntimeError(
            "The regenerated aggregate metrics did not match the saved "
            "stacking_selected_test_metrics.csv table. Review "
            "aggregate_metric_verification.csv before using the statistical "
            "outputs."
        )

    print("\nAll statistical-analysis outputs were created successfully.")
    print(f"Output folder:\n{OUT_DIR}")


if __name__ == "__main__":
    main()
