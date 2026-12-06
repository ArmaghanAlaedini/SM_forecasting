#!/usr/bin/env python3
"""Diagnose extreme operational SM gap-fill predictions on the HPC.

This script does not change any data. It:

1. Finds the most extreme filled rows for selected retrievals.
2. Scans the current operational interpolation and ML prediction files once.
3. Extracts all base-model predictions for those exact pixels.
4. Summarizes prediction ranges for the selected date-pass retrievals.
5. Flags whether the extreme stack outputs were accompanied by extreme base
   predictions.

Recommended location:
    src/code/smap_gap_filling/14_diagnose_operational_extremes.py

Run:
    python src/code/smap_gap_filling/14_diagnose_operational_extremes.py
"""

from __future__ import annotations

from collections import defaultdict
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd


# =============================================================================
# Paths and controls
# =============================================================================

PROJECT_ROOT = Path(__file__).resolve().parents[3]

PROCESSED_ROOT = (
    PROJECT_ROOT
    / "src"
    / "data"
    / "processed"
    / "smap_gap_filling"
)

FINAL_DIR = PROCESSED_ROOT / "08_gapfilled_final"
PREDICTION_DIR = PROCESSED_ROOT / "07_gapfill_predictions"

OUT_DIR = (
    PROCESSED_ROOT
    / "10_diagnostics"
    / "operational_extremes"
)
OUT_DIR.mkdir(parents=True, exist_ok=True)

TARGET_RETRIEVALS = [
    ("2020-07-06", "am"),
    ("2024-03-09", "am"),
]

CHUNK_SIZE = 1_000_000
N_LOWEST_PER_RETRIEVAL = 20
N_HIGHEST_PER_RETRIEVAL = 20

AUDIT_MIN = 0.0
AUDIT_MAX = 0.7


# =============================================================================
# Column helpers
# =============================================================================

DATE_CANDIDATES = ("date", "retrieval_date")
PASS_CANDIDATES = ("pass", "smap_pass")
KEY_CANDIDATES = (
    "smap_pixel_key",
    "pixel_id",
    "grid_id",
    "cell_id",
)
OBSERVED_CANDIDATES = (
    "soil_moisture",
    "smap",
    "observed",
)
FINAL_VALUE_CANDIDATES = (
    "soil_moisture_filled",
    "sm_filled",
    "filled_sm",
)
PREDICTION_CANDIDATES = (
    "prediction",
    "pred",
    "y_pred",
)
METHOD_CANDIDATES = (
    "method",
    "model",
)


def find_first(
    columns: Iterable[str],
    candidates: Iterable[str],
) -> str | None:
    column_set = set(columns)
    return next(
        (candidate for candidate in candidates if candidate in column_set),
        None,
    )


def normalize_method(value: object) -> str:
    name = str(value).strip().lower()
    name = name.replace(" ", "_").replace("-", "_")

    aliases = {
        "histogram_gradient_boosting": "hist_gbdt",
        "hist_gradient_boosting": "hist_gbdt",
        "histgradientboosting": "hist_gbdt",
        "randomforest": "random_forest",
        "same_day_nearest_neighbor": "nearest_neighbor_same_day",
        "nearest_neighbor": "nearest_neighbor_same_day",
        "ordinary_kriging": "centroid_ordinary_kriging",
    }

    return aliases.get(name, name)


def normalize_dates(series: pd.Series) -> pd.Series:
    parsed = pd.to_datetime(
        series,
        errors="coerce",
    )
    return parsed.dt.strftime("%Y-%m-%d")


def write_csv(frame: pd.DataFrame, filename: str) -> Path:
    path = OUT_DIR / filename
    frame.to_csv(path, index=False)
    print(f"[saved] {path}")
    return path


# =============================================================================
# Final-file inspection
# =============================================================================

def find_final_file(date: str, pass_name: str) -> Path:
    compact = date.replace("-", "")

    patterns = [
        f"**/smap_iem_{pass_name}_gapfilled_{compact}.csv",
        f"**/*{pass_name}*gapfilled*{compact}*.csv",
    ]

    matches: list[Path] = []

    for pattern in patterns:
        matches.extend(FINAL_DIR.glob(pattern))

    matches = sorted(set(matches))

    if not matches:
        raise FileNotFoundError(
            f"No current final file found for {date} {pass_name.upper()} "
            f"under {FINAL_DIR}"
        )

    return matches[0]


def collect_extreme_final_rows() -> tuple[pd.DataFrame, str]:
    frames = []
    detected_key_column: str | None = None

    for date, pass_name in TARGET_RETRIEVALS:
        path = find_final_file(date, pass_name)
        frame = pd.read_csv(path, low_memory=False)

        key_column = find_first(frame.columns, KEY_CANDIDATES)
        observed_column = find_first(
            frame.columns,
            OBSERVED_CANDIDATES,
        )
        final_column = find_first(
            frame.columns,
            FINAL_VALUE_CANDIDATES,
        )

        if key_column is None:
            raise ValueError(
                f"Could not find a pixel-key column in {path}.\n"
                f"Columns: {frame.columns.tolist()}"
            )

        if final_column is None:
            raise ValueError(
                f"Could not find the filled-value column in {path}.\n"
                f"Columns: {frame.columns.tolist()}"
            )

        detected_key_column = key_column

        final_values = pd.to_numeric(
            frame[final_column],
            errors="coerce",
        )

        if observed_column is not None:
            observed_values = pd.to_numeric(
                frame[observed_column],
                errors="coerce",
            )
            candidate_mask = observed_values.isna()
        elif "fill_status" in frame.columns:
            candidate_mask = (
                frame["fill_status"]
                .astype(str)
                .str.lower()
                .ne("observed")
            )
        else:
            candidate_mask = pd.Series(True, index=frame.index)

        if "fill_method" in frame.columns:
            candidate_mask &= (
                frame["fill_method"]
                .astype(str)
                .str.lower()
                .eq("stacking")
            )

        candidates = frame.loc[candidate_mask].copy()
        candidates["_final_numeric"] = final_values.loc[
            candidate_mask
        ]

        low = candidates.nsmallest(
            min(N_LOWEST_PER_RETRIEVAL, len(candidates)),
            "_final_numeric",
        )

        high = candidates.nlargest(
            min(N_HIGHEST_PER_RETRIEVAL, len(candidates)),
            "_final_numeric",
        )

        extreme = pd.concat(
            [low, high],
            ignore_index=True,
        ).drop_duplicates(subset=[key_column])

        keep_columns = [
            column
            for column in [
                key_column,
                observed_column,
                final_column,
                "fill_status",
                "fill_method",
                "stacking_eligible",
                *[
                    column
                    for column in frame.columns
                    if column.endswith("_pta")
                ],
            ]
            if column is not None and column in extreme.columns
        ]

        extreme = extreme[keep_columns].copy()
        extreme.insert(0, "source_file", str(path))
        extreme.insert(1, "date", date)
        extreme.insert(2, "pass", pass_name)

        frames.append(extreme)

        print(
            f"Selected {len(extreme):,} extreme final rows from "
            f"{date} {pass_name.upper()}: {path}"
        )

    if not frames or detected_key_column is None:
        raise RuntimeError("No extreme final rows were collected.")

    result = pd.concat(
        frames,
        ignore_index=True,
        sort=False,
    )

    return result, detected_key_column


# =============================================================================
# Prediction-file inspection
# =============================================================================

def find_operational_prediction_files() -> list[Path]:
    expected = [
        (
            PREDICTION_DIR
            / "interpolation"
            / "interpolation_gapfill_predictions.csv"
        ),
        (
            PREDICTION_DIR
            / "ml"
            / "ml_gapfill_predictions.csv"
        ),
    ]

    missing = [
        path for path in expected
        if not path.is_file()
    ]

    if missing:
        raise FileNotFoundError(
            "The following operational prediction files are missing:\n"
            + "\n".join(str(path) for path in missing)
        )

    return expected


def inspect_prediction_schema(path: Path) -> dict[str, str]:
    columns = pd.read_csv(
        path,
        nrows=0,
    ).columns.tolist()

    date_column = find_first(columns, DATE_CANDIDATES)
    pass_column = find_first(columns, PASS_CANDIDATES)
    key_column = find_first(columns, KEY_CANDIDATES)
    prediction_column = find_first(
        columns,
        PREDICTION_CANDIDATES,
    )
    method_column = find_first(columns, METHOD_CANDIDATES)

    required = {
        "date": date_column,
        "pass": pass_column,
        "key": key_column,
        "prediction": prediction_column,
        "method": method_column,
    }

    missing = [
        name for name, column in required.items()
        if column is None
    ]

    if missing:
        raise ValueError(
            f"Could not identify {missing} columns in {path}.\n"
            f"Columns: {columns}"
        )

    return {
        name: str(column)
        for name, column in required.items()
    }


class StreamingStats:
    def __init__(self) -> None:
        self.n = 0
        self.n_finite = 0
        self.minimum = np.inf
        self.maximum = -np.inf
        self.total = 0.0
        self.total_squared = 0.0
        self.n_below_zero = 0
        self.n_above_point_seven = 0

    def update(self, values: pd.Series) -> None:
        numeric = pd.to_numeric(
            values,
            errors="coerce",
        ).to_numpy(dtype=float)

        self.n += len(numeric)
        finite = numeric[np.isfinite(numeric)]
        self.n_finite += len(finite)

        if finite.size == 0:
            return

        self.minimum = min(self.minimum, float(finite.min()))
        self.maximum = max(self.maximum, float(finite.max()))
        self.total += float(finite.sum())
        self.total_squared += float(np.square(finite).sum())
        self.n_below_zero += int(np.sum(finite < AUDIT_MIN))
        self.n_above_point_seven += int(
            np.sum(finite > AUDIT_MAX)
        )

    def as_dict(self) -> dict[str, float | int]:
        if self.n_finite:
            mean = self.total / self.n_finite
            variance = max(
                0.0,
                self.total_squared / self.n_finite
                - mean**2,
            )
            std = np.sqrt(variance)
            minimum = self.minimum
            maximum = self.maximum
        else:
            mean = np.nan
            std = np.nan
            minimum = np.nan
            maximum = np.nan

        return {
            "n_rows": self.n,
            "n_finite": self.n_finite,
            "minimum": minimum,
            "maximum": maximum,
            "mean": mean,
            "standard_deviation": std,
            "n_below_0": self.n_below_zero,
            "n_above_0_7": self.n_above_point_seven,
        }


def scan_operational_predictions(
    prediction_files: list[Path],
    extreme_rows: pd.DataFrame,
    final_key_column: str,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    target_set = {
        (date, pass_name)
        for date, pass_name in TARGET_RETRIEVALS
    }

    keys_by_retrieval = {
        (date, pass_name): set(
            extreme_rows.loc[
                extreme_rows["date"].eq(date)
                & extreme_rows["pass"].eq(pass_name),
                final_key_column,
            ].astype(str)
        )
        for date, pass_name in TARGET_RETRIEVALS
    }

    summaries: dict[
        tuple[str, str, str, str],
        StreamingStats,
    ] = defaultdict(StreamingStats)

    matched_frames: list[pd.DataFrame] = []

    for path in prediction_files:
        schema = inspect_prediction_schema(path)

        usecols = [
            schema["date"],
            schema["pass"],
            schema["key"],
            schema["prediction"],
            schema["method"],
        ]

        print(f"\nScanning {path}")
        print(f"Using columns: {usecols}")

        for chunk_number, chunk in enumerate(
            pd.read_csv(
                path,
                usecols=usecols,
                chunksize=CHUNK_SIZE,
                low_memory=False,
            ),
            start=1,
        ):
            normalized_date = normalize_dates(
                chunk[schema["date"]]
            )
            normalized_pass = (
                chunk[schema["pass"]]
                .astype(str)
                .str.strip()
                .str.lower()
            )

            selected = pd.Series(False, index=chunk.index)

            for date, pass_name in target_set:
                selected |= (
                    normalized_date.eq(date)
                    & normalized_pass.eq(pass_name)
                )

            if not selected.any():
                if chunk_number % 25 == 0:
                    print(
                        f"  scanned approximately "
                        f"{chunk_number * CHUNK_SIZE:,} rows"
                    )
                continue

            target_chunk = chunk.loc[selected].copy()
            target_chunk["_date"] = normalized_date.loc[selected]
            target_chunk["_pass"] = normalized_pass.loc[selected]
            target_chunk["_method"] = (
                target_chunk[schema["method"]]
                .map(normalize_method)
            )
            target_chunk["_key_string"] = (
                target_chunk[schema["key"]]
                .astype(str)
            )

            for (
                date,
                pass_name,
                method,
            ), group in target_chunk.groupby(
                ["_date", "_pass", "_method"],
                observed=True,
                sort=False,
            ):
                source = str(path.relative_to(PROCESSED_ROOT))
                key = (
                    source,
                    date,
                    pass_name,
                    method,
                )
                summaries[key].update(
                    group[schema["prediction"]]
                )

            match_mask = pd.Series(
                False,
                index=target_chunk.index,
            )

            for date, pass_name in target_set:
                keys = keys_by_retrieval[
                    (date, pass_name)
                ]

                match_mask |= (
                    target_chunk["_date"].eq(date)
                    & target_chunk["_pass"].eq(pass_name)
                    & target_chunk["_key_string"].isin(keys)
                )

            if match_mask.any():
                matched = target_chunk.loc[
                    match_mask,
                    [
                        "_date",
                        "_pass",
                        "_key_string",
                        "_method",
                        schema["prediction"],
                    ],
                ].copy()

                matched.columns = [
                    "date",
                    "pass",
                    final_key_column,
                    "method",
                    "base_prediction",
                ]

                matched.insert(
                    0,
                    "prediction_source_file",
                    str(path),
                )

                matched_frames.append(matched)

            if chunk_number % 25 == 0:
                print(
                    f"  scanned approximately "
                    f"{chunk_number * CHUNK_SIZE:,} rows"
                )

    summary_rows = []

    for (
        source,
        date,
        pass_name,
        method,
    ), stats in sorted(summaries.items()):
        summary_rows.append(
            {
                "source_file": source,
                "date": date,
                "pass": pass_name,
                "method": method,
                **stats.as_dict(),
            }
        )

    summary = pd.DataFrame(summary_rows)

    if matched_frames:
        matched_predictions = pd.concat(
            matched_frames,
            ignore_index=True,
            sort=False,
        )
    else:
        matched_predictions = pd.DataFrame()

    return summary, matched_predictions


# =============================================================================
# Pixel-level diagnosis
# =============================================================================

def create_pixel_diagnosis(
    extreme_rows: pd.DataFrame,
    matched_predictions: pd.DataFrame,
    key_column: str,
) -> pd.DataFrame:
    if matched_predictions.empty:
        result = extreme_rows.copy()
        result["diagnosis"] = (
            "No matching base predictions were found."
        )
        return result

    pivot = matched_predictions.pivot_table(
        index=["date", "pass", key_column],
        columns="method",
        values="base_prediction",
        aggfunc="first",
    ).reset_index()

    pivot.columns.name = None

    result = extreme_rows.merge(
        pivot,
        on=["date", "pass", key_column],
        how="left",
        validate="one_to_one",
    )

    base_method_columns = [
        column
        for column in [
            "centroid_ordinary_kriging",
            "regression_kriging",
            "nearest_neighbor_same_day",
            "xgboost",
            "hist_gbdt",
            "random_forest",
        ]
        if column in result.columns
    ]

    if base_method_columns:
        numeric_base = result[
            base_method_columns
        ].apply(
            pd.to_numeric,
            errors="coerce",
        )

        result["base_prediction_minimum"] = (
            numeric_base.min(axis=1)
        )
        result["base_prediction_maximum"] = (
            numeric_base.max(axis=1)
        )

        result["any_base_prediction_outside_0_to_0_7"] = (
            numeric_base.lt(AUDIT_MIN).any(axis=1)
            | numeric_base.gt(AUDIT_MAX).any(axis=1)
        )

        result["number_of_base_predictions_found"] = (
            numeric_base.notna().sum(axis=1)
        )

        result["diagnosis"] = np.where(
            result[
                "any_base_prediction_outside_0_to_0_7"
            ],
            (
                "At least one operational base prediction is outside "
                "[0, 0.7]; investigate that base method first."
            ),
            (
                "All matched base predictions are within [0, 0.7]; "
                "investigate meta-feature scaling, feature order, and "
                "the loaded ridge pipeline."
            ),
        )
    else:
        result["diagnosis"] = (
            "Base-method columns could not be reconstructed."
        )

    return result


# =============================================================================
# Report
# =============================================================================

def write_report(
    summary: pd.DataFrame,
    diagnosis: pd.DataFrame,
) -> Path:
    lines = [
        "Operational extreme-prediction diagnosis",
        "=" * 68,
        f"Project root: {PROJECT_ROOT}",
        f"Prediction directory: {PREDICTION_DIR}",
        "",
        "Target retrieval prediction ranges:",
        (
            summary.to_string(index=False)
            if not summary.empty
            else "No summary rows were generated."
        ),
        "",
        "Pixel-level diagnosis counts:",
        (
            diagnosis["diagnosis"]
            .value_counts(dropna=False)
            .to_string()
            if "diagnosis" in diagnosis.columns
            else "No diagnosis column was generated."
        ),
        "",
        "This script did not modify any model or data file.",
    ]

    path = OUT_DIR / "operational_extreme_diagnosis_report.txt"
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
    print("Operational extreme-prediction diagnosis")
    print("=" * 68)
    print(f"Project root: {PROJECT_ROOT}")
    print(f"Output:       {OUT_DIR}")

    extreme_rows, key_column = collect_extreme_final_rows()

    write_csv(
        extreme_rows,
        "extreme_final_rows_selected.csv",
    )

    prediction_files = find_operational_prediction_files()

    summary, matched_predictions = (
        scan_operational_predictions(
            prediction_files,
            extreme_rows,
            key_column,
        )
    )

    write_csv(
        summary,
        "target_retrieval_base_prediction_ranges.csv",
    )

    write_csv(
        matched_predictions,
        "base_predictions_for_extreme_pixels_long.csv",
    )

    diagnosis = create_pixel_diagnosis(
        extreme_rows,
        matched_predictions,
        key_column,
    )

    write_csv(
        diagnosis,
        "extreme_pixel_diagnosis.csv",
    )

    write_report(
        summary,
        diagnosis,
    )

    print("\nDiagnosis completed. No source file was modified.")


if __name__ == "__main__":
    main()
