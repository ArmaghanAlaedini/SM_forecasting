#!/usr/bin/env python3
"""Audit SMAP, IEM, base-prediction, and final filled-value ranges.

This script does NOT modify any data and does NOT clip any values. Its purpose
is diagnosis:

1. Verify the empirical range of originally observed SMAP retrievals.
2. Summarize the range and missingness of the 20 IEM pixel-support predictors.
3. Summarize prediction ranges in the 2025 test and operational gap-fill files.
4. Identify final filled values outside the configured range and preserve the
   associated IEM predictors and fill method for investigation.

Recommended location:
    src/code/smap_gap_filling/13_audit_smap_iem_prediction_ranges.py

Run:
    python src/code/smap_gap_filling/13_audit_smap_iem_prediction_ranges.py
"""

from __future__ import annotations

from dataclasses import dataclass
import importlib.util
import re
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd


# =============================================================================
# Project paths
# =============================================================================

PROJECT_ROOT = Path(__file__).resolve().parents[3]

CODE_DIR = (
    PROJECT_ROOT
    / "src"
    / "code"
    / "smap_gap_filling"
)

PROCESSED_ROOT = (
    PROJECT_ROOT
    / "src"
    / "data"
    / "processed"
    / "smap_gap_filling"
)

FINAL_DIR = PROCESSED_ROOT / "08_gapfilled_final"

TEST_DIR = PROCESSED_ROOT / "06_selected_methods_test"

OPERATIONAL_PREDICTION_DIR = (
    PROCESSED_ROOT
    / "07_gapfill_predictions"
)

OUT_DIR = (
    PROCESSED_ROOT
    / "10_diagnostics"
    / "range_audit"
)

OUT_DIR.mkdir(parents=True, exist_ok=True)


# =============================================================================
# Controls
# =============================================================================

# These are AUDIT thresholds only. The script does not change values.
AUDIT_MIN = 0.0
AUDIT_MAX = 0.7

CHUNK_SIZE = 250_000
RANDOM_SEED = 1234

# Number of rows sampled from each complete daily file for approximate
# IEM quantiles. Minima, maxima, means, and missingness are still calculated
# from every available row.
IEM_SAMPLE_ROWS_PER_FILE = 30

# Number of most-extreme prediction rows retained from each source/method.
N_EXTREME_ROWS = 20


# =============================================================================
# Configuration loading and column detection
# =============================================================================

def load_python_module(path: Path, module_name: str):
    """Load a Python file without requiring it to be on PYTHONPATH."""
    if not path.is_file():
        return None

    spec = importlib.util.spec_from_file_location(module_name, path)

    if spec is None or spec.loader is None:
        return None

    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


cfg = load_python_module(
    CODE_DIR / "00_config.py",
    "range_audit_config",
)

settings = load_python_module(
    CODE_DIR / "11_gapfilling_setting.py",
    "range_audit_settings",
)


def configured_value(name: str, default):
    """Read a value from settings first, then config, then use a default."""
    if settings is not None and hasattr(settings, name):
        return getattr(settings, name)

    if cfg is not None and hasattr(cfg, name):
        return getattr(cfg, name)

    return default


TARGET_COLUMN = configured_value("TARGET", "smap")
PIXEL_KEY_COLUMN = configured_value("KEY", "smap_pixel_key")

FINAL_VALUE_CANDIDATES = (
    "soil_moisture_filled",
    "sm_filled",
    "filled_sm",
)

TARGET_CANDIDATES = (
    str(TARGET_COLUMN),
    "smap",
    "soil_moisture",
    "sm",
    "observed",
)

PIXEL_KEY_CANDIDATES = (
    str(PIXEL_KEY_COLUMN),
    "smap_pixel_key",
    "pixel_id",
    "grid_id",
    "cell_id",
)

METHOD_CANDIDATES = (
    "method",
    "model",
    "fill_method",
)

PREDICTION_CANDIDATES = (
    "prediction",
    "pred",
    "y_pred",
    "stacking_prediction",
)

DATE_PATTERN = re.compile(r"_(\d{8})\.csv$", re.IGNORECASE)
PASS_PATTERN = re.compile(r"_(am|pm)_", re.IGNORECASE)


# =============================================================================
# Feature manifest
# =============================================================================

def find_feature_manifest() -> Path | None:
    """Find the selected 2025 ML feature manifest."""
    candidates = sorted(
        TEST_DIR.rglob("ml_selected_test_feature_manifest.csv")
    )

    return candidates[0] if candidates else None


FEATURE_MANIFEST_PATH = find_feature_manifest()

if FEATURE_MANIFEST_PATH is not None:
    manifest = pd.read_csv(FEATURE_MANIFEST_PATH)

    if "feature" not in manifest.columns:
        raise ValueError(
            f"Feature manifest lacks a 'feature' column: "
            f"{FEATURE_MANIFEST_PATH}"
        )

    selected_features = (
        manifest["feature"]
        .dropna()
        .astype(str)
        .tolist()
    )
else:
    selected_features = []

IEM_FEATURES = [
    feature
    for feature in selected_features
    if feature.endswith("_pta")
]


# =============================================================================
# Generic helpers
# =============================================================================

def find_first(
    columns: Iterable[str],
    candidates: Iterable[str],
) -> str | None:
    """Return the first candidate present in columns."""
    column_set = set(columns)
    return next(
        (candidate for candidate in candidates if candidate in column_set),
        None,
    )


def parse_date_pass(path: Path) -> tuple[str | None, int | None, str | None]:
    """Extract date, year, and pass from a daily file name."""
    date_match = DATE_PATTERN.search(path.name)
    pass_match = PASS_PATTERN.search(path.name)

    date = None
    year = None
    pass_name = None

    if date_match:
        raw = date_match.group(1)
        date = pd.to_datetime(raw, format="%Y%m%d").strftime("%Y-%m-%d")
        year = int(raw[:4])

    if pass_match:
        pass_name = pass_match.group(1).lower()

    return date, year, pass_name


def discover_complete_files() -> list[Path]:
    """Find one copy of each original complete daily SMAP-IEM file."""
    candidates = [
        path
        for path in PROCESSED_ROOT.rglob(
            "smap_iem_*_complete_*.csv"
        )
        if FINAL_DIR not in path.parents
        and "visualization" not in str(path).lower()
    ]

    # If duplicate copies exist, keep the shortest path for each relative
    # AM/PM filename. This avoids scanning replicated outputs twice.
    by_name: dict[tuple[str, str], Path] = {}

    for path in candidates:
        _, _, pass_name = parse_date_pass(path)
        key = (pass_name or "", path.name)

        previous = by_name.get(key)

        if previous is None or len(path.parts) < len(previous.parts):
            by_name[key] = path

    return sorted(by_name.values())


def discover_final_files() -> list[Path]:
    """Find final gap-filled daily files."""
    if not FINAL_DIR.is_dir():
        return []

    return sorted(
        FINAL_DIR.rglob("smap_iem_*_gapfilled_*.csv")
    )


def discover_prediction_files() -> list[Path]:
    """Find test and operational prediction tables."""
    results: list[Path] = []

    for root in (
        TEST_DIR,
        OPERATIONAL_PREDICTION_DIR,
    ):
        if not root.is_dir():
            continue

        for path in root.rglob("*.csv"):
            lower = path.name.lower()

            if (
                "prediction" in lower
                and "metric" not in lower
                and "coverage" not in lower
            ):
                results.append(path)

    return sorted(set(results))


@dataclass
class NumericStats:
    """Streaming numeric summary."""

    n_total: int = 0
    n_finite: int = 0
    n_missing_or_nonfinite: int = 0
    value_sum: float = 0.0
    value_sum_squared: float = 0.0
    minimum: float = np.inf
    maximum: float = -np.inf
    n_below_audit_min: int = 0
    n_above_audit_max: int = 0

    def update(self, values: pd.Series | np.ndarray) -> None:
        numeric = pd.to_numeric(
            pd.Series(values),
            errors="coerce",
        ).to_numpy(dtype=float)

        self.n_total += int(numeric.size)

        finite = numeric[np.isfinite(numeric)]

        self.n_finite += int(finite.size)
        self.n_missing_or_nonfinite += int(
            numeric.size - finite.size
        )

        if finite.size == 0:
            return

        self.value_sum += float(finite.sum())
        self.value_sum_squared += float(np.square(finite).sum())
        self.minimum = min(self.minimum, float(finite.min()))
        self.maximum = max(self.maximum, float(finite.max()))
        self.n_below_audit_min += int(
            np.sum(finite < AUDIT_MIN)
        )
        self.n_above_audit_max += int(
            np.sum(finite > AUDIT_MAX)
        )

    def as_dict(self) -> dict[str, float | int]:
        if self.n_finite == 0:
            mean = np.nan
            standard_deviation = np.nan
            minimum = np.nan
            maximum = np.nan
        else:
            mean = self.value_sum / self.n_finite
            variance = max(
                0.0,
                self.value_sum_squared / self.n_finite
                - mean**2,
            )
            standard_deviation = float(np.sqrt(variance))
            minimum = self.minimum
            maximum = self.maximum

        return {
            "n_total": self.n_total,
            "n_finite": self.n_finite,
            "n_missing_or_nonfinite": self.n_missing_or_nonfinite,
            "missing_percent": (
                100.0
                * self.n_missing_or_nonfinite
                / self.n_total
                if self.n_total
                else np.nan
            ),
            "minimum": minimum,
            "maximum": maximum,
            "mean": mean,
            "standard_deviation": standard_deviation,
            "n_below_audit_min": self.n_below_audit_min,
            "n_above_audit_max": self.n_above_audit_max,
        }


def write_csv(frame: pd.DataFrame, filename: str) -> Path:
    path = OUT_DIR / filename
    frame.to_csv(path, index=False)
    print(f"[saved] {path}")
    return path


# =============================================================================
# Original SMAP and IEM audit
# =============================================================================

def audit_complete_files(
    complete_files: list[Path],
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Audit original observed SMAP and IEM feature ranges."""
    if not complete_files:
        print("[warning] No complete daily SMAP-IEM files were found.")
        return pd.DataFrame(), pd.DataFrame(), pd.DataFrame()

    print(f"\nAuditing {len(complete_files):,} complete daily files...")

    overall_target = NumericStats()
    target_by_year_pass: dict[
        tuple[int | None, str | None],
        NumericStats,
    ] = {}

    iem_stats = {
        feature: NumericStats()
        for feature in IEM_FEATURES
    }

    sampled_iem_rows: list[pd.DataFrame] = []

    detected_target_column: str | None = None

    for file_index, path in enumerate(complete_files):
        header = pd.read_csv(path, nrows=0).columns.tolist()

        target_column = find_first(
            header,
            TARGET_CANDIDATES,
        )

        if target_column is None:
            print(
                f"[warning] No target column found; skipped: {path}"
            )
            continue

        detected_target_column = target_column

        available_iem = [
            feature for feature in IEM_FEATURES
            if feature in header
        ]

        usecols = [
            target_column,
            *available_iem,
        ]

        frame = pd.read_csv(
            path,
            usecols=usecols,
            low_memory=False,
        )

        date, year, pass_name = parse_date_pass(path)

        overall_target.update(frame[target_column])

        group_stats = target_by_year_pass.setdefault(
            (year, pass_name),
            NumericStats(),
        )
        group_stats.update(frame[target_column])

        for feature in available_iem:
            iem_stats[feature].update(frame[feature])

        if available_iem and not frame.empty:
            n_sample = min(
                IEM_SAMPLE_ROWS_PER_FILE,
                len(frame),
            )

            sample = frame[
                available_iem
            ].sample(
                n=n_sample,
                random_state=RANDOM_SEED + file_index,
            )

            sample.insert(0, "date", date)
            sample.insert(1, "pass", pass_name)
            sampled_iem_rows.append(sample)

        if (file_index + 1) % 250 == 0:
            print(
                f"  scanned {file_index + 1:,}/"
                f"{len(complete_files):,} complete files"
            )

    target_overall = pd.DataFrame(
        [
            {
                "variable": detected_target_column,
                "scope": "all_original_observed_retrievals",
                **overall_target.as_dict(),
            }
        ]
    )

    target_group_rows = []

    for (year, pass_name), stats in sorted(
        target_by_year_pass.items(),
        key=lambda item: (
            item[0][0] or 0,
            item[0][1] or "",
        ),
    ):
        target_group_rows.append(
            {
                "year": year,
                "pass": pass_name,
                "variable": detected_target_column,
                **stats.as_dict(),
            }
        )

    target_by_group = pd.DataFrame(target_group_rows)

    iem_rows = []

    for feature in IEM_FEATURES:
        iem_rows.append(
            {
                "feature": feature,
                **iem_stats[feature].as_dict(),
            }
        )

    iem_summary = pd.DataFrame(iem_rows)

    if sampled_iem_rows:
        sampled_iem = pd.concat(
            sampled_iem_rows,
            ignore_index=True,
            sort=False,
        )

        quantile_rows = []

        for feature in IEM_FEATURES:
            if feature not in sampled_iem.columns:
                continue

            values = pd.to_numeric(
                sampled_iem[feature],
                errors="coerce",
            ).dropna()

            if values.empty:
                continue

            quantile_rows.append(
                {
                    "feature": feature,
                    "sample_n": len(values),
                    "sample_q001": values.quantile(0.001),
                    "sample_q01": values.quantile(0.01),
                    "sample_q05": values.quantile(0.05),
                    "sample_median": values.quantile(0.50),
                    "sample_q95": values.quantile(0.95),
                    "sample_q99": values.quantile(0.99),
                    "sample_q999": values.quantile(0.999),
                }
            )

        iem_quantiles = pd.DataFrame(quantile_rows)
    else:
        iem_quantiles = pd.DataFrame()

    return (
        target_overall,
        target_by_group,
        iem_summary.merge(
            iem_quantiles,
            on="feature",
            how="left",
        ),
    )


# =============================================================================
# Final filled-product audit
# =============================================================================

def audit_final_files(
    final_files: list[Path],
    original_observed_min: float | None,
    original_observed_max: float | None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Audit final filled values and save out-of-range rows."""
    if not final_files:
        print("[warning] No final gap-filled daily files were found.")
        return pd.DataFrame(), pd.DataFrame()

    print(f"\nAuditing {len(final_files):,} final daily files...")

    overall_filled = NumericStats()
    predicted_only = NumericStats()
    observed_only = NumericStats()

    outlier_frames: list[pd.DataFrame] = []

    detected_final_column: str | None = None
    detected_target_column: str | None = None

    for file_index, path in enumerate(final_files):
        header = pd.read_csv(path, nrows=0).columns.tolist()

        final_column = find_first(
            header,
            FINAL_VALUE_CANDIDATES,
        )

        target_column = find_first(
            header,
            TARGET_CANDIDATES,
        )

        if final_column is None:
            print(
                f"[warning] No final filled-value column; skipped: {path}"
            )
            continue

        detected_final_column = final_column
        detected_target_column = target_column

        key_column = find_first(
            header,
            PIXEL_KEY_CANDIDATES,
        )

        extra_columns = [
            column
            for column in (
                key_column,
                "fill_status",
                "fill_method",
                "stacking_eligible",
                target_column,
                *IEM_FEATURES,
            )
            if column is not None and column in header
        ]

        usecols = list(
            dict.fromkeys(
                [
                    final_column,
                    *extra_columns,
                ]
            )
        )

        frame = pd.read_csv(
            path,
            usecols=usecols,
            low_memory=False,
        )

        final_values = pd.to_numeric(
            frame[final_column],
            errors="coerce",
        )

        overall_filled.update(final_values)

        if target_column is not None:
            original_values = pd.to_numeric(
                frame[target_column],
                errors="coerce",
            )

            original_observed_mask = original_values.notna()
            predicted_mask = original_values.isna()
        elif "fill_status" in frame.columns:
            original_observed_mask = (
                frame["fill_status"]
                .astype(str)
                .str.lower()
                .eq("observed")
            )
            predicted_mask = ~original_observed_mask
        else:
            original_observed_mask = pd.Series(
                False,
                index=frame.index,
            )
            predicted_mask = pd.Series(
                True,
                index=frame.index,
            )

        observed_only.update(
            final_values.loc[original_observed_mask]
        )
        predicted_only.update(
            final_values.loc[predicted_mask]
        )

        outside_configured = (
            final_values.lt(AUDIT_MIN)
            | final_values.gt(AUDIT_MAX)
        )

        if (
            original_observed_min is not None
            and original_observed_max is not None
            and np.isfinite(original_observed_min)
            and np.isfinite(original_observed_max)
        ):
            outside_observed_range = (
                final_values.lt(original_observed_min)
                | final_values.gt(original_observed_max)
            )
        else:
            outside_observed_range = pd.Series(
                False,
                index=frame.index,
            )

        outlier_mask = predicted_mask & (
            outside_configured
            | outside_observed_range
        )

        if outlier_mask.any():
            selected_columns = [
                column
                for column in (
                    key_column,
                    target_column,
                    final_column,
                    "fill_status",
                    "fill_method",
                    "stacking_eligible",
                    *IEM_FEATURES,
                )
                if column is not None and column in frame.columns
            ]

            outliers = frame.loc[
                outlier_mask,
                selected_columns,
            ].copy()

            date, year, pass_name = parse_date_pass(path)

            outliers.insert(0, "source_file", str(path))
            outliers.insert(1, "date", date)
            outliers.insert(2, "year", year)
            outliers.insert(3, "pass", pass_name)

            outliers["outside_audit_range_0_to_0_7"] = (
                outside_configured.loc[outlier_mask].to_numpy()
            )
            outliers["outside_original_observed_range"] = (
                outside_observed_range.loc[outlier_mask].to_numpy()
            )

            outlier_frames.append(outliers)

        if (file_index + 1) % 250 == 0:
            print(
                f"  scanned {file_index + 1:,}/"
                f"{len(final_files):,} final files"
            )

    summary = pd.DataFrame(
        [
            {
                "scope": "all_final_values",
                "variable": detected_final_column,
                **overall_filled.as_dict(),
            },
            {
                "scope": "originally_observed_rows_in_final_files",
                "variable": detected_final_column,
                **observed_only.as_dict(),
            },
            {
                "scope": "originally_missing_rows_filled_by_models",
                "variable": detected_final_column,
                **predicted_only.as_dict(),
            },
        ]
    )

    if outlier_frames:
        outliers = pd.concat(
            outlier_frames,
            ignore_index=True,
            sort=False,
        )

        final_column = str(detected_final_column)

        low = outliers.nsmallest(
            min(N_EXTREME_ROWS, len(outliers)),
            final_column,
        )

        high = outliers.nlargest(
            min(N_EXTREME_ROWS, len(outliers)),
            final_column,
        )

        extreme_rows = pd.concat(
            [low, high],
            ignore_index=True,
        ).drop_duplicates()
    else:
        extreme_rows = pd.DataFrame()

    return summary, extreme_rows


# =============================================================================
# Prediction-table audit
# =============================================================================

def prediction_group_key(
    source_path: Path,
    method: str,
) -> tuple[str, str]:
    """Return a stable source/method key."""
    try:
        relative = source_path.relative_to(
            PROCESSED_ROOT
        )
        source = str(relative)
    except ValueError:
        source = str(source_path)

    return source, method


def update_grouped_prediction_stats(
    grouped_stats: dict[tuple[str, str], NumericStats],
    source_path: Path,
    method_values: pd.Series | str,
    predictions: pd.Series,
) -> None:
    """Update prediction summaries for one long-format chunk."""
    if isinstance(method_values, str):
        key = prediction_group_key(
            source_path,
            method_values,
        )

        grouped_stats.setdefault(
            key,
            NumericStats(),
        ).update(predictions)
        return

    work = pd.DataFrame(
        {
            "method": (
                method_values
                .astype(str)
                .str.strip()
                .str.lower()
            ),
            "prediction": pd.to_numeric(
                predictions,
                errors="coerce",
            ),
        }
    )

    for method, group in work.groupby(
        "method",
        observed=True,
        sort=False,
    ):
        key = prediction_group_key(
            source_path,
            method,
        )

        grouped_stats.setdefault(
            key,
            NumericStats(),
        ).update(group["prediction"])


def audit_prediction_files(
    prediction_files: list[Path],
) -> pd.DataFrame:
    """Audit test and operational prediction ranges by source and method."""
    if not prediction_files:
        print(
            "[warning] No prediction files were found under 06 or 07."
        )
        return pd.DataFrame()

    print(
        f"\nAuditing {len(prediction_files):,} prediction files..."
    )

    grouped_stats: dict[
        tuple[str, str],
        NumericStats,
    ] = {}

    for path in prediction_files:
        header = pd.read_csv(
            path,
            nrows=0,
        ).columns.tolist()

        prediction_column = find_first(
            header,
            PREDICTION_CANDIDATES,
        )

        method_column = find_first(
            header,
            METHOD_CANDIDATES,
        )

        if prediction_column is not None:
            usecols = [prediction_column]

            if method_column is not None:
                usecols.append(method_column)

            if method_column is None:
                lower_path = str(path).lower()

                if "stacking" in lower_path:
                    constant_method = "stacking"
                elif "xgboost" in lower_path:
                    constant_method = "xgboost"
                elif "random_forest" in lower_path:
                    constant_method = "random_forest"
                elif "hist" in lower_path:
                    constant_method = "hist_gbdt"
                else:
                    constant_method = "unspecified"
            else:
                constant_method = None

            print(f"  {path}")

            for chunk in pd.read_csv(
                path,
                usecols=usecols,
                chunksize=CHUNK_SIZE,
                low_memory=False,
            ):
                if constant_method is not None:
                    methods: pd.Series | str = constant_method
                else:
                    methods = chunk[str(method_column)]

                update_grouped_prediction_stats(
                    grouped_stats,
                    path,
                    methods,
                    chunk[prediction_column],
                )

            continue

        # Wide-format prediction columns.
        wide_columns = [
            column
            for column in header
            if column.lower().startswith("pred_")
            or column.lower().endswith("_prediction")
        ]

        if not wide_columns:
            print(
                f"[warning] Could not identify prediction columns: {path}"
            )
            continue

        print(f"  {path}")

        for chunk in pd.read_csv(
            path,
            usecols=wide_columns,
            chunksize=CHUNK_SIZE,
            low_memory=False,
        ):
            for column in wide_columns:
                method = column.lower()

                if method.startswith("pred_"):
                    method = method[5:]

                if method.endswith("_prediction"):
                    method = method[: -len("_prediction")]

                key = prediction_group_key(
                    path,
                    method,
                )

                grouped_stats.setdefault(
                    key,
                    NumericStats(),
                ).update(chunk[column])

    rows = []

    for (source, method), stats in sorted(
        grouped_stats.items()
    ):
        rows.append(
            {
                "source_file": source,
                "method": method,
                **stats.as_dict(),
            }
        )

    return pd.DataFrame(rows)


# =============================================================================
# Report
# =============================================================================

def write_report(
    complete_files: list[Path],
    final_files: list[Path],
    prediction_files: list[Path],
    observed_overall: pd.DataFrame,
    final_summary: pd.DataFrame,
    final_extremes: pd.DataFrame,
    prediction_summary: pd.DataFrame,
) -> Path:
    """Write a concise interpretation-free diagnostic report."""
    lines = [
        "SMAP, IEM, prediction, and final-value range audit",
        "=" * 68,
        f"Project root: {PROJECT_ROOT}",
        f"Configured audit interval: [{AUDIT_MIN}, {AUDIT_MAX}]",
        "",
        f"Complete daily files scanned: {len(complete_files):,}",
        f"Final daily files scanned: {len(final_files):,}",
        f"Prediction tables scanned: {len(prediction_files):,}",
        "",
        "Originally observed SMAP summary:",
        (
            observed_overall.to_string(index=False)
            if not observed_overall.empty
            else "Not available"
        ),
        "",
        "Final-value summary:",
        (
            final_summary.to_string(index=False)
            if not final_summary.empty
            else "Not available"
        ),
        "",
        f"Saved extreme final rows: {len(final_extremes):,}",
        "",
        "Prediction ranges by source and method:",
        (
            prediction_summary.to_string(index=False)
            if not prediction_summary.empty
            else "Not available"
        ),
        "",
        "This audit does not modify, reject, or clip any value.",
        (
            "Review the original SMAP range, IEM feature ranges, prediction "
            "ranges, and saved extreme rows before changing finalization code."
        ),
    ]

    path = OUT_DIR / "range_audit_report.txt"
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
    print("SMAP/IEM/prediction range audit")
    print("=" * 68)
    print(f"Project root: {PROJECT_ROOT}")
    print(f"Output:       {OUT_DIR}")
    print(f"Target configured as: {TARGET_COLUMN}")
    print(f"Pixel key configured as: {PIXEL_KEY_COLUMN}")
    print(f"Feature manifest: {FEATURE_MANIFEST_PATH}")
    print(f"Detected IEM features: {len(IEM_FEATURES)}")

    complete_files = discover_complete_files()
    final_files = discover_final_files()
    prediction_files = discover_prediction_files()

    (
        observed_overall,
        observed_by_year_pass,
        iem_summary,
    ) = audit_complete_files(complete_files)

    write_csv(
        observed_overall,
        "observed_smap_range_overall.csv",
    )

    write_csv(
        observed_by_year_pass,
        "observed_smap_range_by_year_pass.csv",
    )

    write_csv(
        iem_summary,
        "iem_feature_range_and_missingness.csv",
    )

    if not observed_overall.empty:
        observed_min = float(
            observed_overall.iloc[0]["minimum"]
        )
        observed_max = float(
            observed_overall.iloc[0]["maximum"]
        )
    else:
        observed_min = None
        observed_max = None

    (
        final_summary,
        final_extremes,
    ) = audit_final_files(
        final_files,
        observed_min,
        observed_max,
    )

    write_csv(
        final_summary,
        "final_filled_value_range_summary.csv",
    )

    write_csv(
        final_extremes,
        "final_extreme_rows_with_iem_features.csv",
    )

    prediction_summary = audit_prediction_files(
        prediction_files
    )

    write_csv(
        prediction_summary,
        "prediction_range_by_source_and_method.csv",
    )

    write_report(
        complete_files,
        final_files,
        prediction_files,
        observed_overall,
        final_summary,
        final_extremes,
        prediction_summary,
    )

    print("\nAudit completed. No source file was modified.")


if __name__ == "__main__":
    main()
