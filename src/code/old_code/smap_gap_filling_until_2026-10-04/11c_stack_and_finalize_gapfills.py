#!/usr/bin/env python3
"""Create final daily SMAP gap fills with the selected gated RF stack.

Selection contract
------------------
``15a_compare_full_reduced_stacks.py`` tunes the full and reduced candidate
meta-models using grouped 2024 spatial-block validation.  This production
script reads its saved feature contract and requires both selected components
to be Random Forest:

* full RF when centroid OK and regression kriging are finite, within the
  frozen GI audit interval, and every full-stack feature is available;
* reduced RF otherwise, provided every reduced-stack feature is available;
* an audited single-method waterfall only when neither RF route can provide a
  finite, in-range prediction.

Observed SMAP values are never replaced.  Model and fallback predictions are
not clipped: values outside the frozen audit interval are rejected and the
next safe route is attempted.  The large base-prediction files are streamed
once into temporary per-retrieval pieces, so only one daily AM/PM field is held
in memory at a time.
"""

from __future__ import annotations

import json
import shutil
from dataclasses import dataclass
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from gapfill_workflow_common import (
    add_basic_columns,
    cfg,
    file_id_from_path,
    list_complete_files,
    parse_date_from_filename,
)


# =============================================================================
# Paths and frozen production choice
# =============================================================================

ML_PREDICTION_PATH = (
    cfg.PREDICTION_DIR
    / "ml"
    / "ml_gapfill_predictions.csv"
)
GI_PREDICTION_PATH = (
    cfg.PREDICTION_DIR
    / "interpolation"
    / "interpolation_gapfill_predictions.csv"
)

COMPARISON_DIR = (
    cfg.TEST_DIR
    / "stacking_framework_comparison"
)
MODEL_DIR = COMPARISON_DIR / "models"
FEATURE_CONTRACT_PATH = (
    COMPARISON_DIR
    / "stacking_feature_contract.json"
)

FINAL_META_MODEL = "random_forest"
FULL_MODEL_PATH = (
    MODEL_DIR
    / f"full_{FINAL_META_MODEL}.joblib"
)
REDUCED_MODEL_PATH = (
    MODEL_DIR
    / f"reduced_{FINAL_META_MODEL}.joblib"
)

SUMMARY_BY_FILE_PATH = (
    cfg.FINAL_DIR
    / "gapfill_summary_by_file.csv"
)
OVERALL_SUMMARY_PATH = (
    cfg.FINAL_DIR
    / "gapfill_overall_summary.csv"
)

SPLIT_ROOT = (
    cfg.PREDICTION_DIR
    / "_split_by_file_11c"
)
ML_SPLIT_DIR = SPLIT_ROOT / "ml"
GI_SPLIT_DIR = SPLIT_ROOT / "interpolation"
SPLIT_CHUNK_ROWS = 2_000_000

FULL_ROUTE = "stacking_gated_full_random_forest"
REDUCED_ROUTE = "stacking_gated_reduced_random_forest"

for pass_name in cfg.PASSES:
    (cfg.FINAL_DIR / pass_name).mkdir(
        parents=True,
        exist_ok=True,
    )


# =============================================================================
# Model contract
# =============================================================================

@dataclass(frozen=True)
class GatedRFBundle:
    full_model: object
    reduced_model: object
    full_features: list[str]
    reduced_features: list[str]
    gi_audit_min: float
    gi_audit_max: float


def require_file(path: Path, label: str) -> None:
    if not path.is_file():
        raise FileNotFoundError(
            f"{label} was not found:\n{path}"
        )


def load_gated_rf_bundle() -> GatedRFBundle:
    require_file(
        FEATURE_CONTRACT_PATH,
        "Stacking feature contract",
    )
    require_file(
        FULL_MODEL_PATH,
        "Selected full RF model",
    )
    require_file(
        REDUCED_MODEL_PATH,
        "Selected reduced RF model",
    )

    contract = json.loads(
        FEATURE_CONTRACT_PATH.read_text(
            encoding="utf-8",
        )
    )

    required_keys = {
        "full",
        "reduced",
        "gi_audit_min",
        "gi_audit_max",
        "best_full_meta_model",
        "best_reduced_meta_model",
    }
    missing = required_keys - set(contract)
    if missing:
        raise ValueError(
            "Stacking feature contract is missing keys: "
            f"{sorted(missing)}"
        )

    selected_full = str(
        contract["best_full_meta_model"]
    )
    selected_reduced = str(
        contract["best_reduced_meta_model"]
    )
    if (
        selected_full != FINAL_META_MODEL
        or selected_reduced != FINAL_META_MODEL
    ):
        raise RuntimeError(
            "The frozen 2024 selection contract does not select "
            "Random Forest for both branches.\n"
            f"best_full_meta_model={selected_full!r}\n"
            f"best_reduced_meta_model={selected_reduced!r}\n"
            "Do not override this using 2025 test results. Re-run step 15a "
            "and inspect selected_meta_model_parameters.csv."
        )

    full_features = [
        str(column)
        for column in contract["full"]
    ]
    reduced_features = [
        str(column)
        for column in contract["reduced"]
    ]
    if not full_features or not reduced_features:
        raise ValueError(
            "The feature contract contains an empty framework."
        )

    gi_audit_min = float(contract["gi_audit_min"])
    gi_audit_max = float(contract["gi_audit_max"])
    if not (
        np.isfinite(gi_audit_min)
        and np.isfinite(gi_audit_max)
        and gi_audit_min < gi_audit_max
    ):
        raise ValueError(
            "Invalid GI audit interval in the feature contract: "
            f"[{gi_audit_min}, {gi_audit_max}]"
        )

    return GatedRFBundle(
        full_model=joblib.load(FULL_MODEL_PATH),
        reduced_model=joblib.load(REDUCED_MODEL_PATH),
        full_features=full_features,
        reduced_features=reduced_features,
        gi_audit_min=gi_audit_min,
        gi_audit_max=gi_audit_max,
    )


# =============================================================================
# Base-prediction indexing
# =============================================================================

def safe_file_id(file_id: str) -> str:
    return (
        str(file_id)
        .replace("/", "__")
        .replace("\\", "__")
    )


def prediction_column(method: str) -> str:
    return f"pred_{method}"


def split_prediction_file(
    source: Path,
    output_dir: Path,
    required_columns: list[str],
    optional_columns: list[str],
    label: str,
) -> int:
    if output_dir.exists():
        shutil.rmtree(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    if not source.exists():
        raise FileNotFoundError(
            f"{label} prediction file not found: {source}"
        )

    header = pd.read_csv(
        source,
        nrows=0,
    ).columns.tolist()
    missing = [
        column
        for column in required_columns
        if column not in header
    ]
    if missing:
        raise ValueError(
            f"{label} prediction file is missing columns: "
            f"{missing}"
        )

    usecols = required_columns + [
        column
        for column in optional_columns
        if column in header
    ]

    seen: set[str] = set()
    total = 0

    for chunk in pd.read_csv(
        source,
        usecols=usecols,
        chunksize=SPLIT_CHUNK_ROWS,
        low_memory=False,
    ):
        total += len(chunk)

        for file_id, group in chunk.groupby(
            "file_id",
            sort=False,
        ):
            destination = (
                output_dir
                / f"{safe_file_id(file_id)}.csv"
            )
            write_header = destination.name not in seen
            group.to_csv(
                destination,
                mode="a",
                header=write_header,
                index=False,
            )
            seen.add(destination.name)

        print(
            f"  {label}: {total:,} rows; "
            f"{len(seen):,} retrieval files"
        )

    return len(seen)


def prepare_prediction_index() -> tuple[int, int]:
    ml_count = split_prediction_file(
        ML_PREDICTION_PATH,
        ML_SPLIT_DIR,
        required_columns=[
            "file_id",
            cfg.KEY,
            "model",
            "prediction",
        ],
        optional_columns=[],
        label="ML",
    )
    gi_count = split_prediction_file(
        GI_PREDICTION_PATH,
        GI_SPLIT_DIR,
        required_columns=[
            "file_id",
            cfg.KEY,
            "method",
            "prediction",
        ],
        optional_columns=[
            "kriging_variance",
            "nearest_distance_m",
            "prediction_status",
        ],
        label="GI",
    )
    return ml_count, gi_count


def read_ml_predictions(
    file_id: str,
) -> pd.DataFrame:
    path = (
        ML_SPLIT_DIR
        / f"{safe_file_id(file_id)}.csv"
    )
    columns = [
        "file_id",
        cfg.KEY,
        *[
            prediction_column(model)
            for model in cfg.SELECTED_ML_MODELS
        ],
    ]

    if not path.exists():
        return pd.DataFrame(columns=columns)

    frame = pd.read_csv(path, low_memory=False)
    frame["prediction"] = pd.to_numeric(
        frame["prediction"],
        errors="coerce",
    )
    wide = frame.pivot_table(
        index=["file_id", cfg.KEY],
        columns="model",
        values="prediction",
        aggfunc="first",
        dropna=False,
    ).reset_index()
    wide.columns.name = None
    wide = wide.rename(
        columns={
            model: prediction_column(model)
            for model in cfg.SELECTED_ML_MODELS
        }
    )

    for column in columns:
        if column not in wide.columns:
            wide[column] = np.nan

    return wide[columns]


def read_gi_predictions(
    file_id: str,
) -> pd.DataFrame:
    path = (
        GI_SPLIT_DIR
        / f"{safe_file_id(file_id)}.csv"
    )
    base_columns = [
        "file_id",
        cfg.KEY,
        *[
            prediction_column(method)
            for method in cfg.SELECTED_INTERPOLATION_METHODS
        ],
    ]

    if not path.exists():
        return pd.DataFrame(columns=base_columns)

    frame = pd.read_csv(path, low_memory=False)
    frame["prediction"] = pd.to_numeric(
        frame["prediction"],
        errors="coerce",
    )
    wide = frame.pivot_table(
        index=["file_id", cfg.KEY],
        columns="method",
        values="prediction",
        aggfunc="first",
        dropna=False,
    ).reset_index()
    wide.columns.name = None
    wide = wide.rename(
        columns={
            method: prediction_column(method)
            for method in cfg.SELECTED_INTERPOLATION_METHODS
        }
    )

    diagnostics = [
        (
            "centroid_ordinary_kriging",
            "kriging_variance",
            "kriging_variance_centroid_ok",
        ),
        (
            "regression_kriging",
            "kriging_variance",
            "kriging_variance_rk",
        ),
        (
            "nearest_neighbor_same_day",
            "nearest_distance_m",
            "nearest_distance_m_nn",
        ),
    ]
    for method, source_column, output_column in diagnostics:
        if source_column not in frame.columns:
            continue
        sub = (
            frame.loc[
                frame["method"].eq(method),
                ["file_id", cfg.KEY, source_column],
            ]
            .drop_duplicates(["file_id", cfg.KEY])
            .rename(
                columns={
                    source_column: output_column
                }
            )
        )
        wide = wide.merge(
            sub,
            on=["file_id", cfg.KEY],
            how="left",
            validate="one_to_one",
        )

    for column in base_columns:
        if column not in wide.columns:
            wide[column] = np.nan

    return wide


def predictions_for_file(
    file_id: str,
) -> pd.DataFrame:
    ml = read_ml_predictions(file_id)
    gi = read_gi_predictions(file_id)
    return gi.merge(
        ml,
        on=["file_id", cfg.KEY],
        how="outer",
        validate="one_to_one",
    )


# =============================================================================
# Gating and safe fallbacks
# =============================================================================

def finite_feature_mask(
    frame: pd.DataFrame,
    columns: list[str],
) -> np.ndarray:
    numeric = frame.reindex(columns=columns).apply(
        pd.to_numeric,
        errors="coerce",
    )
    return np.isfinite(
        numeric.to_numpy(dtype=float)
    ).all(axis=1)


def in_audit_range(
    values: np.ndarray,
    bundle: GatedRFBundle,
) -> np.ndarray:
    values = np.asarray(values, dtype=float)
    return (
        np.isfinite(values)
        & (values >= bundle.gi_audit_min)
        & (values <= bundle.gi_audit_max)
    )


def gi_validity_mask(
    frame: pd.DataFrame,
    bundle: GatedRFBundle,
) -> np.ndarray:
    centroid_source = (
        frame["pred_centroid_ordinary_kriging"]
        if "pred_centroid_ordinary_kriging" in frame
        else pd.Series(np.nan, index=frame.index)
    )
    regression_source = (
        frame["pred_regression_kriging"]
        if "pred_regression_kriging" in frame
        else pd.Series(np.nan, index=frame.index)
    )
    centroid = pd.to_numeric(
        centroid_source,
        errors="coerce",
    ).to_numpy(dtype=float)
    regression = pd.to_numeric(
        regression_source,
        errors="coerce",
    ).to_numpy(dtype=float)
    return (
        in_audit_range(centroid, bundle)
        & in_audit_range(regression, bundle)
    )


def safe_model_prediction(
    model: object,
    frame: pd.DataFrame,
    feature_columns: list[str],
    eligible: np.ndarray,
    bundle: GatedRFBundle,
) -> np.ndarray:
    prediction = np.full(len(frame), np.nan)
    if not eligible.any():
        return prediction

    X = (
        frame.loc[eligible, feature_columns]
        .apply(pd.to_numeric, errors="coerce")
        .to_numpy(dtype=float)
    )
    candidate = np.asarray(
        model.predict(X),
        dtype=float,
    )
    candidate[
        ~in_audit_range(candidate, bundle)
    ] = np.nan
    prediction[np.where(eligible)[0]] = candidate
    return prediction


def waterfall_value(
    row: pd.Series,
    methods: list[str],
    bundle: GatedRFBundle,
) -> tuple[float, str]:
    for method in methods:
        column = prediction_column(method)
        if column not in row.index:
            continue
        value = pd.to_numeric(
            pd.Series([row[column]]),
            errors="coerce",
        ).iloc[0]
        if (
            pd.notna(value)
            and bundle.gi_audit_min
            <= float(value)
            <= bundle.gi_audit_max
        ):
            return float(value), method
    return np.nan, "none"


def fill_missing_rows(
    missing: pd.DataFrame,
    bundle: GatedRFBundle,
    fallback_methods: list[str],
) -> tuple[
    np.ndarray,
    list[str],
    list[str],
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
]:
    n = len(missing)
    values = np.full(n, np.nan)
    statuses = ["unfilled"] * n
    methods = ["none"] * n

    gi_valid = gi_validity_mask(missing, bundle)
    full_complete = finite_feature_mask(
        missing,
        bundle.full_features,
    )
    reduced_complete = finite_feature_mask(
        missing,
        bundle.reduced_features,
    )
    full_eligible = gi_valid & full_complete

    full_prediction = safe_model_prediction(
        bundle.full_model,
        missing,
        bundle.full_features,
        full_eligible,
        bundle,
    )
    reduced_prediction = safe_model_prediction(
        bundle.reduced_model,
        missing,
        bundle.reduced_features,
        reduced_complete,
        bundle,
    )

    use_full = np.isfinite(full_prediction)
    values[use_full] = full_prediction[use_full]

    use_reduced = (
        ~use_full
        & np.isfinite(reduced_prediction)
    )
    values[use_reduced] = reduced_prediction[use_reduced]

    for index in np.where(use_full)[0]:
        statuses[index] = "filled"
        methods[index] = FULL_ROUTE

    for index in np.where(use_reduced)[0]:
        statuses[index] = "filled"
        methods[index] = REDUCED_ROUTE

    for index in np.where(~np.isfinite(values))[0]:
        value, method = waterfall_value(
            missing.iloc[index],
            fallback_methods,
            bundle,
        )
        if np.isfinite(value):
            values[index] = value
            statuses[index] = "filled"
            methods[index] = method

    stacking_eligible = use_full | use_reduced
    return (
        values,
        statuses,
        methods,
        stacking_eligible,
        gi_valid,
        full_eligible,
        reduced_complete,
    )


def output_filename(input_path: Path) -> str:
    return (
        input_path.name
        .replace("_complete_", "_gapfilled_")
        .replace("complete", "gapfilled")
    )


# =============================================================================
# Main production loop
# =============================================================================

def main() -> None:
    bundle = load_gated_rf_bundle()
    fallback_methods = list(
        dict.fromkeys(
            [
                cfg.FINAL_PRIMARY_METHOD,
                *cfg.FINAL_FALLBACK_METHODS,
            ]
        )
    )

    print("11c: Finalize SMAP with gated Random Forest")
    print("=" * 78)
    print(f"Selection source: {FEATURE_CONTRACT_PATH}")
    print(f"Full model:       {FULL_MODEL_PATH}")
    print(f"Reduced model:    {REDUCED_MODEL_PATH}")
    print(
        "GI/output audit: "
        f"[{bundle.gi_audit_min}, "
        f"{bundle.gi_audit_max}]"
    )
    print(f"Fallbacks:        {fallback_methods}")
    print("=" * 78)

    ml_count, gi_count = prepare_prediction_index()
    print(f"Indexed ML retrievals: {ml_count:,}")
    print(f"Indexed GI retrievals: {gi_count:,}")

    summaries: list[dict] = []
    files = list_complete_files(
        years=cfg.GAPFILL_YEARS
    )

    try:
        for index, (pass_name, path) in enumerate(
            files,
            start=1,
        ):
            date = parse_date_from_filename(path)
            frame = pd.read_csv(path, low_memory=False)
            frame = add_basic_columns(
                frame,
                pass_name,
                path,
            )
            file_id = file_id_from_path(
                pass_name,
                path,
            )
            predictions = predictions_for_file(file_id)
            merged = frame.merge(
                predictions,
                on=["file_id", cfg.KEY],
                how="left",
                validate="one_to_one",
            )

            target = pd.to_numeric(
                merged[cfg.TARGET],
                errors="coerce",
            )
            observed_mask = target.notna().to_numpy()
            missing_mask = ~observed_mask

            filled = target.to_numpy(dtype=float)
            fill_status = np.where(
                observed_mask,
                "observed",
                "unfilled",
            ).astype(object)
            fill_method = np.where(
                observed_mask,
                "observed",
                "none",
            ).astype(object)

            stacking_eligible_global = np.zeros(
                len(merged),
                dtype=bool,
            )
            gi_valid_global = np.zeros(
                len(merged),
                dtype=bool,
            )
            full_eligible_global = np.zeros(
                len(merged),
                dtype=bool,
            )
            reduced_eligible_global = np.zeros(
                len(merged),
                dtype=bool,
            )

            if missing_mask.any():
                missing_rows = merged.loc[
                    missing_mask
                ].copy()
                (
                    values,
                    statuses,
                    methods,
                    stacking_eligible,
                    gi_valid,
                    full_eligible,
                    reduced_eligible,
                ) = fill_missing_rows(
                    missing_rows,
                    bundle,
                    fallback_methods,
                )

                global_indices = np.where(
                    missing_mask
                )[0]
                filled = np.array(
                    filled,
                    dtype=float,
                    copy=True,
                )
                filled[global_indices] = values
                fill_status[global_indices] = statuses
                fill_method[global_indices] = methods
                stacking_eligible_global[
                    global_indices
                ] = stacking_eligible
                gi_valid_global[
                    global_indices
                ] = gi_valid
                full_eligible_global[
                    global_indices
                ] = full_eligible
                reduced_eligible_global[
                    global_indices
                ] = reduced_eligible

            merged["soil_moisture_filled"] = filled
            merged["fill_status"] = fill_status
            merged["fill_method"] = fill_method
            merged[
                "stacking_eligible"
            ] = stacking_eligible_global
            merged[
                "gi_full_stack_valid"
            ] = gi_valid_global
            merged[
                "stacking_full_eligible"
            ] = full_eligible_global
            merged[
                "stacking_reduced_eligible"
            ] = reduced_eligible_global

            output_path = (
                cfg.FINAL_DIR
                / pass_name
                / output_filename(path)
            )
            merged.to_csv(output_path, index=False)

            counts = (
                merged["fill_method"]
                .value_counts(dropna=False)
                .to_dict()
            )
            finite_filled = pd.to_numeric(
                merged.loc[
                    merged["fill_status"].eq("filled"),
                    "soil_moisture_filled",
                ],
                errors="coerce",
            )
            out_of_range = (
                (finite_filled < bundle.gi_audit_min)
                | (finite_filled > bundle.gi_audit_max)
            )

            summary = {
                "file_id": file_id,
                "date": date.date().isoformat(),
                "year": int(date.year),
                "pass": pass_name,
                "source_file": str(path.resolve()),
                "output_file": str(output_path.resolve()),
                "n_rows": len(merged),
                "n_observed_original": int(
                    observed_mask.sum()
                ),
                "n_missing_original": int(
                    missing_mask.sum()
                ),
                "n_gi_valid_missing": int(
                    gi_valid_global.sum()
                ),
                "n_full_rf_eligible": int(
                    full_eligible_global.sum()
                ),
                "n_reduced_rf_eligible": int(
                    reduced_eligible_global.sum()
                ),
                "n_stacking_eligible": int(
                    stacking_eligible_global.sum()
                ),
                "n_filled": int(
                    merged["fill_status"]
                    .eq("filled")
                    .sum()
                ),
                "n_unfilled": int(
                    merged["fill_status"]
                    .eq("unfilled")
                    .sum()
                ),
                "n_filled_outside_audit": int(
                    out_of_range.sum()
                ),
                "min_filled_prediction": (
                    float(finite_filled.min())
                    if len(finite_filled)
                    else np.nan
                ),
                "max_filled_prediction": (
                    float(finite_filled.max())
                    if len(finite_filled)
                    else np.nan
                ),
                "final_framework": "gated",
                "full_meta_model": FINAL_META_MODEL,
                "reduced_meta_model": FINAL_META_MODEL,
                "gi_audit_min": bundle.gi_audit_min,
                "gi_audit_max": bundle.gi_audit_max,
            }
            for method, count in counts.items():
                summary[
                    f"fill_method_count__{method}"
                ] = int(count)
            summaries.append(summary)

            if (
                index == 1
                or index % 100 == 0
                or summary[
                    "n_filled_outside_audit"
                ] > 0
            ):
                print(
                    f"  [{index}] {date.date()} "
                    f"{pass_name.upper()} | "
                    f"missing="
                    f"{summary['n_missing_original']} "
                    f"full-rf="
                    f"{counts.get(FULL_ROUTE, 0)} "
                    f"reduced-rf="
                    f"{counts.get(REDUCED_ROUTE, 0)} "
                    f"fallback="
                    f"{summary['n_filled'] - counts.get(FULL_ROUTE, 0) - counts.get(REDUCED_ROUTE, 0)} "
                    f"unfilled="
                    f"{summary['n_unfilled']}"
                )
    finally:
        if SPLIT_ROOT.exists():
            shutil.rmtree(SPLIT_ROOT)

    summary_by_file = pd.DataFrame(summaries)
    if summary_by_file.empty:
        raise RuntimeError(
            "No daily files were processed."
        )

    summary_by_file.to_csv(
        SUMMARY_BY_FILE_PATH,
        index=False,
    )
    method_columns = [
        column
        for column in summary_by_file
        if column.startswith(
            "fill_method_count__"
        )
    ]
    overall = {
        "n_files": len(summary_by_file),
        "n_rows": int(
            summary_by_file["n_rows"].sum()
        ),
        "n_observed_original": int(
            summary_by_file[
                "n_observed_original"
            ].sum()
        ),
        "n_missing_original": int(
            summary_by_file[
                "n_missing_original"
            ].sum()
        ),
        "n_gi_valid_missing": int(
            summary_by_file[
                "n_gi_valid_missing"
            ].sum()
        ),
        "n_full_rf_eligible": int(
            summary_by_file[
                "n_full_rf_eligible"
            ].sum()
        ),
        "n_reduced_rf_eligible": int(
            summary_by_file[
                "n_reduced_rf_eligible"
            ].sum()
        ),
        "n_stacking_eligible": int(
            summary_by_file[
                "n_stacking_eligible"
            ].sum()
        ),
        "n_filled": int(
            summary_by_file["n_filled"].sum()
        ),
        "n_unfilled": int(
            summary_by_file[
                "n_unfilled"
            ].sum()
        ),
        "n_filled_outside_audit": int(
            summary_by_file[
                "n_filled_outside_audit"
            ].sum()
        ),
        "final_framework": "gated",
        "full_meta_model": FINAL_META_MODEL,
        "reduced_meta_model": FINAL_META_MODEL,
        "selection_source": str(
            FEATURE_CONTRACT_PATH
        ),
        "gi_audit_min": bundle.gi_audit_min,
        "gi_audit_max": bundle.gi_audit_max,
        "fallback_methods": ";".join(
            fallback_methods
        ),
        "clip_filled_values": False,
    }
    for column in method_columns:
        overall[column] = int(
            summary_by_file[column]
            .fillna(0)
            .sum()
        )

    pd.DataFrame([overall]).to_csv(
        OVERALL_SUMMARY_PATH,
        index=False,
    )

    print("\nSaved:")
    print(f"  {SUMMARY_BY_FILE_PATH}")
    print(f"  {OVERALL_SUMMARY_PATH}")
    print("\nOverall summary:")
    for key, value in overall.items():
        print(f"  {key}: {value}")

    if overall["n_filled_outside_audit"] != 0:
        raise RuntimeError(
            "At least one accepted filled value is outside "
            "the frozen audit interval."
        )


if __name__ == "__main__":
    main()
