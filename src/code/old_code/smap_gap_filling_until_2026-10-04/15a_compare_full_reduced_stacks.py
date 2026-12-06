#!/usr/bin/env python3
"""
15a_compare_full_reduced_stacks.py

Compare full and reduced stacking frameworks using several meta-models.

Frameworks
----------
full:
    centroid ordinary kriging
    regression kriging
    same-day nearest neighbor
    XGBoost
    Histogram GBDT
    Random Forest

reduced:
    same-day nearest neighbor
    XGBoost
    Histogram GBDT
    Random Forest

gated:
    Use the full stack only when both kriging predictions are finite and
    inside the configured audit interval. Otherwise use the corresponding
    reduced stack.

Meta-models
-----------
ridge
lasso
elastic_net
hist_gbdt
random_forest

Data design
-----------
Development/meta-training:
    2024 spatial-block out-of-fold base predictions already produced by the
    existing workflow.

Independent evaluation:
    2025 random-cell and spatial-block artificial holdouts.

Operational stress test:
    2020-07-06 AM and 2024-03-09 AM original gaps, for which prior diagnostics
    found unstable kriging predictions. No accuracy metric is calculated for
    original gaps because their true SMAP values are unavailable; only output
    ranges and out-of-range counts are reported.

This script does not overwrite the current ridge model or final gap-filled
products. It writes all outputs to a new comparison directory.
"""

from __future__ import annotations

import json
import math
import os
import re
import warnings
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable

import joblib
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.ensemble import (
    HistGradientBoostingRegressor,
    RandomForestRegressor,
)
from sklearn.impute import SimpleImputer
from sklearn.linear_model import ElasticNet, Lasso, Ridge
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score,
)
from sklearn.model_selection import (
    GridSearchCV,
    GroupKFold,
    cross_val_predict,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


# =============================================================================
# Paths
# =============================================================================

def find_project_root() -> Path:
    """Resolve the repository root from the environment or script location."""
    configured = os.environ.get("SMAP_PROJECT_ROOT")

    if configured:
        root = Path(configured).expanduser().resolve()
        if root.is_dir():
            return root

    script_path = Path(__file__).resolve()

    for candidate in [script_path.parent, *script_path.parents]:
        if (
            (candidate / "environment.yml").exists()
            and (candidate / "src").is_dir()
        ):
            return candidate

    # Preserve compatibility with the repository's established script layout:
    # <root>/src/code/smap_gap_filling/<script>.py
    try:
        return script_path.parents[3]
    except IndexError as exc:
        raise RuntimeError(
            "Could not determine the project root. Set SMAP_PROJECT_ROOT."
        ) from exc


PROJECT_ROOT = find_project_root()

GAP_FILLING_DIR = (
    PROJECT_ROOT
    / "src"
    / "data"
    / "processed"
    / "smap_gap_filling"
)

VALIDATION_DIR = GAP_FILLING_DIR / "05_gapfill_model_validation"
TEST_DIR = GAP_FILLING_DIR / "06_selected_methods_test"
OPERATIONAL_DIR = GAP_FILLING_DIR / "07_gapfill_predictions"
COMPLETE_INPUT_DIR = GAP_FILLING_DIR / "03_full_smap_iem_data"

META_TABLE_PATH = (
    VALIDATION_DIR
    / "stacking"
    / "meta_training_table.csv"
)

TEST_HOLDOUT_PATH = (
    TEST_DIR
    / "holdouts"
    / "test_holdouts_2025.csv"
)

TEST_ML_PATH = (
    TEST_DIR
    / "ml"
    / "ml_selected_test_predictions.csv"
)

TEST_INTERP_PATH = (
    TEST_DIR
    / "interpolation"
    / "interpolation_selected_test_predictions.csv"
)

OPERATIONAL_ML_PATH = (
    OPERATIONAL_DIR
    / "ml"
    / "ml_gapfill_predictions.csv"
)

OPERATIONAL_INTERP_PATH = (
    OPERATIONAL_DIR
    / "interpolation"
    / "interpolation_gapfill_predictions.csv"
)

OUT_DIR = (
    TEST_DIR
    / "stacking_framework_comparison"
)

MODEL_DIR = OUT_DIR / "models"
OUT_DIR.mkdir(parents=True, exist_ok=True)
MODEL_DIR.mkdir(parents=True, exist_ok=True)


# =============================================================================
# Configuration
# =============================================================================

TARGET = "soil_moisture"
KEY = "smap_pixel_key"

RANDOM_STATE = 1234
N_GROUP_FOLDS = 5

# Number of simultaneous sklearn fits. Each fit itself uses one CPU.
CV_N_JOBS = int(os.environ.get("STACK_CV_JOBS", "6"))

# Read large prediction files in chunks.
CHUNK_SIZE = 1_000_000

# Physical/audit interval used only for the gated decision and diagnostics.
# No value is clipped by this script.
GI_AUDIT_MIN = 0.0
GI_AUDIT_MAX = 0.7

RUN_OPERATIONAL_STRESS_TEST = (
    os.environ.get("STACK_RUN_OPERATIONAL_STRESS", "1")
    .strip()
    .lower()
    not in {"0", "false", "no"}
)
OPERATIONAL_STRESS_RETRIEVALS = [
    ("2020-07-06", "am"),
    ("2024-03-09", "am"),
]

BASE_PREDICTION_COLUMNS = [
    "pred_centroid_ordinary_kriging",
    "pred_nearest_neighbor_same_day",
    "pred_regression_kriging",
    "pred_xgboost",
    "pred_hist_gbdt",
    "pred_random_forest",
]

FULL_BASE_COLUMNS = [
    "pred_centroid_ordinary_kriging",
    "pred_nearest_neighbor_same_day",
    "pred_regression_kriging",
    "pred_xgboost",
    "pred_hist_gbdt",
    "pred_random_forest",
]

REDUCED_BASE_COLUMNS = [
    "pred_nearest_neighbor_same_day",
    "pred_xgboost",
    "pred_hist_gbdt",
    "pred_random_forest",
]

META_CONTEXT_COLUMNS = [
    "x",
    "y",
    "sin_doy",
    "cos_doy",
    "pass_pm",
]

FRAMEWORK_FEATURES = {
    "full": FULL_BASE_COLUMNS + META_CONTEXT_COLUMNS,
    "reduced": REDUCED_BASE_COLUMNS + META_CONTEXT_COLUMNS,
}

META_MODEL_NAMES = [
    "ridge",
    "lasso",
    "elastic_net",
    "hist_gbdt",
    "random_forest",
]


# =============================================================================
# Utility functions
# =============================================================================

def require_file(path: Path) -> None:
    if not path.is_file():
        raise FileNotFoundError(f"Required file not found: {path}")


def find_first(
    columns: Iterable[str],
    candidates: Iterable[str],
) -> str | None:
    column_set = set(columns)
    return next(
        (candidate for candidate in candidates if candidate in column_set),
        None,
    )


def normalize_date(series: pd.Series) -> pd.Series:
    return pd.to_datetime(
        series,
        errors="coerce",
    ).dt.strftime("%Y-%m-%d")


def normalize_pass(series: pd.Series) -> pd.Series:
    return (
        series.astype(str)
        .str.strip()
        .str.lower()
    )


def normalize_method(value: object) -> str:
    name = str(value).strip().lower()
    name = name.replace(" ", "_").replace("-", "_")

    aliases = {
        "ordinary_kriging": "centroid_ordinary_kriging",
        "centroid_ok": "centroid_ordinary_kriging",
        "nearest_neighbor": "nearest_neighbor_same_day",
        "same_day_nearest_neighbor": "nearest_neighbor_same_day",
        "histogram_gradient_boosting": "hist_gbdt",
        "hist_gradient_boosting": "hist_gbdt",
        "histgradientboosting": "hist_gbdt",
        "randomforest": "random_forest",
    }

    return aliases.get(name, name)


def add_temporal_features(frame: pd.DataFrame) -> pd.DataFrame:
    result = frame.copy()
    date = pd.to_datetime(result["date"], errors="coerce")
    doy = date.dt.dayofyear.astype(float)

    result["sin_doy"] = np.sin(
        2.0 * np.pi * doy / 366.0
    )
    result["cos_doy"] = np.cos(
        2.0 * np.pi * doy / 366.0
    )
    result["pass_pm"] = (
        normalize_pass(result["pass"]).eq("pm")
    ).astype(float)

    return result


def calculate_metrics(
    observed: np.ndarray | pd.Series,
    predicted: np.ndarray | pd.Series,
) -> dict[str, float | int]:
    y_true = np.asarray(observed, dtype=float)
    y_pred = np.asarray(predicted, dtype=float)

    valid = np.isfinite(y_true) & np.isfinite(y_pred)

    if valid.sum() == 0:
        return {
            "n": 0,
            "rmse": np.nan,
            "ubrmse": np.nan,
            "mae": np.nan,
            "bias": np.nan,
            "r2": np.nan,
        }

    y_true = y_true[valid]
    y_pred = y_pred[valid]
    error = y_pred - y_true

    rmse = float(np.sqrt(np.mean(np.square(error))))
    bias = float(np.mean(error))

    return {
        "n": int(len(y_true)),
        "rmse": rmse,
        "ubrmse": float(
            np.sqrt(
                max(
                    0.0,
                    rmse**2 - bias**2,
                )
            )
        ),
        "mae": float(mean_absolute_error(y_true, y_pred)),
        "bias": bias,
        "r2": (
            float(r2_score(y_true, y_pred))
            if len(y_true) >= 2
            else np.nan
        ),
    }


def calculate_group_metrics(
    frame: pd.DataFrame,
    prediction_column: str,
    *,
    group_columns: list[str],
    framework: str,
    meta_model: str,
    split: str,
) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []

    for group_key, group in frame.groupby(
        group_columns,
        observed=True,
        sort=True,
    ):
        if not isinstance(group_key, tuple):
            group_key = (group_key,)

        row = dict(zip(group_columns, group_key))
        row.update(
            {
                "split": split,
                "framework": framework,
                "meta_model": meta_model,
                **calculate_metrics(
                    group["observed"],
                    group[prediction_column],
                ),
            }
        )
        rows.append(row)

    return pd.DataFrame(rows)


def write_csv(
    frame: pd.DataFrame,
    filename: str,
) -> Path:
    path = OUT_DIR / filename
    frame.to_csv(path, index=False)
    print(f"[saved] {path}")
    return path


# =============================================================================
# Input construction
# =============================================================================

def load_validation_meta_table() -> pd.DataFrame:
    require_file(META_TABLE_PATH)

    print(f"\nReading 2024 meta table:\n  {META_TABLE_PATH}")
    frame = pd.read_csv(
        META_TABLE_PATH,
        low_memory=False,
    )

    required = {
        "date",
        "pass",
        KEY,
        TARGET,
        *BASE_PREDICTION_COLUMNS,
        "x",
        "y",
    }

    missing = required - set(frame.columns)

    if missing:
        raise ValueError(
            "The 2024 meta table is missing required columns: "
            f"{sorted(missing)}"
        )

    frame["date"] = normalize_date(frame["date"])
    frame["pass"] = normalize_pass(frame["pass"])
    frame[KEY] = frame[KEY].astype(str)

    frame = add_temporal_features(frame)
    frame["observed"] = pd.to_numeric(
        frame[TARGET],
        errors="coerce",
    )

    numeric_columns = (
        BASE_PREDICTION_COLUMNS
        + META_CONTEXT_COLUMNS
        + ["observed"]
    )

    for column in numeric_columns:
        frame[column] = pd.to_numeric(
            frame[column],
            errors="coerce",
        )

    frame["date_pass_group"] = (
        frame["date"].astype(str)
        + "_"
        + frame["pass"].astype(str)
    )

    # Current workflow builds the meta model from 2024 spatial-block
    # predictions. If a holdout column happens to exist, enforce that choice.
    if "holdout_mode" in frame.columns:
        frame = frame[
            frame["holdout_mode"].eq("spatial_block")
        ].copy()

    print(f"2024 rows: {len(frame):,}")
    print(
        "2024 date-pass groups: "
        f"{frame['date_pass_group'].nunique():,}"
    )

    return frame.reset_index(drop=True)


def pivot_long_prediction_file(
    path: Path,
    *,
    method_column_candidates: tuple[str, ...],
    expected_methods: list[str],
    label: str,
) -> pd.DataFrame:
    require_file(path)

    header = pd.read_csv(
        path,
        nrows=0,
    ).columns.tolist()

    method_column = find_first(
        header,
        method_column_candidates,
    )

    prediction_column = find_first(
        header,
        ("prediction", "pred", "y_pred"),
    )

    required_id_columns = [
        "holdout_mode",
        "date",
        "pass",
        KEY,
    ]

    missing_id = [
        column
        for column in required_id_columns
        if column not in header
    ]

    if method_column is None:
        raise ValueError(
            f"Could not identify a method/model column in {path}."
        )

    if prediction_column is None:
        raise ValueError(
            f"Could not identify a prediction column in {path}."
        )

    if missing_id:
        raise ValueError(
            f"{path} is missing identifier columns: {missing_id}"
        )

    usecols = [
        *required_id_columns,
        method_column,
        prediction_column,
    ]

    parts: list[pd.DataFrame] = []

    print(f"\nReading {label} test predictions:\n  {path}")

    for chunk_number, chunk in enumerate(
        pd.read_csv(
            path,
            usecols=usecols,
            chunksize=CHUNK_SIZE,
            low_memory=False,
        ),
        start=1,
    ):
        chunk[method_column] = (
            chunk[method_column]
            .map(normalize_method)
        )

        chunk = chunk[
            chunk[method_column].isin(expected_methods)
        ].copy()

        if chunk.empty:
            continue

        chunk["date"] = normalize_date(chunk["date"])
        chunk["pass"] = normalize_pass(chunk["pass"])
        chunk[KEY] = chunk[KEY].astype(str)
        chunk[prediction_column] = pd.to_numeric(
            chunk[prediction_column],
            errors="coerce",
        )

        parts.append(chunk)

        if chunk_number % 5 == 0:
            print(
                f"  scanned approximately "
                f"{chunk_number * CHUNK_SIZE:,} rows"
            )

    if not parts:
        raise RuntimeError(
            f"No expected {label} predictions were found in {path}."
        )

    long_frame = pd.concat(
        parts,
        ignore_index=True,
    )

    wide = long_frame.pivot_table(
        index=required_id_columns,
        columns=method_column,
        values=prediction_column,
        aggfunc="first",
        dropna=False,
    ).reset_index()

    wide.columns.name = None

    for method in expected_methods:
        if method not in wide.columns:
            wide[method] = np.nan

    wide = wide.rename(
        columns={
            method: f"pred_{method}"
            for method in expected_methods
        }
    )

    print(f"{label} wide rows: {len(wide):,}")
    return wide


def load_test_meta_table() -> pd.DataFrame:
    require_file(TEST_HOLDOUT_PATH)

    anchor_columns = [
        "holdout_mode",
        "date",
        "pass",
        KEY,
        "observed",
        "x",
        "y",
    ]

    print(f"\nReading 2025 holdouts:\n  {TEST_HOLDOUT_PATH}")
    anchor = pd.read_csv(
        TEST_HOLDOUT_PATH,
        usecols=anchor_columns,
        low_memory=False,
    )

    anchor["date"] = normalize_date(anchor["date"])
    anchor["pass"] = normalize_pass(anchor["pass"])
    anchor[KEY] = anchor[KEY].astype(str)
    anchor["observed"] = pd.to_numeric(
        anchor["observed"],
        errors="coerce",
    )
    anchor["x"] = pd.to_numeric(
        anchor["x"],
        errors="coerce",
    )
    anchor["y"] = pd.to_numeric(
        anchor["y"],
        errors="coerce",
    )
    anchor = add_temporal_features(anchor)

    ml = pivot_long_prediction_file(
        TEST_ML_PATH,
        method_column_candidates=("model", "method"),
        expected_methods=[
            "xgboost",
            "hist_gbdt",
            "random_forest",
        ],
        label="ML",
    )

    interpolation = pivot_long_prediction_file(
        TEST_INTERP_PATH,
        method_column_candidates=("method", "model"),
        expected_methods=[
            "centroid_ordinary_kriging",
            "nearest_neighbor_same_day",
            "regression_kriging",
        ],
        label="interpolation",
    )

    identifiers = [
        "holdout_mode",
        "date",
        "pass",
        KEY,
    ]

    frame = (
        anchor.merge(
            ml,
            on=identifiers,
            how="left",
            validate="one_to_one",
        )
        .merge(
            interpolation,
            on=identifiers,
            how="left",
            validate="one_to_one",
        )
    )

    numeric_columns = (
        BASE_PREDICTION_COLUMNS
        + META_CONTEXT_COLUMNS
        + ["observed"]
    )

    for column in numeric_columns:
        frame[column] = pd.to_numeric(
            frame[column],
            errors="coerce",
        )

    frame["date_pass_group"] = (
        frame["date"].astype(str)
        + "_"
        + frame["pass"].astype(str)
    )

    print(f"2025 rows: {len(frame):,}")
    print(
        frame["holdout_mode"]
        .value_counts(dropna=False)
        .to_string()
    )

    return frame.reset_index(drop=True)


# =============================================================================
# Meta-model specifications
# =============================================================================

@dataclass(frozen=True)
class ModelSpecification:
    estimator: Pipeline
    parameter_grid: dict[str, list[Any]]


def get_model_specification(
    model_name: str,
) -> ModelSpecification:
    if model_name == "ridge":
        return ModelSpecification(
            estimator=Pipeline(
                [
                    (
                        "imputer",
                        SimpleImputer(
                            strategy="median",
                            keep_empty_features=True,
                        ),
                    ),
                    ("scaler", StandardScaler()),
                    (
                        "model",
                        Ridge(
                            fit_intercept=True,
                            random_state=RANDOM_STATE,
                        ),
                    ),
                ]
            ),
            parameter_grid={
                "model__alpha": [
                    0.01,
                    0.1,
                    1.0,
                    10.0,
                    100.0,
                ],
            },
        )

    if model_name == "lasso":
        return ModelSpecification(
            estimator=Pipeline(
                [
                    (
                        "imputer",
                        SimpleImputer(
                            strategy="median",
                            keep_empty_features=True,
                        ),
                    ),
                    ("scaler", StandardScaler()),
                    (
                        "model",
                        Lasso(
                            fit_intercept=True,
                            max_iter=50_000,
                            selection="cyclic",
                            random_state=RANDOM_STATE,
                        ),
                    ),
                ]
            ),
            parameter_grid={
                "model__alpha": [
                    1e-6,
                    1e-5,
                    1e-4,
                    1e-3,
                    1e-2,
                ],
            },
        )

    if model_name == "elastic_net":
        return ModelSpecification(
            estimator=Pipeline(
                [
                    (
                        "imputer",
                        SimpleImputer(
                            strategy="median",
                            keep_empty_features=True,
                        ),
                    ),
                    ("scaler", StandardScaler()),
                    (
                        "model",
                        ElasticNet(
                            fit_intercept=True,
                            max_iter=50_000,
                            selection="cyclic",
                            random_state=RANDOM_STATE,
                        ),
                    ),
                ]
            ),
            parameter_grid={
                "model__alpha": [
                    1e-5,
                    1e-4,
                    1e-3,
                ],
                "model__l1_ratio": [
                    0.25,
                    0.75,
                ],
            },
        )

    if model_name == "hist_gbdt":
        return ModelSpecification(
            estimator=Pipeline(
                [
                    (
                        "imputer",
                        SimpleImputer(
                            strategy="median",
                            keep_empty_features=True,
                        ),
                    ),
                    (
                        "model",
                        HistGradientBoostingRegressor(
                            learning_rate=0.04,
                            max_iter=350,
                            random_state=RANDOM_STATE,
                            early_stopping=False,
                        ),
                    ),
                ]
            ),
            parameter_grid={
                "model__max_leaf_nodes": [15, 31],
                "model__l2_regularization": [0.05],
            },
        )

    if model_name == "random_forest":
        return ModelSpecification(
            estimator=Pipeline(
                [
                    (
                        "imputer",
                        SimpleImputer(
                            strategy="median",
                            keep_empty_features=True,
                        ),
                    ),
                    (
                        "model",
                        RandomForestRegressor(
                            n_estimators=180,
                            random_state=RANDOM_STATE,
                            n_jobs=1,
                            max_depth=None,
                        ),
                    ),
                ]
            ),
            parameter_grid={
                "model__max_features": ["sqrt"],
                "model__min_samples_leaf": [2, 5],
            },
        )

    raise ValueError(f"Unknown meta-model: {model_name}")


# =============================================================================
# Framework training and evaluation
# =============================================================================

def complete_feature_mask(
    frame: pd.DataFrame,
    feature_columns: list[str],
) -> pd.Series:
    numeric = frame[feature_columns].apply(
        pd.to_numeric,
        errors="coerce",
    )
    return np.isfinite(numeric).all(axis=1)


def gi_validity_mask(frame: pd.DataFrame) -> pd.Series:
    centroid = pd.to_numeric(
        frame["pred_centroid_ordinary_kriging"],
        errors="coerce",
    )
    regression = pd.to_numeric(
        frame["pred_regression_kriging"],
        errors="coerce",
    )

    return (
        np.isfinite(centroid)
        & np.isfinite(regression)
        & centroid.between(
            GI_AUDIT_MIN,
            GI_AUDIT_MAX,
            inclusive="both",
        )
        & regression.between(
            GI_AUDIT_MIN,
            GI_AUDIT_MAX,
            inclusive="both",
        )
    )


@dataclass
class FittedCandidate:
    framework: str
    meta_model: str
    feature_columns: list[str]
    estimator: Pipeline
    oof_prediction: np.ndarray
    best_params: dict[str, Any]
    grouped_cv_rmse: float


def train_candidate(
    validation: pd.DataFrame,
    *,
    framework: str,
    meta_model: str,
) -> FittedCandidate:
    feature_columns = FRAMEWORK_FEATURES[framework]

    mask = (
        complete_feature_mask(
            validation,
            feature_columns,
        )
        & np.isfinite(validation["observed"])
    )

    subset = validation.loc[mask].copy()

    if subset.empty:
        raise RuntimeError(
            f"No complete rows for {framework}/{meta_model}."
        )

    X = subset[feature_columns].to_numpy(dtype=float)
    y = subset["observed"].to_numpy(dtype=float)
    groups = subset["date_pass_group"].astype(str).to_numpy()

    n_groups = pd.Series(groups).nunique()
    n_splits = min(N_GROUP_FOLDS, n_groups)

    if n_splits < 2:
        raise RuntimeError(
            f"Need at least two date-pass groups; found {n_groups}."
        )

    group_cv = GroupKFold(n_splits=n_splits)
    specification = get_model_specification(meta_model)

    print("\n" + "=" * 78)
    print(
        f"Tuning {framework} framework with "
        f"{meta_model} meta-model"
    )
    print("=" * 78)
    print(f"Rows: {len(subset):,}")
    print(f"Groups: {n_groups:,}")
    print(f"Features: {feature_columns}")

    search = GridSearchCV(
        estimator=specification.estimator,
        param_grid=specification.parameter_grid,
        scoring="neg_root_mean_squared_error",
        cv=group_cv,
        n_jobs=CV_N_JOBS,
        refit=True,
        return_train_score=False,
        verbose=1,
    )

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        search.fit(
            X,
            y,
            groups=groups,
        )

    best_estimator = search.best_estimator_
    best_params = search.best_params_
    grouped_cv_rmse = float(-search.best_score_)

    print(f"Best grouped-CV RMSE: {grouped_cv_rmse:.8f}")
    print(f"Best parameters: {best_params}")

    # Generate grouped out-of-fold predictions with the selected
    # hyperparameters. The independent 2025 test remains the final unbiased
    # evaluation.
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        oof = cross_val_predict(
            clone(best_estimator),
            X,
            y,
            groups=groups,
            cv=group_cv,
            method="predict",
            n_jobs=CV_N_JOBS,
            verbose=1,
        )

    # Refit the selected estimator on all available 2024 rows.
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        best_estimator.fit(X, y)

    complete_oof = np.full(
        len(validation),
        np.nan,
        dtype=float,
    )
    complete_oof[mask.to_numpy()] = oof

    return FittedCandidate(
        framework=framework,
        meta_model=meta_model,
        feature_columns=feature_columns,
        estimator=best_estimator,
        oof_prediction=complete_oof,
        best_params=best_params,
        grouped_cv_rmse=grouped_cv_rmse,
    )


def predict_candidate(
    candidate: FittedCandidate,
    frame: pd.DataFrame,
) -> np.ndarray:
    mask = complete_feature_mask(
        frame,
        candidate.feature_columns,
    )

    prediction = np.full(
        len(frame),
        np.nan,
        dtype=float,
    )

    if mask.any():
        X = frame.loc[
            mask,
            candidate.feature_columns,
        ].to_numpy(dtype=float)

        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            prediction[mask.to_numpy()] = (
                candidate.estimator.predict(X)
            )

    return prediction


def extract_linear_coefficients(
    candidate: FittedCandidate,
) -> pd.DataFrame:
    pipeline = candidate.estimator
    model = pipeline.named_steps.get("model")

    if not hasattr(model, "coef_"):
        return pd.DataFrame()

    coefficients = np.asarray(
        model.coef_,
        dtype=float,
    ).reshape(-1)

    result = pd.DataFrame(
        {
            "framework": candidate.framework,
            "meta_model": candidate.meta_model,
            "feature": candidate.feature_columns,
            "coefficient": coefficients,
            "absolute_coefficient": np.abs(coefficients),
        }
    )

    result["intercept"] = float(
        np.asarray(model.intercept_).reshape(-1)[0]
    )

    return result.sort_values(
        "absolute_coefficient",
        ascending=False,
    ).reset_index(drop=True)


# =============================================================================
# Operational stress-test construction
# =============================================================================

def parse_date_from_filename(path: Path) -> str:
    match = re.search(r"(\d{8})", path.name)

    if not match:
        raise ValueError(
            f"Could not parse date from {path.name}"
        )

    return pd.to_datetime(
        match.group(1),
        format="%Y%m%d",
    ).strftime("%Y-%m-%d")


def find_complete_file(
    date: str,
    pass_name: str,
) -> Path:
    compact_date = date.replace("-", "")
    folder = (
        COMPLETE_INPUT_DIR
        / pass_name
        / "complete"
    )

    exact = (
        folder
        / f"smap_iem_{pass_name}_complete_{compact_date}.csv"
    )

    if exact.is_file():
        return exact

    matches = sorted(
        folder.glob(f"*{compact_date}*.csv")
    )

    if not matches:
        raise FileNotFoundError(
            f"No complete input file found for "
            f"{date} {pass_name.upper()} under {folder}"
        )

    return matches[0]


def read_operational_anchor() -> pd.DataFrame:
    frames: list[pd.DataFrame] = []

    for date, pass_name in OPERATIONAL_STRESS_RETRIEVALS:
        path = find_complete_file(
            date,
            pass_name,
        )

        header = pd.read_csv(
            path,
            nrows=0,
        ).columns.tolist()

        target_column = find_first(
            header,
            (TARGET, "smap", "observed"),
        )

        key_column = find_first(
            header,
            (KEY, "pixel_id"),
        )

        if target_column is None or key_column is None:
            raise ValueError(
                f"Could not identify target/key columns in {path}"
            )

        usecols = [
            key_column,
            target_column,
            "x",
            "y",
        ]

        frame = pd.read_csv(
            path,
            usecols=usecols,
            low_memory=False,
        )

        frame = frame.rename(
            columns={
                key_column: KEY,
                target_column: TARGET,
            }
        )

        frame[KEY] = frame[KEY].astype(str)
        frame[TARGET] = pd.to_numeric(
            frame[TARGET],
            errors="coerce",
        )
        frame = frame[
            frame[TARGET].isna()
        ].copy()

        frame.insert(0, "date", date)
        frame.insert(1, "pass", pass_name)

        frames.append(frame)

    anchor = pd.concat(
        frames,
        ignore_index=True,
    )

    anchor = add_temporal_features(anchor)

    return anchor


def scan_operational_prediction_file(
    path: Path,
    *,
    method_column_candidates: tuple[str, ...],
    expected_methods: list[str],
    label: str,
) -> pd.DataFrame:
    require_file(path)

    header = pd.read_csv(
        path,
        nrows=0,
    ).columns.tolist()

    date_column = find_first(
        header,
        ("date", "retrieval_date"),
    )
    pass_column = find_first(
        header,
        ("pass", "smap_pass"),
    )
    key_column = find_first(
        header,
        (KEY, "pixel_id"),
    )
    method_column = find_first(
        header,
        method_column_candidates,
    )
    prediction_column = find_first(
        header,
        ("prediction", "pred", "y_pred"),
    )

    detected = {
        "date": date_column,
        "pass": pass_column,
        "key": key_column,
        "method": method_column,
        "prediction": prediction_column,
    }

    missing = [
        name
        for name, column in detected.items()
        if column is None
    ]

    if missing:
        raise ValueError(
            f"Could not identify {missing} columns in {path}.\n"
            f"Columns: {header}"
        )

    usecols = [
        str(date_column),
        str(pass_column),
        str(key_column),
        str(method_column),
        str(prediction_column),
    ]

    target_pairs = set(OPERATIONAL_STRESS_RETRIEVALS)
    parts: list[pd.DataFrame] = []

    print(f"\nScanning operational {label} predictions:\n  {path}")

    for chunk_number, chunk in enumerate(
        pd.read_csv(
            path,
            usecols=usecols,
            chunksize=CHUNK_SIZE,
            low_memory=False,
        ),
        start=1,
    ):
        normalized_date = normalize_date(
            chunk[str(date_column)]
        )
        normalized_pass = normalize_pass(
            chunk[str(pass_column)]
        )

        selected = pd.Series(
            False,
            index=chunk.index,
        )

        for date, pass_name in target_pairs:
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

        selected_chunk = chunk.loc[selected].copy()
        selected_chunk["date"] = normalized_date.loc[selected]
        selected_chunk["pass"] = normalized_pass.loc[selected]
        selected_chunk[KEY] = (
            selected_chunk[str(key_column)]
            .astype(str)
        )
        selected_chunk["method"] = (
            selected_chunk[str(method_column)]
            .map(normalize_method)
        )
        selected_chunk["prediction"] = pd.to_numeric(
            selected_chunk[str(prediction_column)],
            errors="coerce",
        )

        selected_chunk = selected_chunk[
            selected_chunk["method"].isin(expected_methods)
        ][
            [
                "date",
                "pass",
                KEY,
                "method",
                "prediction",
            ]
        ].copy()

        parts.append(selected_chunk)

        if chunk_number % 25 == 0:
            print(
                f"  scanned approximately "
                f"{chunk_number * CHUNK_SIZE:,} rows"
            )

    if not parts:
        raise RuntimeError(
            f"No operational {label} rows matched "
            f"{OPERATIONAL_STRESS_RETRIEVALS}"
        )

    long_frame = pd.concat(
        parts,
        ignore_index=True,
    )

    wide = long_frame.pivot_table(
        index=["date", "pass", KEY],
        columns="method",
        values="prediction",
        aggfunc="first",
        dropna=False,
    ).reset_index()

    wide.columns.name = None

    for method in expected_methods:
        if method not in wide.columns:
            wide[method] = np.nan

    return wide.rename(
        columns={
            method: f"pred_{method}"
            for method in expected_methods
        }
    )


def build_operational_stress_table() -> pd.DataFrame:
    anchor = read_operational_anchor()

    ml = scan_operational_prediction_file(
        OPERATIONAL_ML_PATH,
        method_column_candidates=("model", "method"),
        expected_methods=[
            "xgboost",
            "hist_gbdt",
            "random_forest",
        ],
        label="ML",
    )

    interpolation = scan_operational_prediction_file(
        OPERATIONAL_INTERP_PATH,
        method_column_candidates=("method", "model"),
        expected_methods=[
            "centroid_ordinary_kriging",
            "nearest_neighbor_same_day",
            "regression_kriging",
        ],
        label="interpolation",
    )

    identifiers = [
        "date",
        "pass",
        KEY,
    ]

    frame = (
        anchor.merge(
            ml,
            on=identifiers,
            how="left",
            validate="one_to_one",
        )
        .merge(
            interpolation,
            on=identifiers,
            how="left",
            validate="one_to_one",
        )
    )

    for column in (
        BASE_PREDICTION_COLUMNS
        + META_CONTEXT_COLUMNS
    ):
        frame[column] = pd.to_numeric(
            frame[column],
            errors="coerce",
        )

    print(
        "\nOperational stress rows: "
        f"{len(frame):,}"
    )

    return frame


# =============================================================================
# Reporting helpers
# =============================================================================

def create_range_summary(
    frame: pd.DataFrame,
    prediction_columns: dict[str, tuple[str, str]],
) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []

    for (
        date,
        pass_name,
    ), retrieval in frame.groupby(
        ["date", "pass"],
        observed=True,
        sort=True,
    ):
        for prediction_column, (
            framework,
            meta_model,
        ) in prediction_columns.items():
            values = pd.to_numeric(
                retrieval[prediction_column],
                errors="coerce",
            )
            finite = values[np.isfinite(values)]

            rows.append(
                {
                    "date": date,
                    "pass": pass_name,
                    "framework": framework,
                    "meta_model": meta_model,
                    "n_rows": len(retrieval),
                    "n_finite": len(finite),
                    "minimum": (
                        float(finite.min())
                        if len(finite)
                        else np.nan
                    ),
                    "maximum": (
                        float(finite.max())
                        if len(finite)
                        else np.nan
                    ),
                    "mean": (
                        float(finite.mean())
                        if len(finite)
                        else np.nan
                    ),
                    "standard_deviation": (
                        float(finite.std(ddof=0))
                        if len(finite)
                        else np.nan
                    ),
                    "n_below_0": int(
                        np.sum(finite < GI_AUDIT_MIN)
                    ),
                    "n_above_0_7": int(
                        np.sum(finite > GI_AUDIT_MAX)
                    ),
                }
            )

    return pd.DataFrame(rows)


def dataframe_to_latex_table(
    frame: pd.DataFrame,
    *,
    caption: str,
    label: str,
    columns: list[str],
) -> str:
    display = frame[columns].copy()

    for column in [
        "rmse",
        "ubrmse",
        "mae",
        "bias",
        "r2",
    ]:
        if column in display.columns:
            display[column] = display[column].map(
                lambda value: (
                    f"{value:.6f}"
                    if pd.notna(value)
                    else ""
                )
            )

    return display.to_latex(
        index=False,
        escape=True,
        caption=caption,
        label=label,
        longtable=False,
        bold_rows=False,
    )


def write_report(
    validation_metrics: pd.DataFrame,
    test_metrics: pd.DataFrame,
    operational_ranges: pd.DataFrame,
    selected_parameters: pd.DataFrame,
    best_full: str,
    best_reduced: str,
) -> Path:
    lines = [
        "Full, reduced, and gated stacking comparison",
        "=" * 78,
        "",
        "Framework definitions",
        "-" * 78,
        (
            "full: centroid OK + RK + same-day NN + XGBoost + "
            "Histogram GBDT + Random Forest"
        ),
        (
            "reduced: same-day NN + XGBoost + Histogram GBDT + "
            "Random Forest"
        ),
        (
            "gated: full when both kriging predictions are finite and "
            f"within [{GI_AUDIT_MIN}, {GI_AUDIT_MAX}]; otherwise reduced"
        ),
        "",
        f"Best full meta-model by 2024 grouped-CV RMSE: {best_full}",
        f"Best reduced meta-model by 2024 grouped-CV RMSE: {best_reduced}",
        "",
        "Selected hyperparameters",
        "-" * 78,
        selected_parameters.to_string(index=False),
        "",
        "2024 grouped out-of-fold validation metrics",
        "-" * 78,
        validation_metrics.to_string(index=False),
        "",
        "Independent 2025 test metrics",
        "-" * 78,
        test_metrics.to_string(index=False),
    ]

    if not operational_ranges.empty:
        lines.extend(
            [
                "",
                "Operational stress-test prediction ranges",
                "-" * 78,
                operational_ranges.to_string(index=False),
            ]
        )

    lines.extend(
        [
            "",
            "Interpretation notes",
            "-" * 78,
            (
                "The independent 2025 test metrics are the primary basis "
                "for comparing predictive accuracy."
            ),
            (
                "The operational stress test has no ground truth for the "
                "original gaps; it is used only to assess numerical and "
                "physical stability."
            ),
            (
                "This script does not clip predictions and does not replace "
                "the current final gap-filled products."
            ),
        ]
    )

    path = OUT_DIR / "stacking_framework_comparison_report.txt"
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
    print("Full/reduced stacking and meta-model comparison")
    print("=" * 78)
    print(f"Project root: {PROJECT_ROOT}")
    print(f"Output:       {OUT_DIR}")
    print(f"CV jobs:      {CV_N_JOBS}")
    print(f"GI audit:     [{GI_AUDIT_MIN}, {GI_AUDIT_MAX}]")

    validation = load_validation_meta_table()
    test = load_test_meta_table()

    # Keep a strict common target support for framework comparison.
    common_validation_mask = (
        complete_feature_mask(
            validation,
            FRAMEWORK_FEATURES["full"],
        )
        & np.isfinite(validation["observed"])
    )

    common_test_mask = (
        complete_feature_mask(
            test,
            FRAMEWORK_FEATURES["full"],
        )
        & np.isfinite(test["observed"])
    )

    print(
        "\nCommon validation support: "
        f"{common_validation_mask.sum():,}/"
        f"{len(validation):,}"
    )
    print(
        "Common 2025 test support: "
        f"{common_test_mask.sum():,}/"
        f"{len(test):,}"
    )

    if common_validation_mask.sum() == 0:
        raise RuntimeError(
            "No complete six-model rows in the 2024 meta table."
        )

    if common_test_mask.sum() == 0:
        raise RuntimeError(
            "No complete six-model rows in the 2025 test table."
        )

    # Restrict both frameworks to the same rows for a fair comparison.
    validation = validation.loc[
        common_validation_mask
    ].reset_index(drop=True)

    test = test.loc[
        common_test_mask
    ].reset_index(drop=True)

    candidates: dict[
        tuple[str, str],
        FittedCandidate,
    ] = {}

    validation_prediction_columns: dict[
        str,
        tuple[str, str],
    ] = {}

    test_prediction_columns: dict[
        str,
        tuple[str, str],
    ] = {}

    selected_parameter_rows: list[dict[str, Any]] = []
    coefficient_frames: list[pd.DataFrame] = []

    # Train full and reduced frameworks with every candidate meta-model.
    for framework in ["full", "reduced"]:
        for meta_model in META_MODEL_NAMES:
            candidate = train_candidate(
                validation,
                framework=framework,
                meta_model=meta_model,
            )

            candidates[
                (framework, meta_model)
            ] = candidate

            validation_column = (
                f"pred_{framework}_{meta_model}"
            )
            test_column = (
                f"pred_{framework}_{meta_model}"
            )

            validation[validation_column] = (
                candidate.oof_prediction
            )

            test[test_column] = predict_candidate(
                candidate,
                test,
            )

            validation_prediction_columns[
                validation_column
            ] = (framework, meta_model)

            test_prediction_columns[
                test_column
            ] = (framework, meta_model)

            model_path = (
                MODEL_DIR
                / f"{framework}_{meta_model}.joblib"
            )
            joblib.dump(
                candidate.estimator,
                model_path,
            )
            print(f"[saved] {model_path}")

            selected_parameter_rows.append(
                {
                    "framework": framework,
                    "meta_model": meta_model,
                    "grouped_cv_rmse": (
                        candidate.grouped_cv_rmse
                    ),
                    "best_parameters": json.dumps(
                        candidate.best_params,
                        sort_keys=True,
                    ),
                    "feature_columns": ";".join(
                        candidate.feature_columns
                    ),
                    "model_path": str(model_path),
                }
            )

            coefficients = extract_linear_coefficients(
                candidate
            )

            if not coefficients.empty:
                coefficient_frames.append(coefficients)

    selected_parameters = pd.DataFrame(
        selected_parameter_rows
    ).sort_values(
        ["framework", "grouped_cv_rmse"]
    ).reset_index(drop=True)

    best_full = (
        selected_parameters[
            selected_parameters["framework"].eq("full")
        ]
        .sort_values("grouped_cv_rmse")
        .iloc[0]["meta_model"]
    )

    best_reduced = (
        selected_parameters[
            selected_parameters["framework"].eq("reduced")
        ]
        .sort_values("grouped_cv_rmse")
        .iloc[0]["meta_model"]
    )

    # Add same-meta gated predictions.
    validation_gi_valid = gi_validity_mask(validation)
    test_gi_valid = gi_validity_mask(test)

    for meta_model in META_MODEL_NAMES:
        full_column = f"pred_full_{meta_model}"
        reduced_column = f"pred_reduced_{meta_model}"
        gated_column = f"pred_gated_{meta_model}"

        validation[gated_column] = np.where(
            validation_gi_valid,
            validation[full_column],
            validation[reduced_column],
        )

        test[gated_column] = np.where(
            test_gi_valid,
            test[full_column],
            test[reduced_column],
        )

        validation_prediction_columns[
            gated_column
        ] = ("gated", meta_model)

        test_prediction_columns[
            gated_column
        ] = ("gated", meta_model)

    # Add a hybrid that uses the independently best full and reduced
    # meta-models.
    best_gated_name = (
        f"best_full_{best_full}__"
        f"best_reduced_{best_reduced}"
    )
    best_gated_column = "pred_gated_best_components"

    validation[best_gated_column] = np.where(
        validation_gi_valid,
        validation[f"pred_full_{best_full}"],
        validation[f"pred_reduced_{best_reduced}"],
    )

    test[best_gated_column] = np.where(
        test_gi_valid,
        test[f"pred_full_{best_full}"],
        test[f"pred_reduced_{best_reduced}"],
    )

    validation_prediction_columns[
        best_gated_column
    ] = ("gated", best_gated_name)

    test_prediction_columns[
        best_gated_column
    ] = ("gated", best_gated_name)

    # -------------------------------------------------------------------------
    # Validation metrics
    # -------------------------------------------------------------------------
    validation_metric_rows: list[dict[str, Any]] = []
    validation_retrieval_frames: list[pd.DataFrame] = []

    for prediction_column, (
        framework,
        meta_model,
    ) in validation_prediction_columns.items():
        validation_metric_rows.append(
            {
                "split": "validation",
                "holdout_mode": "spatial_block",
                "framework": framework,
                "meta_model": meta_model,
                **calculate_metrics(
                    validation["observed"],
                    validation[prediction_column],
                ),
            }
        )

        validation_retrieval_frames.append(
            calculate_group_metrics(
                validation,
                prediction_column,
                group_columns=["date", "pass"],
                framework=framework,
                meta_model=meta_model,
                split="validation",
            )
        )

    validation_metrics = pd.DataFrame(
        validation_metric_rows
    ).sort_values(
        ["rmse", "mae"]
    ).reset_index(drop=True)

    validation_retrieval_metrics = pd.concat(
        validation_retrieval_frames,
        ignore_index=True,
    )

    # -------------------------------------------------------------------------
    # Independent 2025 metrics
    # -------------------------------------------------------------------------
    test_metric_rows: list[dict[str, Any]] = []
    test_retrieval_frames: list[pd.DataFrame] = []

    for prediction_column, (
        framework,
        meta_model,
    ) in test_prediction_columns.items():
        for holdout_mode, subset in test.groupby(
            "holdout_mode",
            observed=True,
            sort=True,
        ):
            test_metric_rows.append(
                {
                    "split": "test",
                    "holdout_mode": holdout_mode,
                    "framework": framework,
                    "meta_model": meta_model,
                    **calculate_metrics(
                        subset["observed"],
                        subset[prediction_column],
                    ),
                }
            )

        test_retrieval_frames.append(
            calculate_group_metrics(
                test,
                prediction_column,
                group_columns=[
                    "holdout_mode",
                    "date",
                    "pass",
                ],
                framework=framework,
                meta_model=meta_model,
                split="test",
            )
        )

    test_metrics = pd.DataFrame(
        test_metric_rows
    ).sort_values(
        [
            "holdout_mode",
            "rmse",
            "mae",
        ]
    ).reset_index(drop=True)

    test_retrieval_metrics = pd.concat(
        test_retrieval_frames,
        ignore_index=True,
    )

    # -------------------------------------------------------------------------
    # Save comparison data
    # -------------------------------------------------------------------------
    write_csv(
        selected_parameters,
        "selected_meta_model_parameters.csv",
    )

    write_csv(
        validation_metrics,
        "validation_framework_meta_model_metrics.csv",
    )

    write_csv(
        validation_retrieval_metrics,
        "validation_retrieval_metrics.csv",
    )

    write_csv(
        test_metrics,
        "test_framework_meta_model_metrics.csv",
    )

    write_csv(
        test_retrieval_metrics,
        "test_retrieval_metrics.csv",
    )

    if coefficient_frames:
        coefficients = pd.concat(
            coefficient_frames,
            ignore_index=True,
        )
        write_csv(
            coefficients,
            "linear_meta_model_coefficients.csv",
        )

    validation_output_columns = [
        "date",
        "pass",
        KEY,
        "observed",
        *validation_prediction_columns.keys(),
    ]

    test_output_columns = [
        "holdout_mode",
        "date",
        "pass",
        KEY,
        "observed",
        *test_prediction_columns.keys(),
    ]

    write_csv(
        validation[validation_output_columns],
        "validation_oof_predictions_wide.csv",
    )

    write_csv(
        test[test_output_columns],
        "test_predictions_wide.csv",
    )

    # Save a machine-readable feature contract.
    feature_contract = {
        "full": FRAMEWORK_FEATURES["full"],
        "reduced": FRAMEWORK_FEATURES["reduced"],
        "gi_audit_min": GI_AUDIT_MIN,
        "gi_audit_max": GI_AUDIT_MAX,
        "best_full_meta_model": best_full,
        "best_reduced_meta_model": best_reduced,
        "best_gated_name": best_gated_name,
    }

    feature_contract_path = (
        OUT_DIR / "stacking_feature_contract.json"
    )
    feature_contract_path.write_text(
        json.dumps(
            feature_contract,
            indent=2,
            sort_keys=True,
        ),
        encoding="utf-8",
    )
    print(f"[saved] {feature_contract_path}")

    # -------------------------------------------------------------------------
    # Operational stress test
    # -------------------------------------------------------------------------
    operational_ranges = pd.DataFrame()

    if RUN_OPERATIONAL_STRESS_TEST:
        operational = build_operational_stress_table()
        operational_prediction_columns: dict[
            str,
            tuple[str, str],
        ] = {}

        for framework in ["full", "reduced"]:
            for meta_model in META_MODEL_NAMES:
                candidate = candidates[
                    (framework, meta_model)
                ]

                column = (
                    f"pred_{framework}_{meta_model}"
                )

                operational[column] = predict_candidate(
                    candidate,
                    operational,
                )

                operational_prediction_columns[
                    column
                ] = (framework, meta_model)

        operational_gi_valid = gi_validity_mask(
            operational
        )

        operational["gi_full_stack_valid"] = (
            operational_gi_valid
        )

        for meta_model in META_MODEL_NAMES:
            column = f"pred_gated_{meta_model}"

            operational[column] = np.where(
                operational_gi_valid,
                operational[
                    f"pred_full_{meta_model}"
                ],
                operational[
                    f"pred_reduced_{meta_model}"
                ],
            )

            operational_prediction_columns[
                column
            ] = ("gated", meta_model)

        operational[best_gated_column] = np.where(
            operational_gi_valid,
            operational[
                f"pred_full_{best_full}"
            ],
            operational[
                f"pred_reduced_{best_reduced}"
            ],
        )

        operational_prediction_columns[
            best_gated_column
        ] = ("gated", best_gated_name)

        operational_ranges = create_range_summary(
            operational,
            operational_prediction_columns,
        ).sort_values(
            [
                "date",
                "pass",
                "framework",
                "meta_model",
            ]
        ).reset_index(drop=True)

        write_csv(
            operational_ranges,
            "operational_stress_prediction_ranges.csv",
        )

        operational_output_columns = [
            "date",
            "pass",
            KEY,
            "gi_full_stack_valid",
            *BASE_PREDICTION_COLUMNS,
            *operational_prediction_columns.keys(),
        ]

        write_csv(
            operational[operational_output_columns],
            "operational_stress_predictions_wide.csv",
        )

    # -------------------------------------------------------------------------
    # Text and LaTeX reports
    # -------------------------------------------------------------------------
    write_report(
        validation_metrics,
        test_metrics,
        operational_ranges,
        selected_parameters,
        best_full,
        best_reduced,
    )

    latex_parts = [
        "% Automatically generated by 15a_compare_full_reduced_stacks.py",
        dataframe_to_latex_table(
            validation_metrics,
            caption=(
                "Grouped out-of-fold 2024 spatial-block performance "
                "of the full, reduced, and gated stacking frameworks."
            ),
            label="tab:stack_framework_validation",
            columns=[
                "framework",
                "meta_model",
                "n",
                "rmse",
                "ubrmse",
                "mae",
                "bias",
                "r2",
            ],
        ),
    ]

    for holdout_mode in [
        "random_cell",
        "spatial_block",
    ]:
        subset = test_metrics[
            test_metrics["holdout_mode"].eq(
                holdout_mode
            )
        ].copy()

        latex_parts.append(
            dataframe_to_latex_table(
                subset,
                caption=(
                    "Independent 2025 "
                    f"{holdout_mode.replace('_', ' ')} performance "
                    "of the full, reduced, and gated stacking frameworks."
                ),
                label=(
                    "tab:stack_framework_test_"
                    + holdout_mode
                ),
                columns=[
                    "framework",
                    "meta_model",
                    "n",
                    "rmse",
                    "ubrmse",
                    "mae",
                    "bias",
                    "r2",
                ],
            )
        )

    latex_path = OUT_DIR / "stacking_framework_tables.tex"
    latex_path.write_text(
        "\n\n".join(latex_parts),
        encoding="utf-8",
    )
    print(f"[saved] {latex_path}")

    print("\n" + "=" * 78)
    print("Comparison completed successfully.")
    print(f"Best full meta-model:    {best_full}")
    print(f"Best reduced meta-model: {best_reduced}")
    print(f"Output directory:\n{OUT_DIR}")
    print("=" * 78)


if __name__ == "__main__":
    main()
