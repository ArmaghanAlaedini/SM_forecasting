#!/usr/bin/env python3
"""
gapfill_workflow_common.py

Shared Python helpers for the workflow scripts (05 onward).

This file is not run on its own. Scripts import from it, for example
    from gapfill_workflow_common import cfg, list_complete_files, read_complete_file

What it provides
    cfg                         the settings in 00_config.py
    stable_seed                 a reproducible random seed for one named step
    parse_date_from_filename    the YYYYMMDD date written in a file name
    file_id_from_path           the "<pass>/<file name>" identifier of a retrieval
    split_for_year              "train", "validation", "test", or "unused"
    list_complete_files         the daily complete tables (from 03), by year and pass
    add_basic_columns           date, year, month, day of year, sin_doy, cos_doy, pass_pm
    add_context_columns         sin_doy, cos_doy, pass_pm from the date and pass columns
    read_complete_file          one complete table with those columns added
    read_target_pixels          some columns of chosen pixels of many complete tables
    accuracy_metrics            RMSE, MAE, bias, unbiased RMSE, and R-squared on finite pairs
    field_bootstrap_rmse        RMSE resampled over whole date-pass fields
    load_lattice_with_grid      the lattice (from 01) with its row and column in the grid
    ML base models              build_ml_model, predict_in_chunks, training_sample_fingerprint
                                (08 tunes them, 13 refits the selected ones)
    stacking                    the base-model selection of 10, the stack input
                                columns, the gate, the routes, and the fitted
                                meta-models (11, 12, 15, and production)
    labels                      readable names of models, groups, and learners
    figure style                colors, journal_style, apply_figure_style, and
                                save_figure, shared by every figure so they match
                                the paper figures
"""

from __future__ import annotations

import hashlib
import importlib.util
import json
import re
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import TYPE_CHECKING, Any, Iterable

import numpy as np
import pandas as pd

if TYPE_CHECKING:
    import geopandas as gpd


# =============================================================================
# Configuration
# =============================================================================

def load_config():
    """Load 00_config.py from this folder.

    A file name that starts with a number cannot be imported with a normal
    import statement, so the file is loaded from its path instead.
    """
    config_path = Path(__file__).resolve().with_name("00_config.py")
    spec = importlib.util.spec_from_file_location(name="cfg", location=config_path)
    cfg = importlib.util.module_from_spec(spec=spec)
    spec.loader.exec_module(module=cfg)
    return cfg


cfg = load_config()


# =============================================================================
# Reproducible seeds
# =============================================================================

def stable_seed(*parts: object) -> int:
    """Turn the project seed and a few labels into one reproducible seed.

    For example stable_seed("validation", "am", "2024-05-01", "random_cell") always
    gives the same number, on every computer and in every run, but a different
    number than the same call with "pm". This lets every retrieval get its own
    random draw without the draws depending on the order files are processed.
    """
    text = "|".join([str(cfg.RANDOM_SEED), *(str(part) for part in parts)])
    digest = hashlib.blake2b(text.encode(encoding="utf-8"), digest_size=8).digest()
    return int.from_bytes(bytes=digest, byteorder="little") % (2**32 - 1)


# =============================================================================
# Files and dates
# =============================================================================

def parse_date_from_filename(path: Path) -> pd.Timestamp:
    """Read the YYYYMMDD date written in a file name."""
    match = re.search(pattern=r"(20\d{6})", string=path.name)
    if match is None:
        raise ValueError(f"No YYYYMMDD date in the file name {path.name}")
    return pd.to_datetime(arg=match.group(1), format="%Y%m%d")


def file_id_from_path(pass_name: str, path: Path) -> str:
    """Identifier of one retrieval, for example "am/smap_iem_am_complete_20240101.csv"."""
    return f"{pass_name.lower()}/{path.name}"


def split_for_year(year: int) -> str:
    """Role of a year in the study design."""
    if year in cfg.TRAIN_YEARS:
        return "train"
    if year == cfg.VALIDATION_YEAR:
        return "validation"
    if year == cfg.TEST_YEAR:
        return "test"
    return "unused"


def list_complete_files(
    years: Iterable[int] | None = None,
    passes: Iterable[str] | None = None,
) -> list[tuple[str, Path]]:
    """List the daily complete tables written by 03 as (pass, path) pairs.

    years and passes restrict the list; None means all. The list is sorted by
    pass and then by date.
    """
    wanted_years = None if years is None else {int(year) for year in years}
    wanted_passes = list(cfg.PASSES if passes is None else passes)
    files: list[tuple[str, Path]] = []

    for pass_name in wanted_passes:
        folder = cfg.FULL_SMAP_IEM_DIR / pass_name / "complete"
        if not folder.is_dir():
            raise FileNotFoundError(f"Missing folder of complete tables (run 03 first): {folder}")
        for path in sorted(folder.glob(pattern="*.csv")):
            if wanted_years is None or parse_date_from_filename(path=path).year in wanted_years:
                files.append((pass_name, path))

    if not files:
        raise FileNotFoundError(f"No complete tables found under {cfg.FULL_SMAP_IEM_DIR}")

    return files


# =============================================================================
# Reading complete tables
# =============================================================================

def add_basic_columns(frame: pd.DataFrame, pass_name: str, path: Path) -> pd.DataFrame:
    """Add the date, calendar, and pass columns used by every modeling script.

    The date comes from the table's date column, or from the file name where
    that column is missing. sin_doy and cos_doy use the fixed period
    DAY_OF_YEAR_PERIOD (366) in 00_config.py.
    """
    if cfg.KEY not in frame.columns:
        raise ValueError(f"{path} has no {cfg.KEY} column.")

    out = frame.loc[:, ~frame.columns.duplicated()].copy()

    file_date = parse_date_from_filename(path=path)
    if "date" in out.columns:
        date = pd.to_datetime(arg=out["date"], errors="coerce").fillna(value=file_date)
    else:
        date = pd.Series(data=file_date, index=out.index)

    out["date"] = pd.to_datetime(arg=date).dt.normalize()
    out["year"] = out["date"].dt.year.astype(int)
    out["month"] = out["date"].dt.month.astype(int)
    out["day_of_year"] = out["date"].dt.dayofyear.astype(int)
    out["pass"] = pass_name.lower()
    out = add_context_columns(frame=out)
    out["file_id"] = file_id_from_path(pass_name=pass_name, path=path)
    out[cfg.KEY] = out[cfg.KEY].astype(str)

    return out


def add_context_columns(frame: pd.DataFrame) -> pd.DataFrame:
    """Add sin_doy, cos_doy, and pass_pm, computed from the date and pass columns.

    The same function makes these predictors for the ML models (through
    add_basic_columns) and for the meta-models (11, 15, production), so they are
    identical everywhere. sin_doy and cos_doy use the fixed period
    DAY_OF_YEAR_PERIOD (366); pass_pm is 1 for PM and 0 for AM.
    """
    for column in ["date", "pass"]:
        if column not in frame.columns:
            raise ValueError(f"add_context_columns needs a {column} column.")
    out = frame.copy()
    day_of_year = pd.to_datetime(arg=out["date"]).dt.dayofyear.to_numpy(dtype=float)
    out["sin_doy"] = np.sin(2.0 * np.pi * day_of_year / cfg.DAY_OF_YEAR_PERIOD)
    out["cos_doy"] = np.cos(2.0 * np.pi * day_of_year / cfg.DAY_OF_YEAR_PERIOD)
    out["pass_pm"] = (out["pass"].astype(dtype=str).str.lower() == "pm").astype(int)
    return out


def read_complete_file(pass_name: str, path: Path, usecols: list[str] | None = None) -> pd.DataFrame:
    """Read one complete table (all columns, or only usecols) and add the basic columns.

    Columns in usecols that the file does not have are skipped here; the
    calling script decides whether a missing column is an error.
    """
    if usecols is None:
        raw = pd.read_csv(filepath_or_buffer=path, low_memory=False, dtype={cfg.KEY: str})
    else:
        header = pd.read_csv(filepath_or_buffer=path, nrows=0).columns
        existing = [column for column in dict.fromkeys(usecols) if column in header]
        raw = pd.read_csv(filepath_or_buffer=path, usecols=existing, low_memory=False, dtype={cfg.KEY: str})

    return add_basic_columns(frame=raw, pass_name=pass_name, path=path)


def _read_pixels_of_one_table(task: tuple[str, str, list[str], list[str]]) -> pd.DataFrame:
    """Chosen columns of chosen pixels of one complete table (runs in a worker process)."""
    pass_name, path_text, keys, columns = task
    frame = read_complete_file(pass_name=pass_name, path=Path(path_text), usecols=[cfg.KEY, *columns])
    return frame[frame[cfg.KEY].isin(values=set(keys))]


def read_target_pixels(targets: pd.DataFrame, columns: list[str], workers: int) -> pd.DataFrame:
    """Columns of the target pixels of many retrievals, read from the complete tables of 03.

    targets holds file_id, pass, and smap_pixel_key (one row per pixel); every
    retrieval is read once, in worker processes. The result has the basic
    columns of add_basic_columns plus the requested columns the tables have, one
    row per target pixel, sorted by file_id and pixel key so it is the same
    whenever the targets are.
    """
    distinct = targets[["file_id", "pass", cfg.KEY]].drop_duplicates()
    tasks = [
        (pass_name, str(cfg.get_complete_file_path_from_file_id(file_id=file_id)), group[cfg.KEY].tolist(), list(columns))
        for (file_id, pass_name), group in distinct.groupby(by=["file_id", "pass"])
    ]
    with ProcessPoolExecutor(max_workers=max(1, workers)) as pool:
        frames = list(pool.map(_read_pixels_of_one_table, tasks, chunksize=8))
    pixels = pd.concat(objs=frames, ignore_index=True)
    found = len(pixels)
    if found != len(distinct):
        raise RuntimeError(f"{len(distinct) - found} target pixels were not found in their complete tables. "
                           "07 and 03 disagree; rerun 07 after 03.")
    return pixels.sort_values(by=["file_id", cfg.KEY]).reset_index(drop=True)


# =============================================================================
# Accuracy metrics
# =============================================================================

def accuracy_metrics(observed: Iterable[float], predicted: Iterable[float]) -> dict[str, float | int]:
    """RMSE, MAE, bias (prediction minus observation), unbiased RMSE, and R-squared on finite pairs.

    The unbiased RMSE is the RMSE after removing the bias, sqrt(RMSE^2 - bias^2).
    """
    observed = np.asarray(a=observed, dtype=float)
    predicted = np.asarray(a=predicted, dtype=float)
    finite = np.isfinite(observed) & np.isfinite(predicted)
    observed, predicted = observed[finite], predicted[finite]
    if len(observed) == 0:
        return {"rmse": np.nan, "mae": np.nan, "bias": np.nan, "ubrmse": np.nan, "r2": np.nan, "n": 0}
    error = predicted - observed
    rmse = float(np.sqrt(np.mean(a=error ** 2)))
    bias = float(np.mean(a=error))
    total = float(np.sum(a=(observed - observed.mean()) ** 2))
    return {
        "rmse": rmse,
        "mae": float(np.mean(a=np.abs(error))),
        "bias": bias,
        "ubrmse": float(np.sqrt(max(rmse ** 2 - bias ** 2, 0.0))),
        "r2": float(1.0 - np.sum(a=error ** 2) / total) if total > 0 else np.nan,
        "n": int(len(observed)),
    }


def field_bootstrap_rmse(
    observed: np.ndarray,
    predictions: dict[str, np.ndarray],
    field_ids: np.ndarray,
    resamples: int,
    seed: int,
) -> tuple[dict[str, float], dict[str, np.ndarray], int]:
    """Pooled RMSE of several predictions, and the same RMSE in resamples of whole fields.

    The pixels of one date-pass field share that day's errors and are not
    independent, so the resampling unit is the field: each resample draws as
    many fields as there are, with replacement, and a field drawn twice counts
    twice. The squared errors are summed per field once, so every resample only
    reweights the fields, which is exact and fast. Every prediction must be
    finite on every row (score on common support).

    Returns the point RMSE per name, the resampled RMSEs per name (one value
    per resample, in the same resamples for every name, so differences between
    names can be read from them), and the number of fields.
    """
    observed = np.asarray(a=observed, dtype=float)
    fields, field_index = np.unique(ar=np.asarray(a=field_ids), return_inverse=True)
    counts = np.bincount(field_index, minlength=len(fields)).astype(dtype=float)
    generator = np.random.default_rng(seed=seed)
    draws = generator.integers(low=0, high=len(fields), size=(resamples, len(fields)))
    weights = np.stack([np.bincount(draw, minlength=len(fields)) for draw in draws]).astype(dtype=float)
    pixels_per_resample = weights @ counts

    point, resampled = {}, {}
    for name, predicted in predictions.items():
        squared_error = (np.asarray(a=predicted, dtype=float) - observed) ** 2
        if not np.isfinite(squared_error).all():
            raise ValueError(f"field_bootstrap_rmse needs finite predictions on every row; {name} has missing values.")
        sse = np.bincount(field_index, weights=squared_error, minlength=len(fields))
        point[name] = float(np.sqrt(sse.sum() / counts.sum()))
        resampled[name] = np.sqrt((weights @ sse) / pixels_per_resample)
    return point, resampled, len(fields)


# =============================================================================
# ML base models (08 tunes them, 13 refits the selected ones)
# =============================================================================

# Rows predicted at a time, to keep memory low on many target pixels.
PREDICTION_CHUNK_ROWS = 200_000


def normalize_parameters(parameters: dict) -> dict:
    """Undo what JSON does to the values (lists back to tuples for the layer sizes)."""
    out = dict(parameters)
    if "hidden_layer_sizes" in out and isinstance(out["hidden_layer_sizes"], list):
        out["hidden_layer_sizes"] = tuple(out["hidden_layer_sizes"])
    return out


def build_ml_model(model_name: str, parameters: dict, n_jobs: int):
    """Median imputation (+ scaling for the network) followed by the estimator.

    The imputer and scaler are part of the pipeline, so they learn their values
    from the training rows of each fit only. Every estimator gets RANDOM_SEED,
    so a refit with the same rows and settings gives the same model.
    """
    from sklearn.ensemble import ExtraTreesRegressor, HistGradientBoostingRegressor, RandomForestRegressor
    from sklearn.impute import SimpleImputer
    from sklearn.neural_network import MLPRegressor
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import StandardScaler

    settings = {**cfg.ML_FIXED_SETTINGS[model_name], **normalize_parameters(parameters=parameters)}
    seed = cfg.RANDOM_SEED
    if model_name == "random_forest":
        estimator = RandomForestRegressor(random_state=seed, n_jobs=n_jobs, **settings)
    elif model_name == "extra_trees":
        estimator = ExtraTreesRegressor(random_state=seed, n_jobs=n_jobs, **settings)
    elif model_name == "hist_gbdt":
        estimator = HistGradientBoostingRegressor(random_state=seed, **settings)
    elif model_name == "xgboost":
        from xgboost import XGBRegressor

        estimator = XGBRegressor(random_state=seed, n_jobs=n_jobs, **settings)
    elif model_name == "ffnn_mlp":
        estimator = MLPRegressor(random_state=seed, **settings)
    else:
        raise ValueError(f"Unknown ML model: {model_name}")

    # keep_empty_features keeps a predictor that is missing in every training
    # row (it becomes 0) instead of dropping it, so the column count never changes.
    steps = [("imputer", SimpleImputer(strategy="median", keep_empty_features=True))]
    if model_name == "ffnn_mlp":
        steps.append(("scaler", StandardScaler()))
    steps.append(("model", estimator))
    return Pipeline(steps=steps)


def predict_in_chunks(model: Any, features: pd.DataFrame) -> np.ndarray:
    """Predictions of many rows, a chunk at a time to keep memory low."""
    parts = [model.predict(X=features.iloc[start:start + PREDICTION_CHUNK_ROWS]) for start in range(0, len(features), PREDICTION_CHUNK_ROWS)]
    return np.concatenate(parts).astype(dtype=float) if parts else np.array(object=[], dtype=float)


def training_sample_fingerprint(sample: pd.DataFrame) -> str:
    """Short fingerprint of the training rows: which pixels and their observed values."""
    text = "\n".join(
        f"{file_id}|{key}|{value:.6g}"
        for file_id, key, value in zip(sample["file_id"], sample[cfg.KEY], sample[cfg.TARGET])
    )
    return hashlib.sha256(text.encode(encoding="utf-8")).hexdigest()[:16]


# =============================================================================
# Stacking (11, 12, 15, and production)
# =============================================================================
# The base predictions enter the stacks as columns pred_<learner>. The gate,
# the routes, and the fallback are defined once here, so the 2024 tuning (12),
# the 2025 test (15), and production choose values in exactly the same way.

STACK_NAMES = ["full", "reduced"]
FRAMEWORK_NAMES = ["full", "reduced", "gated"]
ROUTE_FULL = "full_stack"
ROUTE_REDUCED = "reduced_stack"
ROUTE_NONE = "none"


def prediction_column(learner: str) -> str:
    """Column of a base learner's prediction, for example "pred_xgboost"."""
    return f"pred_{learner}"


def fallback_route(column: str) -> str:
    """Route name of a fallback value, for example "fallback_nearest_neighbor_same_day"."""
    return "fallback_" + column.removeprefix("pred_")


def load_base_model_selection() -> dict:
    """The base-model selection written by 10 for SELECTION_HOLDOUT_MODE, checked.

    Stops when 10 has not run, when it ran for another design than the one
    in 00_config.py now, or when the selection is incomplete.
    """
    path = cfg.BASE_MODEL_SELECTION_PATH
    if not path.is_file():
        raise FileNotFoundError(f"Missing {path}. Run 10 first.")
    selection = json.loads(s=path.read_text(encoding="utf-8"))
    if selection.get("selection_holdout_mode") != cfg.SELECTION_HOLDOUT_MODE:
        raise RuntimeError(
            f"{path.name} was written for {selection.get('selection_holdout_mode')}, but SELECTION_HOLDOUT_MODE is "
            f"{cfg.SELECTION_HOLDOUT_MODE}. Run 10 again, then 11 onward."
        )
    group = selection.get("predictor_group")
    if group not in cfg.ML_FEATURE_GROUPS or selection.get("features") != cfg.ML_FEATURE_GROUPS[group]:
        raise RuntimeError(f"The predictor group in {path.name} does not match ML_FEATURE_GROUPS in 00_config.py. Run 08 to 10 again.")
    models = selection.get("ml_models", [])
    if len(models) != cfg.NUMBER_OF_SELECTED_ML_MODELS or any(not entry.get("hyperparameters") for entry in models):
        raise RuntimeError(f"{path.name} must list {cfg.NUMBER_OF_SELECTED_ML_MODELS} ML models with their tuned settings. Run 10 again.")
    learners = [entry["learner"] for entry in selection.get("gi_learners", [])]
    if sorted(learners) != sorted(cfg.GI_BASE_LEARNERS) or any(not entry.get("config_id") for entry in selection["gi_learners"]):
        raise RuntimeError(f"{path.name} must list every GI learner with its tuned setting. Run 09 select and 10 again.")
    selection["ml_models"] = sorted(models, key=lambda entry: entry["rank"])
    return selection


def selected_ml_models(selection: dict) -> list[str]:
    """Names of the selected ML models, best first."""
    return [entry["model"] for entry in selection["ml_models"]]


def stack_input_columns(selection: dict) -> dict[str, list[str]]:
    """Ordered input columns of the full and the reduced stack.

    full      every GI learner (order of GI_BASE_LEARNERS), the selected ML
              models (best first), then META_CONTEXT_FEATURES
    reduced   the same without the kriging learners
    """
    kriging = {prediction_column(learner=learner) for learner in cfg.KRIGING_BASE_LEARNERS}
    full = [prediction_column(learner=learner) for learner in cfg.GI_BASE_LEARNERS]
    full += [prediction_column(learner=model) for model in selected_ml_models(selection=selection)]
    full += list(cfg.META_CONTEXT_FEATURES)
    return {"full": full, "reduced": [column for column in full if column not in kriging]}


def fallback_columns(selection: dict) -> list[str]:
    """Base predictions tried in order when no stack gives an accepted value."""
    return [prediction_column(learner=learner) for learner in cfg.FALLBACK_GI_ORDER] + [
        prediction_column(learner=model) for model in selected_ml_models(selection=selection)
    ]


def in_audit_interval(values: Any) -> np.ndarray:
    """True where a value is finite and inside [SOIL_MOISTURE_AUDIT_MIN, SOIL_MOISTURE_AUDIT_MAX]."""
    values = np.asarray(a=values, dtype=float)
    return np.isfinite(values) & (values >= cfg.SOIL_MOISTURE_AUDIT_MIN) & (values <= cfg.SOIL_MOISTURE_AUDIT_MAX)


def finite_rows(frame: pd.DataFrame, columns: list[str]) -> np.ndarray:
    """True where every listed column is finite."""
    missing = [column for column in columns if column not in frame.columns]
    if missing:
        raise KeyError(f"Missing columns {missing}.")
    return np.isfinite(frame[columns].to_numpy(dtype=float)).all(axis=1)


def gate_is_open(frame: pd.DataFrame) -> np.ndarray:
    """True where both kriging predictions are finite and inside the audit interval."""
    open_rows = np.ones(shape=len(frame), dtype=bool)
    for learner in cfg.KRIGING_BASE_LEARNERS:
        open_rows &= in_audit_interval(values=frame[prediction_column(learner=learner)])
    return open_rows


def choose_values(
    framework: str,
    frame: pd.DataFrame,
    full_prediction: np.ndarray,
    reduced_prediction: np.ndarray,
    fallback: list[str],
) -> tuple[np.ndarray, np.ndarray]:
    """The value and route of every row under one framework (see PRODUCTION_STACKING_FRAMEWORK).

    full_prediction and reduced_prediction are the stack outputs, missing
    where a stack's inputs are not all finite. Values outside the audit interval
    are rejected, never clipped, and the next route is tried; the fallback
    columns are tried in order. Rows where nothing is accepted keep a missing
    value and the route "none".
    """
    if framework not in FRAMEWORK_NAMES:
        raise ValueError(f"framework must be one of {FRAMEWORK_NAMES}, not {framework!r}.")
    n_rows = len(frame)
    values = np.full(shape=n_rows, fill_value=np.nan)
    routes = np.full(shape=n_rows, fill_value=ROUTE_NONE, dtype=object)

    if framework in {"full", "gated"}:
        use = in_audit_interval(values=full_prediction)
        if framework == "gated":
            use &= gate_is_open(frame=frame)
        values[use], routes[use] = np.asarray(a=full_prediction, dtype=float)[use], ROUTE_FULL
    if framework in {"reduced", "gated"}:
        use = ~np.isfinite(values) & in_audit_interval(values=reduced_prediction)
        values[use], routes[use] = np.asarray(a=reduced_prediction, dtype=float)[use], ROUTE_REDUCED
    for column in fallback:
        candidate = frame[column].to_numpy(dtype=float)
        use = ~np.isfinite(values) & in_audit_interval(values=candidate)
        values[use], routes[use] = candidate[use], fallback_route(column=column)
    return values, routes


def build_meta_model(meta_model: str, parameters: dict, n_jobs: int):
    """One meta-model candidate: scaling + linear model, or a tree ensemble.

    There is no imputation step: the stacks only see rows whose inputs are all
    finite, and a missing input makes the fit or the prediction stop with an error.
    """
    from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
    from sklearn.linear_model import ElasticNet, Lasso, Ridge
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import StandardScaler

    settings = {**cfg.META_FIXED_SETTINGS[meta_model], **parameters}
    seed = cfg.RANDOM_SEED
    if meta_model == "ridge":
        return Pipeline(steps=[("scaler", StandardScaler()), ("model", Ridge(**settings))])
    if meta_model == "lasso":
        return Pipeline(steps=[("scaler", StandardScaler()), ("model", Lasso(random_state=seed, **settings))])
    if meta_model == "elastic_net":
        return Pipeline(steps=[("scaler", StandardScaler()), ("model", ElasticNet(random_state=seed, **settings))])
    if meta_model == "hist_gbdt":
        return Pipeline(steps=[("model", HistGradientBoostingRegressor(random_state=seed, **settings))])
    if meta_model == "random_forest":
        return Pipeline(steps=[("model", RandomForestRegressor(random_state=seed, n_jobs=n_jobs, **settings))])
    raise ValueError(f"Unknown meta-model: {meta_model}")


def load_meta_model(framework: str, meta_model: str, input_columns: list[str]) -> dict:
    """A meta-model fitted by 12, checked against the current selection and audit interval.

    The stored bundle holds the fitted pipeline and the ordered input columns it
    was fitted on; a model fitted for another base-model selection or audit
    interval stops the script.
    """
    import joblib

    path = cfg.get_meta_model_path(framework=framework, meta_model=meta_model)
    if not path.is_file():
        raise FileNotFoundError(f"Missing {path}. Run 12 first.")
    bundle = joblib.load(filename=path)
    if bundle.get("framework") != framework or bundle.get("meta_model") != meta_model:
        raise RuntimeError(f"{path.name} holds another model ({bundle.get('framework')}, {bundle.get('meta_model')}).")
    if bundle.get("input_columns") != list(input_columns):
        raise RuntimeError(f"{path.name} was fitted on other inputs than the current base-model selection. Run 11 and 12 again.")
    if bundle.get("audit_interval") != [cfg.SOIL_MOISTURE_AUDIT_MIN, cfg.SOIL_MOISTURE_AUDIT_MAX]:
        raise RuntimeError(f"{path.name} was fitted with another audit interval. Run 12 again.")
    # Random forests predict with every core of the job that loads them.
    estimator = bundle["pipeline"].named_steps["model"]
    if "n_jobs" in estimator.get_params():
        estimator.set_params(n_jobs=cfg.N_CPUS)
    return bundle


def predict_stack(bundle: dict, frame: pd.DataFrame) -> np.ndarray:
    """Output of one fitted stack on every row whose inputs are all finite (missing elsewhere).

    The inputs are passed as a table with the stored column names in the stored
    order; scikit-learn also checks the names against those seen in the fit.
    """
    columns = bundle["input_columns"]
    rows = finite_rows(frame=frame, columns=columns)
    prediction = np.full(shape=len(frame), fill_value=np.nan)
    if rows.any():
        prediction[rows] = predict_in_chunks(model=bundle["pipeline"], features=frame.loc[rows, columns])
    return prediction


# =============================================================================
# Lattice grid
# =============================================================================

def load_lattice_with_grid() -> "gpd.GeoDataFrame":
    """The lattice from 01, with each pixel's position in the lattice grid.

    The lattice is a rectangle of EASE-Grid 2.0 cells (42 rows by 86 columns for
    the Iowa box). Added columns
        lattice_row     0 at the northern edge, increasing southward
        lattice_col     0 at the western edge, increasing eastward
    The spacing between neighboring centroids (9008 m) is stored in
    lattice.attrs["spacing_m"], and the grid size in lattice.attrs["n_rows"]
    and lattice.attrs["n_cols"].
    """
    import geopandas as gpd
    from scipy.spatial import cKDTree

    if not cfg.SMAP_LATTICE_PATH.is_file():
        raise FileNotFoundError(f"SMAP lattice not found (run 01 first): {cfg.SMAP_LATTICE_PATH}")

    lattice = gpd.read_parquet(path=cfg.SMAP_LATTICE_PATH).reset_index(drop=True)
    lattice[cfg.KEY] = lattice[cfg.KEY].astype(str)

    centroids = lattice[["x", "y"]].to_numpy(dtype=float)
    neighbor_distances, _ = cKDTree(data=centroids).query(x=centroids, k=2)
    spacing_m = float(np.median(a=neighbor_distances[:, 1]))

    lattice["lattice_col"] = np.rint((lattice["x"] - lattice["x"].min()) / spacing_m).astype(int)
    lattice["lattice_row"] = np.rint((lattice["y"].max() - lattice["y"]) / spacing_m).astype(int)

    if lattice.duplicated(subset=["lattice_row", "lattice_col"]).any():
        raise ValueError("Two lattice pixels fall on the same grid position; the lattice is not a regular grid.")

    lattice.attrs["spacing_m"] = spacing_m
    lattice.attrs["n_rows"] = int(lattice["lattice_row"].max()) + 1
    lattice.attrs["n_cols"] = int(lattice["lattice_col"].max()) + 1
    return lattice


# =============================================================================
# Figure style shared by every workflow figure
# =============================================================================
# Every color comes from viridis so the figures stay readable with color
# vision deficiency. There is no red anywhere: pixels without a value are light
# gray, pixels hidden by a holdout design are dark gray, and everything that is
# analyzed (soil moisture, correlations, trends, categories) uses viridis.
# Colorbars always run from yellow (low) to dark blue (high). AM and PM are told
# apart by panel labels, not by color.
# Other parts of the style match the paper figures made by the Visualization
# scripts: matplotlib's default font, thin white pixel borders, black station
# markers with a white edge, a light grid, legends without a frame, panel
# titles such as "(a) ...", and every single-page figure saved as PNG (400 dpi)
# and PDF. Multi-page figures (one page per station or per group) are saved as
# PDF only.

# viridis sampled at 0.00, 0.05, ..., 1.00 (matplotlib.colormaps["viridis"]).
VIRIDIS = {
    0.00: "#440154", 0.05: "#471365", 0.10: "#482475", 0.15: "#463480", 0.20: "#414487",
    0.25: "#3b528b", 0.30: "#355f8d", 0.35: "#2f6c8e", 0.40: "#2a788e", 0.45: "#25848e",
    0.50: "#21918c", 0.55: "#1e9c89", 0.60: "#22a884", 0.65: "#2fb47c", 0.70: "#44bf70",
    0.75: "#5ec962", 0.80: "#7ad151", 0.85: "#9bd93c", 0.90: "#bddf26", 0.95: "#dfe318",
    1.00: "#fde725",
}


def viridis_colors(n: int, start: float = 0.0, stop: float = 0.9) -> list[str]:
    """n colors evenly spaced along viridis (stop below 1.0 keeps them visible on white)."""
    import matplotlib

    colormap = matplotlib.colormaps["viridis"]
    positions = [start] if n == 1 else [start + (stop - start) * i / (n - 1) for i in range(n)]
    return [matplotlib.colors.to_hex(colormap(position)) for position in positions]


# Categories without a fixed color take these in order.
CATEGORY_COLORS = [VIRIDIS[0.00], VIRIDIS[0.30], VIRIDIS[0.60], VIRIDIS[0.85], VIRIDIS[0.15], VIRIDIS[0.45], VIRIDIS[0.70], VIRIDIS[0.95]]
NEUTRAL_COLOR = "0.70"                    # "not significant" and other neutral categories

# AM and PM keep the colors of the SMAP availability figure: viridis at 0.25 and 0.75.
PASS_COLORS = {"am": VIRIDIS[0.25], "pm": VIRIDIS[0.75]}
PASS_LABELS = {"am": "AM", "pm": "PM"}

# Kriged IEM values sit halfway between AM and PM; the point sensor is black.
KRIGED_COLOR = VIRIDIS[0.50]
POINT_SENSOR_COLOR = "black"

# Station soil water by depth (used by 05): shallow dark, deep light.
DEPTH_COLORS = {"soil12vwc": VIRIDIS[0.00], "soil24vwc": VIRIDIS[0.45], "soil50vwc": VIRIDIS[0.85]}

# Holdout designs (used by 07 and later). The swath cuts get one design per
# width in SWATH_CUT_WIDTHS_PX (00_config.py), so labels and colors follow that
# list. Colors are spread evenly along viridis in the order of HOLDOUT_MODES.
HOLDOUT_MODE_LABELS = {
    "random_cell": "Random cell",
    "spatial_block": "Spatial block",
    **{mode: f"Swath cut {width} px" for mode, width in zip(cfg.SWATH_CUT_MODES, cfg.SWATH_CUT_WIDTHS_PX)},
    "whole_field": "Whole field",
}
_VIRIDIS_STEPS = list(VIRIDIS.values())   # viridis at 0.00, 0.05, ..., 1.00
HOLDOUT_MODE_COLORS = {
    mode: _VIRIDIS_STEPS[round(18 * position / max(len(cfg.HOLDOUT_MODES) - 1, 1))]
    for position, mode in enumerate(cfg.HOLDOUT_MODES)
}

# Every colorbar runs from yellow (low) to dark blue (high), so the colormaps
# are viridis reversed.
SM_CMAP = "viridis_r"                     # soil moisture maps
CORRELATION_CMAP = "viridis_r"            # correlations, differences, and trends (the colorbar marks zero)
MISSING_PIXEL_COLOR = "0.88"              # pixels without a value (light gray)
TARGET_PIXEL_COLOR = "0.45"               # pixels hidden by a holdout design (dark gray)
PIXEL_EDGE_COLOR = (1.0, 1.0, 1.0, 0.20)  # thin white pixel borders
PIXEL_EDGE_WIDTH = 0.10
STATION_COLOR = "black"                   # station markers, drawn with a white edge
REFERENCE_LINE_COLOR = "0.35"             # zero lines, 1:1 lines, thresholds
FROZEN_SHADE_COLOR = "0.92"               # shading of frozen periods in time series
GRID_ALPHA = 0.25
PNG_DPI = 400
SOIL_MOISTURE_UNIT = r"m$^3$ m$^{-3}$"


# Readable names of the models and learners in figures and reports.
ML_MODEL_LABELS = {
    "random_forest": "Random forest",
    "extra_trees": "Extra trees",
    "hist_gbdt": "HistGBDT",
    "xgboost": "XGBoost",
    "ffnn_mlp": "Neural network",
}
FEATURE_GROUP_LABELS = {
    "selected_iem_pta": "9 IEM",
    "selected_iem_spatiotemporal": "9 IEM + space/time",
    "all_iem_pta": "20 IEM",
    "all_iem_spatiotemporal": "20 IEM + space/time",
}
GI_LEARNER_LABELS = {
    "centroid_ordinary_kriging": "Ordinary kriging",
    "regression_kriging": "Regression kriging",
    "nearest_neighbor_same_day": "Nearest neighbor",
}
META_MODEL_LABELS = {
    "ridge": "Ridge",
    "lasso": "LASSO",
    "elastic_net": "Elastic net",
    "hist_gbdt": "HistGBDT",
    "random_forest": "Random forest",
}
FRAMEWORK_LABELS = {"full": "Full stack", "reduced": "Reduced stack", "gated": "Gated stack"}

# One look per learner in the comparison figures (10, 16); the markers differ
# too, so the figures read in grayscale. "best_ml" is the best (10) or first
# selected (16) ML model, "stack" the chosen stack.
LEARNER_STYLE = {
    "centroid_ordinary_kriging": {"color": VIRIDIS[0.00], "marker": "o", "label": "Ordinary kriging"},
    "regression_kriging": {"color": VIRIDIS[0.30], "marker": "^", "label": "Regression kriging"},
    "nearest_neighbor_same_day": {"color": VIRIDIS[0.55], "marker": "v", "label": "Nearest neighbor"},
    "best_ml": {"color": VIRIDIS[0.80], "marker": "s", "label": "Best ML model"},
    "stack": {"color": "black", "marker": "D", "label": "Stack"},
}

# Journal figure sizes: one column 3.5 in, two columns 7.2 in, 8 pt text.
FIGURE_WIDTH_IN = 7.2
HALF_WIDTH_IN = 3.5
FONT_SIZE_PT = 8


def journal_style() -> dict:
    """matplotlib settings for figures at journal size (8 pt text), used with plt.rc_context."""
    return {
        "font.size": FONT_SIZE_PT,
        "axes.labelsize": FONT_SIZE_PT,
        "axes.titlesize": FONT_SIZE_PT,
        "xtick.labelsize": FONT_SIZE_PT - 0.5,
        "ytick.labelsize": FONT_SIZE_PT - 0.5,
        "legend.fontsize": FONT_SIZE_PT - 0.5,
        "axes.linewidth": 0.6,
        "xtick.major.width": 0.6,
        "ytick.major.width": 0.6,
        "grid.linewidth": 0.4,
    }


def apply_figure_style() -> None:
    """matplotlib settings shared by every workflow figure."""
    import matplotlib.pyplot as plt

    plt.rcParams.update(
        {
            "axes.grid": True,
            "grid.alpha": GRID_ALPHA,
            "axes.titlesize": 11,
            "legend.frameon": False,
            "legend.fontsize": 8,
            "savefig.bbox": "tight",
            "pdf.fonttype": 42,          # embed fonts as TrueType, as journals ask
            "ps.fonttype": 42,
        }
    )


def save_figure(figure, output_stem: Path, save_png: bool = True, save_pdf: bool = True, dpi: int = PNG_DPI) -> list[Path]:
    """Save one figure as <output_stem>.png and <output_stem>.pdf and close it.

    output_stem is the path without a suffix, for example figures/distance_to_source.
    Returns the paths written.
    """
    import matplotlib.pyplot as plt

    output_stem = Path(output_stem)
    output_stem.parent.mkdir(parents=True, exist_ok=True)
    written: list[Path] = []
    if save_png:
        figure.savefig(fname=output_stem.with_suffix(".png"), dpi=dpi, bbox_inches="tight")
        written.append(output_stem.with_suffix(".png"))
    if save_pdf:
        figure.savefig(fname=output_stem.with_suffix(".pdf"), bbox_inches="tight")
        written.append(output_stem.with_suffix(".pdf"))
    plt.close(fig=figure)
    return written
