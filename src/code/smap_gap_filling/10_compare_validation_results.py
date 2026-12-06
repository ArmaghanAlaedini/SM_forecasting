#!/usr/bin/env python3
"""
10_compare_validation_results.py

Compare every tuned base learner on the 2024 artificial gaps, design by design,
and choose the predictor group and the ML base learners for stacking.

What is compared
    ML       every model and predictor group tuned by 08 (with its reference
             settings too, to show the gain from tuning)
    GI       ordinary kriging, regression kriging, and nearest neighbor, each with
             the hyperparameters 09 tuned on the same design (and the two
             kriging learners with the earlier settings)
    Designs  random_cell, spatial_block, and every swath cut (every learner),
             and whole_field (ML only: no same-day SMAP is left for GI)

How the comparison is made fair
    Common support  in each design, only target pixels that every learner
                    predicted are scored (GI can fail in a few fields). Scores on
                    each learner's own support are in the metrics table too.
    Uncertainty     95% intervals from a bootstrap over fields: 1000 resamples of
                    whole date-pass fields, because the pixels of one field share
                    that day's errors and are not independent. Intervals are
                    given for each learner's RMSE and for its difference to the
                    best learner of the design.
    Distance        RMSE by distance from the target to its nearest source pixel
                    (1 pixel = 9 km), pooled over the GI designs. This shows where
                    same-day GI stops helping and the ML models take over.

The selection (made for every design; SELECTION_HOLDOUT_MODE in 00_config.py
picks the one used by 11 and later)
    Predictor group   the group whose best tuned model has the lowest RMSE on the
                      design's common support.
    ML base learners  the NUMBER_OF_SELECTED_ML_MODELS models of that group with
                      the lowest RMSE, with their tuned hyperparameters.
    GI base learners  all three, with the hyperparameters tuned on that design.
    Changing SELECTION_HOLDOUT_MODE and rerunning only this script (a few
    minutes) writes the selection of another design.

Assumptions and constraints
    - The swath cuts are nested (the 2 px targets are also 5, 10, and 20 px
      targets), so their scores are not independent; they show how each
      learner degrades as the gap widens on the same fields.
    - ML predictions of a pixel are identical in every design (no same-day
      SMAP); differences in ML scores between designs come from which pixels
      each design scores.
    - AM and PM are pooled in the figures; the report gives them separately.

Inputs
    07_holdout_manifests/holdouts_validation_2024_*.csv            (from 07)
    08_ml_tuning_and_validation/ml_validation_predictions_2024.parquet,
        ml_best_hyperparameters.csv, tuning/best_parameters/*.json  (from 08)
    09_interpolation_validation/predictions/gi_validation_predictions_2024_<pass>.csv,
        gi_selected_hyperparameters.csv                             (from 09)

Outputs (10_validation_comparison/)
    comparison_metrics_2024.csv          design x support x pass x learner x setting: RMSE, MAE,
                                         bias, unbiased RMSE, R-squared, n
    comparison_rmse_intervals_2024.csv   design x learner: RMSE with its 95% interval, and the
                                         difference to the best learner with its interval
    comparison_by_distance_2024.csv      design x distance band x learner: RMSE and n
    gi_coverage_2024.csv                 share of targets each GI learner predicted, per design and pass
    selection_by_design.csv              chosen predictor group and ranked ML models of every design
    selected_base_models_by_design.json  the full selection of every design
    selected_base_models.json            the selection of SELECTION_HOLDOUT_MODE (read by 11 and later)
    comparison_report.txt                the results in words and tables
    figures/rmse_by_design.png/.pdf      GI learners and the best ML model on every design
    figures/rmse_by_distance.png/.pdf    RMSE against the distance to the nearest source pixel
    figures/selection.png/.pdf           the chosen design: predictor groups and the gain from tuning

Run (from the project root)
    python src/code/smap_gap_filling/10_compare_validation_results.py
"""

from __future__ import annotations

import json
import warnings
from datetime import datetime
from pathlib import Path

import matplotlib

# Nova has no display. The Agg backend draws figures straight to files; it has
# to be chosen before pyplot is imported.
matplotlib.use(backend="Agg")

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import Rectangle  # noqa: E402

from gapfill_workflow_common import (  # noqa: E402
    CORRELATION_CMAP,
    FEATURE_GROUP_LABELS,
    FIGURE_WIDTH_IN,
    FONT_SIZE_PT,
    GI_LEARNER_LABELS,
    HALF_WIDTH_IN,
    HOLDOUT_MODE_LABELS,
    LEARNER_STYLE,
    MISSING_PIXEL_COLOR,
    ML_MODEL_LABELS,
    accuracy_metrics,
    apply_figure_style,
    cfg,
    journal_style,
    save_figure,
)


# =============================================================================
# Settings of this script
# =============================================================================

OUT_DIR = cfg.COMPARISON_DIR
FIG_DIR = OUT_DIR / "figures"
METRICS_PATH = OUT_DIR / "comparison_metrics_2024.csv"
INTERVALS_PATH = OUT_DIR / "comparison_rmse_intervals_2024.csv"
DISTANCE_PATH = OUT_DIR / "comparison_by_distance_2024.csv"
COVERAGE_PATH = OUT_DIR / "gi_coverage_2024.csv"
SELECTION_TABLE_PATH = OUT_DIR / "selection_by_design.csv"
SELECTION_ALL_PATH = OUT_DIR / "selected_base_models_by_design.json"
REPORT_PATH = OUT_DIR / "comparison_report.txt"

BOOTSTRAP_RESAMPLES = 1000

# Distance from a target to its nearest source pixel, in lattice pixels (one
# pixel is 9 km). A side neighbor is 1 pixel away and a diagonal one 1.4, so
# both fall in the first band.
PIXEL_KM = cfg.SMAP_CELL_SIZE_M / 1000.0
DISTANCE_EDGES_PX = [0.0, 1.5, 3.5, 6.5, 11.5, np.inf]
DISTANCE_LABELS = ["1 px", "2-3 px", "4-6 px", "7-11 px", "12+ px"]
# Distance bands with fewer targets than this are left out of the figure (they stay in the table).
MIN_TARGETS_PER_BAND_IN_FIGURE = 200

# One look per learner in every figure (LEARNER_STYLE of the common file). ML
# gets one series (the best ML model of each design).
BEST_ML = "best_ml"
SERIES_STYLE = {name: LEARNER_STYLE[name] for name in [*cfg.GI_BASE_LEARNERS, BEST_ML]}


# =============================================================================
# Reading
# =============================================================================

def ml_learner(model_name: str, group: str) -> str:
    """Name of an ML learner in the tables, for example "xgboost|selected_iem_pta"."""
    return f"{model_name}|{group}"


def learner_label(learner: str) -> str:
    """Readable name of a learner, for example "XGBoost (9 IEM)"."""
    if learner in GI_LEARNER_LABELS:
        return GI_LEARNER_LABELS[learner]
    model_name, group = learner.split(sep="|")
    return f"{ML_MODEL_LABELS.get(model_name, model_name)} ({FEATURE_GROUP_LABELS.get(group, group)})"


def read_inputs() -> dict:
    """Manifests (07), ML predictions (08), GI predictions and tuned settings (09)."""
    manifests = []
    for holdout_mode in cfg.HOLDOUT_MODES:
        path = cfg.get_holdout_manifest_path(split="validation", holdout_mode=holdout_mode)
        if not path.is_file():
            raise FileNotFoundError(f"Missing {path}. Run 07 first.")
        manifests.append(pd.read_csv(filepath_or_buffer=path, dtype={cfg.KEY: str},
                                     usecols=["holdout_mode", "date", "pass", "file_id", cfg.KEY, "observed", "distance_to_nearest_source_km"]))
    manifest = pd.concat(objs=manifests, ignore_index=True)

    for path, step in [(cfg.ML_VALIDATION_PREDICTION_PATH, "08 (summarize)"), (cfg.ML_BEST_HYPERPARAMETERS_PATH, "08 (summarize)"),
                       (cfg.GI_SELECTED_HYPERPARAMETERS_PATH, "09 (select)")]:
        if not path.is_file():
            raise FileNotFoundError(f"Missing {path}. Run {step} first.")
    ml = pd.read_parquet(path=cfg.ML_VALIDATION_PREDICTION_PATH)
    ml_columns = [column for column in ml.columns if column.startswith(("tuned-", "reference-"))]
    ml = ml[["file_id", cfg.KEY, *ml_columns]]

    gi_parts = []
    for pass_name in cfg.PASSES:
        path = cfg.get_gi_validation_prediction_path(pass_name=pass_name)
        if not path.is_file():
            raise FileNotFoundError(f"Missing {path}. Run 09 (validate) first.")
        gi_parts.append(pd.read_csv(filepath_or_buffer=path, dtype={cfg.KEY: str}))
    gi = pd.concat(objs=gi_parts, ignore_index=True)
    gi_columns = [column for column in gi.columns if column.startswith(tuple(cfg.GI_BASE_LEARNERS))]
    gi = gi[["holdout_mode", "file_id", cfg.KEY, *gi_columns]]

    # Every GI design of 07 must have GI predictions; an older 09 run made
    # before 07 added a design would silently leave it out otherwise.
    missing = sorted(set(cfg.GI_HOLDOUT_MODES) - set(gi["holdout_mode"]))
    if missing:
        raise RuntimeError(f"No GI predictions for {missing}. Run 09 (tune, select, validate) after 07.")

    return {
        "manifest": manifest,
        "ml": ml,
        "gi": gi,
        "gi_selected": pd.read_csv(filepath_or_buffer=cfg.GI_SELECTED_HYPERPARAMETERS_PATH),
    }


def rename_ml_column(column: str) -> str:
    """ "tuned-<model>-<group>" to "<model>|<group>", and "reference-..." to "<model>|<group>|reference"."""
    if not column.startswith(("tuned-", "reference-")):
        return column
    setting, model_name, group = column.split(sep="-", maxsplit=2)
    learner = ml_learner(model_name=model_name, group=group)
    return learner if setting == "tuned" else f"{learner}|reference"


def build_design_tables(inputs: dict) -> dict[str, pd.DataFrame]:
    """One table per design: every target with every learner's prediction.

    Columns are learner names: tuned ML "model|group", reference ML
    "model|group|reference", GI "<learner>" and "<learner>|reference".
    """
    ml = inputs["ml"].rename(columns=rename_ml_column)
    gi = inputs["gi"].rename(columns=lambda column: column.replace("_reference", "|reference") if column.endswith("_reference") else column)
    tables = {}
    for holdout_mode, manifest in inputs["manifest"].groupby(by="holdout_mode", sort=False):
        table = manifest.merge(right=ml, on=["file_id", cfg.KEY], how="left")
        if holdout_mode in cfg.GI_HOLDOUT_MODES:
            table = table.merge(right=gi[gi["holdout_mode"] == holdout_mode].drop(columns="holdout_mode"),
                                on=["file_id", cfg.KEY], how="left")
        tables[holdout_mode] = table.reset_index(drop=True)
    return tables


def tuned_learners(table: pd.DataFrame) -> list[str]:
    """Learner columns with tuned settings (GI names and "model|group")."""
    return [column for column in table.columns
            if (column in cfg.GI_BASE_LEARNERS or column.count("|") == 1) and not column.endswith("|reference")]


def common_support(table: pd.DataFrame, learners: list[str]) -> np.ndarray:
    """Targets that every learner predicted and that have an observation."""
    return np.isfinite(table[learners].to_numpy(dtype=float)).all(axis=1) & np.isfinite(table["observed"].to_numpy(dtype=float))


# =============================================================================
# Metrics
# =============================================================================

def all_metrics(tables: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Metrics per design, support (common or own), pass, learner, and setting."""
    rows = []
    for holdout_mode, table in tables.items():
        learners = tuned_learners(table=table)
        support = common_support(table=table, learners=learners)
        columns = [column for column in table.columns if column in learners or column.endswith("|reference")]
        for support_name, mask in [("common", support), ("own", np.ones(len(table), dtype=bool))]:
            for pass_label in ["all", *cfg.PASSES]:
                rows_mask = mask & ((table["pass"] == pass_label).to_numpy() if pass_label != "all" else True)
                observed = table.loc[rows_mask, "observed"].to_numpy(dtype=float)
                for column in columns:
                    learner, setting = (column[: -len("|reference")], "reference") if column.endswith("|reference") else (column, "tuned")
                    rows.append({"holdout_mode": holdout_mode, "support": support_name, "pass": pass_label,
                                 "learner": learner, "kind": "GI" if learner in cfg.GI_BASE_LEARNERS else "ML", "setting": setting,
                                 **accuracy_metrics(observed=observed, predicted=table.loc[rows_mask, column].to_numpy(dtype=float))})
    return pd.DataFrame(data=rows)


def bootstrap_intervals(tables: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """RMSE and difference-to-best intervals from resampling whole fields.

    The squared errors are summed per field once; every resample then only
    reweights the fields (a field drawn twice counts twice), which is exact and
    fast.
    """
    rows = []
    generator = np.random.default_rng(seed=cfg.RANDOM_SEED)
    for holdout_mode, table in tables.items():
        learners = tuned_learners(table=table)
        subset = table[common_support(table=table, learners=learners)]
        if subset.empty:
            continue
        fields, field_index = np.unique(subset["file_id"].to_numpy(), return_inverse=True)
        observed = subset["observed"].to_numpy(dtype=float)
        sse = np.zeros(shape=(len(fields), len(learners)))
        for position, learner in enumerate(learners):
            sse[:, position] = np.bincount(field_index, weights=(subset[learner].to_numpy(dtype=float) - observed) ** 2, minlength=len(fields))
        counts = np.bincount(field_index, minlength=len(fields)).astype(dtype=float)
        draws = generator.integers(low=0, high=len(fields), size=(BOOTSTRAP_RESAMPLES, len(fields)))
        weights = np.stack([np.bincount(draw, minlength=len(fields)) for draw in draws]).astype(dtype=float)
        boot_rmse = np.sqrt((weights @ sse) / (weights @ counts)[:, None])
        point = np.sqrt(sse.sum(axis=0) / counts.sum())
        best = int(np.argmin(point))
        ml_positions = [position for position, learner in enumerate(learners) if learner not in cfg.GI_BASE_LEARNERS]
        best_ml = learners[min(ml_positions, key=lambda position: point[position])] if ml_positions else ""
        for position, learner in enumerate(learners):
            difference = boot_rmse[:, position] - boot_rmse[:, best]
            rows.append({
                "holdout_mode": holdout_mode, "learner": learner, "kind": "GI" if learner in cfg.GI_BASE_LEARNERS else "ML",
                "rmse": point[position],
                "rmse_low": np.quantile(a=boot_rmse[:, position], q=0.025), "rmse_high": np.quantile(a=boot_rmse[:, position], q=0.975),
                "best_learner": learners[best], "is_best_ml": learner == best_ml,
                "difference_to_best": point[position] - point[best],
                "difference_low": np.quantile(a=difference, q=0.025), "difference_high": np.quantile(a=difference, q=0.975),
                "share_of_resamples_better_than_best": float(np.mean(a=difference < 0)) if position != best else np.nan,
                "n_fields": len(fields), "n_targets": int(counts.sum()),
            })
    return pd.DataFrame(data=rows)


def distance_band(distance_km: pd.Series) -> pd.Series:
    """Distance band of every target, in lattice pixels."""
    return pd.cut(x=distance_km / PIXEL_KM, bins=DISTANCE_EDGES_PX, labels=DISTANCE_LABELS, right=True)


def metrics_by_distance(tables: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """RMSE per distance band, per GI design and for all GI designs pooled ("all_gi_designs")."""
    rows = []
    pooled_parts = []
    for holdout_mode, table in tables.items():
        if holdout_mode not in cfg.GI_HOLDOUT_MODES:
            continue
        learners = tuned_learners(table=table)
        subset = table[common_support(table=table, learners=learners)]
        pooled_parts.append(subset)
        rows += band_rows(subset=subset, learners=learners, name=holdout_mode)
    if pooled_parts:
        pooled = pd.concat(objs=pooled_parts, ignore_index=True)
        learners = [learner for learner in tuned_learners(table=pooled) if pooled[learner].notna().all()]
        rows += band_rows(subset=pooled, learners=learners, name="all_gi_designs")
    return pd.DataFrame(data=rows)


def band_rows(subset: pd.DataFrame, learners: list[str], name: str) -> list[dict]:
    """Metric rows of every distance band of one set of targets."""
    rows = []
    for band, part in subset.groupby(by=distance_band(distance_km=subset["distance_to_nearest_source_km"]), observed=True):
        observed = part["observed"].to_numpy(dtype=float)
        for learner in learners:
            rows.append({"holdout_mode": name, "distance_band": str(band), "learner": learner,
                         "kind": "GI" if learner in cfg.GI_BASE_LEARNERS else "ML",
                         **accuracy_metrics(observed=observed, predicted=part[learner].to_numpy(dtype=float))})
    return rows


def gi_coverage(tables: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Share of each design's targets that each GI learner predicted."""
    rows = []
    for holdout_mode, table in tables.items():
        if holdout_mode not in cfg.GI_HOLDOUT_MODES:
            continue
        for pass_label in ["all", *cfg.PASSES]:
            part = table if pass_label == "all" else table[table["pass"] == pass_label]
            for learner in cfg.GI_BASE_LEARNERS:
                if learner in part.columns:
                    rows.append({"holdout_mode": holdout_mode, "pass": pass_label, "learner": learner,
                                 "n_targets": len(part), "share_predicted": float(np.isfinite(part[learner].to_numpy(dtype=float)).mean())})
    return pd.DataFrame(data=rows)


# =============================================================================
# Selection
# =============================================================================

def select_for_design(holdout_mode: str, common: pd.DataFrame, gi_selected: pd.DataFrame) -> dict:
    """Predictor group, ML base learners, and GI settings of one design."""
    ml_rows = common[common["kind"] == "ML"].copy()
    ml_rows[["model", "feature_group"]] = ml_rows["learner"].str.split(pat="|", expand=True)
    best_by_group = ml_rows.groupby(by="feature_group")["rmse"].min().sort_values()
    group = str(best_by_group.index[0])
    # Ties in RMSE go to the model listed first alphabetically, so the choice is fixed.
    ranked = ml_rows[ml_rows["feature_group"] == group].sort_values(by=["rmse", "model"]).reset_index(drop=True)
    selected_models = []
    for rank, row in enumerate(ranked.head(n=cfg.NUMBER_OF_SELECTED_ML_MODELS).itertuples(index=False), start=1):
        record_path = cfg.get_tuning_result_path(model_name=row.model, feature_group=group)
        record = json.loads(s=record_path.read_text(encoding="utf-8")) if record_path.is_file() else {}
        selected_models.append({
            "rank": rank, "model": row.model, "rmse_2024": row.rmse,
            "hyperparameters": record.get("best_parameters", {}), "fixed_settings": record.get("fixed_settings", {}),
            "cv_rmse_2020_2023": record.get("best_cv_rmse_mean"),
        })
    gi_learners = []
    if holdout_mode in cfg.GI_HOLDOUT_MODES:
        for learner in cfg.GI_BASE_LEARNERS:
            row = gi_selected[(gi_selected["learner"] == learner) & (gi_selected["holdout_mode"] == holdout_mode)]
            gi_row = common[common["learner"] == learner]
            hyperparameters = {}
            if not row.empty:
                first = row.iloc[0]
                hyperparameters = {key: (None if pd.isna(obj=first[key]) else (int(first[key]) if key in {"nmax", "max_covariates"} else first[key]))
                                   for key in ["variogram_model", "nmax", "trend", "max_covariates"] if key in row.columns}
                hyperparameters = {key: value for key, value in hyperparameters.items() if value not in (None, "")}
            gi_learners.append({"learner": learner, "config_id": row.iloc[0]["config_id"] if not row.empty else "",
                                "hyperparameters": hyperparameters,
                                "rmse_2024": float(gi_row["rmse"].iloc[0]) if not gi_row.empty else None})
    return {
        "holdout_mode": holdout_mode,
        "predictor_group": group,
        "features": cfg.ML_FEATURE_GROUPS[group],
        "rmse_of_best_model_by_group": {key: float(value) for key, value in best_by_group.items()},
        "ml_models": selected_models,
        "ml_ranking_in_group": [{"model": row.model, "rmse_2024": row.rmse} for row in ranked.itertuples(index=False)],
        "gi_learners": gi_learners,
    }


def make_selection(metrics_table: pd.DataFrame, gi_selected: pd.DataFrame) -> dict:
    """The selection of every design, from the tuned learners on common support (AM and PM together)."""
    selections = {}
    for holdout_mode in cfg.HOLDOUT_MODES:
        common = metrics_table[(metrics_table["holdout_mode"] == holdout_mode) & (metrics_table["support"] == "common")
                               & (metrics_table["pass"] == "all") & (metrics_table["setting"] == "tuned")]
        if common.empty:
            continue
        selections[holdout_mode] = select_for_design(holdout_mode=holdout_mode, common=common, gi_selected=gi_selected)
    return selections


def selection_table(selections: dict) -> pd.DataFrame:
    """Every design's chosen group and the ranking of its models (selected ones marked)."""
    rows = []
    for holdout_mode, selection in selections.items():
        for rank, entry in enumerate(selection["ml_ranking_in_group"], start=1):
            rows.append({"holdout_mode": holdout_mode, "predictor_group": selection["predictor_group"], "rank": rank,
                         "model": entry["model"], "rmse_2024": entry["rmse_2024"], "selected": rank <= cfg.NUMBER_OF_SELECTED_ML_MODELS})
    return pd.DataFrame(data=rows)


# =============================================================================
# Figures
# =============================================================================

def design_tick_label(holdout_mode: str) -> str:
    """Two-line axis label of a design: "Swath cut" over "10 px", "Random" over "cell", and so on."""
    label = HOLDOUT_MODE_LABELS[holdout_mode]
    if label.startswith("Swath cut "):
        return "Swath cut\n" + label[len("Swath cut "):]
    return label.replace(" ", "\n", 1)


def series_handles(series: list[str]) -> list[Line2D]:
    """Legend entries of the learner series."""
    return [Line2D(xdata=[], ydata=[], color=SERIES_STYLE[name]["color"], marker=SERIES_STYLE[name]["marker"], markersize=4.0,
                   linestyle="none", label=SERIES_STYLE[name]["label"]) for name in series]


def plot_rmse_by_design(intervals: pd.DataFrame) -> list[Path]:
    """Which base learner is most accurate on each design, and where same-day GI stops helping."""
    designs = [mode for mode in cfg.HOLDOUT_MODES if mode in set(intervals["holdout_mode"])]
    series = [*cfg.GI_BASE_LEARNERS, BEST_ML]
    offsets = dict(zip(series, np.linspace(start=-0.27, stop=0.27, num=len(series))))

    with plt.rc_context(rc=journal_style()):
        figure, axis = plt.subplots(figsize=(FIGURE_WIDTH_IN, 2.8))
        for position, design in enumerate(designs):
            part = intervals[intervals["holdout_mode"] == design]
            for name in series:
                row = part[part["is_best_ml"]] if name == BEST_ML else part[part["learner"] == name]
                if row.empty:
                    continue
                row = row.iloc[0]
                x = position + offsets[name]
                style = SERIES_STYLE[name]
                axis.plot([x, x], [1000.0 * row["rmse_low"], 1000.0 * row["rmse_high"]], color=style["color"], linewidth=0.9, zorder=2)
                axis.plot([x], [1000.0 * row["rmse"]], color=style["color"], marker=style["marker"], markersize=4.0, linestyle="none", zorder=3)
        axis.set_xticks(ticks=range(len(designs)), labels=[design_tick_label(holdout_mode=design) for design in designs])
        axis.set_xlim(left=-0.6, right=len(designs) - 0.4)
        axis.set_ylabel(ylabel=r"2024 RMSE (10$^{-3}$ m$^3$ m$^{-3}$)")
        axis.grid(visible=True, axis="y", alpha=0.25)
        axis.grid(visible=False, axis="x")
        figure.tight_layout()
        handles = series_handles(series=series)
        handles.append(Line2D(xdata=[], ydata=[], color="0.3", linewidth=0.9, label="95% interval (fields resampled)"))
        figure.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, 0.0), ncol=len(handles), frameon=False, handletextpad=0.3, columnspacing=1.2)
        return save_figure(figure=figure, output_stem=FIG_DIR / "rmse_by_design")


def plot_rmse_by_distance(distance: pd.DataFrame, top_ml: str) -> list[Path] | None:
    """RMSE against the distance to the nearest source pixel, all GI designs pooled."""
    pooled = distance[distance["holdout_mode"] == "all_gi_designs"]
    if pooled.empty:
        return None
    sizes = pooled.groupby(by="distance_band")["n"].max()
    bands = [band for band in DISTANCE_LABELS if sizes.get(band, 0) >= MIN_TARGETS_PER_BAND_IN_FIGURE]
    positions = np.arange(stop=len(bands))
    series = {**{learner: learner for learner in cfg.GI_BASE_LEARNERS}, BEST_ML: top_ml}

    with plt.rc_context(rc=journal_style()):
        figure, axis = plt.subplots(figsize=(HALF_WIDTH_IN, 2.6))
        for name, learner in series.items():
            values = pooled[pooled["learner"] == learner].set_index(keys="distance_band").reindex(index=bands)["rmse"]
            style = SERIES_STYLE[name]
            axis.plot(positions, 1000.0 * values.to_numpy(dtype=float), color=style["color"], marker=style["marker"], markersize=4.0,
                      linewidth=1.0, linestyle="--" if name == BEST_ML else "-")
        axis.set_xticks(ticks=positions, labels=bands)
        axis.set_xlabel(xlabel=f"Distance to the nearest source pixel (1 px = {PIXEL_KM:.0f} km)")
        axis.set_ylabel(ylabel=r"2024 RMSE (10$^{-3}$ m$^3$ m$^{-3}$)")
        axis.grid(visible=True, axis="y", alpha=0.25)
        axis.grid(visible=False, axis="x")
        figure.tight_layout()
        handles = series_handles(series=list(series))
        handles[-1] = Line2D(xdata=[], ydata=[], color=SERIES_STYLE[BEST_ML]["color"], marker="s", markersize=4.0, linestyle="--",
                             label=learner_label(learner=top_ml))
        figure.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, 0.0), ncol=2, frameon=False, handletextpad=0.3)
        return save_figure(figure=figure, output_stem=FIG_DIR / "rmse_by_distance")


def plot_selection(metrics_table: pd.DataFrame, selection: dict) -> list[Path]:
    """The chosen design: (a) RMSE of every ML model and predictor group, (b) tuned against earlier settings."""
    design = selection["holdout_mode"]
    common = metrics_table[(metrics_table["holdout_mode"] == design) & (metrics_table["support"] == "common") & (metrics_table["pass"] == "all")]
    ml = common[(common["kind"] == "ML") & (common["setting"] == "tuned")].copy()
    ml[["model", "feature_group"]] = ml["learner"].str.split(pat="|", expand=True)
    models = [model for model in cfg.CANDIDATE_ML_MODELS if model in set(ml["model"])]
    groups = [group for group in cfg.ML_TUNING_FEATURE_GROUPS if group in set(ml["feature_group"])]
    grid = 1000.0 * ml.pivot(index="model", columns="feature_group", values="rmse").reindex(index=models, columns=groups).to_numpy(dtype=float)

    with plt.rc_context(rc=journal_style()):
        figure, (left, right) = plt.subplots(nrows=1, ncols=2, figsize=(FIGURE_WIDTH_IN, 0.36 * len(models) + 1.6),
                                             gridspec_kw={"width_ratios": [1.15, 1.0]})
        # (a) Yellow is the lowest RMSE, dark blue the highest, as in every colorbar.
        colormap = plt.get_cmap(name=CORRELATION_CMAP).copy()
        colormap.set_bad(color=MISSING_PIXEL_COLOR)
        low, high = np.nanmin(a=grid), np.nanmax(a=grid)
        image = left.imshow(X=np.ma.masked_invalid(grid), cmap=colormap, aspect="auto", vmin=low, vmax=high)
        for row_index in range(grid.shape[0]):
            for column_index in range(grid.shape[1]):
                value = grid[row_index, column_index]
                if np.isfinite(value):
                    share = (value - low) / (high - low) if high > low else 0.5
                    left.text(x=column_index, y=row_index, s=f"{value:.1f}", ha="center", va="center",
                              fontsize=FONT_SIZE_PT - 1, color="white" if share > 0.55 else "black")
        chosen = groups.index(selection["predictor_group"])
        left.add_patch(Rectangle(xy=(chosen - 0.5, -0.5), width=1.0, height=len(models), fill=False, edgecolor="black", linewidth=1.4))
        left.set_xticks(ticks=range(len(groups)), labels=[FEATURE_GROUP_LABELS.get(group, group).replace(" + ", "\n+ ") for group in groups])
        left.set_yticks(ticks=range(len(models)), labels=[ML_MODEL_LABELS[model] for model in models])
        left.grid(visible=False)
        left.set_title(label=f"(a) {HOLDOUT_MODE_LABELS[design]}, tuned ML models (outline = chosen group)", loc="left")
        colorbar = figure.colorbar(mappable=image, ax=left, shrink=0.85, pad=0.02)
        colorbar.set_label(label=r"RMSE (10$^{-3}$ m$^3$ m$^{-3}$)")
        colorbar.outline.set_linewidth(w=0.4)

        # (b) Tuned (filled) against earlier settings (open), on the same targets.
        learners = [learner for learner in cfg.KRIGING_BASE_LEARNERS if design in cfg.GI_HOLDOUT_MODES]
        learners += [ml_learner(model_name=model, group=selection["predictor_group"]) for model in models]
        for position, learner in enumerate(learners):
            tuned = common[(common["learner"] == learner) & (common["setting"] == "tuned")]["rmse"]
            earlier = common[(common["learner"] == learner) & (common["setting"] == "reference")]["rmse"]
            if tuned.empty or earlier.empty:
                continue
            color = SERIES_STYLE.get(learner, SERIES_STYLE[BEST_ML])["color"]
            right.plot([1000.0 * earlier.iloc[0], 1000.0 * tuned.iloc[0]], [position, position], color=color, linewidth=0.8)
            right.plot([1000.0 * earlier.iloc[0]], [position], marker="o", markersize=4.0, markerfacecolor="white", markeredgecolor=color, linestyle="none")
            right.plot([1000.0 * tuned.iloc[0]], [position], marker="o", markersize=4.0, color=color, linestyle="none")
        right.set_yticks(ticks=range(len(learners)), labels=[learner_label(learner=learner).split(" (")[0] for learner in learners])
        right.invert_yaxis()
        right.set_xlabel(xlabel=r"2024 RMSE (10$^{-3}$ m$^3$ m$^{-3}$)")
        right.grid(visible=True, axis="x", alpha=0.25)
        right.grid(visible=False, axis="y")
        right.set_title(label="(b) Tuned (filled) and earlier settings (open)", loc="left")
        figure.tight_layout(w_pad=1.5)
        return save_figure(figure=figure, output_stem=FIG_DIR / "selection")


# =============================================================================
# Report
# =============================================================================

def indented(frame: pd.DataFrame, index: bool = False) -> list[str]:
    """A table as indented text lines."""
    return ["    " + line for line in frame.to_string(index=index).splitlines()]


def write_report(metrics_table: pd.DataFrame, intervals: pd.DataFrame, distance: pd.DataFrame, coverage: pd.DataFrame,
                 selections: dict, gi_selected: pd.DataFrame) -> None:
    """Write comparison_report.txt."""
    lines = ["10 Comparison of the tuned base learners on the 2024 artificial gaps", "=" * 78, ""]
    lines += [
        f"Selection used by 11 and later: SELECTION_HOLDOUT_MODE = {cfg.SELECTION_HOLDOUT_MODE}",
        f"RMSE in m3/m3 on common support (targets every learner predicted), AM and PM together; "
        f"95% intervals from {BOOTSTRAP_RESAMPLES} resamples of whole fields.",
        "",
    ]
    for number, design in enumerate([mode for mode in cfg.HOLDOUT_MODES if mode in selections], start=1):
        selection = selections[design]
        part = intervals[intervals["holdout_mode"] == design].sort_values(by="rmse")
        lines += [f"{number}. {HOLDOUT_MODE_LABELS[design]} ({design})", "-" * 78,
                  f"    {int(part['n_targets'].iloc[0]):,} targets in {int(part['n_fields'].iloc[0])} fields"]
        shown = part[(part["kind"] == "GI") | part["is_best_ml"]
                     | part["learner"].isin(values=[ml_learner(model_name=entry["model"], group=selection["predictor_group"]) for entry in selection["ml_models"]])]
        for row in shown.itertuples(index=False):
            lines.append(f"    {learner_label(learner=row.learner):<42} {row.rmse:.5f} [{row.rmse_low:.5f}, {row.rmse_high:.5f}]   "
                         f"vs best +{row.difference_to_best:.5f} [{row.difference_low:+.5f}, {row.difference_high:+.5f}]")
        lines.append(f"    chosen predictor group {FEATURE_GROUP_LABELS.get(selection['predictor_group'])}; best model RMSE by group "
                     + ", ".join(f"{FEATURE_GROUP_LABELS.get(group, group)} {value:.5f}" for group, value in selection["rmse_of_best_model_by_group"].items()))
        lines.append("    selected ML base learners " + ", ".join(f"{entry['rank']}. {ML_MODEL_LABELS[entry['model']]} ({entry['rmse_2024']:.5f})"
                                                        for entry in selection["ml_models"]))
        if selection["gi_learners"]:
            lines.append("    GI settings tuned on this design " + "; ".join(f"{GI_LEARNER_LABELS[entry['learner']]} {entry['config_id']}"
                                                                         for entry in selection["gi_learners"]))
        lines.append("")

    number = len(selections) + 1
    pooled = distance[distance["holdout_mode"] == "all_gi_designs"]
    if not pooled.empty:
        top_ml = selections[cfg.SELECTION_HOLDOUT_MODE]["ml_models"][0]
        top = ml_learner(model_name=top_ml["model"], group=selections[cfg.SELECTION_HOLDOUT_MODE]["predictor_group"])
        table = pooled[pooled["learner"].isin(values=[*cfg.GI_BASE_LEARNERS, top])].pivot(index="distance_band", columns="learner", values="rmse")
        table = table.reindex(index=[band for band in DISTANCE_LABELS if band in table.index])
        table.columns = [learner_label(learner=column) for column in table.columns]
        table["targets"] = pooled.groupby(by="distance_band")["n"].max().reindex(index=table.index)
        lines += [f"{number}. RMSE by distance to the nearest source pixel, every GI design pooled", "-" * 78, *indented(frame=table.round(decimals=5), index=True), ""]
        number += 1

    lines += [f"{number}. Share of targets each GI learner predicted", "-" * 78]
    lines += indented(frame=coverage[coverage["pass"] == "all"].pivot(index="learner", columns="holdout_mode", values="share_predicted")
                      .reindex(columns=[mode for mode in cfg.GI_HOLDOUT_MODES]).round(decimals=4), index=True)
    lines.append("")
    number += 1

    lines += [f"{number}. GI settings tuned on 2020-2023 per design, and the gain over the earlier settings in the tuning sample", "-" * 78]
    shown = gi_selected[["learner", "holdout_mode", "config_id", "tuning_rmse", "reference_tuning_rmse", "rmse_gain_percent", "n_fields", "at_grid_edge"]]
    lines += indented(frame=shown.round(decimals={"tuning_rmse": 5, "reference_tuning_rmse": 5, "rmse_gain_percent": 1}).fillna(value=""))
    lines.append("")
    number += 1

    lines += [f"{number}. AM and PM separately (tuned, common support)", "-" * 78]
    learners = [*cfg.GI_BASE_LEARNERS] + sorted({ml_learner(model_name=entry["model"], group=selection["predictor_group"])
                                                for selection in selections.values() for entry in selection["ml_models"]})
    by_pass = metrics_table[(metrics_table["support"] == "common") & (metrics_table["setting"] == "tuned")
                            & (metrics_table["pass"] != "all") & metrics_table["learner"].isin(values=learners)]
    pivot = by_pass.pivot_table(index=["holdout_mode", "learner"], columns="pass", values="rmse")
    pivot = pivot.reindex(index=[(mode, learner) for mode in cfg.HOLDOUT_MODES for learner in learners if (mode, learner) in pivot.index])
    lines += indented(frame=pivot.round(decimals=5), index=True)
    REPORT_PATH.write_text(data="\n".join(lines) + "\n", encoding="utf-8")


# =============================================================================
# Main
# =============================================================================

def main() -> None:
    # Empty slices in rare bands give harmless RuntimeWarnings (mean of nothing).
    warnings.filterwarnings(action="ignore", category=RuntimeWarning)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    apply_figure_style()

    print("10: comparison of the tuned base learners on the 2024 gaps")
    inputs = read_inputs()
    tables = build_design_tables(inputs=inputs)
    for design, table in tables.items():
        learners = tuned_learners(table=table)
        print(f"  {design:<14} {len(table):>9,} targets, {len(learners)} learners, common support {int(common_support(table=table, learners=learners).sum()):,}")

    metrics_table = all_metrics(tables=tables)
    intervals = bootstrap_intervals(tables=tables)
    distance = metrics_by_distance(tables=tables)
    coverage = gi_coverage(tables=tables)
    selections = make_selection(metrics_table=metrics_table, gi_selected=inputs["gi_selected"])
    if cfg.SELECTION_HOLDOUT_MODE not in selections:
        raise RuntimeError(f"No results for SELECTION_HOLDOUT_MODE = {cfg.SELECTION_HOLDOUT_MODE}.")

    metrics_table.to_csv(path_or_buf=METRICS_PATH, index=False)
    intervals.to_csv(path_or_buf=INTERVALS_PATH, index=False)
    distance.to_csv(path_or_buf=DISTANCE_PATH, index=False)
    coverage.to_csv(path_or_buf=COVERAGE_PATH, index=False)
    selection_table(selections=selections).to_csv(path_or_buf=SELECTION_TABLE_PATH, index=False)
    stamp = {"created": datetime.now().isoformat(timespec="seconds"), "random_seed": cfg.RANDOM_SEED}
    SELECTION_ALL_PATH.write_text(data=json.dumps(obj={**stamp, "designs": selections}, indent=2, default=str), encoding="utf-8")
    active = {**stamp, "selection_holdout_mode": cfg.SELECTION_HOLDOUT_MODE, **selections[cfg.SELECTION_HOLDOUT_MODE]}
    cfg.BASE_MODEL_SELECTION_PATH.write_text(data=json.dumps(obj=active, indent=2, default=str), encoding="utf-8")

    print("Drawing figures ...")
    selection = selections[cfg.SELECTION_HOLDOUT_MODE]
    top_ml = ml_learner(model_name=selection["ml_models"][0]["model"], group=selection["predictor_group"])
    written = plot_rmse_by_design(intervals=intervals)
    written += plot_rmse_by_distance(distance=distance, top_ml=top_ml) or []
    written += plot_selection(metrics_table=metrics_table, selection=selection)
    write_report(metrics_table=metrics_table, intervals=intervals, distance=distance, coverage=coverage,
                 selections=selections, gi_selected=inputs["gi_selected"])

    for path in [METRICS_PATH, INTERVALS_PATH, DISTANCE_PATH, COVERAGE_PATH, SELECTION_TABLE_PATH, SELECTION_ALL_PATH,
                 cfg.BASE_MODEL_SELECTION_PATH, REPORT_PATH, *written]:
        print(f"  {path}")
    print()
    print(REPORT_PATH.read_text(encoding="utf-8"))


if __name__ == "__main__":
    main()
