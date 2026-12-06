#!/usr/bin/env python3
"""
15c_visualize_test_gapfills_by_meta_model.py

Export independent, publication-ready map panels from the 2025 artificial-gap
test results.  Each map is saved as its own PNG and PDF so that LaTeX controls
the final grid layout.

Outputs
-------
1. One original SMAP field.
2. One masked field for each selected holdout mode.
3. One reconstructed field for every selected
   holdout-mode x framework x meta-model combination.
4. One separate horizontal colorbar.
5. A panel manifest mapping each short panel label to its file and model.
6. A range audit reporting missing and physically out-of-range values.

Each map has a short descriptive label beneath it, such as
"Random-cell | Gated Ridge".  No alphabetical panel labels are generated;
LaTeX controls only the arrangement of the independent images.

The displayed masks are not regenerated here.  They are taken from the shared
2025 holdout manifest produced by 10_generate_holdout_manifests.py, then
restricted to the common-support rows actually compared by
15a_compare_full_reduced_stacks.py.  The script verifies the manifest,
comparison predictions, and original field before exporting any panel.

This script reads existing test predictions.  It does not fit models, modify
source data, or create operational/full daily gap-filled products.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import geopandas as gpd
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
from matplotlib.cm import ScalarMappable
from matplotlib.colors import Normalize
import numpy as np
import pandas as pd

from visualization_common import (
    VISUALIZATION_ROOT,
    auto_marker_size,
    cfg,
    complete_file_path,
    coord_columns,
    read_spatial_csv,
)


# =============================================================================
# USER CONTROLS
# =============================================================================

# The selected date must have rows in test_predictions_wide.csv for both
# requested holdout modes.
TEST_DATE = "2025-09-15"
TEST_PASS = "am"

# Use the same holdout modes and order as the modeling workflow.
# "random_cell" is the pixel-masking experiment.
# "spatial_block" is the contiguous block-masking experiment.
HOLDOUT_MODES = list(cfg.HOLDOUT_MODES)

META_MODELS = [
    "ridge",
    "lasso",
    "elastic_net",
    "hist_gbdt",
    "random_forest",
]

# Main-paper default: compare the five meta-models within the gated framework.
# To export the complete framework comparison, use:
# FRAMEWORKS = ["full", "reduced", "gated"]
FRAMEWORKS = ["full", "reduced", "gated"]

RECONSTRUCTION_SELECTION = [
    # Random-cell comparison
    ("random_cell", "gated", "elastic_net"),
    ("random_cell", "full", "random_forest"),
    ("random_cell", "reduced", "random_forest"),
    ("random_cell", "gated", "random_forest"),

    # Spatial-block comparison
    ("spatial_block", "gated", "elastic_net"),
    ("spatial_block", "full", "random_forest"),
    ("spatial_block", "reduced", "random_forest"),
    ("spatial_block", "gated", "random_forest"),
]
# None exports the full HOLDOUT_MODES x FRAMEWORKS x META_MODELS cross-product.
# For a compact evidence-focused figure, uncomment the list below.  These
# choices are justified by the 2025 test metrics, not by visual appearance:
# - gated Elastic Net: lowest random-cell RMSE;
# - full/gated Random Forest: lowest spatial-block RMSE;
# - reduced Random Forest: useful failure/ablation contrast.
# RECONSTRUCTION_SELECTION: list[tuple[str, str, str]] | None = None
# RECONSTRUCTION_SELECTION = [
#     ("random_cell", "gated", "elastic_net"),
#     ("spatial_block", "full", "random_forest"),
#     ("spatial_block", "reduced", "random_forest"),
#     ("spatial_block", "gated", "random_forest"),
# ]

SM_CMAP = "viridis"
MISSING_PIXEL_COLOR = "0.88"
PIXEL_EDGE_COLOR = (1.0, 1.0, 1.0, 0.20)
PIXEL_EDGE_WIDTH = 0.10

# None gives a shared, date-specific 1st-99th percentile scale across every
# exported panel.  This usually reveals spatial differences more clearly.
#
# For a fixed physical scale, use for example:
# COLOR_LIMITS = (0.0, 0.6)
COLOR_LIMITS: tuple[float, float] | None = None
LOWER_PERCENTILE = 1.0
UPPER_PERCENTILE = 99.0

# These thresholds are used only in range_audit.csv; values are never clipped.
PHYSICAL_MIN = 0.0
PHYSICAL_MAX = 0.6

SHOW_STATIONS = False
STATION_MARKER_SIZE = 10

PANEL_FIGSIZE = (3.65, 2.45)
COLORBAR_FIGSIZE = (5.2, 0.72)
PNG_DPI = 500
CHUNK_SIZE = 250_000

# A spatial-block manifest can fall back to random-cell masking when coordinates
# are unusable or no eligible block exists.  For a journal figure labelled
# "spatial block", fail instead of silently plotting a fallback.
REQUIRE_TRUE_SPATIAL_BLOCK = True
OBSERVED_TOLERANCE = 1e-10


# =============================================================================
# PATHS AND LABELS
# =============================================================================

COMPARISON_DIR = (
    Path(cfg.TEST_DIR)
    / "stacking_framework_comparison"
)

TEST_PREDICTIONS_PATH = (
    COMPARISON_DIR
    / "test_predictions_wide.csv"
)
TEST_HOLDOUT_PATH = Path(cfg.TEST_HOLDOUT_PATH)

DATE_COMPACT = pd.to_datetime(TEST_DATE).strftime("%Y%m%d")
DATE_NORMALIZED = pd.to_datetime(TEST_DATE).strftime("%Y-%m-%d")
PASS_NORMALIZED = TEST_PASS.strip().lower()

OUT_DIR = (
    Path(VISUALIZATION_ROOT)
    / "09_latex_test_panels_labeled"
    / f"{PASS_NORMALIZED}_{DATE_COMPACT}"
)

PANEL_DIR = OUT_DIR / "panels"
COLORBAR_DIR = OUT_DIR / "colorbar"

META_MODEL_LABELS = {
    "ridge": "Ridge",
    "lasso": "LASSO",
    "elastic_net": "Elastic Net",
    "hist_gbdt": "Histogram GBDT",
    "random_forest": "Random Forest",
}

FRAMEWORK_LABELS = {
    "full": "Full stack",
    "reduced": "Reduced stack",
    "gated": "Gated stack",
}

HOLDOUT_LABELS = {
    "random_cell": "Random-cell holdout",
    "spatial_block": "Spatial-block holdout",
}


@dataclass
class Panel:
    display_order: int
    label: str
    file_stem: str
    panel_type: str
    frame: pd.DataFrame
    description: str
    holdout_mode: str = ""
    holdout_generation: str = ""
    framework: str = ""
    meta_model: str = ""


# =============================================================================
# VALIDATION AND DATA HELPERS
# =============================================================================

def prediction_column(
    framework: str,
    meta_model: str,
) -> str:
    return f"pred_{framework}_{meta_model}"


def requested_reconstructions() -> list[tuple[str, str, str]]:
    if RECONSTRUCTION_SELECTION is not None:
        return list(RECONSTRUCTION_SELECTION)
    return [
        (holdout_mode, framework, meta_model)
        for holdout_mode in HOLDOUT_MODES
        for framework in FRAMEWORKS
        for meta_model in META_MODELS
    ]


def validate_controls() -> None:
    if PASS_NORMALIZED not in {"am", "pm"}:
        raise ValueError("TEST_PASS must be 'am' or 'pm'.")

    unknown_holdouts = set(HOLDOUT_MODES) - set(HOLDOUT_LABELS)
    unknown_frameworks = set(FRAMEWORKS) - set(FRAMEWORK_LABELS)
    unknown_models = set(META_MODELS) - set(META_MODEL_LABELS)

    if unknown_holdouts:
        raise ValueError(f"Unknown holdout modes: {sorted(unknown_holdouts)}")
    if unknown_frameworks:
        raise ValueError(f"Unknown frameworks: {sorted(unknown_frameworks)}")
    if unknown_models:
        raise ValueError(f"Unknown meta-models: {sorted(unknown_models)}")

    unknown_selected_holdouts = {
        holdout_mode
        for holdout_mode, _, _ in requested_reconstructions()
        if holdout_mode not in HOLDOUT_LABELS
    }
    unknown_selected_frameworks = {
        framework
        for _, framework, _ in requested_reconstructions()
        if framework not in FRAMEWORK_LABELS
    }
    unknown_selected_models = {
        meta_model
        for _, _, meta_model in requested_reconstructions()
        if meta_model not in META_MODEL_LABELS
    }
    if unknown_selected_holdouts:
        raise ValueError(
            "Unknown holdouts in RECONSTRUCTION_SELECTION: "
            f"{sorted(unknown_selected_holdouts)}"
        )
    if unknown_selected_frameworks:
        raise ValueError(
            "Unknown frameworks in RECONSTRUCTION_SELECTION: "
            f"{sorted(unknown_selected_frameworks)}"
        )
    if unknown_selected_models:
        raise ValueError(
            "Unknown meta-models in RECONSTRUCTION_SELECTION: "
            f"{sorted(unknown_selected_models)}"
        )
    if len(requested_reconstructions()) != len(
        set(requested_reconstructions())
    ):
        raise ValueError(
            "RECONSTRUCTION_SELECTION contains duplicate entries."
        )

    if COLOR_LIMITS is not None:
        if len(COLOR_LIMITS) != 2:
            raise ValueError("COLOR_LIMITS must contain exactly two values.")
        if not COLOR_LIMITS[0] < COLOR_LIMITS[1]:
            raise ValueError("COLOR_LIMITS must satisfy vmin < vmax.")

    if not TEST_PREDICTIONS_PATH.is_file():
        raise FileNotFoundError(
            "Required comparison file was not found:\n"
            f"{TEST_PREDICTIONS_PATH}"
        )
    if not TEST_HOLDOUT_PATH.is_file():
        raise FileNotFoundError(
            "Required shared 2025 holdout manifest was not found:\n"
            f"{TEST_HOLDOUT_PATH}\n"
            "Run 10_generate_holdout_manifests.py before this visualization."
        )


def load_complete_field() -> tuple[pd.DataFrame, gpd.GeoDataFrame | None, Path]:
    path = complete_file_path(
        DATE_NORMALIZED,
        PASS_NORMALIZED,
    )
    frame, geoframe = read_spatial_csv(path)

    key = cfg.KEY
    target = cfg.TARGET

    required = [key, target]
    missing = [column for column in required if column not in frame.columns]
    if missing:
        raise ValueError(
            f"Complete field is missing required columns {missing}: {path}"
        )

    frame = frame.copy()
    frame[key] = frame[key].astype(str)
    frame[target] = pd.to_numeric(frame[target], errors="coerce")

    if frame[key].duplicated().any():
        raise ValueError(
            f"Complete field contains duplicate {key!r} values: {path}"
        )

    if geoframe is not None:
        geoframe = geoframe.copy()
        geoframe[key] = geoframe[key].astype(str)
        geoframe = (
            geoframe.set_index(key)
            .loc[frame[key]]
            .reset_index()
        )

    return frame, geoframe, path


def required_prediction_columns(
    holdout_mode: str | None = None,
) -> list[str]:
    return list(
        dict.fromkeys(
            prediction_column(framework, meta_model)
            for selected_holdout, framework, meta_model
            in requested_reconstructions()
            if holdout_mode is None or selected_holdout == holdout_mode
        )
    )


def load_test_rows(holdout_mode: str) -> pd.DataFrame:
    key = cfg.KEY
    prediction_columns = required_prediction_columns(holdout_mode)
    requested = [
        key,
        "date",
        "pass",
        "holdout_mode",
        "observed",
        *prediction_columns,
    ]

    header = pd.read_csv(
        TEST_PREDICTIONS_PATH,
        nrows=0,
    ).columns.tolist()

    missing = [column for column in requested if column not in header]
    if missing:
        raise ValueError(
            "test_predictions_wide.csv is missing required columns:\n"
            f"{missing}"
        )

    parts: list[pd.DataFrame] = []

    for chunk in pd.read_csv(
        TEST_PREDICTIONS_PATH,
        usecols=requested,
        chunksize=CHUNK_SIZE,
        low_memory=False,
    ):
        dates = pd.to_datetime(
            chunk["date"],
            errors="coerce",
        ).dt.strftime("%Y-%m-%d")

        selected = (
            dates.eq(DATE_NORMALIZED)
            & chunk["pass"].astype(str).str.lower().eq(PASS_NORMALIZED)
            & chunk["holdout_mode"].astype(str).eq(holdout_mode)
        )

        if selected.any():
            retained = chunk.loc[selected].copy()
            retained["date"] = DATE_NORMALIZED
            retained["pass"] = PASS_NORMALIZED
            parts.append(retained)

    if not parts:
        raise RuntimeError(
            "No test rows were found for "
            f"{DATE_NORMALIZED} {PASS_NORMALIZED.upper()} "
            f"{holdout_mode}."
        )

    result = pd.concat(parts, ignore_index=True)
    result[key] = result[key].astype(str)

    if result[key].duplicated().any():
        raise ValueError(
            "Duplicate test pixels were found for "
            f"{DATE_NORMALIZED} {PASS_NORMALIZED.upper()} "
            f"{holdout_mode}."
        )

    numeric = ["observed", *prediction_columns]
    for column in numeric:
        result[column] = pd.to_numeric(result[column], errors="coerce")

    return result


def load_manifest_rows(holdout_mode: str) -> pd.DataFrame:
    """Load the exact shared holdout assigned by step 10."""
    key = cfg.KEY
    requested = [
        key,
        "date",
        "pass",
        "holdout_mode",
        "observed",
        "holdout_generation",
    ]

    header = pd.read_csv(TEST_HOLDOUT_PATH, nrows=0).columns.tolist()
    missing = [column for column in requested if column not in header]
    if missing:
        raise ValueError(
            "The shared test holdout manifest is missing required columns:\n"
            f"{missing}"
        )

    parts: list[pd.DataFrame] = []
    for chunk in pd.read_csv(
        TEST_HOLDOUT_PATH,
        usecols=requested,
        chunksize=CHUNK_SIZE,
        low_memory=False,
    ):
        dates = pd.to_datetime(
            chunk["date"],
            errors="coerce",
        ).dt.strftime("%Y-%m-%d")
        selected = (
            dates.eq(DATE_NORMALIZED)
            & chunk["pass"].astype(str).str.lower().eq(PASS_NORMALIZED)
            & chunk["holdout_mode"].astype(str).eq(holdout_mode)
        )
        if selected.any():
            retained = chunk.loc[selected].copy()
            retained["date"] = DATE_NORMALIZED
            retained["pass"] = PASS_NORMALIZED
            parts.append(retained)

    if not parts:
        raise RuntimeError(
            "No shared holdout-manifest rows were found for "
            f"{DATE_NORMALIZED} {PASS_NORMALIZED.upper()} {holdout_mode}."
        )

    result = pd.concat(parts, ignore_index=True)
    result[key] = result[key].astype(str)
    result["observed"] = pd.to_numeric(
        result["observed"],
        errors="coerce",
    )

    if result[key].duplicated().any():
        raise ValueError(
            "Duplicate pixels were found in the shared holdout manifest for "
            f"{DATE_NORMALIZED} {PASS_NORMALIZED.upper()} {holdout_mode}."
        )

    return result


def verify_mask_against_workflow(
    original: pd.DataFrame,
    test_rows: pd.DataFrame,
    manifest_rows: pd.DataFrame,
    holdout_mode: str,
) -> dict[str, object]:
    """
    Verify that the plotted test mask is the one used by the model comparison.

    Step 15a compares frameworks only on common six-component support, so its
    prediction rows may be a strict subset of the step-10 holdout manifest.
    The figure masks that evaluated subset: every masked pixel therefore has a
    finite reconstruction from every requested framework/meta-model.
    """
    key = cfg.KEY
    target = cfg.TARGET

    test_lookup = test_rows.set_index(key)
    manifest_lookup = manifest_rows.set_index(key)
    original_lookup = original.set_index(key)[target]

    test_keys = set(test_lookup.index)
    manifest_keys = set(manifest_lookup.index)
    extra_test_keys = test_keys - manifest_keys
    if extra_test_keys:
        raise ValueError(
            "The comparison predictions contain pixels that were not assigned "
            f"to the shared {holdout_mode} manifest. Examples: "
            f"{sorted(extra_test_keys)[:10]}"
        )

    generation_values = sorted(
        manifest_rows["holdout_generation"]
        .dropna()
        .astype(str)
        .unique()
        .tolist()
    )
    if len(generation_values) != 1:
        raise ValueError(
            "Expected one holdout_generation value for the selected "
            f"{holdout_mode} retrieval, found {generation_values}."
        )
    generation = generation_values[0]

    if holdout_mode == "random_cell" and generation != "random_cell":
        raise ValueError(
            "The random-cell holdout has an unexpected generation label: "
            f"{generation!r}."
        )
    if (
        holdout_mode == "spatial_block"
        and REQUIRE_TRUE_SPATIAL_BLOCK
        and generation != "contiguous_quantile_block"
    ):
        raise RuntimeError(
            "The selected spatial_block case is actually a random fallback "
            f"({generation}). Choose another TEST_DATE/TEST_PASS for the paper "
            "figure, or set REQUIRE_TRUE_SPATIAL_BLOCK=False only if you intend "
            "to label the panel as a fallback."
        )

    ordered_keys = test_rows[key].tolist()
    test_observed = test_lookup.loc[ordered_keys, "observed"].to_numpy(
        dtype=float
    )
    manifest_observed = manifest_lookup.loc[
        ordered_keys,
        "observed",
    ].to_numpy(dtype=float)
    original_observed = pd.to_numeric(
        original_lookup.loc[ordered_keys],
        errors="coerce",
    ).to_numpy(dtype=float)

    if not np.allclose(
        test_observed,
        manifest_observed,
        rtol=0.0,
        atol=OBSERVED_TOLERANCE,
        equal_nan=False,
    ):
        raise ValueError(
            "Observed values in test_predictions_wide.csv do not match the "
            f"shared {holdout_mode} manifest."
        )
    if not np.allclose(
        test_observed,
        original_observed,
        rtol=0.0,
        atol=OBSERVED_TOLERANCE,
        equal_nan=False,
    ):
        raise ValueError(
            "Observed values in test_predictions_wide.csv do not match the "
            "selected complete original field."
        )

    prediction_columns = required_prediction_columns(holdout_mode)
    finite_predictions = np.isfinite(
        test_rows[prediction_columns].to_numpy(dtype=float)
    )
    if not finite_predictions.all():
        bad_count = int((~finite_predictions).sum())
        raise ValueError(
            f"{bad_count:,} requested prediction values are missing or "
            "non-finite. The paper panels require complete common support."
        )

    return {
        "holdout_mode": holdout_mode,
        "holdout_generation": generation,
        "n_manifest_holdout": len(manifest_rows),
        "n_common_support_plotted": len(test_rows),
        "n_manifest_rows_not_plotted": len(manifest_rows) - len(test_rows),
        "prediction_keys_subset_of_manifest": True,
        "observed_matches_manifest": True,
        "observed_matches_original": True,
        "all_requested_predictions_finite": True,
    }


def reconstruct_fields(
    original: pd.DataFrame,
    test_rows: pd.DataFrame,
    holdout_mode: str,
) -> tuple[pd.DataFrame, dict[tuple[str, str], pd.DataFrame]]:
    key = cfg.KEY
    target = cfg.TARGET

    original = original.copy()
    test_rows = test_rows.copy()
    original[key] = original[key].astype(str)
    test_rows[key] = test_rows[key].astype(str)

    unknown_keys = set(test_rows[key]) - set(original[key])
    if unknown_keys:
        examples = sorted(unknown_keys)[:10]
        raise ValueError(
            "Test pixels are absent from the complete field. "
            f"Examples: {examples}"
        )

    heldout_keys = set(test_rows[key])
    masked = original.copy()
    masked.loc[masked[key].isin(heldout_keys), target] = np.nan

    reconstructed: dict[tuple[str, str], pd.DataFrame] = {}

    combinations = [
        (framework, meta_model)
        for selected_holdout, framework, meta_model
        in requested_reconstructions()
        if selected_holdout == holdout_mode
    ]
    for framework, meta_model in combinations:
        column = prediction_column(framework, meta_model)
        lookup = test_rows.set_index(key)[column]
        field = masked.copy()
        selected = field[key].isin(lookup.index)
        field.loc[selected, target] = (
            field.loc[selected, key].map(lookup)
        )
        reconstructed[(framework, meta_model)] = field

    return masked, reconstructed


def load_station_points(
    target_crs,
) -> gpd.GeoDataFrame | None:
    if not SHOW_STATIONS:
        return None

    configured = [
        getattr(cfg, "IEM_STATIONS_FULL_PATH", None),
        getattr(cfg, "IEM_STATIONS_FULL_FALLBACK_PATH", None),
    ]
    path = next(
        (
            Path(str(value)).expanduser()
            for value in configured
            if value not in (None, "")
            and Path(str(value)).expanduser().is_file()
        ),
        None,
    )

    if path is None:
        print("[warning] IEM station file was not found; overlay skipped.")
        return None

    stations = pd.read_csv(path, low_memory=False)
    stations = stations.loc[:, ~stations.columns.duplicated()].copy()

    lon = next(
        (
            column
            for column in ["lon", "longitude", "station_lon"]
            if column in stations.columns
        ),
        None,
    )
    lat = next(
        (
            column
            for column in ["lat", "latitude", "station_lat"]
            if column in stations.columns
        ),
        None,
    )

    if lon is None or lat is None:
        print("[warning] Station longitude/latitude columns were not found.")
        return None

    stations[lon] = pd.to_numeric(stations[lon], errors="coerce")
    stations[lat] = pd.to_numeric(stations[lat], errors="coerce")
    stations = (
        stations.dropna(subset=[lon, lat])
        .drop_duplicates([lon, lat])
    )

    points = gpd.GeoDataFrame(
        stations,
        geometry=gpd.points_from_xy(stations[lon], stations[lat]),
        crs="EPSG:4326",
    )

    if target_crs is not None:
        points = points.to_crs(target_crs)

    return points


# =============================================================================
# PANEL CONSTRUCTION
# =============================================================================

def build_panels(
    original: pd.DataFrame,
    test_rows_by_holdout: dict[str, pd.DataFrame],
    verification_by_holdout: dict[str, dict[str, object]],
) -> list[Panel]:
    panels: list[Panel] = []

    def add_panel(
        *,
        label: str,
        panel_type: str,
        frame: pd.DataFrame,
        description: str,
        holdout_mode: str = "",
        holdout_generation: str = "",
        framework: str = "",
        meta_model: str = "",
    ) -> None:
        index = len(panels)
        components = [
            panel_type,
            holdout_mode,
            framework,
            meta_model,
        ]
        file_stem = "_".join(
            component
            for component in components
            if component
        )

        panels.append(
            Panel(
                display_order=index + 1,
                label=label,
                file_stem=file_stem,
                panel_type=panel_type,
                frame=frame,
                description=description,
                holdout_mode=holdout_mode,
                holdout_generation=holdout_generation,
                framework=framework,
                meta_model=meta_model,
            )
        )

    add_panel(
        label="Original SMAP",
        panel_type="original",
        frame=original.copy(),
        description=(
            f"Original SMAP field, {DATE_NORMALIZED} "
            f"{PASS_NORMALIZED.upper()}"
        ),
    )

    for holdout_mode in HOLDOUT_MODES:
        holdout_generation = str(
            verification_by_holdout[holdout_mode]["holdout_generation"]
        )
        masked, reconstructed = reconstruct_fields(
            original,
            test_rows_by_holdout[holdout_mode],
            holdout_mode,
        )

        add_panel(
            label=(
                "Random-cell mask"
                if holdout_mode == "random_cell"
                else "Spatial-block mask"
            ),
            panel_type="masked",
            frame=masked,
            description=f"{HOLDOUT_LABELS[holdout_mode]} masked field",
            holdout_mode=holdout_mode,
            holdout_generation=holdout_generation,
        )

        combinations = [
            (framework, meta_model)
            for selected_holdout, framework, meta_model
            in requested_reconstructions()
            if selected_holdout == holdout_mode
        ]
        for framework, meta_model in combinations:
            mask_label = (
                "Random-cell"
                if holdout_mode == "random_cell"
                else "Spatial-block"
            )
            add_panel(
                label=(
                    f"{mask_label} | "
                    f"{FRAMEWORK_LABELS[framework]} "
                    f"{META_MODEL_LABELS[meta_model]}"
                ),
                panel_type="reconstructed",
                frame=reconstructed[(framework, meta_model)],
                description=(
                    f"{HOLDOUT_LABELS[holdout_mode]}, "
                    f"{FRAMEWORK_LABELS[framework]}, "
                    f"{META_MODEL_LABELS[meta_model]}"
                ),
                holdout_mode=holdout_mode,
                holdout_generation=holdout_generation,
                framework=framework,
                meta_model=meta_model,
            )

    return panels


def determine_color_limits(
    panels: list[Panel],
) -> tuple[float, float]:
    if COLOR_LIMITS is not None:
        return float(COLOR_LIMITS[0]), float(COLOR_LIMITS[1])

    values: list[np.ndarray] = []

    for panel in panels:
        array = pd.to_numeric(
            panel.frame[cfg.TARGET],
            errors="coerce",
        ).to_numpy(dtype=float)
        finite = array[np.isfinite(array)]
        if finite.size:
            values.append(finite)

    if not values:
        raise ValueError("No finite SM values were available for plotting.")

    combined = np.concatenate(values)
    vmin = float(np.percentile(combined, LOWER_PERCENTILE))
    vmax = float(np.percentile(combined, UPPER_PERCENTILE))

    if not np.isfinite(vmin) or not np.isfinite(vmax):
        raise ValueError("Calculated color limits are not finite.")
    if vmin == vmax:
        delta = max(abs(vmin) * 1e-6, 1e-6)
        vmin -= delta
        vmax += delta

    return vmin, vmax


# =============================================================================
# PLOTTING
# =============================================================================

def draw_field(
    axis,
    frame: pd.DataFrame,
    geoframe: gpd.GeoDataFrame | None,
    stations: gpd.GeoDataFrame | None,
    *,
    vmin: float,
    vmax: float,
) -> None:
    values = pd.to_numeric(frame[cfg.TARGET], errors="coerce")

    if geoframe is not None:
        spatial = geoframe.copy()
        spatial["_sm_value"] = values.to_numpy()
        spatial.plot(
            column="_sm_value",
            ax=axis,
            cmap=SM_CMAP,
            vmin=vmin,
            vmax=vmax,
            linewidth=PIXEL_EDGE_WIDTH,
            edgecolor=PIXEL_EDGE_COLOR,
            missing_kwds={
                "color": MISSING_PIXEL_COLOR,
                "edgecolor": PIXEL_EDGE_COLOR,
                "linewidth": PIXEL_EDGE_WIDTH,
            },
            rasterized=True,
        )

        if (
            SHOW_STATIONS
            and stations is not None
            and not stations.empty
        ):
            stations.plot(
                ax=axis,
                color="black",
                marker="o",
                markersize=STATION_MARKER_SIZE,
                edgecolor="white",
                linewidth=0.30,
                alpha=0.95,
                zorder=10,
            )
    else:
        xcol, ycol = coord_columns(frame)
        x = pd.to_numeric(frame[xcol], errors="coerce")
        y = pd.to_numeric(frame[ycol], errors="coerce")
        valid_xy = np.isfinite(x) & np.isfinite(y)
        present = valid_xy & np.isfinite(values)
        missing = valid_xy & ~np.isfinite(values)
        marker_size = auto_marker_size(len(frame))

        axis.scatter(
            x[missing],
            y[missing],
            color=MISSING_PIXEL_COLOR,
            marker="s",
            s=marker_size,
            linewidths=0,
            rasterized=True,
        )
        axis.scatter(
            x[present],
            y[present],
            c=values[present],
            cmap=SM_CMAP,
            vmin=vmin,
            vmax=vmax,
            marker="s",
            s=marker_size,
            linewidths=0,
            rasterized=True,
        )

    axis.set_axis_off()
    axis.set_aspect("equal", adjustable="box")
    axis.set_anchor("C")


def export_panel(
    panel: Panel,
    geoframe: gpd.GeoDataFrame | None,
    stations: gpd.GeoDataFrame | None,
    *,
    vmin: float,
    vmax: float,
) -> None:
    figure = plt.figure(figsize=PANEL_FIGSIZE)
    axis = figure.add_axes([0.01, 0.18, 0.98, 0.81])

    draw_field(
        axis,
        panel.frame,
        geoframe,
        stations,
        vmin=vmin,
        vmax=vmax,
    )

    # Print a short descriptive label beneath the independent map.
    figure.text(
        0.5,
        0.025,
        panel.label.replace(" | ", "\n"),
        ha="center",
        va="bottom",
        fontsize=9.5,
        fontweight="normal",
        linespacing=1.05,
    )

    output = PANEL_DIR / panel.file_stem
    figure.savefig(
        output.with_suffix(".png"),
        dpi=PNG_DPI,
        bbox_inches="tight",
        pad_inches=0.015,
    )
    figure.savefig(
        output.with_suffix(".pdf"),
        bbox_inches="tight",
        pad_inches=0.015,
    )
    plt.close(figure)


def export_colorbar(
    *,
    vmin: float,
    vmax: float,
) -> None:
    figure = plt.figure(figsize=COLORBAR_FIGSIZE)
    axis = figure.add_axes([0.06, 0.47, 0.88, 0.27])

    mappable = ScalarMappable(
        norm=Normalize(vmin=vmin, vmax=vmax),
        cmap=SM_CMAP,
    )
    mappable.set_array([])

    colorbar = figure.colorbar(
        mappable,
        cax=axis,
        orientation="horizontal",
    )
    colorbar.set_label(
        r"SM (m$^3$ m$^{-3}$)",
        fontsize=10,
        labelpad=3,
    )
    colorbar.ax.tick_params(labelsize=9)

    output = COLORBAR_DIR / (
        f"shared_colorbar_{PASS_NORMALIZED}_{DATE_COMPACT}"
    )
    figure.savefig(
        output.with_suffix(".png"),
        dpi=PNG_DPI,
        bbox_inches="tight",
        pad_inches=0.02,
        transparent=True,
    )
    figure.savefig(
        output.with_suffix(".pdf"),
        bbox_inches="tight",
        pad_inches=0.02,
        transparent=True,
    )
    plt.close(figure)


# =============================================================================
# TABLES
# =============================================================================

def write_manifest(panels: list[Panel]) -> Path:
    rows = []

    for panel in panels:
        rows.append(
            {
                "display_order": panel.display_order,
                "panel_label": panel.label,
                "file_stem": panel.file_stem,
                "png_file": str(
                    (PANEL_DIR / panel.file_stem).with_suffix(".png")
                ),
                "pdf_file": str(
                    (PANEL_DIR / panel.file_stem).with_suffix(".pdf")
                ),
                "date": DATE_NORMALIZED,
                "pass": PASS_NORMALIZED,
                "panel_type": panel.panel_type,
                "holdout_mode": panel.holdout_mode,
                "holdout_generation": panel.holdout_generation,
                "framework": panel.framework,
                "meta_model": panel.meta_model,
                "description": panel.description,
            }
        )

    path = OUT_DIR / "panel_manifest.csv"
    pd.DataFrame(rows).to_csv(path, index=False)
    return path


def write_mask_verification(
    verification_by_holdout: dict[str, dict[str, object]],
) -> Path:
    path = OUT_DIR / "mask_verification.csv"
    rows = [
        verification_by_holdout[holdout_mode]
        for holdout_mode in HOLDOUT_MODES
    ]
    pd.DataFrame(rows).to_csv(path, index=False)
    return path


def write_range_audit(
    panels: list[Panel],
    *,
    vmin: float,
    vmax: float,
) -> Path:
    rows = []

    for panel in panels:
        values = pd.to_numeric(
            panel.frame[cfg.TARGET],
            errors="coerce",
        )
        finite = values[np.isfinite(values)]

        rows.append(
            {
                "display_order": panel.display_order,
                "panel_label": panel.label,
                "file_stem": panel.file_stem,
                "description": panel.description,
                "n_pixels": len(values),
                "n_finite": len(finite),
                "n_missing": int(values.isna().sum()),
                "minimum": float(finite.min()) if len(finite) else np.nan,
                "maximum": float(finite.max()) if len(finite) else np.nan,
                "n_below_physical_min": int(
                    (finite < PHYSICAL_MIN).sum()
                ),
                "n_above_physical_max": int(
                    (finite > PHYSICAL_MAX).sum()
                ),
                "colorbar_vmin": vmin,
                "colorbar_vmax": vmax,
            }
        )

    path = OUT_DIR / "panel_range_audit.csv"
    pd.DataFrame(rows).to_csv(path, index=False)
    return path


def write_summary(
    *,
    complete_path: Path,
    panels: list[Panel],
    test_rows_by_holdout: dict[str, pd.DataFrame],
    verification_by_holdout: dict[str, dict[str, object]],
    vmin: float,
    vmax: float,
) -> Path:
    lines = [
        "LaTeX test-panel export",
        "=" * 78,
        f"Date: {DATE_NORMALIZED}",
        f"Pass: {PASS_NORMALIZED.upper()}",
        f"Complete field: {complete_path}",
        f"Shared holdout manifest: {TEST_HOLDOUT_PATH}",
        f"Test predictions: {TEST_PREDICTIONS_PATH}",
        f"Panels: {len(panels)}",
        f"Meta-models: {', '.join(META_MODELS)}",
        f"Frameworks: {', '.join(FRAMEWORKS)}",
        f"Holdout modes: {', '.join(HOLDOUT_MODES)}",
        f"Shared color limits: [{vmin:.8f}, {vmax:.8f}]",
        (
            "Color mode: explicit"
            if COLOR_LIMITS is not None
            else (
                "Color mode: shared date-specific "
                f"{LOWER_PERCENTILE:g}th-"
                f"{UPPER_PERCENTILE:g}th percentiles"
            )
        ),
        "",
        "Mask verification:",
    ]

    for holdout_mode in HOLDOUT_MODES:
        verification = verification_by_holdout[holdout_mode]
        lines.append(
            f"  {holdout_mode}: generation="
            f"{verification['holdout_generation']}; "
            f"manifest={verification['n_manifest_holdout']:,}; "
            f"common-support plotted="
            f"{len(test_rows_by_holdout[holdout_mode]):,}; "
            f"manifest rows not plotted="
            f"{verification['n_manifest_rows_not_plotted']:,}"
        )

    lines.extend(
        [
            "",
            "Each map has a short descriptive label beneath it.",
            "No alphabetical panel labels are generated.",
            "Use panel_manifest.csv for the paper caption and file ordering.",
            (
                "Masks use the shared step-10 manifest, restricted to the "
                "common-support rows compared in step 15a."
            ),
            (
                "mask_verification.csv records the manifest-generation label "
                "and all consistency checks."
            ),
            "The colorbar is saved separately in the colorbar directory.",
            "No predictions were clipped or modified.",
        ]
    )

    path = OUT_DIR / "export_summary.txt"
    path.write_text("\n".join(lines), encoding="utf-8")
    return path


# =============================================================================
# MAIN
# =============================================================================

def main() -> None:
    validate_controls()

    PANEL_DIR.mkdir(parents=True, exist_ok=True)
    COLORBAR_DIR.mkdir(parents=True, exist_ok=True)

    original, geoframe, complete_path = load_complete_field()
    stations = load_station_points(
        geoframe.crs if geoframe is not None else None
    )

    test_rows_by_holdout = {
        holdout_mode: load_test_rows(holdout_mode)
        for holdout_mode in HOLDOUT_MODES
    }
    manifest_rows_by_holdout = {
        holdout_mode: load_manifest_rows(holdout_mode)
        for holdout_mode in HOLDOUT_MODES
    }
    verification_by_holdout = {
        holdout_mode: verify_mask_against_workflow(
            original,
            test_rows_by_holdout[holdout_mode],
            manifest_rows_by_holdout[holdout_mode],
            holdout_mode,
        )
        for holdout_mode in HOLDOUT_MODES
    }

    panels = build_panels(
        original,
        test_rows_by_holdout,
        verification_by_holdout,
    )
    vmin, vmax = determine_color_limits(panels)

    print("15c: Export independent test panels for LaTeX")
    print("=" * 78)
    print(f"Date/pass: {DATE_NORMALIZED} {PASS_NORMALIZED.upper()}")
    print(f"Panels:    {len(panels)}")
    print(f"Scale:     [{vmin:.6f}, {vmax:.6f}]")
    print(f"Output:    {OUT_DIR}")
    print("=" * 78)

    for index, panel in enumerate(panels, start=1):
        export_panel(
            panel,
            geoframe,
            stations,
            vmin=vmin,
            vmax=vmax,
        )
        print(
            f"[{index:02d}/{len(panels):02d}] "
            f"{panel.label}: {panel.description}"
        )

    export_colorbar(vmin=vmin, vmax=vmax)
    manifest_path = write_manifest(panels)
    verification_path = write_mask_verification(
        verification_by_holdout
    )
    audit_path = write_range_audit(
        panels,
        vmin=vmin,
        vmax=vmax,
    )
    summary_path = write_summary(
        complete_path=complete_path,
        panels=panels,
        test_rows_by_holdout=test_rows_by_holdout,
        verification_by_holdout=verification_by_holdout,
        vmin=vmin,
        vmax=vmax,
    )

    print("\nSaved:")
    print(f"  Panels:   {PANEL_DIR}")
    print(f"  Colorbar: {COLORBAR_DIR}")
    print(f"  Manifest: {manifest_path}")
    print(f"  Mask QA:  {verification_path}")
    print(f"  Audit:    {audit_path}")
    print(f"  Summary:  {summary_path}")


if __name__ == "__main__":
    main()