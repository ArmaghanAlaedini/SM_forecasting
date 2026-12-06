#!/usr/bin/env python3
"""Visualize a selected final gap-filled SMAP archive.

The script reads:

* original: ``smap_iem_<pass>_complete_<YYYYMMDD>.csv``
* final: ``smap_iem_<pass>_gapfilled_<YYYYMMDD>.csv``

If ``--date`` is omitted, the date/pass with the largest number of originally
missing pixels is selected from ``gapfill_summary_by_file.csv``.
"""
#run from the termianl
# python   src/code/smap_gap_filling/Visualization/12b_visualize_final_gapfill_results.py   --date 2025-09-15   --pass-name pm

from __future__ import annotations

import argparse
from pathlib import Path

import geopandas as gpd
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
from matplotlib.cm import ScalarMappable
from matplotlib.colors import Normalize
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
import numpy as np
import pandas as pd

from visualization_common import (
    VISUALIZATION_ROOT,
    auto_marker_size,
    cfg,
    complete_file_path,
    coord_columns,
    gapfilled_file_path,
    pretty_method,
    read_spatial_csv,
    robust_limits,
    save_figure,
)


# =============================================================================
# Output paths
# =============================================================================

FINAL_DIR = Path(cfg.FINAL_DIR)
OUT_DIR = VISUALIZATION_ROOT / "06_final_gapfill"
FIG_DIR = OUT_DIR / "figures"
FIXED_COLOR_LIMITS: tuple[float, float] | None = None

OUT_DIR.mkdir(parents=True, exist_ok=True)
FIG_DIR.mkdir(parents=True, exist_ok=True)

SUMMARY_PATH = FINAL_DIR / "gapfill_summary_by_file.csv"


# =============================================================================
# Plot appearance
# =============================================================================

METHOD_COLORS = {
    "observed": "#4C78A8",
    "stacking": "#59A14F",
    "stacking_gated_full_random_forest": "#59A14F",
    "stacking_gated_reduced_random_forest": "#F28E2B",
    "nearest_neighbor_same_day": "#F28E2B",
    "centroid_ordinary_kriging": "#B07AA1",
    "regression_kriging": "#E15759",
    "xgboost": "#76B7B2",
    "hist_gbdt": "#EDC948",
    "random_forest": "#9C755F",
    "none": "#BAB0AC",
}

_COMMON_PRETTY_METHOD = pretty_method


def pretty_method(method: str) -> str:
    """Use publication labels for the new gated-RF production routes."""
    labels = {
        "stacking_gated_full_random_forest": "Gated full Random Forest",
        "stacking_gated_reduced_random_forest": "Gated reduced Random Forest",
    }
    return labels.get(str(method), _COMMON_PRETTY_METHOD(str(method)))

STATUS_COLORS = {
    "observed": "#4C78A8",
    "filled": "#59A14F",
    "unfilled": "#E15759",
}

MISSING_PIXEL_COLOR = "0.90"
STATION_COLOR = "black"
STATION_MARKER_SIZE = 16


# =============================================================================
# Command-line controls
# =============================================================================

def parse_args() -> argparse.Namespace:
    """Parse command-line controls."""
    parser = argparse.ArgumentParser(description=__doc__)

    parser.add_argument(
        "--date",
        default=None,
        help=(
            "Date to visualize in YYYY-MM-DD or YYYYMMDD format. "
            "If omitted, the retrieval with the most original gaps is selected."
        ),
    )

    parser.add_argument(
        "--pass-name",
        "--pass",
        dest="pass_name",
        choices=("am", "pm"),
        default="am",
        help="SMAP satellite pass to visualize (default: am).",
    )

    parser.add_argument(
        "--no-stations",
        action="store_true",
        help="Do not overlay IEM in situ station locations.",
    )

    parser.add_argument(
        "--final-dir",
        type=Path,
        default=Path(cfg.FINAL_DIR),
        help=(
            "Directory containing am/, pm/, and gapfill_summary_by_file.csv. "
            "This allows a Ridge archive and the gated-RF archive to coexist "
            "without editing 00_config.py."
        ),
    )

    parser.add_argument(
        "--output-tag",
        default=None,
        help=(
            "Optional suffix for the visualization output directory. "
            "By default, the final-directory name is used."
        ),
    )

    parser.add_argument(
        "--color-min",
        type=float,
        default=None,
        help=(
            "Optional fixed lower SM color limit. Supply together with "
            "--color-max when comparing different final archives."
        ),
    )

    parser.add_argument(
        "--color-max",
        type=float,
        default=None,
        help=(
            "Optional fixed upper SM color limit. Supply together with "
            "--color-min when comparing different final archives."
        ),
    )

    return parser.parse_args()


# =============================================================================
# Data helpers
# =============================================================================

def coerce_bool(series: pd.Series, *, name: str) -> pd.Series:
    """Convert a CSV column to a reliable Boolean series."""
    if pd.api.types.is_bool_dtype(series):
        return series.fillna(False).astype(bool)

    numeric = pd.to_numeric(series, errors="coerce")
    text = series.astype("string").str.strip().str.lower()

    result = pd.Series(pd.NA, index=series.index, dtype="boolean")
    result.loc[numeric.eq(1)] = True
    result.loc[numeric.eq(0)] = False
    result.loc[text.isin({"true", "t", "yes", "y"})] = True
    result.loc[text.isin({"false", "f", "no", "n", ""})] = False
    result.loc[series.isna()] = False

    invalid = result.isna()
    if invalid.any():
        examples = sorted(text.loc[invalid].dropna().unique().tolist())[:5]
        raise ValueError(
            f"Column {name!r} contains unrecognized Boolean values: {examples}"
        )

    return result.astype(bool)


def choose_date(pass_name: str, requested_date: str | None) -> str:
    """Return the requested date or automatically select one."""
    if requested_date is not None:
        try:
            parsed = pd.to_datetime(requested_date, errors="raise")
        except (TypeError, ValueError) as exc:
            raise ValueError(
                f"Invalid --date value {requested_date!r}; "
                "use YYYY-MM-DD or YYYYMMDD."
            ) from exc

        return parsed.strftime("%Y-%m-%d")

    if not SUMMARY_PATH.exists():
        raise FileNotFoundError(
            "No --date was supplied and the summary file is missing: "
            f"{SUMMARY_PATH}"
        )

    summary = pd.read_csv(SUMMARY_PATH)
    summary["date"] = pd.to_datetime(summary["date"], errors="coerce")
    summary["n_missing_original"] = pd.to_numeric(
        summary["n_missing_original"],
        errors="coerce",
    )

    candidates = summary[
        summary["pass"].astype(str).str.lower().eq(pass_name)
        & summary["date"].notna()
        & summary["n_missing_original"].gt(0)
    ].copy()

    if candidates.empty:
        raise RuntimeError(
            f"No gap-filled day with original gaps was found for pass={pass_name}."
        )

    row = candidates.sort_values(
        ["n_missing_original", "date"],
        ascending=[False, True],
    ).iloc[0]

    return row["date"].strftime("%Y-%m-%d")


def load_aligned_day(date: str, pass_name: str):
    """Load and align the original and final files by SMAP pixel key."""
    original_path = complete_file_path(date, pass_name)
    ymd = pd.to_datetime(date).strftime("%Y%m%d")
    final_path = (
        FINAL_DIR
        / pass_name
        / f"smap_iem_{pass_name}_gapfilled_{ymd}.csv"
    )

    original, original_geo = read_spatial_csv(original_path)
    final, final_geo = read_spatial_csv(final_path)

    key = cfg.KEY

    for name, frame in (("original", original), ("final", final)):
        if key not in frame.columns:
            raise ValueError(
                f"{name} file does not contain {key}: {date} {pass_name}"
            )

        frame[key] = frame[key].astype(str)

        if frame[key].duplicated().any():
            raise ValueError(f"{name} file contains duplicate {key} values.")

    original_keys = set(original[key])
    final_keys = set(final[key])

    if original_keys != final_keys:
        raise ValueError(
            "Original and final files do not contain the same SMAP pixel keys. "
            f"Only original={len(original_keys - final_keys)}, "
            f"only final={len(final_keys - original_keys)}"
        )

    final_order = final.set_index(key)
    original = original.set_index(key).loc[final_order.index].reset_index()
    final = final_order.reset_index()

    if original_geo is not None:
        original_geo[key] = original_geo[key].astype(str)
        original_geo = (
            original_geo.set_index(key)
            .loc[final[key]]
            .reset_index()
        )

    if final_geo is not None:
        final_geo[key] = final_geo[key].astype(str)
        final_geo = (
            final_geo.set_index(key)
            .loc[final[key]]
            .reset_index()
        )

    if cfg.TARGET not in original.columns:
        raise ValueError(
            f"Original complete file is missing target column {cfg.TARGET!r}."
        )

    required = [
        cfg.TARGET,
        "soil_moisture_filled",
        "fill_status",
        "fill_method",
        "stacking_eligible",
    ]

    missing = [column for column in required if column not in final.columns]

    if missing:
        raise ValueError(
            f"Final gap-filled file is missing required columns: {missing}"
        )

    final["stacking_eligible"] = coerce_bool(
        final["stacking_eligible"],
        name="stacking_eligible",
    )

    return (
        original,
        final,
        original_geo,
        final_geo,
        original_path,
        final_path,
    )


def load_station_points(
    target_crs,
    disabled: bool,
) -> gpd.GeoDataFrame | None:
    """Load IEM in situ station locations and project them to the map CRS."""
    if disabled:
        return None

    configured_paths = [
        getattr(cfg, "IEM_STATIONS_FULL_PATH", None),
        getattr(cfg, "IEM_STATIONS_FULL_FALLBACK_PATH", None),
    ]

    candidates = [
        Path(str(value)).expanduser()
        for value in configured_paths
        if value not in (None, "")
    ]

    path = next(
        (candidate for candidate in candidates if candidate.is_file()),
        None,
    )

    if path is None:
        print(
            "[warning] Station overlay skipped: configured station file was not found."
        )
        return None

    stations = pd.read_csv(path, low_memory=False)
    stations = stations.loc[:, ~stations.columns.duplicated()].copy()

    lon_candidates = ["lon", "longitude", "station_lon"]
    lat_candidates = ["lat", "latitude", "station_lat"]

    lon = next(
        (column for column in lon_candidates if column in stations),
        None,
    )
    lat = next(
        (column for column in lat_candidates if column in stations),
        None,
    )

    if lon is None or lat is None:
        print(
            f"[warning] Station overlay skipped: no longitude/latitude columns in {path}"
        )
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
# Plot helpers
# =============================================================================

def overlay_stations(
    ax,
    stations: gpd.GeoDataFrame | None,
) -> None:
    """Overlay black IEM in situ station points."""
    if stations is None or stations.empty:
        return

    stations.plot(
        ax=ax,
        color=STATION_COLOR,
        marker="o",
        markersize=STATION_MARKER_SIZE,
        edgecolor="white",
        linewidth=0.35,
        alpha=0.95,
        zorder=10,
    )


def station_legend_handle() -> Line2D:
    """Create the legend symbol for the IEM in situ stations."""
    return Line2D(
        [0],
        [0],
        marker="o",
        color="none",
        markerfacecolor=STATION_COLOR,
        markeredgecolor="white",
        markeredgewidth=0.5,
        markersize=6,
        linestyle="None",
        label="IEM in situ stations",
    )


def plot_continuous(
    ax,
    frame: pd.DataFrame,
    geoframe: gpd.GeoDataFrame | None,
    column: str,
    *,
    vmin: float,
    vmax: float,
    stations: gpd.GeoDataFrame | None,
) -> None:
    """Plot a continuous SM field."""
    values = pd.to_numeric(frame[column], errors="coerce")

    if geoframe is not None:
        spatial = geoframe.copy()
        spatial[column] = values.to_numpy()

        spatial.plot(
            column=column,
            ax=ax,
            cmap="viridis",
            vmin=vmin,
            vmax=vmax,
            linewidth=0,
            missing_kwds={"color": MISSING_PIXEL_COLOR},
            rasterized=True,
        )

        overlay_stations(ax, stations)

        ax.set_axis_off()
        ax.set_aspect("equal")
        return

    xcol, ycol = coord_columns(frame)
    x = pd.to_numeric(frame[xcol], errors="coerce")
    y = pd.to_numeric(frame[ycol], errors="coerce")

    valid = np.isfinite(x) & np.isfinite(y) & np.isfinite(values)

    ax.scatter(
        x[valid],
        y[valid],
        c=values[valid],
        cmap="viridis",
        vmin=vmin,
        vmax=vmax,
        marker="s",
        s=auto_marker_size(len(frame)),
        linewidths=0,
        rasterized=True,
    )

    ax.set_xlabel(xcol)
    ax.set_ylabel(ycol)
    ax.set_aspect("equal", adjustable="box")
    ax.grid(alpha=0.15)


# =============================================================================
# Main before/after figure
# =============================================================================

def plot_before_after(
    original: pd.DataFrame,
    final: pd.DataFrame,
    original_geo,
    final_geo,
    stations,
    date: str,
    pass_name: str,
) -> None:
    """Plot journal-style original and final SM fields.

    Manual spacing controls
    -----------------------
    The four-element lists passed to ``fig.add_axes`` follow:

        [left, bottom, width, height]

    All values are fractions of the complete figure dimensions.

    To increase or decrease spacing later:

    * Main title vertical position:
      change ``MAIN_TITLE_Y``.
    * Distance between the main title and maps:
      change ``MAP_BOTTOM`` or ``MAP_HEIGHT``.
      The map top is ``MAP_BOTTOM + MAP_HEIGHT``.
    * Distance between maps and colorbar:
      change ``COLORBAR_BOTTOM``.
    * Colorbar length:
      change ``COLORBAR_LEFT`` and ``COLORBAR_WIDTH``.
    * Horizontal distance between maps:
      change ``LEFT_MAP_LEFT``, ``RIGHT_MAP_LEFT``, and ``MAP_WIDTH``.
    """
    if FIXED_COLOR_LIMITS is None:
        vmin, vmax = robust_limits(
            [
                original[cfg.TARGET],
                final["soil_moisture_filled"],
            ]
        )
    else:
        vmin, vmax = FIXED_COLOR_LIMITS

    if vmin is None or vmax is None:
        raise ValueError(
            "No finite SM values were available for the before/after map."
        )

    # -------------------------------------------------------------------------
    # Journal-figure dimensions and spacing controls
    # -------------------------------------------------------------------------

    FIGURE_WIDTH = 14.5
    FIGURE_HEIGHT = 5.2

    # Main title. Lower values move the title downward.
    MAIN_TITLE_Y = 0.965

    # Map positions. Increasing MAP_BOTTOM moves both maps upward.
    # Increasing MAP_HEIGHT also raises their top edge.
    MAP_BOTTOM = 0.265
    MAP_HEIGHT = 0.555
    MAP_WIDTH = 0.405

    LEFT_MAP_LEFT = 0.055
    RIGHT_MAP_LEFT = 0.535

    # Compact horizontal colorbar.
    # Increase COLORBAR_BOTTOM to move it closer to the maps.
    COLORBAR_LEFT = 0.365
    COLORBAR_BOTTOM = 0.175
    COLORBAR_WIDTH = 0.270
    COLORBAR_HEIGHT = 0.030

    fig = plt.figure(
        figsize=(FIGURE_WIDTH, FIGURE_HEIGHT),
        constrained_layout=False,
    )

    # Create the two map axes using exact figure coordinates. This prevents
    # Matplotlib's automatic layout routines from reintroducing large gaps.
    axes = [
        fig.add_axes(
            [
                LEFT_MAP_LEFT,
                MAP_BOTTOM,
                MAP_WIDTH,
                MAP_HEIGHT,
            ]
        ),
        fig.add_axes(
            [
                RIGHT_MAP_LEFT,
                MAP_BOTTOM,
                MAP_WIDTH,
                MAP_HEIGHT,
            ]
        ),
    ]

    plot_continuous(
        axes[0],
        original,
        original_geo,
        cfg.TARGET,
        vmin=vmin,
        vmax=vmax,
        stations=stations,
    )

    plot_continuous(
        axes[1],
        final,
        final_geo,
        "soil_moisture_filled",
        vmin=vmin,
        vmax=vmax,
        stations=stations,
    )

    # Equal-aspect maps can otherwise be vertically centered inside their axes.
    # North anchoring keeps both maps aligned toward the top.
    for ax in axes:
        ax.set_anchor("N")

    axes[0].set_title(
        "Original SMAP SM",
        fontsize=11,
        fontweight="normal",
        pad=6,
    )

    axes[1].set_title(
        "Final gap-filled SMAP SM",
        fontsize=11,
        fontweight="normal",
        pad=6,
    )

    # Add one explanatory legend to avoid repeating the station label.
    if stations is not None and not stations.empty:
        axes[0].legend(
            handles=[station_legend_handle()],
            loc="lower left",
            bbox_to_anchor=(0.00, -0.05),
            borderaxespad=0.3,
            frameon=True,
            framealpha=0.92,
            facecolor="white",
            edgecolor="0.75",
            fontsize=8,
            borderpad=0.45,
            handletextpad=0.45,
        )

    fig.suptitle(
        f"Before and after gap filling — {date} {pass_name.upper()}",
        fontsize=15,
        fontweight="normal",
        y=MAIN_TITLE_Y,
    )

    # Create a short horizontal colorbar directly below the maps.
    colorbar_ax = fig.add_axes(
        [
            COLORBAR_LEFT,
            COLORBAR_BOTTOM,
            COLORBAR_WIDTH,
            COLORBAR_HEIGHT,
        ]
    )

    mappable = ScalarMappable(
        norm=Normalize(vmin=vmin, vmax=vmax),
        cmap="viridis",
    )
    mappable.set_array([])

    colorbar = fig.colorbar(
        mappable,
        cax=colorbar_ax,
        orientation="horizontal",
    )

    colorbar.set_label(
        r"SM (m$^3$ m$^{-3}$)",
        fontsize=9,
        labelpad=3,
    )

    colorbar.ax.tick_params(
        axis="x",
        labelsize=8,
        length=3,
        width=0.8,
        direction="out",
    )

    colorbar.outline.set_linewidth(0.8)

    save_figure(
        fig,
        FIG_DIR / f"before_after_{pass_name}_{date.replace('-', '')}",
    )

# =============================================================================
# Categorical maps
# =============================================================================

def plot_category(
    frame: pd.DataFrame,
    geoframe: gpd.GeoDataFrame | None,
    column: str,
    colors: dict[str, str],
    stations,
    title: str,
    filename: str,
) -> None:
    """Plot a categorical field such as fill status or fill method."""
    categories = frame[column].fillna("none").astype(str)
    present = set(categories.unique())
    ordered_categories = [
        category for category in colors
        if category in present
    ]
    ordered_categories.extend(
        sorted(present.difference(ordered_categories))
    )

    fig, ax = plt.subplots(figsize=(9.5, 7.3))

    if geoframe is not None:
        spatial = geoframe.copy()
        spatial[column] = categories.to_numpy()

        for category in ordered_categories:
            mask = spatial[column].eq(category)

            spatial.loc[mask].plot(
                ax=ax,
                color=colors.get(category, "0.55"),
                linewidth=0,
                rasterized=True,
            )

        overlay_stations(ax, stations)
        ax.set_axis_off()
        ax.set_aspect("equal")

    else:
        xcol, ycol = coord_columns(frame)
        x = pd.to_numeric(frame[xcol], errors="coerce")
        y = pd.to_numeric(frame[ycol], errors="coerce")

        for category in ordered_categories:
            mask = (
                categories.eq(category)
                & np.isfinite(x)
                & np.isfinite(y)
            )

            ax.scatter(
                x[mask],
                y[mask],
                color=colors.get(category, "0.55"),
                marker="s",
                s=auto_marker_size(len(frame)),
                linewidths=0,
                rasterized=True,
            )

        ax.set_xlabel(xcol)
        ax.set_ylabel(ycol)
        ax.set_aspect("equal", adjustable="box")
        ax.grid(alpha=0.15)

    # GeoPandas polygon collections do not reliably expose categorical legend
    # handles. Build the handles explicitly so every plotted route appears.
    handles = [
        Patch(
            facecolor=colors.get(category, "0.55"),
            edgecolor="none",
            label=pretty_method(category),
        )
        for category in ordered_categories
    ]

    if stations is not None and not stations.empty:
        handles.append(station_legend_handle())

    ax.set_title(title, pad=8)

    ax.legend(
        handles=handles,
        loc="upper center",
        bbox_to_anchor=(0.5, -0.035),
        ncol=min(3, len(handles)),
        fontsize=9,
        frameon=True,
        framealpha=0.92,
        facecolor="white",
        edgecolor="0.75",
        borderpad=0.55,
        columnspacing=1.2,
        handletextpad=0.5,
    )

    fig.subplots_adjust(
        left=0.03,
        right=0.97,
        top=0.92,
        bottom=0.16,
    )

    save_figure(
        fig,
        FIG_DIR / filename,
    )


# =============================================================================
# Stacking eligibility map
# =============================================================================

def plot_stacking_eligibility(
    final,
    final_geo,
    stations,
    date,
    pass_name,
) -> None:
    """Plot stacking eligibility and fallback requirements."""
    original_missing = pd.to_numeric(
        final[cfg.TARGET],
        errors="coerce",
    ).isna()

    category = pd.Series(
        "observed",
        index=final.index,
        dtype=object,
    )

    category.loc[
        original_missing & final["stacking_eligible"]
    ] = "stacking_eligible"

    category.loc[
        original_missing & ~final["stacking_eligible"]
    ] = "fallback_required"

    frame = final.copy()
    frame["eligibility_class"] = category

    colors = {
        "observed": "#4C78A8",
        "stacking_eligible": "#59A14F",
        "fallback_required": "#F28E2B",
    }

    labels = {
        "observed": "Observed",
        "stacking_eligible": "Eligible for six-model stack",
        "fallback_required": "Required fallback",
    }

    fig, ax = plt.subplots(figsize=(9.5, 7.3))

    if final_geo is not None:
        spatial = final_geo.copy()
        spatial["eligibility_class"] = category.to_numpy()

        for category_name in (
            "observed",
            "stacking_eligible",
            "fallback_required",
        ):
            mask = spatial["eligibility_class"].eq(category_name)

            spatial.loc[mask].plot(
                ax=ax,
                color=colors[category_name],
                linewidth=0,
                label=labels[category_name],
                rasterized=True,
            )

        overlay_stations(ax, stations)
        ax.set_axis_off()
        ax.set_aspect("equal")

    else:
        xcol, ycol = coord_columns(frame)
        x = pd.to_numeric(frame[xcol], errors="coerce")
        y = pd.to_numeric(frame[ycol], errors="coerce")

        for category_name in (
            "observed",
            "stacking_eligible",
            "fallback_required",
        ):
            mask = (
                category.eq(category_name)
                & np.isfinite(x)
                & np.isfinite(y)
            )

            ax.scatter(
                x[mask],
                y[mask],
                c=colors[category_name],
                marker="s",
                s=auto_marker_size(len(frame)),
                linewidths=0,
                label=labels[category_name],
                rasterized=True,
            )

        ax.set_aspect("equal", adjustable="box")
        ax.set_xlabel(xcol)
        ax.set_ylabel(ycol)
        ax.grid(alpha=0.15)

    handles, legend_labels = ax.get_legend_handles_labels()

    if stations is not None and not stations.empty:
        handles.append(station_legend_handle())
        legend_labels.append("IEM in situ stations")

    ax.legend(
        handles=handles,
        labels=legend_labels,
        loc="best",
        fontsize=8,
        frameon=True,
        framealpha=0.92,
    )

    ax.set_title(
        f"Stacking eligibility — {date} {pass_name.upper()}",
        pad=8,
    )

    fig.tight_layout()

    save_figure(
        fig,
        FIG_DIR / f"stacking_eligibility_{pass_name}_{date.replace('-', '')}",
    )


# =============================================================================
# Distribution and daily coverage figures
# =============================================================================

def plot_distribution(
    original,
    final,
    date,
    pass_name,
) -> None:
    """Compare observed and final-field SM distributions."""
    observed = pd.to_numeric(
        original[cfg.TARGET],
        errors="coerce",
    ).dropna()

    filled = pd.to_numeric(
        final["soil_moisture_filled"],
        errors="coerce",
    ).dropna()

    fig, ax = plt.subplots(figsize=(8.6, 5.7))

    ax.hist(
        observed,
        bins=45,
        alpha=0.62,
        label="Original observed",
    )

    ax.hist(
        filled,
        bins=45,
        alpha=0.45,
        label="Final complete field",
    )

    ax.set_xlabel(r"SM (m$^3$ m$^{-3}$)")
    ax.set_ylabel("Pixel count")
    ax.set_title(f"SM distribution — {date} {pass_name.upper()}")
    ax.grid(axis="y", alpha=0.22)
    ax.legend()

    fig.tight_layout()

    save_figure(
        fig,
        FIG_DIR / f"distribution_{pass_name}_{date.replace('-', '')}",
    )


def plot_daily_summary(pass_name: str) -> None:
    """Plot daily original gaps and gap-filling coverage."""
    if not SUMMARY_PATH.exists():
        return

    summary = pd.read_csv(SUMMARY_PATH)
    summary["date"] = pd.to_datetime(summary["date"], errors="coerce")

    sub = (
        summary[
            summary["pass"].astype(str).str.lower().eq(pass_name)
        ]
        .sort_values("date")
    )

    if sub.empty:
        return

    fig, ax = plt.subplots(figsize=(13, 5.8))

    for column, label in (
        ("n_missing_original", "Original gaps"),
        ("n_stacking_eligible", "Stacking eligible"),
        ("n_filled", "Filled"),
        ("n_unfilled", "Unfilled"),
    ):
        if column in sub:
            ax.plot(
                sub["date"],
                sub[column],
                label=label,
                linewidth=1.2,
            )

    ax.set_xlabel("Date")
    ax.set_ylabel("Pixel count")
    ax.set_title(f"Daily gap-filling coverage — {pass_name.upper()}")
    ax.grid(alpha=0.25)
    ax.legend(ncol=2)

    fig.tight_layout()

    save_figure(
        fig,
        FIG_DIR / f"daily_gapfill_coverage_{pass_name}",
    )


# =============================================================================
# Text summary
# =============================================================================

def write_summary(
    original,
    final,
    date,
    pass_name,
    original_path,
    final_path,
) -> None:
    """Write a text summary for the selected date and pass."""
    lines = [
        "Final gap-fill visualization summary",
        "=" * 56,
        f"Date: {date}",
        f"Pass: {pass_name.upper()}",
        f"Original file: {original_path}",
        f"Final file: {final_path}",
        f"Project seed: {cfg.RANDOM_SEED}",
        "",
        f"Rows: {len(final):,}",
        (
            "Original observed: "
            f"{pd.to_numeric(original[cfg.TARGET], errors='coerce').notna().sum():,}"
        ),
        (
            "Original missing: "
            f"{pd.to_numeric(original[cfg.TARGET], errors='coerce').isna().sum():,}"
        ),
        (
            "Stacking eligible: "
            f"{final['stacking_eligible'].sum():,}"
        ),
        "",
        "Fill status counts:",
    ]

    for key, value in final["fill_status"].value_counts(dropna=False).items():
        lines.append(f"  {key}: {value:,}")

    lines.append("")
    lines.append("Fill method counts:")

    for key, value in final["fill_method"].value_counts(dropna=False).items():
        lines.append(f"  {pretty_method(str(key))}: {value:,}")

    values = pd.to_numeric(
        final["soil_moisture_filled"],
        errors="coerce",
    )

    lines.extend(
        [
            "",
            "soil_moisture_filled:",
            f"  min:  {values.min():.6f}",
            f"  mean: {values.mean():.6f}",
            f"  max:  {values.max():.6f}",
        ]
    )

    path = (
        OUT_DIR
        / f"selected_day_summary_{pass_name}_{date.replace('-', '')}.txt"
    )

    path.write_text(
        "\n".join(lines),
        encoding="utf-8",
    )

    print(f"[saved] {path}")


# =============================================================================
# Main
# =============================================================================

def main() -> None:
    """Run all final gap-fill visualizations."""
    args = parse_args()

    global FINAL_DIR, SUMMARY_PATH, OUT_DIR, FIG_DIR, FIXED_COLOR_LIMITS
    FINAL_DIR = args.final_dir.expanduser().resolve()
    SUMMARY_PATH = FINAL_DIR / "gapfill_summary_by_file.csv"

    output_tag = (
        args.output_tag.strip()
        if args.output_tag is not None
        else FINAL_DIR.name
    )
    OUT_DIR = VISUALIZATION_ROOT / f"06_final_gapfill_{output_tag}"
    FIG_DIR = OUT_DIR / "figures"
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    FIG_DIR.mkdir(parents=True, exist_ok=True)

    if not FINAL_DIR.is_dir():
        raise FileNotFoundError(
            f"The requested final directory does not exist: {FINAL_DIR}"
        )

    supplied_limits = (
        args.color_min is not None,
        args.color_max is not None,
    )
    if any(supplied_limits) and not all(supplied_limits):
        raise ValueError(
            "--color-min and --color-max must be supplied together."
        )
    if all(supplied_limits):
        if args.color_min >= args.color_max:
            raise ValueError("--color-min must be smaller than --color-max.")
        FIXED_COLOR_LIMITS = (
            float(args.color_min),
            float(args.color_max),
        )

    date = choose_date(
        args.pass_name,
        args.date,
    )

    (
        original,
        final,
        original_geo,
        final_geo,
        original_path,
        final_path,
    ) = load_aligned_day(
        date,
        args.pass_name,
    )

    target_crs = final_geo.crs if final_geo is not None else None

    stations = load_station_points(
        target_crs,
        args.no_stations,
    )

    print("12b: Visualize final gap-filled products")
    print(f"Date:          {date}")
    print(f"Pass:          {args.pass_name.upper()}")
    print(f"Original file: {original_path}")
    print(f"Final file:    {final_path}")
    print(f"Output:        {OUT_DIR}")

    write_summary(
        original,
        final,
        date,
        args.pass_name,
        original_path,
        final_path,
    )

    plot_before_after(
        original,
        final,
        original_geo,
        final_geo,
        stations,
        date,
        args.pass_name,
    )

    plot_category(
        final,
        final_geo,
        "fill_status",
        STATUS_COLORS,
        stations,
        f"Fill status — {date} {args.pass_name.upper()}",
        f"fill_status_{args.pass_name}_{date.replace('-', '')}",
    )

    plot_category(
        final,
        final_geo,
        "fill_method",
        METHOD_COLORS,
        stations,
        f"Fill method — {date} {args.pass_name.upper()}",
        f"fill_method_{args.pass_name}_{date.replace('-', '')}",
    )

    plot_stacking_eligibility(
        final,
        final_geo,
        stations,
        date,
        args.pass_name,
    )

    plot_distribution(
        original,
        final,
        date,
        args.pass_name,
    )

    plot_daily_summary(args.pass_name)

    print(f"\nSaved figures to: {FIG_DIR}")
    print("Done.")


if __name__ == "__main__":
    main()