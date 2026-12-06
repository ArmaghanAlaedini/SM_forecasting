#!/usr/bin/env python3
"""
15d_visualize_operational_gapfills_by_meta_model.py

Create independent, publication-ready PNG/PDF maps for a completed operational
stress retrieval under selected stacking frameworks and meta-models.

This script reads the two retrievals saved by step 15a in
operational_stress_predictions_wide.csv. It does not create an all-date archive
for every meta-model. Observed SMAP cells are preserved, and the selected
prediction column is inserted only at originally missing cells.

The saved stress retrievals are:
    2020-07-06 AM
    2024-03-09 AM

Each map is exported without an embedded title. Use the accompanying
panel_manifest.csv for short LaTeX labels; this keeps labels legible when maps
are arranged in a journal figure.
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

SELECTED_DATE = "2020-07-06"
SELECTED_PASS = "am"

# Recommended main-text comparison. These models remain physically plausible
# on the two saved operational stress retrievals.
SELECTED_PANELS = [
    ("full", "random_forest"),
    ("reduced", "random_forest"),
    ("gated", "random_forest"),
    ("gated", "elastic_net"),
]

# None uses pooled 1st-99th percentiles across the original and selected
# completed fields. Use (0.0, 0.6) for a fixed physical scale across dates.
COLOR_LIMITS: tuple[float, float] | None = None
LOWER_PERCENTILE = 1.0
UPPER_PERCENTILE = 99.0

PHYSICAL_MIN = 0.0
PHYSICAL_MAX = 0.6
SM_CMAP = "viridis"
MISSING_PIXEL_COLOR = "0.88"
PANEL_FIGSIZE = (5.2, 3.2)
COLORBAR_FIGSIZE = (5.4, 0.72)
PNG_DPI = 500


# =============================================================================
# PATHS AND LABELS
# =============================================================================

COMPARISON_DIR = (
    Path(cfg.TEST_DIR)
    / "stacking_framework_comparison"
)
STRESS_PATH = (
    COMPARISON_DIR
    / "operational_stress_predictions_wide.csv"
)

DATE_NORMALIZED = pd.to_datetime(SELECTED_DATE).strftime("%Y-%m-%d")
DATE_COMPACT = pd.to_datetime(SELECTED_DATE).strftime("%Y%m%d")
PASS_NORMALIZED = SELECTED_PASS.strip().lower()

OUT_DIR = (
    Path(VISUALIZATION_ROOT)
    / "10_operational_meta_model_panels"
    / f"{PASS_NORMALIZED}_{DATE_COMPACT}"
)
PANEL_DIR = OUT_DIR / "panels"
COLORBAR_DIR = OUT_DIR / "colorbar"

FRAMEWORK_LABELS = {
    "full": "Full stack",
    "reduced": "Reduced stack",
    "gated": "Gated stack",
}

META_MODEL_LABELS = {
    "ridge": "Ridge",
    "lasso": "LASSO",
    "elastic_net": "Elastic Net",
    "hist_gbdt": "Histogram GBDT",
    "random_forest": "Random Forest",
}


@dataclass
class Panel:
    file_stem: str
    label: str
    panel_type: str
    framework: str
    meta_model: str
    frame: pd.DataFrame


def validate_controls() -> None:
    if PASS_NORMALIZED not in {"am", "pm"}:
        raise ValueError("SELECTED_PASS must be 'am' or 'pm'.")

    unknown_frameworks = {
        framework
        for framework, _ in SELECTED_PANELS
        if framework not in FRAMEWORK_LABELS
    }
    unknown_models = {
        model
        for _, model in SELECTED_PANELS
        if model not in META_MODEL_LABELS
    }

    if unknown_frameworks:
        raise ValueError(
            f"Unknown frameworks: {sorted(unknown_frameworks)}"
        )
    if unknown_models:
        raise ValueError(
            f"Unknown meta-models: {sorted(unknown_models)}"
        )
    if len(SELECTED_PANELS) != len(set(SELECTED_PANELS)):
        raise ValueError("SELECTED_PANELS contains duplicates.")


def load_inputs():
    if not STRESS_PATH.exists():
        raise FileNotFoundError(
            f"Required operational stress table not found: {STRESS_PATH}"
        )

    original_path = complete_file_path(
        DATE_NORMALIZED,
        PASS_NORMALIZED,
    )
    original, geoframe = read_spatial_csv(original_path)

    required_original = {cfg.KEY, cfg.TARGET}
    missing_original = required_original - set(original.columns)
    if missing_original:
        raise ValueError(
            "Original daily field is missing columns: "
            f"{sorted(missing_original)}"
        )

    header = pd.read_csv(STRESS_PATH, nrows=0).columns.tolist()
    prediction_columns = [
        f"pred_{framework}_{meta_model}"
        for framework, meta_model in SELECTED_PANELS
    ]
    required_stress = [
        "date",
        "pass",
        cfg.KEY,
        *prediction_columns,
    ]
    missing_stress = set(required_stress) - set(header)
    if missing_stress:
        raise ValueError(
            "Operational stress table is missing columns: "
            f"{sorted(missing_stress)}"
        )

    stress = pd.read_csv(
        STRESS_PATH,
        usecols=required_stress,
        low_memory=False,
    )
    stress["date"] = pd.to_datetime(
        stress["date"],
        errors="coerce",
    ).dt.strftime("%Y-%m-%d")
    stress["pass"] = (
        stress["pass"].astype(str).str.strip().str.lower()
    )
    stress = stress[
        stress["date"].eq(DATE_NORMALIZED)
        & stress["pass"].eq(PASS_NORMALIZED)
    ].copy()

    if stress.empty:
        available = pd.read_csv(
            STRESS_PATH,
            usecols=["date", "pass"],
        ).drop_duplicates()
        raise ValueError(
            "The selected date/pass is not one of the saved operational "
            "stress retrievals.\nAvailable retrievals:\n"
            + available.to_string(index=False)
        )

    for frame in (original, stress):
        frame[cfg.KEY] = frame[cfg.KEY].astype(str)

    if stress[cfg.KEY].duplicated().any():
        raise ValueError(
            "Operational stress table contains duplicate pixel keys."
        )

    return original, geoframe, stress, original_path


def build_panels(
    original: pd.DataFrame,
    stress: pd.DataFrame,
) -> list[Panel]:
    panels = [
        Panel(
            file_stem="original",
            label="Original SMAP",
            panel_type="original",
            framework="",
            meta_model="",
            frame=original.copy(),
        )
    ]

    original_keys = original[cfg.KEY].astype(str)
    observed = pd.to_numeric(
        original[cfg.TARGET],
        errors="coerce",
    )
    originally_missing = observed.isna()
    stress_keys = set(stress[cfg.KEY].astype(str))
    missing_keys = set(original_keys.loc[originally_missing])

    absent = missing_keys - stress_keys
    extra = stress_keys - missing_keys
    if absent or extra:
        raise ValueError(
            "Stress predictions do not match the originally missing cells: "
            f"missing predictions={len(absent)}, "
            f"unexpected predictions={len(extra)}."
        )

    for framework, meta_model in SELECTED_PANELS:
        prediction_column = f"pred_{framework}_{meta_model}"
        prediction_lookup = (
            stress.set_index(cfg.KEY)[prediction_column]
        )

        completed = original.copy()
        values = observed.copy()
        values.loc[originally_missing] = pd.to_numeric(
            original_keys.loc[originally_missing].map(
                prediction_lookup
            ),
            errors="coerce",
        ).to_numpy()
        completed[cfg.TARGET] = values

        if values.isna().any():
            raise ValueError(
                f"{prediction_column} left "
                f"{int(values.isna().sum())} cells unfilled."
            )

        panels.append(
            Panel(
                file_stem=f"{framework}_{meta_model}",
                label=(
                    f"{FRAMEWORK_LABELS[framework]} "
                    f"{META_MODEL_LABELS[meta_model]}"
                ),
                panel_type="completed",
                framework=framework,
                meta_model=meta_model,
                frame=completed,
            )
        )

    return panels


def determine_limits(panels: list[Panel]) -> tuple[float, float]:
    if COLOR_LIMITS is not None:
        vmin, vmax = map(float, COLOR_LIMITS)
    else:
        values = pd.concat(
            [
                pd.to_numeric(
                    panel.frame[cfg.TARGET],
                    errors="coerce",
                )
                for panel in panels
            ],
            ignore_index=True,
        )
        values = values[np.isfinite(values)]
        if values.empty:
            raise ValueError("No finite SM values are available.")
        vmin = float(
            np.percentile(values, LOWER_PERCENTILE)
        )
        vmax = float(
            np.percentile(values, UPPER_PERCENTILE)
        )

    if not np.isfinite(vmin) or not np.isfinite(vmax) or vmin >= vmax:
        raise ValueError(
            f"Invalid shared color limits: {(vmin, vmax)}"
        )
    return vmin, vmax


def draw_field(
    axis,
    frame: pd.DataFrame,
    geoframe: gpd.GeoDataFrame | None,
    *,
    vmin: float,
    vmax: float,
) -> None:
    values = pd.to_numeric(
        frame[cfg.TARGET],
        errors="coerce",
    )

    if geoframe is not None:
        spatial = geoframe.copy()
        spatial["_plot_value"] = values.to_numpy()
        spatial.plot(
            ax=axis,
            column="_plot_value",
            cmap=SM_CMAP,
            vmin=vmin,
            vmax=vmax,
            missing_kwds={
                "color": MISSING_PIXEL_COLOR,
                "edgecolor": "none",
            },
            linewidth=0,
            rasterized=True,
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
    *,
    vmin: float,
    vmax: float,
) -> None:
    figure = plt.figure(figsize=PANEL_FIGSIZE)
    axis = figure.add_axes([0.005, 0.005, 0.99, 0.99])
    draw_field(
        axis,
        panel.frame,
        geoframe,
        vmin=vmin,
        vmax=vmax,
    )

    output = PANEL_DIR / panel.file_stem
    figure.savefig(
        output.with_suffix(".png"),
        dpi=PNG_DPI,
        bbox_inches="tight",
        pad_inches=0.01,
    )
    figure.savefig(
        output.with_suffix(".pdf"),
        bbox_inches="tight",
        pad_inches=0.01,
    )
    plt.close(figure)


def export_colorbar(*, vmin: float, vmax: float) -> None:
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

    output = (
        COLORBAR_DIR
        / f"shared_colorbar_{PASS_NORMALIZED}_{DATE_COMPACT}"
    )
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


def write_tables(
    panels: list[Panel],
    *,
    vmin: float,
    vmax: float,
    original_path: Path,
) -> None:
    manifest_rows = []
    audit_rows = []

    for display_order, panel in enumerate(panels, start=1):
        values = pd.to_numeric(
            panel.frame[cfg.TARGET],
            errors="coerce",
        )
        finite = values[np.isfinite(values)]
        manifest_rows.append(
            {
                "display_order": display_order,
                "label": panel.label,
                "file_stem": panel.file_stem,
                "png_file": str(
                    (PANEL_DIR / panel.file_stem).with_suffix(".png")
                ),
                "framework": panel.framework,
                "meta_model": panel.meta_model,
            }
        )
        audit_rows.append(
            {
                "label": panel.label,
                "n_cells": len(values),
                "n_finite": int(np.isfinite(values).sum()),
                "minimum": float(finite.min()) if len(finite) else np.nan,
                "maximum": float(finite.max()) if len(finite) else np.nan,
                "n_below_physical_min": int(
                    (finite < PHYSICAL_MIN).sum()
                ),
                "n_above_physical_max": int(
                    (finite > PHYSICAL_MAX).sum()
                ),
                "shared_color_min": vmin,
                "shared_color_max": vmax,
            }
        )

    pd.DataFrame(manifest_rows).to_csv(
        OUT_DIR / "panel_manifest.csv",
        index=False,
    )
    pd.DataFrame(audit_rows).to_csv(
        OUT_DIR / "range_audit.csv",
        index=False,
    )

    (OUT_DIR / "export_summary.txt").write_text(
        "\n".join(
            [
                "Operational stress-retrieval meta-model maps",
                f"Date: {DATE_NORMALIZED}",
                f"Pass: {PASS_NORMALIZED.upper()}",
                f"Original field: {original_path}",
                f"Prediction table: {STRESS_PATH}",
                f"Shared color range: [{vmin:.6f}, {vmax:.6f}]",
                "Observed SMAP values were preserved.",
                "Predictions were inserted only at originally missing cells.",
                "Predictions were not clipped.",
                (
                    "These are selected operational stress retrievals, not "
                    "all-date production archives for every meta-model."
                ),
            ]
        ),
        encoding="utf-8",
    )


def main() -> None:
    validate_controls()
    PANEL_DIR.mkdir(parents=True, exist_ok=True)
    COLORBAR_DIR.mkdir(parents=True, exist_ok=True)

    original, geoframe, stress, original_path = load_inputs()
    panels = build_panels(original, stress)
    vmin, vmax = determine_limits(panels)

    print("15d: Operational completed fields by meta-model")
    print("=" * 72)
    print(f"Date/pass: {DATE_NORMALIZED} {PASS_NORMALIZED.upper()}")
    print(f"Panels:    {len(panels)}")
    print(f"Scale:     [{vmin:.6f}, {vmax:.6f}]")
    print(f"Output:    {OUT_DIR}")
    print("=" * 72)

    for index, panel in enumerate(panels, start=1):
        export_panel(
            panel,
            geoframe,
            vmin=vmin,
            vmax=vmax,
        )
        print(
            f"[{index:02d}/{len(panels):02d}] "
            f"{panel.label}"
        )

    export_colorbar(vmin=vmin, vmax=vmax)
    write_tables(
        panels,
        vmin=vmin,
        vmax=vmax,
        original_path=original_path,
    )
    print("Done.")


if __name__ == "__main__":
    main()
