#!/usr/bin/env python3
"""
15b_visualize_stacking_framework_comparison.py

Visualize the full, reduced, and gated stacking-framework comparison.

The script is designed to match the visual style of the existing final
gap-fill visualization workflow:

- restrained blue, orange, and green framework colors;
- white background and light gray grid lines;
- journal-ready PNG and PDF outputs;
- separate figures rather than crowded multi-panel dashboards;
- clear titles, units, annotations, and saved text/CSV summaries.

IMPORTANT MODEL-SELECTION RULE
------------------------------
The "best" meta-model for each framework is selected ONLY from the 2024
validation results. The independent 2025 test results are displayed afterward
and are never used to select the model.

Expected inputs
---------------
src/data/processed/smap_gap_filling/
06_selected_methods_test/stacking_framework_comparison/

    validation_framework_meta_model_metrics.csv
    test_framework_meta_model_metrics.csv
    operational_stress_prediction_ranges.csv
    operational_stress_predictions_wide.csv
    selected_meta_model_parameters.csv

Outputs
-------
The figures and summaries are written under:

src/data/processed/smap_gap_filling/
09_final_visualization/
07_stacking_framework_comparison/

Run from the repository root:

    python \
      src/code/smap_gap_filling/Visualization/\
15b_visualize_stacking_framework_comparison.py
"""

from __future__ import annotations

import os
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd

from visualization_common import (
    VISUALIZATION_ROOT,
    save_figure,
)


# =============================================================================
# USER CONTROLS
# =============================================================================

# Meta-models to display. Valid values:
#   "ridge"
#   "lasso"
#   "elastic_net"
#   "hist_gbdt"
#   "random_forest"
#
# Keep all five to reproduce the complete comparison. You may reduce the list,
# for example:
#   SELECTED_META_MODELS = ["ridge", "lasso", "random_forest"]
SELECTED_META_MODELS = [
    "ridge",
    "lasso",
    "elastic_net",
    "hist_gbdt",
    "random_forest",
]

# Frameworks to display. Valid values:
#   "full"     = six-model ML-GI stack
#   "reduced"  = same-day NN + three ML models
#   "gated"    = full when GI predictions are valid; otherwise reduced
SELECTED_FRAMEWORKS = [
    "full",
    "reduced",
    "gated",
]

# Operational stress-test retrieval to visualize.
#
# Available retrievals currently include:
#   2020-07-06 AM
#   2024-03-09 AM
#
# Use None for SELECTED_DATE to create operational figures for every available
# date matching SELECTED_PASS.
SELECTED_DATE: str | None = "2024-03-09"
SELECTED_PASS = "am"

# Metric used to select the best meta-model within each framework from the
# 2024 validation results.
#
# Recommended:
#   "rmse"  -> lower is better
# Alternatives:
#   "mae"   -> lower is better
#   "r2"    -> higher is better
BEST_MODEL_SELECTION_METRIC = "rmse"

# Figures to create.
MAKE_ALL_MODEL_VALIDATION_FIGURES = True
MAKE_ALL_MODEL_TEST_FIGURES = True
MAKE_BEST_MODEL_SUMMARY_FIGURE = True
MAKE_OPERATIONAL_RANGE_FIGURE = True
MAKE_OPERATIONAL_FAILURE_FIGURE = True
MAKE_OPERATIONAL_DISTRIBUTION_FIGURE = True

# Test metrics to visualize for every selected meta-model.
TEST_METRICS_TO_PLOT = [
    "rmse",
    "mae",
    "r2",
]

# Validation metrics to visualize for every selected meta-model.
VALIDATION_METRICS_TO_PLOT = [
    "rmse",
    "mae",
    "r2",
]

# Operational audit interval. This is shown in figures only. The visualization
# script does not clip, reject, or modify predictions.
AUDIT_MIN = 0.0
AUDIT_MAX = 0.7

# Histogram controls for pixel-level operational predictions.
HISTOGRAM_BINS = 45
HISTOGRAM_ALPHA = 0.38

# Figure controls.
FIGURE_DPI = 350
BAR_FIGURE_SIZE = (11.4, 6.5)
BEST_SUMMARY_FIGURE_SIZE = (10.8, 6.3)
OPERATIONAL_FIGURE_SIZE = (11.4, 6.5)

# Save the data used in each figure for reproducibility.
SAVE_PLOT_DATA = True


# =============================================================================
# Project and input paths
# =============================================================================

def find_project_root() -> Path:
    """Find the repository root without assuming the current directory."""
    configured = os.environ.get("SMAP_PROJECT_ROOT")

    if configured:
        root = Path(configured).expanduser().resolve()

        if root.is_dir():
            return root

    script_path = Path(__file__).resolve()

    for candidate in [
        script_path.parent,
        *script_path.parents,
    ]:
        if (
            (candidate / "environment.yml").is_file()
            and (candidate / "src").is_dir()
        ):
            return candidate

    raise RuntimeError(
        "Could not determine the project root. "
        "Set SMAP_PROJECT_ROOT to the repository root."
    )


PROJECT_ROOT = find_project_root()

COMPARISON_DIR = (
    PROJECT_ROOT
    / "src"
    / "data"
    / "processed"
    / "smap_gap_filling"
    / "06_selected_methods_test"
    / "stacking_framework_comparison"
)

OUT_DIR = (
    VISUALIZATION_ROOT
    / "07_stacking_framework_comparison"
)

FIG_DIR = OUT_DIR / "figures"
TABLE_DIR = OUT_DIR / "tables"

OUT_DIR.mkdir(parents=True, exist_ok=True)
FIG_DIR.mkdir(parents=True, exist_ok=True)
TABLE_DIR.mkdir(parents=True, exist_ok=True)

VALIDATION_METRICS_PATH = (
    COMPARISON_DIR
    / "validation_framework_meta_model_metrics.csv"
)

TEST_METRICS_PATH = (
    COMPARISON_DIR
    / "test_framework_meta_model_metrics.csv"
)

OPERATIONAL_RANGES_PATH = (
    COMPARISON_DIR
    / "operational_stress_prediction_ranges.csv"
)

OPERATIONAL_PREDICTIONS_PATH = (
    COMPARISON_DIR
    / "operational_stress_predictions_wide.csv"
)

PARAMETERS_PATH = (
    COMPARISON_DIR
    / "selected_meta_model_parameters.csv"
)


# =============================================================================
# Plot appearance
# =============================================================================

# These colors intentionally follow the established final-gapfill theme:
# blue for the full/reference framework, orange for the fallback/reduced
# framework, and green for the selected/gated framework.
FRAMEWORK_COLORS = {
    "full": "#4C78A8",
    "reduced": "#F28E2B",
    "gated": "#59A14F",
}

FRAMEWORK_LABELS = {
    "full": "Full ML–GI stack",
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

METRIC_LABELS = {
    "rmse": r"RMSE (m$^3$ m$^{-3}$)",
    "ubrmse": r"ubRMSE (m$^3$ m$^{-3}$)",
    "mae": r"MAE (m$^3$ m$^{-3}$)",
    "bias": r"Bias (m$^3$ m$^{-3}$)",
    "r2": r"$R^2$",
    "n_outside_range": (
        "Number of predictions outside "
        f"[{AUDIT_MIN}, {AUDIT_MAX}]"
    ),
}

HOLDOUT_LABELS = {
    "random_cell": "Random-cell",
    "spatial_block": "Spatial-block",
}

GRID_ALPHA = 0.22
BEST_EDGE_COLOR = "black"
BEST_EDGE_WIDTH = 1.8
BEST_MARKER = "★"


# =============================================================================
# Validation
# =============================================================================

VALID_META_MODELS = set(META_MODEL_LABELS)
VALID_FRAMEWORKS = set(FRAMEWORK_LABELS)
VALID_SELECTION_METRICS = {"rmse", "mae", "r2"}


def validate_controls() -> None:
    """Fail clearly when a controller contains an unsupported value."""
    unknown_models = (
        set(SELECTED_META_MODELS)
        - VALID_META_MODELS
    )

    if unknown_models:
        raise ValueError(
            "Unknown SELECTED_META_MODELS values: "
            f"{sorted(unknown_models)}"
        )

    unknown_frameworks = (
        set(SELECTED_FRAMEWORKS)
        - VALID_FRAMEWORKS
    )

    if unknown_frameworks:
        raise ValueError(
            "Unknown SELECTED_FRAMEWORKS values: "
            f"{sorted(unknown_frameworks)}"
        )

    if not SELECTED_META_MODELS:
        raise ValueError(
            "SELECTED_META_MODELS cannot be empty."
        )

    if not SELECTED_FRAMEWORKS:
        raise ValueError(
            "SELECTED_FRAMEWORKS cannot be empty."
        )

    if (
        BEST_MODEL_SELECTION_METRIC
        not in VALID_SELECTION_METRICS
    ):
        raise ValueError(
            "BEST_MODEL_SELECTION_METRIC must be one of "
            f"{sorted(VALID_SELECTION_METRICS)}."
        )

    if SELECTED_PASS not in {"am", "pm"}:
        raise ValueError(
            "SELECTED_PASS must be 'am' or 'pm'."
        )


def require_file(path: Path) -> None:
    """Raise an informative error when an expected input is missing."""
    if not path.is_file():
        raise FileNotFoundError(
            f"Required comparison input not found:\n{path}"
        )


# =============================================================================
# Data helpers
# =============================================================================

def clean_metric_rows(
    frame: pd.DataFrame,
) -> pd.DataFrame:
    """
    Retain only actual trained meta-models and selected frameworks.

    The special row named
    ``best_full_random_forest__best_reduced_random_forest`` is intentionally
    excluded because it is a reporting combination, not a sixth meta-model.
    """
    result = frame[
        frame["meta_model"].isin(
            SELECTED_META_MODELS
        )
        & frame["framework"].isin(
            SELECTED_FRAMEWORKS
        )
    ].copy()

    result["meta_model"] = pd.Categorical(
        result["meta_model"],
        categories=SELECTED_META_MODELS,
        ordered=True,
    )

    result["framework"] = pd.Categorical(
        result["framework"],
        categories=SELECTED_FRAMEWORKS,
        ordered=True,
    )

    return result.sort_values(
        ["meta_model", "framework"]
    ).reset_index(drop=True)


def load_inputs() -> tuple[
    pd.DataFrame,
    pd.DataFrame,
    pd.DataFrame,
    pd.DataFrame,
    pd.DataFrame,
]:
    """Load all comparison tables used by the visualizations."""
    required = [
        VALIDATION_METRICS_PATH,
        TEST_METRICS_PATH,
        OPERATIONAL_RANGES_PATH,
        PARAMETERS_PATH,
    ]

    for path in required:
        require_file(path)

    validation = clean_metric_rows(
        pd.read_csv(
            VALIDATION_METRICS_PATH,
            low_memory=False,
        )
    )

    test = clean_metric_rows(
        pd.read_csv(
            TEST_METRICS_PATH,
            low_memory=False,
        )
    )

    operational_ranges = clean_metric_rows(
        pd.read_csv(
            OPERATIONAL_RANGES_PATH,
            low_memory=False,
        )
    )

    parameters = pd.read_csv(
        PARAMETERS_PATH,
        low_memory=False,
    )

    if OPERATIONAL_PREDICTIONS_PATH.is_file():
        operational_predictions = pd.read_csv(
            OPERATIONAL_PREDICTIONS_PATH,
            low_memory=False,
        )
    else:
        operational_predictions = pd.DataFrame()

        if MAKE_OPERATIONAL_DISTRIBUTION_FIGURE:
            print(
                "[warning] Pixel-level operational distribution "
                "figure skipped because this file is missing:"
            )
            print(OPERATIONAL_PREDICTIONS_PATH)

    return (
        validation,
        test,
        operational_ranges,
        operational_predictions,
        parameters,
    )


def select_best_meta_models(
    validation: pd.DataFrame,
) -> pd.DataFrame:
    """
    Select one best meta-model per framework using 2024 validation only.
    """
    metric = BEST_MODEL_SELECTION_METRIC

    if metric not in validation.columns:
        raise ValueError(
            f"Validation table does not contain {metric!r}."
        )

    ascending = metric != "r2"
    best_rows = []

    for framework in SELECTED_FRAMEWORKS:
        subset = validation[
            validation["framework"].eq(framework)
        ].copy()

        subset[metric] = pd.to_numeric(
            subset[metric],
            errors="coerce",
        )

        subset = subset.dropna(subset=[metric])

        if subset.empty:
            raise RuntimeError(
                "No valid validation rows were available "
                f"for framework={framework!r}."
            )

        row = subset.sort_values(
            [metric, "meta_model"],
            ascending=[ascending, True],
        ).iloc[0].copy()

        row["selection_metric"] = metric
        row["selection_value"] = row[metric]
        best_rows.append(row)

    best = pd.DataFrame(best_rows)

    best["meta_model"] = best[
        "meta_model"
    ].astype(str)

    best["framework"] = best[
        "framework"
    ].astype(str)

    return best.reset_index(drop=True)


def selected_operational_retrievals(
    operational_ranges: pd.DataFrame,
) -> list[tuple[str, str]]:
    """Resolve the operational date/pass controller."""
    available = (
        operational_ranges[
            ["date", "pass"]
        ]
        .drop_duplicates()
        .copy()
    )

    available["date"] = (
        available["date"].astype(str)
    )
    available["pass"] = (
        available["pass"]
        .astype(str)
        .str.lower()
    )

    if SELECTED_DATE is None:
        selected = available[
            available["pass"].eq(SELECTED_PASS)
        ]

        if selected.empty:
            raise ValueError(
                "No operational stress-test retrievals "
                f"were found for pass={SELECTED_PASS!r}."
            )

        return list(
            selected.itertuples(
                index=False,
                name=None,
            )
        )

    normalized_date = pd.to_datetime(
        SELECTED_DATE,
        errors="raise",
    ).strftime("%Y-%m-%d")

    requested = (
        normalized_date,
        SELECTED_PASS,
    )

    available_pairs = set(
        available.itertuples(
            index=False,
            name=None,
        )
    )

    if requested not in available_pairs:
        formatted = "\n".join(
            f"  {date} {pass_name.upper()}"
            for date, pass_name in sorted(
                available_pairs
            )
        )

        raise ValueError(
            "The selected operational retrieval is not "
            "available.\n"
            f"Requested: {normalized_date} "
            f"{SELECTED_PASS.upper()}\n"
            "Available retrievals:\n"
            f"{formatted}"
        )

    return [requested]


def prediction_column(
    framework: str,
    meta_model: str,
) -> str:
    """Return the wide-table column for a framework/meta-model pair."""
    return f"pred_{framework}_{meta_model}"


def metric_direction(metric: str) -> str:
    return "max" if metric == "r2" else "min"


def metric_is_better(
    candidate: float,
    reference: float,
    metric: str,
) -> bool:
    if metric_direction(metric) == "max":
        return candidate > reference

    return candidate < reference


# =============================================================================
# Reproducibility summaries
# =============================================================================

def build_best_model_summary(
    best_models: pd.DataFrame,
    validation: pd.DataFrame,
    test: pd.DataFrame,
    operational_ranges: pd.DataFrame,
) -> pd.DataFrame:
    """
    Build one compact table containing validation selection, independent test,
    and operational stability results for the selected best model of each
    framework.
    """
    rows: list[dict[str, object]] = []

    for best_row in best_models.itertuples(
        index=False
    ):
        framework = str(best_row.framework)
        meta_model = str(best_row.meta_model)

        validation_row = validation[
            validation["framework"].eq(framework)
            & validation["meta_model"].eq(meta_model)
        ]

        if validation_row.empty:
            continue

        validation_row = validation_row.iloc[0]

        row: dict[str, object] = {
            "framework": framework,
            "meta_model": meta_model,
            "selection_metric": (
                BEST_MODEL_SELECTION_METRIC
            ),
            "validation_rmse": (
                validation_row.get("rmse", np.nan)
            ),
            "validation_mae": (
                validation_row.get("mae", np.nan)
            ),
            "validation_r2": (
                validation_row.get("r2", np.nan)
            ),
        }

        for holdout_mode in [
            "random_cell",
            "spatial_block",
        ]:
            test_row = test[
                test["framework"].eq(framework)
                & test["meta_model"].eq(meta_model)
                & test["holdout_mode"].eq(
                    holdout_mode
                )
            ]

            if test_row.empty:
                continue

            test_row = test_row.iloc[0]

            for metric in [
                "rmse",
                "mae",
                "bias",
                "r2",
            ]:
                row[
                    f"test_{holdout_mode}_{metric}"
                ] = test_row.get(
                    metric,
                    np.nan,
                )

        selected_ranges = operational_ranges[
            operational_ranges[
                "framework"
            ].eq(framework)
            & operational_ranges[
                "meta_model"
            ].eq(meta_model)
        ]

        for _, range_row in selected_ranges.iterrows():
            retrieval_key = (
                f"{str(range_row['date']).replace('-', '')}_"
                f"{str(range_row['pass']).lower()}"
            )

            row[
                f"operational_{retrieval_key}_minimum"
            ] = range_row["minimum"]

            row[
                f"operational_{retrieval_key}_maximum"
            ] = range_row["maximum"]

            row[
                f"operational_{retrieval_key}_outside"
            ] = (
                int(range_row["n_below_0"])
                + int(range_row["n_above_0_7"])
            )

        rows.append(row)

    return pd.DataFrame(rows)


def write_text_summary(
    best_summary: pd.DataFrame,
    parameters: pd.DataFrame,
) -> None:
    """Write an informative text summary of model selection and controls."""
    lines = [
        "Stacking-framework visualization summary",
        "=" * 68,
        f"Project root: {PROJECT_ROOT}",
        f"Comparison input: {COMPARISON_DIR}",
        f"Visualization output: {OUT_DIR}",
        "",
        "Controllers",
        "-" * 68,
        (
            "Selected meta-models: "
            + ", ".join(SELECTED_META_MODELS)
        ),
        (
            "Selected frameworks: "
            + ", ".join(SELECTED_FRAMEWORKS)
        ),
        (
            "Selected operational date: "
            + (
                SELECTED_DATE
                if SELECTED_DATE is not None
                else "all available dates"
            )
        ),
        f"Selected pass: {SELECTED_PASS.upper()}",
        (
            "Best-model selection source: "
            "2024 validation only"
        ),
        (
            "Best-model selection metric: "
            f"{BEST_MODEL_SELECTION_METRIC}"
        ),
        "",
        "Best meta-model by framework",
        "-" * 68,
    ]

    for row in best_summary.itertuples(
        index=False
    ):
        framework = str(row.framework)
        model = str(row.meta_model)

        lines.append(
            f"{FRAMEWORK_LABELS[framework]}: "
            f"{META_MODEL_LABELS[model]}"
        )

        parameter_row = parameters[
            parameters["framework"].eq(
                framework
            )
            & parameters["meta_model"].eq(
                model
            )
        ]

        if not parameter_row.empty:
            lines.append(
                "  selected parameters: "
                + str(
                    parameter_row.iloc[0][
                        "best_parameters"
                    ]
                )
            )

        for name in [
            "validation_rmse",
            "test_random_cell_rmse",
            "test_spatial_block_rmse",
        ]:
            if name in best_summary.columns:
                value = getattr(
                    row,
                    name,
                    np.nan,
                )

                if pd.notna(value):
                    lines.append(
                        f"  {name}: {float(value):.6f}"
                    )

    lines.extend(
        [
            "",
            "Interpretation",
            "-" * 68,
            (
                "The best model for each framework is selected "
                "using the 2024 validation set. Independent "
                "2025 results are displayed only after selection."
            ),
            (
                "Operational figures show stability on original "
                "gaps and do not provide an accuracy estimate "
                "because true SM is unavailable for those gaps."
            ),
            (
                "This visualization script does not modify, "
                "clip, retrain, or overwrite any prediction."
            ),
        ]
    )

    path = OUT_DIR / "visualization_summary.txt"

    path.write_text(
        "\n".join(lines),
        encoding="utf-8",
    )

    print(f"[saved] {path}")


# =============================================================================
# Generic plot helpers
# =============================================================================

def add_bar_labels(
    axis,
    bars,
    values: np.ndarray,
    *,
    metric: str,
) -> None:
    """Add compact values above bars."""
    finite = values[np.isfinite(values)]

    if finite.size == 0:
        return

    span = float(
        finite.max() - finite.min()
    )

    if span == 0:
        span = max(
            abs(float(finite.max())),
            1.0,
        )

    offset = span * 0.02

    for bar, value in zip(bars, values):
        if not np.isfinite(value):
            continue

        label = (
            f"{value:.3f}"
            if metric == "r2"
            else f"{value:.4f}"
        )

        axis.text(
            bar.get_x()
            + bar.get_width() / 2,
            bar.get_height() + offset,
            label,
            ha="center",
            va="bottom",
            fontsize=7.5,
            rotation=90,
        )


def framework_legend_handles(
) -> list[Line2D]:
    """Create stable framework legend handles."""
    return [
        Line2D(
            [0],
            [0],
            marker="s",
            linestyle="None",
            markersize=8,
            markerfacecolor=(
                FRAMEWORK_COLORS[framework]
            ),
            markeredgecolor="none",
            label=FRAMEWORK_LABELS[framework],
        )
        for framework in SELECTED_FRAMEWORKS
    ]


def grouped_metric_figure(
    frame: pd.DataFrame,
    best_models: pd.DataFrame,
    *,
    metric: str,
    title: str,
    filename_stem: str,
) -> None:
    """
    Plot every selected meta-model and framework, highlighting models selected
    from the 2024 validation set.
    """
    x = np.arange(
        len(SELECTED_META_MODELS),
        dtype=float,
    )

    n_frameworks = len(
        SELECTED_FRAMEWORKS
    )

    total_group_width = 0.78
    bar_width = (
        total_group_width / n_frameworks
    )

    figure, axis = plt.subplots(
        figsize=BAR_FIGURE_SIZE
    )

    best_lookup = {
        str(row.framework): str(
            row.meta_model
        )
        for row in best_models.itertuples(
            index=False
        )
    }

    plot_data_rows = []

    for framework_index, framework in enumerate(
        SELECTED_FRAMEWORKS
    ):
        subset = (
            frame[
                frame["framework"].eq(framework)
            ]
            .copy()
        )

        subset["meta_model"] = (
            subset["meta_model"].astype(str)
        )

        subset = (
            subset.set_index("meta_model")
            .reindex(SELECTED_META_MODELS)
        )

        values = pd.to_numeric(
            subset[metric],
            errors="coerce",
        ).to_numpy(dtype=float)

        offset = (
            framework_index
            - (n_frameworks - 1) / 2
        ) * bar_width

        positions = x + offset

        bars = axis.bar(
            positions,
            values,
            width=bar_width * 0.90,
            color=FRAMEWORK_COLORS[
                framework
            ],
            label=FRAMEWORK_LABELS[
                framework
            ],
            alpha=0.90,
        )

        for model, bar, value in zip(
            SELECTED_META_MODELS,
            bars,
            values,
        ):
            is_selected = (
                best_lookup.get(framework)
                == model
            )

            if is_selected:
                bar.set_edgecolor(
                    BEST_EDGE_COLOR
                )
                bar.set_linewidth(
                    BEST_EDGE_WIDTH
                )

                if np.isfinite(value):
                    axis.text(
                        bar.get_x()
                        + bar.get_width() / 2,
                        bar.get_height(),
                        BEST_MARKER,
                        ha="center",
                        va="bottom",
                        fontsize=12,
                        fontweight="normal",
                    )

            plot_data_rows.append(
                {
                    "framework": framework,
                    "meta_model": model,
                    "metric": metric,
                    "value": value,
                    "selected_from_validation": (
                        is_selected
                    ),
                }
            )

        add_bar_labels(
            axis,
            bars,
            values,
            metric=metric,
        )

    axis.set_xticks(x)

    axis.set_xticklabels(
        [
            META_MODEL_LABELS[model]
            for model in SELECTED_META_MODELS
        ],
        rotation=15,
        ha="right",
    )

    axis.set_ylabel(
        METRIC_LABELS.get(
            metric,
            metric.upper(),
        )
    )

    axis.set_title(
        title,
        fontsize=14,
        fontweight="normal",
        pad=12,
    )

    axis.grid(
        axis="y",
        alpha=GRID_ALPHA,
    )

    axis.set_axisbelow(True)

    legend_handles = (
        framework_legend_handles()
        + [
            Line2D(
                [0],
                [0],
                marker="*",
                linestyle="None",
                color=BEST_EDGE_COLOR,
                markersize=10,
                label=(
                    "Selected using 2024 validation"
                ),
            )
        ]
    )

    axis.legend(
        handles=legend_handles,
        loc="best",
        frameon=True,
        framealpha=0.92,
        fontsize=8,
    )

    axis.margins(y=0.18)
    figure.tight_layout()

    save_figure(
        figure,
        FIG_DIR / filename_stem,
    )

    if SAVE_PLOT_DATA:
        pd.DataFrame(
            plot_data_rows
        ).to_csv(
            TABLE_DIR
            / f"{filename_stem}_plot_data.csv",
            index=False,
        )


# =============================================================================
# Best-model summary figure
# =============================================================================

def plot_best_model_summary(
    best_summary: pd.DataFrame,
) -> None:
    """
    Compare each framework's validation-selected meta-model across validation
    and the two independent 2025 holdout designs.
    """
    split_definitions = [
        (
            "2024 validation",
            "validation_rmse",
        ),
        (
            "2025 random-cell",
            "test_random_cell_rmse",
        ),
        (
            "2025 spatial-block",
            "test_spatial_block_rmse",
        ),
    ]

    x = np.arange(
        len(split_definitions),
        dtype=float,
    )

    n_frameworks = len(
        SELECTED_FRAMEWORKS
    )

    total_group_width = 0.78
    bar_width = (
        total_group_width / n_frameworks
    )

    figure, axis = plt.subplots(
        figsize=BEST_SUMMARY_FIGURE_SIZE
    )

    plot_data_rows = []

    for framework_index, framework in enumerate(
        SELECTED_FRAMEWORKS
    ):
        row = best_summary[
            best_summary["framework"].eq(
                framework
            )
        ]

        if row.empty:
            continue

        row = row.iloc[0]
        model = str(row["meta_model"])

        values = np.array(
            [
                pd.to_numeric(
                    row.get(column, np.nan),
                    errors="coerce",
                )
                for _, column
                in split_definitions
            ],
            dtype=float,
        )

        offset = (
            framework_index
            - (n_frameworks - 1) / 2
        ) * bar_width

        bars = axis.bar(
            x + offset,
            values,
            width=bar_width * 0.90,
            color=FRAMEWORK_COLORS[
                framework
            ],
            edgecolor=BEST_EDGE_COLOR,
            linewidth=0.8,
            alpha=0.92,
            label=(
                f"{FRAMEWORK_LABELS[framework]} — "
                f"{META_MODEL_LABELS[model]}"
            ),
        )

        add_bar_labels(
            axis,
            bars,
            values,
            metric="rmse",
        )

        for (
            split_label,
            metric_column,
        ), value in zip(
            split_definitions,
            values,
        ):
            plot_data_rows.append(
                {
                    "framework": framework,
                    "meta_model": model,
                    "split": split_label,
                    "metric": "rmse",
                    "value": value,
                }
            )

    axis.set_xticks(x)

    axis.set_xticklabels(
        [
            label
            for label, _
            in split_definitions
        ]
    )

    axis.set_ylabel(
        METRIC_LABELS["rmse"]
    )

    axis.set_title(
        "Validation-selected meta-models across "
        "validation and independent testing",
        fontsize=14,
        fontweight="normal",
        pad=12,
    )

    axis.grid(
        axis="y",
        alpha=GRID_ALPHA,
    )

    axis.set_axisbelow(True)

    axis.legend(
        loc="best",
        frameon=True,
        framealpha=0.92,
        fontsize=8,
    )

    axis.margins(y=0.15)
    figure.tight_layout()

    filename = (
        "best_meta_models_rmse_across_splits"
    )

    save_figure(
        figure,
        FIG_DIR / filename,
    )

    if SAVE_PLOT_DATA:
        pd.DataFrame(
            plot_data_rows
        ).to_csv(
            TABLE_DIR
            / f"{filename}_plot_data.csv",
            index=False,
        )


# =============================================================================
# Operational range and stability figures
# =============================================================================

def operational_subset(
    frame: pd.DataFrame,
    *,
    date: str,
    pass_name: str,
) -> pd.DataFrame:
    result = frame[
        frame["date"].astype(str).eq(date)
        & frame["pass"]
        .astype(str)
        .str.lower()
        .eq(pass_name)
    ].copy()

    result["meta_model"] = (
        result["meta_model"].astype(str)
    )

    result["framework"] = (
        result["framework"].astype(str)
    )

    return result


def plot_operational_ranges(
    operational_ranges: pd.DataFrame,
    best_models: pd.DataFrame,
    *,
    date: str,
    pass_name: str,
) -> None:
    """
    Plot minimum, mean, and maximum predictions for every selected model.
    """
    subset = operational_subset(
        operational_ranges,
        date=date,
        pass_name=pass_name,
    )

    x = np.arange(
        len(SELECTED_META_MODELS),
        dtype=float,
    )

    offsets = np.linspace(
        -0.23,
        0.23,
        len(SELECTED_FRAMEWORKS),
    )

    figure, axis = plt.subplots(
        figsize=OPERATIONAL_FIGURE_SIZE
    )

    best_lookup = {
        str(row.framework): str(
            row.meta_model
        )
        for row in best_models.itertuples(
            index=False
        )
    }

    plot_data_rows = []

    for offset, framework in zip(
        offsets,
        SELECTED_FRAMEWORKS,
    ):
        framework_rows = (
            subset[
                subset["framework"].eq(
                    framework
                )
            ]
            .set_index("meta_model")
            .reindex(SELECTED_META_MODELS)
        )

        minimum = pd.to_numeric(
            framework_rows["minimum"],
            errors="coerce",
        ).to_numpy(dtype=float)

        maximum = pd.to_numeric(
            framework_rows["maximum"],
            errors="coerce",
        ).to_numpy(dtype=float)

        mean = pd.to_numeric(
            framework_rows["mean"],
            errors="coerce",
        ).to_numpy(dtype=float)

        positions = x + offset

        first_label = True

        for model, position, low, high, center in zip(
            SELECTED_META_MODELS,
            positions,
            minimum,
            maximum,
            mean,
        ):
            if not (
                np.isfinite(low)
                and np.isfinite(high)
                and np.isfinite(center)
            ):
                continue

            is_selected = (
                best_lookup.get(framework)
                == model
            )

            line_width = (
                3.0 if is_selected else 1.6
            )

            marker_size = (
                7.0 if is_selected else 5.0
            )

            axis.plot(
                [position, position],
                [low, high],
                color=FRAMEWORK_COLORS[
                    framework
                ],
                linewidth=line_width,
                alpha=0.92,
                label=(
                    FRAMEWORK_LABELS[
                        framework
                    ]
                    if first_label
                    else None
                ),
            )

            axis.plot(
                position,
                center,
                marker="o",
                linestyle="None",
                markersize=marker_size,
                color=FRAMEWORK_COLORS[
                    framework
                ],
                markeredgecolor=(
                    BEST_EDGE_COLOR
                    if is_selected
                    else "none"
                ),
                markeredgewidth=(
                    1.2 if is_selected else 0.0
                ),
            )

            axis.plot(
                position,
                low,
                marker="_",
                linestyle="None",
                markersize=8,
                color=FRAMEWORK_COLORS[
                    framework
                ],
            )

            axis.plot(
                position,
                high,
                marker="_",
                linestyle="None",
                markersize=8,
                color=FRAMEWORK_COLORS[
                    framework
                ],
            )

            if is_selected:
                axis.text(
                    position,
                    high,
                    BEST_MARKER,
                    ha="center",
                    va="bottom",
                    fontsize=11,
                    color=BEST_EDGE_COLOR,
                )

            plot_data_rows.append(
                {
                    "date": date,
                    "pass": pass_name,
                    "framework": framework,
                    "meta_model": model,
                    "minimum": low,
                    "mean": center,
                    "maximum": high,
                    "selected_from_validation": (
                        is_selected
                    ),
                }
            )

            first_label = False

    axis.axhline(
        AUDIT_MIN,
        color="0.35",
        linestyle="--",
        linewidth=1.0,
        label=(
            f"Audit bounds [{AUDIT_MIN}, "
            f"{AUDIT_MAX}]"
        ),
    )

    axis.axhline(
        AUDIT_MAX,
        color="0.35",
        linestyle="--",
        linewidth=1.0,
    )

    axis.set_xticks(x)

    axis.set_xticklabels(
        [
            META_MODEL_LABELS[model]
            for model in SELECTED_META_MODELS
        ],
        rotation=15,
        ha="right",
    )

    axis.set_ylabel(
        r"Predicted SM (m$^3$ m$^{-3}$)"
    )

    axis.set_title(
        "Operational prediction ranges — "
        f"{date} {pass_name.upper()}",
        fontsize=14,
        fontweight="normal",
        pad=12,
    )

    axis.grid(
        axis="y",
        alpha=GRID_ALPHA,
    )

    axis.set_axisbelow(True)

    axis.legend(
        loc="best",
        frameon=True,
        framealpha=0.92,
        fontsize=8,
    )

    figure.tight_layout()

    filename = (
        "operational_prediction_ranges_"
        f"{date.replace('-', '')}_{pass_name}"
    )

    save_figure(
        figure,
        FIG_DIR / filename,
    )

    if SAVE_PLOT_DATA:
        pd.DataFrame(
            plot_data_rows
        ).to_csv(
            TABLE_DIR
            / f"{filename}_plot_data.csv",
            index=False,
        )


def plot_operational_failures(
    operational_ranges: pd.DataFrame,
    best_models: pd.DataFrame,
    *,
    date: str,
    pass_name: str,
) -> None:
    """Plot the number of predictions outside the audit interval."""
    subset = operational_subset(
        operational_ranges,
        date=date,
        pass_name=pass_name,
    )

    subset["n_outside_range"] = (
        pd.to_numeric(
            subset["n_below_0"],
            errors="coerce",
        ).fillna(0)
        + pd.to_numeric(
            subset["n_above_0_7"],
            errors="coerce",
        ).fillna(0)
    )

    grouped_metric_figure(
        subset,
        best_models,
        metric="n_outside_range",
        title=(
            "Operational predictions outside "
            f"[{AUDIT_MIN}, {AUDIT_MAX}] — "
            f"{date} {pass_name.upper()}"
        ),
        filename_stem=(
            "operational_out_of_range_"
            f"{date.replace('-', '')}_{pass_name}"
        ),
    )


def plot_operational_best_distributions(
    operational_predictions: pd.DataFrame,
    best_models: pd.DataFrame,
    *,
    date: str,
    pass_name: str,
) -> None:
    """
    Plot pixel-level distributions for the validation-selected meta-model in
    each framework.
    """
    if operational_predictions.empty:
        return

    if "date" not in operational_predictions.columns:
        raise ValueError(
            "operational_stress_predictions_wide.csv "
            "does not contain a date column."
        )

    if "pass" not in operational_predictions.columns:
        raise ValueError(
            "operational_stress_predictions_wide.csv "
            "does not contain a pass column."
        )

    subset = operational_predictions[
        operational_predictions["date"]
        .astype(str)
        .eq(date)
        & operational_predictions["pass"]
        .astype(str)
        .str.lower()
        .eq(pass_name)
    ].copy()

    if subset.empty:
        print(
            "[warning] No pixel-level operational "
            f"predictions found for {date} "
            f"{pass_name.upper()}."
        )
        return

    figure, axis = plt.subplots(
        figsize=OPERATIONAL_FIGURE_SIZE
    )

    plot_data_rows = []

    for row in best_models.itertuples(
        index=False
    ):
        framework = str(row.framework)
        meta_model = str(row.meta_model)

        column = prediction_column(
            framework,
            meta_model,
        )

        if column not in subset.columns:
            print(
                "[warning] Missing operational "
                f"prediction column: {column}"
            )
            continue

        values = pd.to_numeric(
            subset[column],
            errors="coerce",
        ).dropna()

        if values.empty:
            continue

        axis.hist(
            values,
            bins=HISTOGRAM_BINS,
            histtype="stepfilled",
            alpha=HISTOGRAM_ALPHA,
            color=FRAMEWORK_COLORS[
                framework
            ],
            label=(
                f"{FRAMEWORK_LABELS[framework]} — "
                f"{META_MODEL_LABELS[meta_model]}"
            ),
        )

        plot_data_rows.append(
            pd.DataFrame(
                {
                    "date": date,
                    "pass": pass_name,
                    "framework": framework,
                    "meta_model": meta_model,
                    "prediction": values.to_numpy(),
                }
            )
        )

    axis.axvline(
        AUDIT_MIN,
        color="0.35",
        linestyle="--",
        linewidth=1.0,
    )

    axis.axvline(
        AUDIT_MAX,
        color="0.35",
        linestyle="--",
        linewidth=1.0,
    )

    axis.set_xlabel(
        r"Predicted SM (m$^3$ m$^{-3}$)"
    )

    axis.set_ylabel("Pixel count")

    axis.set_title(
        "Operational prediction distributions of "
        "validation-selected meta-models — "
        f"{date} {pass_name.upper()}",
        fontsize=14,
        fontweight="normal",
        pad=12,
    )

    axis.grid(
        axis="y",
        alpha=GRID_ALPHA,
    )

    axis.legend(
        loc="best",
        frameon=True,
        framealpha=0.92,
        fontsize=8,
    )

    figure.tight_layout()

    filename = (
        "best_meta_model_operational_distributions_"
        f"{date.replace('-', '')}_{pass_name}"
    )

    save_figure(
        figure,
        FIG_DIR / filename,
    )

    if SAVE_PLOT_DATA and plot_data_rows:
        pd.concat(
            plot_data_rows,
            ignore_index=True,
        ).to_csv(
            TABLE_DIR
            / f"{filename}_plot_data.csv",
            index=False,
        )


# =============================================================================
# Main
# =============================================================================

def main() -> None:
    """Create every requested comparison figure and summary."""
    validate_controls()

    (
        validation,
        test,
        operational_ranges,
        operational_predictions,
        parameters,
    ) = load_inputs()

    best_models = select_best_meta_models(
        validation
    )

    best_summary = build_best_model_summary(
        best_models,
        validation,
        test,
        operational_ranges,
    )

    best_summary_path = (
        TABLE_DIR
        / "best_meta_model_results.csv"
    )

    best_summary.to_csv(
        best_summary_path,
        index=False,
    )

    print(f"[saved] {best_summary_path}")

    selection_path = (
        TABLE_DIR
        / "best_meta_model_selection_from_validation.csv"
    )

    best_models.to_csv(
        selection_path,
        index=False,
    )

    print(f"[saved] {selection_path}")

    write_text_summary(
        best_summary,
        parameters,
    )

    print(
        "15b: Visualize stacking-framework comparison"
    )
    print(f"Project root:      {PROJECT_ROOT}")
    print(f"Comparison input:  {COMPARISON_DIR}")
    print(f"Output:            {OUT_DIR}")
    print(
        "Selected models:   "
        + ", ".join(SELECTED_META_MODELS)
    )
    print(
        "Selected frameworks: "
        + ", ".join(SELECTED_FRAMEWORKS)
    )
    print(
        "Selection metric:   "
        f"2024 validation {BEST_MODEL_SELECTION_METRIC}"
    )

    print("\nBest meta-models selected from 2024 validation:")

    for row in best_models.itertuples(
        index=False
    ):
        print(
            f"  {FRAMEWORK_LABELS[str(row.framework)]}: "
            f"{META_MODEL_LABELS[str(row.meta_model)]} "
            f"({BEST_MODEL_SELECTION_METRIC}="
            f"{float(row.selection_value):.6f})"
        )

    if MAKE_ALL_MODEL_VALIDATION_FIGURES:
        for metric in VALIDATION_METRICS_TO_PLOT:
            grouped_metric_figure(
                validation,
                best_models,
                metric=metric,
                title=(
                    "2024 grouped spatial-block validation — "
                    f"{METRIC_LABELS.get(metric, metric.upper())}"
                ),
                filename_stem=(
                    "validation_"
                    f"{metric}_all_meta_models"
                ),
            )

    if MAKE_ALL_MODEL_TEST_FIGURES:
        for holdout_mode in [
            "random_cell",
            "spatial_block",
        ]:
            holdout = test[
                test["holdout_mode"].eq(
                    holdout_mode
                )
            ].copy()

            for metric in TEST_METRICS_TO_PLOT:
                grouped_metric_figure(
                    holdout,
                    best_models,
                    metric=metric,
                    title=(
                        "Independent 2025 "
                        f"{HOLDOUT_LABELS[holdout_mode]} "
                        "test — "
                        f"{METRIC_LABELS.get(metric, metric.upper())}"
                    ),
                    filename_stem=(
                        "test_"
                        f"{holdout_mode}_{metric}_"
                        "all_meta_models"
                    ),
                )

    if MAKE_BEST_MODEL_SUMMARY_FIGURE:
        plot_best_model_summary(
            best_summary
        )

    retrievals = selected_operational_retrievals(
        operational_ranges
    )

    for date, pass_name in retrievals:
        if MAKE_OPERATIONAL_RANGE_FIGURE:
            plot_operational_ranges(
                operational_ranges,
                best_models,
                date=date,
                pass_name=pass_name,
            )

        if MAKE_OPERATIONAL_FAILURE_FIGURE:
            plot_operational_failures(
                operational_ranges,
                best_models,
                date=date,
                pass_name=pass_name,
            )

        if (
            MAKE_OPERATIONAL_DISTRIBUTION_FIGURE
        ):
            plot_operational_best_distributions(
                operational_predictions,
                best_models,
                date=date,
                pass_name=pass_name,
            )

    print(f"\nSaved figures to: {FIG_DIR}")
    print(f"Saved tables to:  {TABLE_DIR}")
    print("Done.")


if __name__ == "__main__":
    main()