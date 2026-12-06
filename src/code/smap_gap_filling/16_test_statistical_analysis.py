#!/usr/bin/env python3
"""
16_test_statistical_analysis.py

Uncertainty and significance of the 2025 test: is the stack more accurate than
each base learner, by how much, and where?

Methods compared (on the common support of each design, from 15)
    the three GI learners, the selected ML models, and the stack (the family
    chosen by 12 under PRODUCTION_STACKING_FRAMEWORK).

What is computed, per design
    Pooled RMSE      over every target pixel, with a 95% interval from resampling
                     whole date-pass fields (2000 resamples), and the difference
                     to the stack with its interval.
    Field metrics    RMSE, unbiased RMSE, MAE, and absolute bias of every field
                     (one date and pass) and method.
    Paired tests     for every base learner and field metric, the per-field
                     difference base minus stack (positive means the stack was
                     better): mean and median, a 95% interval of the mean from
                     resampling fields, the share of fields where the stack won,
                     the Wilcoxon signed-rank test (two-sided), Holm's adjustment
                     over the base learners of one design and metric, and the
                     matched-pairs rank-biserial correlation (from -1 to 1;
                     positive means the stack wins more often and by more).
    Breakdowns       pooled RMSE by pass and season, and by distance from the
                     target to its nearest source pixel (all GI designs pooled).

Assumptions and constraints
    - The field is the unit of resampling and testing: the pixels of one field
      share that day's errors, so treating pixels as independent would make the
      intervals far too narrow.
    - The swath cuts are nested (the 2 px targets are also 5, 10, and 20 px
      targets) and share fields, so their tests are not independent of each
      other; Holm's adjustment is applied within a design, not across designs.
    - whole_field has no GI learner and the stack falls back to the first
      selected ML model there, so its tests compare the ML models only.
    - The first selected ML model in the figures is the one ranked first on 2024,
      not the best on 2025, so the test year chooses nothing.

Inputs
    15_stacking_test/stacking_test_predictions_2025.parquet     (from 15)
    12_stacking_meta_models/stacking_selection.json             (from 12)
    10_validation_comparison/selected_base_models.json          (from 10)

Outputs (16_test_statistical_analysis/)
    rmse_intervals_2025.csv            design x method: pooled RMSE, 95% interval, difference to the stack
    field_metrics_2025.csv             design x field x method: n, RMSE, unbiased RMSE, MAE, bias
    paired_tests_2025.csv              design x base method x metric: differences, wins, Wilcoxon, Holm
    rmse_by_pass_and_season_2025.csv   design x pass x season x method: pooled RMSE and n
    rmse_by_distance_2025.csv          GI designs pooled x distance band x method: pooled RMSE and n
    test_statistics_report.txt         the results in words and tables
    figures/test_rmse_by_design.png/.pdf     RMSE with 95% intervals on every design
    figures/test_rmse_by_distance.png/.pdf   RMSE against the distance to the nearest source pixel

Run (from the project root)
    python src/code/smap_gap_filling/16_test_statistical_analysis.py
"""

from __future__ import annotations

import json
import warnings
from pathlib import Path

import matplotlib

# Nova has no display. The Agg backend draws figures straight to files; it has
# to be chosen before pyplot is imported.
matplotlib.use(backend="Agg")

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from scipy.stats import rankdata, wilcoxon  # noqa: E402
from statsmodels.stats.multitest import multipletests  # noqa: E402

from gapfill_workflow_common import (  # noqa: E402
    FIGURE_WIDTH_IN,
    GI_LEARNER_LABELS,
    HALF_WIDTH_IN,
    HOLDOUT_MODE_LABELS,
    LEARNER_STYLE,
    META_MODEL_LABELS,
    ML_MODEL_LABELS,
    apply_figure_style,
    cfg,
    field_bootstrap_rmse,
    journal_style,
    load_base_model_selection,
    prediction_column,
    save_figure,
    selected_ml_models,
    stable_seed,
)


# =============================================================================
# Settings of this script
# =============================================================================

OUT_DIR = cfg.STATISTICAL_ANALYSIS_DIR
FIG_DIR = OUT_DIR / "figures"
INTERVALS_PATH = OUT_DIR / "rmse_intervals_2025.csv"
FIELD_METRICS_PATH = OUT_DIR / "field_metrics_2025.csv"
PAIRED_TESTS_PATH = OUT_DIR / "paired_tests_2025.csv"
PASS_SEASON_PATH = OUT_DIR / "rmse_by_pass_and_season_2025.csv"
DISTANCE_PATH = OUT_DIR / "rmse_by_distance_2025.csv"
REPORT_PATH = OUT_DIR / "test_statistics_report.txt"

BOOTSTRAP_RESAMPLES = 2000
SIGNIFICANCE_LEVEL = 0.05

# Field metrics compared in the paired tests (lower is better for each).
PAIRED_METRICS = ["rmse", "ubrmse", "mae", "absolute_bias"]

# A per-field difference smaller than this counts as a tie (the stack can
# equal a base learner exactly, for example where it falls back to it).
TIE_TOLERANCE = 1e-12

SEASONS = {12: "DJF", 1: "DJF", 2: "DJF", 3: "MAM", 4: "MAM", 5: "MAM", 6: "JJA", 7: "JJA", 8: "JJA", 9: "SON", 10: "SON", 11: "SON"}

# Distance bands in lattice pixels (one pixel is 9 km), as in 10.
PIXEL_KM = cfg.SMAP_CELL_SIZE_M / 1000.0
DISTANCE_EDGES_PX = [0.0, 1.5, 3.5, 6.5, 11.5, np.inf]
DISTANCE_LABELS = ["1 px", "2-3 px", "4-6 px", "7-11 px", "12+ px"]
MIN_TARGETS_PER_BAND_IN_FIGURE = 200

STACK = "stack"


# =============================================================================
# Reading
# =============================================================================

def read_inputs() -> tuple[pd.DataFrame, dict, list[str]]:
    """The 2025 predictions of 15 with one column per method, the stacking selection, and the method order."""
    selection = load_base_model_selection()
    if not cfg.STACKING_SELECTION_PATH.is_file():
        raise FileNotFoundError(f"Missing {cfg.STACKING_SELECTION_PATH}. Run 12 first.")
    stacking = json.loads(s=cfg.STACKING_SELECTION_PATH.read_text(encoding="utf-8"))
    if not cfg.STACKING_TEST_PREDICTION_PATH.is_file():
        raise FileNotFoundError(f"Missing {cfg.STACKING_TEST_PREDICTION_PATH}. Run 15 first.")
    table = pd.read_parquet(path=cfg.STACKING_TEST_PREDICTION_PATH)
    value_column = f"value_{stacking['framework']}"
    methods = [*cfg.GI_BASE_LEARNERS, *selected_ml_models(selection=selection)]
    needed = [value_column, "common_support", "observed", "file_id", "date", "pass", "holdout_mode", "distance_to_nearest_source_km",
              *[prediction_column(learner=method) for method in methods]]
    missing = [column for column in needed if column not in table.columns]
    if missing:
        raise RuntimeError(f"{cfg.STACKING_TEST_PREDICTION_PATH.name} lacks {missing}. Run 15 again.")
    table = table.rename(columns={**{prediction_column(learner=method): method for method in methods}, value_column: STACK})
    table = table[table["common_support"]].reset_index(drop=True)
    table["season"] = pd.to_datetime(arg=table["date"]).dt.month.map(SEASONS)
    return table, stacking, [*methods, STACK]


def methods_in(part: pd.DataFrame, methods: list[str]) -> list[str]:
    """Methods with a value on these targets (the GI learners have none in whole_field)."""
    return [method for method in methods if np.isfinite(part[method].to_numpy(dtype=float)).all()]


def method_label(method: str, stacking: dict) -> str:
    if method == STACK:
        return f"Stack ({META_MODEL_LABELS[stacking['meta_model']]}, {stacking['framework']})"
    return GI_LEARNER_LABELS.get(method, ML_MODEL_LABELS.get(method, method))


# =============================================================================
# Statistics
# =============================================================================

def pooled_intervals(table: pd.DataFrame, methods: list[str]) -> pd.DataFrame:
    """Pooled RMSE with 95% field-bootstrap intervals, and the difference to the stack, per design."""
    rows = []
    for holdout_mode, part in table.groupby(by="holdout_mode", sort=False):
        present = methods_in(part=part, methods=methods)
        point, resampled, n_fields = field_bootstrap_rmse(
            observed=part["observed"].to_numpy(dtype=float),
            predictions={method: part[method].to_numpy(dtype=float) for method in present},
            field_ids=part["file_id"].to_numpy(),
            resamples=BOOTSTRAP_RESAMPLES,
            seed=stable_seed("test_bootstrap", holdout_mode),
        )
        for method in present:
            difference = resampled[method] - resampled[STACK]
            rows.append({
                "holdout_mode": holdout_mode, "method": method, "rmse": point[method],
                "rmse_low": float(np.quantile(a=resampled[method], q=0.025)), "rmse_high": float(np.quantile(a=resampled[method], q=0.975)),
                "difference_to_stack": point[method] - point[STACK],
                "difference_low": float(np.quantile(a=difference, q=0.025)), "difference_high": float(np.quantile(a=difference, q=0.975)),
                "share_of_resamples_better_than_stack": float(np.mean(a=difference < 0)) if method != STACK else np.nan,
                "n_fields": n_fields, "n_targets": len(part),
            })
    return pd.DataFrame(data=rows)


def field_metrics(table: pd.DataFrame, methods: list[str]) -> pd.DataFrame:
    """RMSE, unbiased RMSE, MAE, bias, and absolute bias of every field and method."""
    parts = []
    keys = ["holdout_mode", "file_id", "date", "pass", "season"]
    for method in methods:
        error = table[method].to_numpy(dtype=float) - table["observed"].to_numpy(dtype=float)
        frame = table[keys].assign(error=error, squared=error ** 2, absolute=np.abs(error))
        frame = frame[np.isfinite(error)]
        grouped = frame.groupby(by=keys, sort=False).agg(n=("error", "size"), bias=("error", "mean"), mse=("squared", "mean"), mae=("absolute", "mean"))
        grouped = grouped.reset_index()
        grouped["method"] = method
        grouped["rmse"] = np.sqrt(grouped["mse"])
        grouped["ubrmse"] = np.sqrt(np.clip(a=grouped["mse"] - grouped["bias"] ** 2, a_min=0.0, a_max=None))
        grouped["absolute_bias"] = grouped["bias"].abs()
        parts.append(grouped.drop(columns="mse"))
    return pd.concat(objs=parts, ignore_index=True)


def bootstrap_mean_interval(values: np.ndarray, seed: int) -> tuple[float, float]:
    """95% interval of the mean of per-field values, from resampling the fields."""
    if len(values) < 2:
        return (float(values[0]), float(values[0])) if len(values) else (np.nan, np.nan)
    generator = np.random.default_rng(seed=seed)
    means = values[generator.integers(low=0, high=len(values), size=(BOOTSTRAP_RESAMPLES, len(values)))].mean(axis=1)
    return float(np.quantile(a=means, q=0.025)), float(np.quantile(a=means, q=0.975))


def rank_biserial(differences: np.ndarray) -> float:
    """Matched-pairs rank-biserial correlation of the nonzero differences (positive: the stack wins)."""
    nonzero = differences[np.abs(differences) > TIE_TOLERANCE]
    if len(nonzero) == 0:
        return 0.0
    ranks = rankdata(a=np.abs(nonzero))
    return float((ranks[nonzero > 0].sum() - ranks[nonzero < 0].sum()) / ranks.sum())


def paired_tests(fields: pd.DataFrame, methods: list[str]) -> pd.DataFrame:
    """The stack against every base learner, field by field, per design and metric."""
    rows = []
    for holdout_mode, part in fields.groupby(by="holdout_mode", sort=False):
        wide = {metric: part.pivot(index="file_id", columns="method", values=metric) for metric in PAIRED_METRICS}
        for metric in PAIRED_METRICS:
            frame = wide[metric]
            for method in [method for method in methods if method != STACK and method in frame.columns]:
                paired = frame[[method, STACK]].dropna()
                differences = (paired[method] - paired[STACK]).to_numpy(dtype=float)
                nonzero = differences[np.abs(differences) > TIE_TOLERANCE]
                # Wilcoxon needs at least one nonzero difference; with none, the two methods are identical here.
                p_value = float(wilcoxon(x=nonzero, alternative="two-sided").pvalue) if len(nonzero) else 1.0
                low, high = bootstrap_mean_interval(values=differences, seed=stable_seed("paired", holdout_mode, metric, method))
                rows.append({
                    "holdout_mode": holdout_mode, "metric": metric, "base_method": method, "n_fields": len(differences),
                    "mean_base": float(paired[method].mean()), "mean_stack": float(paired[STACK].mean()),
                    "mean_difference": float(differences.mean()), "difference_low": low, "difference_high": high,
                    "median_difference": float(np.median(a=differences)),
                    "stack_win_share": float(np.mean(a=differences > TIE_TOLERANCE)),
                    "tie_share": float(np.mean(a=np.abs(differences) <= TIE_TOLERANCE)),
                    "base_win_share": float(np.mean(a=differences < -TIE_TOLERANCE)),
                    "wilcoxon_p": p_value, "rank_biserial": rank_biserial(differences=differences),
                })
    tests = pd.DataFrame(data=rows)
    # Holm's step-down adjustment over the base learners of one design and metric.
    tests["wilcoxon_p_holm"] = np.nan
    for _, index in tests.groupby(by=["holdout_mode", "metric"]).groups.items():
        tests.loc[index, "wilcoxon_p_holm"] = multipletests(pvals=tests.loc[index, "wilcoxon_p"].to_numpy(), alpha=SIGNIFICANCE_LEVEL, method="holm")[1]
    tests["significant_holm"] = tests["wilcoxon_p_holm"] < SIGNIFICANCE_LEVEL
    return tests


def pooled_rmse_rows(part: pd.DataFrame, methods: list[str], labels: dict) -> list[dict]:
    """Pooled RMSE and n of every method on one set of targets."""
    observed = part["observed"].to_numpy(dtype=float)
    return [{**labels, "method": method, "n_targets": len(part),
             "rmse": float(np.sqrt(np.mean(a=(part[method].to_numpy(dtype=float) - observed) ** 2)))} for method in methods_in(part=part, methods=methods)]


def by_pass_and_season(table: pd.DataFrame, methods: list[str]) -> pd.DataFrame:
    rows = []
    for (holdout_mode, pass_name, season), part in table.groupby(by=["holdout_mode", "pass", "season"], sort=False):
        rows += pooled_rmse_rows(part=part, methods=methods, labels={"holdout_mode": holdout_mode, "pass": pass_name, "season": season})
    for (holdout_mode, pass_name), part in table.groupby(by=["holdout_mode", "pass"], sort=False):
        rows += pooled_rmse_rows(part=part, methods=methods, labels={"holdout_mode": holdout_mode, "pass": pass_name, "season": "all"})
    return pd.DataFrame(data=rows)


def by_distance(table: pd.DataFrame, methods: list[str]) -> pd.DataFrame:
    """Pooled RMSE per distance band, all GI designs together (the targets of the nested swath cuts count once per design)."""
    gi = table[table["holdout_mode"].isin(values=cfg.GI_HOLDOUT_MODES)]
    bands = pd.cut(x=gi["distance_to_nearest_source_km"] / PIXEL_KM, bins=DISTANCE_EDGES_PX, labels=DISTANCE_LABELS, right=True)
    rows = []
    for band, part in gi.groupby(by=bands, observed=True):
        rows += pooled_rmse_rows(part=part, methods=methods, labels={"holdout_mode": "all_gi_designs", "distance_band": str(band)})
    return pd.DataFrame(data=rows)


# =============================================================================
# Figures
# =============================================================================

def series_of(methods: list[str]) -> dict[str, str]:
    """Figure series: the GI learners, the first selected ML model (as "best_ml"), and the stack."""
    first_ml = next(method for method in methods if method not in cfg.GI_BASE_LEARNERS and method != STACK)
    return {**{learner: learner for learner in cfg.GI_BASE_LEARNERS}, "best_ml": first_ml, STACK: STACK}


def legend_handles(series: dict[str, str], stacking: dict) -> list[Line2D]:
    handles = []
    for name, method in series.items():
        style = LEARNER_STYLE[name]
        label = ML_MODEL_LABELS[method] if name == "best_ml" else (method_label(method=STACK, stacking=stacking) if name == STACK else style["label"])
        handles.append(Line2D(xdata=[], ydata=[], color=style["color"], marker=style["marker"], markersize=4.0, linestyle="none", label=label))
    return handles


def design_tick_label(holdout_mode: str) -> str:
    label = HOLDOUT_MODE_LABELS[holdout_mode]
    return "Swath cut\n" + label[len("Swath cut "):] if label.startswith("Swath cut ") else label.replace(" ", "\n", 1)


def plot_rmse_by_design(intervals: pd.DataFrame, methods: list[str], stacking: dict) -> list[Path]:
    """Is the stack more accurate than every base learner on every kind of gap?"""
    designs = [mode for mode in cfg.HOLDOUT_MODES if mode in set(intervals["holdout_mode"])]
    series = series_of(methods=methods)
    offsets = dict(zip(series, np.linspace(start=-0.3, stop=0.3, num=len(series))))
    with plt.rc_context(rc=journal_style()):
        figure, axis = plt.subplots(figsize=(FIGURE_WIDTH_IN, 2.8))
        for position, design in enumerate(designs):
            part = intervals[intervals["holdout_mode"] == design].set_index(keys="method")
            for name, method in series.items():
                if method not in part.index:
                    continue
                row, style, x = part.loc[method], LEARNER_STYLE[name], position + offsets[name]
                axis.plot([x, x], [1000.0 * row["rmse_low"], 1000.0 * row["rmse_high"]], color=style["color"], linewidth=0.9, zorder=2)
                axis.plot([x], [1000.0 * row["rmse"]], color=style["color"], marker=style["marker"], markersize=4.0, linestyle="none", zorder=3)
        axis.set_xticks(ticks=range(len(designs)), labels=[design_tick_label(holdout_mode=design) for design in designs])
        axis.set_xlim(left=-0.6, right=len(designs) - 0.4)
        axis.set_ylabel(ylabel=r"2025 RMSE (10$^{-3}$ m$^3$ m$^{-3}$)")
        axis.grid(visible=True, axis="y", alpha=0.25)
        axis.grid(visible=False, axis="x")
        figure.tight_layout()
        handles = legend_handles(series=series, stacking=stacking)
        handles.append(Line2D(xdata=[], ydata=[], color="0.3", linewidth=0.9, label="95% interval (fields resampled)"))
        figure.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, 0.0), ncol=3, frameon=False, handletextpad=0.3, columnspacing=1.2)
        return save_figure(figure=figure, output_stem=FIG_DIR / "test_rmse_by_design")


def plot_rmse_by_distance(distance: pd.DataFrame, methods: list[str], stacking: dict) -> list[Path] | None:
    """How the error of each method grows with the distance to the nearest same-day observation."""
    if distance.empty:
        return None
    sizes = distance.groupby(by="distance_band")["n_targets"].max()
    bands = [band for band in DISTANCE_LABELS if sizes.get(band, 0) >= MIN_TARGETS_PER_BAND_IN_FIGURE]
    positions = np.arange(stop=len(bands))
    series = series_of(methods=methods)
    with plt.rc_context(rc=journal_style()):
        figure, axis = plt.subplots(figsize=(HALF_WIDTH_IN, 2.6))
        for name, method in series.items():
            values = distance[distance["method"] == method].set_index(keys="distance_band").reindex(index=bands)["rmse"]
            style = LEARNER_STYLE[name]
            axis.plot(positions, 1000.0 * values.to_numpy(dtype=float), color=style["color"], marker=style["marker"], markersize=4.0,
                      linewidth=1.0, linestyle="--" if name == "best_ml" else "-")
        axis.set_xticks(ticks=positions, labels=bands)
        axis.set_xlabel(xlabel=f"Distance to the nearest source pixel (1 px = {PIXEL_KM:.0f} km)")
        axis.set_ylabel(ylabel=r"2025 RMSE (10$^{-3}$ m$^3$ m$^{-3}$)")
        axis.grid(visible=True, axis="y", alpha=0.25)
        axis.grid(visible=False, axis="x")
        figure.tight_layout()
        figure.legend(handles=legend_handles(series=series, stacking=stacking), loc="upper center", bbox_to_anchor=(0.5, 0.0), ncol=2,
                      frameon=False, handletextpad=0.3)
        return save_figure(figure=figure, output_stem=FIG_DIR / "test_rmse_by_distance")


# =============================================================================
# Report
# =============================================================================

def write_report(intervals: pd.DataFrame, tests: pd.DataFrame, pass_season: pd.DataFrame, distance: pd.DataFrame,
                 methods: list[str], stacking: dict) -> None:
    """Write test_statistics_report.txt."""
    lines = ["16 Statistical analysis of the 2025 test (common support of each design)", "=" * 78, ""]
    lines += [
        f"The stack: {method_label(method=STACK, stacking=stacking)}.",
        f"Intervals: 95%, {BOOTSTRAP_RESAMPLES} resamples of whole date-pass fields. Differences are base minus stack:",
        "positive means the stack is more accurate. Wilcoxon signed-rank tests on per-field metrics, Holm-adjusted",
        "over the base learners of each design and metric. The swath cuts are nested, so their results are not",
        "independent of each other.",
        "",
    ]
    number = 0
    for holdout_mode in [mode for mode in cfg.HOLDOUT_MODES if mode in set(intervals["holdout_mode"])]:
        number += 1
        part = intervals[intervals["holdout_mode"] == holdout_mode].sort_values(by="rmse")
        lines += [f"{number}. {HOLDOUT_MODE_LABELS[holdout_mode]} ({int(part['n_targets'].iloc[0]):,} targets in {int(part['n_fields'].iloc[0])} fields)",
                  "-" * 78]
        for row in part.itertuples(index=False):
            difference = "" if row.method == STACK else f"   base - stack {row.difference_to_stack:+.5f} [{row.difference_low:+.5f}, {row.difference_high:+.5f}]"
            lines.append(f"    {method_label(method=row.method, stacking=stacking):<40} {row.rmse:.5f} [{row.rmse_low:.5f}, {row.rmse_high:.5f}]{difference}")
        rmse_tests = tests[(tests["holdout_mode"] == holdout_mode) & (tests["metric"] == "rmse")]
        if not rmse_tests.empty:
            lines.append("    field RMSE, stack against each base learner: stack wins / mean difference [95%] / Holm p / rank-biserial")
            for row in rmse_tests.itertuples(index=False):
                lines.append(f"      {method_label(method=row.base_method, stacking=stacking):<24} {100 * row.stack_win_share:5.1f}% of {row.n_fields} fields   "
                             f"{row.mean_difference:+.5f} [{row.difference_low:+.5f}, {row.difference_high:+.5f}]   p {row.wilcoxon_p_holm:.2g}   r {row.rank_biserial:+.2f}")
        lines.append("")

    number += 1
    lines += [f"{number}. Paired tests over every design and base learner: pairs where the stack is significantly better or worse",
              "    (in whole_field the stack is the first selected ML model, so there it compares the ML models)", "-" * 78]
    summary = tests.assign(
        stack_better=tests["significant_holm"] & (tests["mean_difference"] > 0),
        stack_worse=tests["significant_holm"] & (tests["mean_difference"] < 0),
    ).groupby(by="metric")[["stack_better", "stack_worse"]].sum().reindex(index=PAIRED_METRICS)
    summary["pairs"] = tests.groupby(by="metric").size().reindex(index=PAIRED_METRICS)
    lines += ["    " + line for line in summary.to_string().splitlines()]
    lines.append("")

    number += 1
    lines += [f"{number}. Pooled RMSE of the stack by pass and season (every method is in {PASS_SEASON_PATH.name})", "-" * 78]
    shown = pass_season[pass_season["method"] == STACK]
    pivot = shown.pivot_table(index=["holdout_mode", "pass"], columns="season", values="rmse")
    pivot = pivot.reindex(columns=[season for season in ["DJF", "MAM", "JJA", "SON", "all"] if season in pivot.columns]).rename_axis(columns=None)
    pivot.index = [f"{HOLDOUT_MODE_LABELS[mode]:<16} {pass_name.upper()}" for mode, pass_name in pivot.index]
    lines += ["    " + line for line in pivot.round(decimals=5).to_string().splitlines()]
    lines.append("")

    if not distance.empty:
        number += 1
        lines += [f"{number}. Pooled RMSE by distance to the nearest source pixel (all GI designs)", "-" * 78]
        pivot = distance.pivot(index="distance_band", columns="method", values="rmse").reindex(index=[band for band in DISTANCE_LABELS if band in set(distance["distance_band"])])
        pivot = pivot.reindex(columns=[method for method in methods if method in pivot.columns])
        pivot.columns = [method_label(method=method, stacking=stacking).split(" (")[0] for method in pivot.columns]
        pivot["targets"] = distance.groupby(by="distance_band")["n_targets"].max().reindex(index=pivot.index)
        lines += ["    " + line for line in pivot.round(decimals=5).to_string().splitlines()]
    REPORT_PATH.write_text(data="\n".join(lines) + "\n", encoding="utf-8")


# =============================================================================
# Main
# =============================================================================

def main() -> None:
    # Groups without targets give harmless RuntimeWarnings (mean of nothing).
    warnings.filterwarnings(action="ignore", category=RuntimeWarning)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    apply_figure_style()
    print("16: statistical analysis of the 2025 test")
    table, stacking, methods = read_inputs()
    print(f"  {len(table):,} targets on common support over {table['holdout_mode'].nunique()} designs")

    intervals = pooled_intervals(table=table, methods=methods)
    fields = field_metrics(table=table, methods=methods)
    tests = paired_tests(fields=fields, methods=methods)
    pass_season = by_pass_and_season(table=table, methods=methods)
    distance = by_distance(table=table, methods=methods)

    intervals.to_csv(path_or_buf=INTERVALS_PATH, index=False)
    fields.to_csv(path_or_buf=FIELD_METRICS_PATH, index=False)
    tests.to_csv(path_or_buf=PAIRED_TESTS_PATH, index=False)
    pass_season.to_csv(path_or_buf=PASS_SEASON_PATH, index=False)
    distance.to_csv(path_or_buf=DISTANCE_PATH, index=False)

    written = plot_rmse_by_design(intervals=intervals, methods=methods, stacking=stacking)
    written += plot_rmse_by_distance(distance=distance, methods=methods, stacking=stacking) or []
    write_report(intervals=intervals, tests=tests, pass_season=pass_season, distance=distance, methods=methods, stacking=stacking)
    for path in [INTERVALS_PATH, FIELD_METRICS_PATH, PAIRED_TESTS_PATH, PASS_SEASON_PATH, DISTANCE_PATH, REPORT_PATH, *written]:
        print(f"  {path}")
    print()
    print(REPORT_PATH.read_text(encoding="utf-8"))


if __name__ == "__main__":
    main()
