#!/usr/bin/env python3
"""
06_feature_screening.py

Describe the 20 IEM point-to-area predictors before any model is compared.

This is a descriptive step. It does not choose predictors or models; the four
predictor groups in 00_config.py are compared later (08 and 10) on the shared
2024 artificial gaps. Correlations use only the 2020-2023 training years, and
the 2024 and 2025 years appear only in the availability audit, never in a
performance number.

What it reports
    1. Dataset audit         rows, observed pixels, original gaps, dates, and pixels
                             per split (train, validation, test) and pass.
    2. Predictor missingness share of rows where each predictor is missing, per
                             split, separately for observed pixels and original gaps.
                             A predictor that is often missing at the original gaps
                             is less useful for filling them.
    3. Correlation           Spearman correlation of each predictor with observed
                             SMAP soil moisture in the training years, for the raw
                             values and for month anomalies (each value minus the
                             mean of its calendar month), which removes the shared
                             seasonal cycle.
    4. Predictor groups      the four groups from 00_config.py, written as a table.

Rows are sampled to keep the run light: at most ROWS_PER_FILE pixels from each
daily table, drawn with a reproducible seed per retrieval.

Inputs
    03_full_smap_iem_data/<pass>/complete/*.csv     from 03

Outputs (06_feature_screening/)
    dataset_audit_by_split.csv
    feature_missingness_by_split.csv
    feature_correlations_train.csv
    feature_sets_screened.csv
    selected_feature_screening.csv     the nine-variable group with its correlations
    figures/top_feature_correlations.png and .pdf

Run
    python src/code/smap_gap_filling/06_feature_screening.py
"""

from __future__ import annotations

import warnings

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import Patch

from gapfill_workflow_common import (
    NEUTRAL_COLOR,
    REFERENCE_LINE_COLOR,
    VIRIDIS,
    apply_figure_style,
    cfg,
    list_complete_files,
    parse_date_from_filename,
    read_complete_file,
    save_figure,
    split_for_year,
    stable_seed,
)


# =============================================================================
# Settings used only by this script
# =============================================================================

# Most pixels read from each daily table (sampled with a seed per retrieval).
ROWS_PER_FILE = 350

# Fewest paired values needed for a correlation.
MIN_PAIRS_FOR_CORRELATION = 3

OUT_DIR = cfg.FEATURE_SCREENING_DIR
FIG_DIR = OUT_DIR / "figures"

DATASET_AUDIT_PATH = OUT_DIR / "dataset_audit_by_split.csv"
MISSINGNESS_PATH = OUT_DIR / "feature_missingness_by_split.csv"
CORRELATION_PATH = OUT_DIR / "feature_correlations_train.csv"
FEATURE_SET_PATH = OUT_DIR / "feature_sets_screened.csv"
SELECTED_SCREENING_PATH = OUT_DIR / "selected_feature_screening.csv"
FIGURE_STEM = FIG_DIR / "top_feature_correlations"


# =============================================================================
# Reading the sample
# =============================================================================

def collect_screening_rows() -> pd.DataFrame:
    """Up to ROWS_PER_FILE pixels from every daily table of the study years."""
    columns = [cfg.KEY, cfg.TARGET, *cfg.ALL_IEM_PTA_FEATURES]
    parts: list[pd.DataFrame] = []
    files = list_complete_files(years=cfg.ALL_YEARS)

    for number, (pass_name, path) in enumerate(files, start=1):
        date = parse_date_from_filename(path=path)
        split = split_for_year(year=date.year)
        if split == "unused":
            continue

        table = read_complete_file(pass_name=pass_name, path=path, usecols=columns)
        for column in [cfg.TARGET, *cfg.ALL_IEM_PTA_FEATURES]:
            if column not in table.columns:
                table[column] = np.nan
            table[column] = pd.to_numeric(arg=table[column], errors="coerce")

        table["split"] = split
        table["target_status"] = np.where(table[cfg.TARGET].notna(), "observed", "original_gap")

        if len(table) > ROWS_PER_FILE:
            table = table.sample(
                n=ROWS_PER_FILE,
                random_state=stable_seed("feature_screening", pass_name, date.date()),
            )

        parts.append(table[["date", "year", "month", "pass", "split", "target_status", cfg.KEY, cfg.TARGET, *cfg.ALL_IEM_PTA_FEATURES]])

        if number % 500 == 0:
            print(f"  read {number:,} of {len(files):,} daily tables")

    if not parts:
        raise RuntimeError("No rows were collected for feature screening.")

    return pd.concat(objs=parts, ignore_index=True)


# =============================================================================
# Summaries
# =============================================================================

def make_dataset_audit(data: pd.DataFrame) -> pd.DataFrame:
    """Rows, observed pixels, original gaps, dates, and pixels per split and pass."""
    return (
        data.groupby(by=["split", "pass"], as_index=False)
        .agg(
            n_rows=(cfg.KEY, "size"),
            n_observed=(cfg.TARGET, lambda values: int(values.notna().sum())),
            n_original_gaps=(cfg.TARGET, lambda values: int(values.isna().sum())),
            n_unique_dates=("date", "nunique"),
            n_unique_pixels=(cfg.KEY, "nunique"),
        )
        .sort_values(by=["split", "pass"])
    )


def make_missingness(data: pd.DataFrame) -> pd.DataFrame:
    """Share of rows with a missing predictor, per split and target status."""
    rows: list[dict] = []
    for (split, target_status), subset in data.groupby(by=["split", "target_status"], sort=True):
        for feature in cfg.ALL_IEM_PTA_FEATURES:
            values = subset[feature]
            rows.append(
                {
                    "split": split,
                    "target_status": target_status,
                    "feature": feature,
                    "n_rows": len(subset),
                    "n_available": int(values.notna().sum()),
                    "missing_rate": float(values.isna().mean()),
                }
            )
    return pd.DataFrame(data=rows)


def month_anomaly(values: pd.Series, month: pd.Series) -> pd.Series:
    """Each value minus the mean of its calendar month."""
    return values - values.groupby(by=month).transform("mean")


def make_correlations(data: pd.DataFrame) -> pd.DataFrame:
    """Spearman correlation of every predictor with observed SMAP in the training years."""
    train = data[(data["split"] == "train") & data[cfg.TARGET].notna()]
    target = train[cfg.TARGET]
    target_anomaly = month_anomaly(values=target, month=train["month"])

    rows: list[dict] = []
    for feature in cfg.ALL_IEM_PTA_FEATURES:
        values = train[feature]
        values_anomaly = month_anomaly(values=values, month=train["month"])

        raw_pairs = target.notna() & values.notna()
        anomaly_pairs = target_anomaly.notna() & values_anomaly.notna()

        raw = target[raw_pairs].corr(other=values[raw_pairs], method="spearman") if raw_pairs.sum() >= MIN_PAIRS_FOR_CORRELATION else np.nan
        anomaly = (
            target_anomaly[anomaly_pairs].corr(other=values_anomaly[anomaly_pairs], method="spearman")
            if anomaly_pairs.sum() >= MIN_PAIRS_FOR_CORRELATION
            else np.nan
        )
        rows.append(
            {
                "feature": feature,
                "n_raw_pairs": int(raw_pairs.sum()),
                "raw_spearman": raw,
                "abs_raw_spearman": abs(raw) if pd.notna(raw) else np.nan,
                "n_month_anomaly_pairs": int(anomaly_pairs.sum()),
                "month_anomaly_spearman": anomaly,
                "abs_month_anomaly_spearman": abs(anomaly) if pd.notna(anomaly) else np.nan,
            }
        )

    return pd.DataFrame(data=rows).sort_values(by="abs_month_anomaly_spearman", ascending=False, na_position="last")


def make_feature_set_table() -> pd.DataFrame:
    """The four predictor groups of 00_config.py, one row per predictor."""
    return pd.DataFrame(
        data=[
            {"feature_group": group, "position": position, "feature": feature, "n_features": len(features)}
            for group, features in cfg.ML_FEATURE_GROUPS.items()
            for position, feature in enumerate(features, start=1)
        ]
    )


def plot_correlations(correlations: pd.DataFrame) -> list:
    """Spearman correlation of every predictor with observed SMAP: (a) raw values, (b) month anomalies.

    Predictors are ordered by the absolute month-anomaly correlation, strongest
    at the top. The nine predictors of SELECTED_IEM_PTA_FEATURES are blue, the
    others gray.
    """
    subset = correlations.dropna(subset=["abs_month_anomaly_spearman"])
    if subset.empty:
        return []
    subset = subset.sort_values(by="abs_month_anomaly_spearman")
    colors = [VIRIDIS[0.50] if feature in cfg.SELECTED_IEM_PTA_FEATURES else NEUTRAL_COLOR for feature in subset["feature"]]
    positions = np.arange(len(subset))

    figure, axes = plt.subplots(nrows=1, ncols=2, sharey=True, figsize=(11.0, max(4.5, 0.3 * len(subset) + 1.5)))
    for axis, column, title in [
        (axes[0], "raw_spearman", "(a) Raw values"),
        (axes[1], "month_anomaly_spearman", "(b) Month anomalies (seasonal cycle removed)"),
    ]:
        axis.barh(y=positions, width=subset[column], color=colors, height=0.65)
        axis.axvline(x=0.0, color=REFERENCE_LINE_COLOR, linewidth=0.8)
        axis.set_xlim(-1.0, 1.0)
        axis.set_xlabel(xlabel="Spearman correlation with observed SMAP, 2020-2023")
        axis.set_title(label=title)
    axes[0].set_yticks(ticks=positions, labels=subset["feature"])
    handles = [
        Patch(facecolor=VIRIDIS[0.50], label="Nine selected IEM predictors"),
        Patch(facecolor=NEUTRAL_COLOR, label="Other IEM predictors"),
    ]
    axes[1].legend(handles=handles, loc="lower right")
    figure.tight_layout()
    return save_figure(figure=figure, output_stem=FIGURE_STEM)


# =============================================================================
# Main
# =============================================================================

def main() -> None:
    warnings.filterwarnings(action="ignore", category=RuntimeWarning)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    apply_figure_style()

    print("06: Predictor availability and correlation screening")
    print("=" * 78)
    print(f"Training years:  {cfg.TRAIN_YEARS} (correlations)")
    print(f"Validation year: {cfg.VALIDATION_YEAR} (availability audit only)")
    print(f"Test year:       {cfg.TEST_YEAR} (availability audit only)")
    print(f"Seed:            {cfg.RANDOM_SEED}")
    print("=" * 78)

    data = collect_screening_rows()
    audit = make_dataset_audit(data=data)
    missingness = make_missingness(data=data)
    correlations = make_correlations(data=data)
    feature_sets = make_feature_set_table()

    # The nine-variable group with its correlations and its missingness at training-year gaps.
    gap_missingness = missingness[
        (missingness["split"] == "train") & (missingness["target_status"] == "original_gap")
    ][["feature", "missing_rate"]].rename(columns={"missing_rate": "missing_rate_among_train_gaps"})
    selected = correlations[correlations["feature"].isin(values=cfg.SELECTED_IEM_PTA_FEATURES)].merge(
        right=gap_missingness, on="feature", how="left"
    )
    position_of_feature = {feature: position for position, feature in enumerate(cfg.SELECTED_IEM_PTA_FEATURES, start=1)}
    selected["selected_position"] = selected["feature"].map(position_of_feature)
    selected = selected.sort_values(by="selected_position")

    audit.to_csv(path_or_buf=DATASET_AUDIT_PATH, index=False)
    missingness.to_csv(path_or_buf=MISSINGNESS_PATH, index=False)
    correlations.to_csv(path_or_buf=CORRELATION_PATH, index=False)
    feature_sets.to_csv(path_or_buf=FEATURE_SET_PATH, index=False)
    selected.to_csv(path_or_buf=SELECTED_SCREENING_PATH, index=False)
    figure_paths = plot_correlations(correlations=correlations)

    print("\nSaved:")
    for path in [DATASET_AUDIT_PATH, MISSINGNESS_PATH, CORRELATION_PATH, FEATURE_SET_PATH, SELECTED_SCREENING_PATH, *figure_paths]:
        print(f"  {path}")
    print("\nCorrelation with observed SMAP (training years, strongest month-anomaly first):")
    print(correlations[["feature", "raw_spearman", "month_anomaly_spearman", "n_raw_pairs"]].round(decimals=3).to_string(index=False))


if __name__ == "__main__":
    main()
