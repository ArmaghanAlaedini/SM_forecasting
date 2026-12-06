#!/usr/bin/env python3
"""
16_describe_smap_availability.py

Descriptive analysis of original SMAP SM availability over the fixed
Iowa-buffer study domain.

One retrieval = one date-pass field (AM or PM).

Outputs:
- Retrieval-level missingness
- AM, PM, and combined summaries
- Missingness-category counts
- Monthly and annual summaries
- High-stress retrieval list
- Complete-domain-absence list
- Missing processed date-pass audit
- Longest consecutive stress periods
- Publication-quality PNG and PDF figure

Important:
- Missingness is based on smap_status.
- observed and original_NA refer to the original SMAP data.
- Gap-filled values are not used.
- Missing SM values are not automatically classified as swath gaps.
"""

from __future__ import annotations

import re
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from visualization_common import (
    VISUALIZATION_ROOT,
    cfg,
    save_figure,
)


# ============================================================
# SETTINGS
# ============================================================

INPUT_DIR = Path(cfg.FULL_SMAP_IEM_DIR)

OUTPUT_DIR = (
    VISUALIZATION_ROOT
    / "16_smap_availability"
)

START_DATE = pd.Timestamp("2020-01-01")
END_DATE = pd.Timestamp("2025-12-31")

# Study-defined threshold, not an official SMAP category.
HIGH_STRESS_THRESHOLD = 0.90

TARGET_COLUMN = getattr(
    cfg,
    "TARGET",
    "soil_moisture",
)

DATE_PATTERN = re.compile(
    r"_(\d{8})\.csv$",
    re.IGNORECASE,
)

CATEGORY_ORDER = [
    "No missing",
    ">0 to <25% missing",
    "25 to <50% missing",
    "50 to <75% missing",
    "75 to <90% missing",
    "90 to <100% missing",
    "100% missing",
]


# ============================================================
# READ AND VALIDATE DAILY FILES
# ============================================================

def extract_date(path: Path) -> pd.Timestamp:
    """Extract YYYYMMDD from a daily filename."""

    match = DATE_PATTERN.search(path.name)

    if match is None:
        raise ValueError(
            f"Could not extract a date from {path.name}"
        )

    return pd.to_datetime(
        match.group(1),
        format="%Y%m%d",
    )


def read_one_retrieval(
    path: Path,
    satellite_pass: str,
) -> dict:
    """Count original observed and missing pixels in one file."""

    header = pd.read_csv(
        path,
        nrows=0,
    ).columns.tolist()

    if "smap_status" not in header:
        raise KeyError(
            f"{path.name} does not contain smap_status."
        )

    usecols = ["smap_status"]

    if TARGET_COLUMN in header:
        usecols.append(TARGET_COLUMN)

    data = pd.read_csv(
        path,
        usecols=usecols,
        low_memory=False,
    )

    status = (
        data["smap_status"]
        .astype("string")
        .str.strip()
        .str.lower()
    )

    observed = status.eq("observed")
    missing = status.eq("original_na")
    unclassified = ~(observed | missing)

    if unclassified.any():
        unexpected = sorted(
            status.loc[unclassified]
            .dropna()
            .unique()
            .tolist()
        )

        raise ValueError(
            f"{path.name} contains "
            f"{int(unclassified.sum())} unclassified rows. "
            f"Values: {unexpected}"
        )

    # Verify that the target column agrees with smap_status.
    if TARGET_COLUMN in data.columns:
        sm = pd.to_numeric(
            data[TARGET_COLUMN],
            errors="coerce",
        )

        observed_but_missing = observed & sm.isna()
        missing_but_finite = missing & sm.notna()

        if (
            observed_but_missing.any()
            or missing_but_finite.any()
        ):
            raise ValueError(
                f"Status/value inconsistency in {path.name}: "
                f"{int(observed_but_missing.sum())} observed "
                f"rows have missing SM and "
                f"{int(missing_but_finite.sum())} original_NA "
                "rows have finite SM."
            )

    date = extract_date(path)
    n_cells = len(data)
    n_observed = int(observed.sum())
    n_missing = int(missing.sum())

    return {
        "date": date,
        "year": date.year,
        "month": date.month,
        "month_name": date.strftime("%b"),
        "doy": date.dayofyear,
        "pass": satellite_pass,
        "n_cells": n_cells,
        "n_observed": n_observed,
        "n_missing": n_missing,
        "observed_fraction": n_observed / n_cells,
        "missing_fraction": n_missing / n_cells,
        "source_file": str(path),
    }


def collect_retrievals() -> pd.DataFrame:
    """Read all AM and PM complete files."""

    records = []

    for satellite_pass in ["AM", "PM"]:
        pass_lower = satellite_pass.lower()

        pass_dir = (
            INPUT_DIR
            / pass_lower
            / "complete"
        )

        if not pass_dir.exists():
            raise FileNotFoundError(
                f"Input directory not found: {pass_dir}"
            )

        pattern = (
            f"smap_iem_{pass_lower}_complete_*.csv"
        )

        files = sorted(
            pass_dir.glob(pattern)
        )

        print(
            f"Found {len(files):,} "
            f"{satellite_pass} files."
        )

        for number, path in enumerate(
            files,
            start=1,
        ):
            date = extract_date(path)

            if not (
                START_DATE
                <= date
                <= END_DATE
            ):
                continue

            records.append(
                read_one_retrieval(
                    path,
                    satellite_pass,
                )
            )

            if number % 100 == 0:
                print(
                    f"  Processed {number:,}/"
                    f"{len(files):,} "
                    f"{satellite_pass} files"
                )

    retrievals = pd.DataFrame(records)

    if retrievals.empty:
        raise RuntimeError(
            "No retrieval files were found."
        )

    duplicate = retrievals.duplicated(
        ["date", "pass"],
        keep=False,
    )

    if duplicate.any():
        raise ValueError(
            "Duplicate date-pass retrievals found:\n"
            + retrievals.loc[
                duplicate,
                ["date", "pass", "source_file"],
            ].to_string(index=False)
        )

    domain_sizes = sorted(
        retrievals["n_cells"].unique()
    )

    if len(domain_sizes) != 1:
        raise ValueError(
            "Domain size is inconsistent across files. "
            f"Sizes found: {domain_sizes}"
        )

    print(
        f"Fixed study-domain size: "
        f"{domain_sizes[0]:,} cells"
    )

    return retrievals.sort_values(
        ["date", "pass"]
    ).reset_index(drop=True)


# ============================================================
# CLASSIFICATION
# ============================================================

def classify_missingness(
    fraction: pd.Series,
) -> pd.Series:
    """Assign one missingness category per retrieval."""

    conditions = [
        fraction.eq(0),
        fraction.gt(0) & fraction.lt(0.25),
        fraction.ge(0.25) & fraction.lt(0.50),
        fraction.ge(0.50) & fraction.lt(0.75),
        fraction.ge(0.75) & fraction.lt(0.90),
        fraction.ge(0.90) & fraction.lt(1.00),
        fraction.eq(1.00),
    ]

    values = np.select(
        conditions,
        CATEGORY_ORDER,
        default="Invalid",
    )

    return pd.Series(
        pd.Categorical(
            values,
            categories=CATEGORY_ORDER,
            ordered=True,
        ),
        index=fraction.index,
    )


# ============================================================
# EXPECTED-FILE AUDIT
# ============================================================

def create_archive_audit(
    retrievals: pd.DataFrame,
) -> pd.DataFrame:
    """Compare available files with expected AM and PM records."""

    dates = pd.date_range(
        START_DATE,
        END_DATE,
        freq="D",
    )

    expected = pd.MultiIndex.from_product(
        [dates, ["AM", "PM"]],
        names=["date", "pass"],
    ).to_frame(index=False)

    audit = expected.merge(
        retrievals[
            ["date", "pass", "source_file"]
        ],
        on=["date", "pass"],
        how="left",
        validate="one_to_one",
    )

    audit["file_available"] = (
        audit["source_file"].notna()
    )

    audit["year"] = audit["date"].dt.year
    audit["month"] = audit["date"].dt.month

    return audit.sort_values(
        ["date", "pass"]
    ).reset_index(drop=True)


# ============================================================
# SUMMARY STATISTICS
# ============================================================

def summarize_subset(
    data: pd.DataFrame,
    label: str,
    n_expected: int,
) -> dict:
    """Calculate one summary row."""

    fraction = data["missing_fraction"]
    n_available = len(data)

    def result(condition: pd.Series) -> tuple[int, float]:
        count = int(condition.sum())

        percentage = (
            100 * count / n_available
            if n_available
            else np.nan
        )

        return count, percentage

    ge50_n, ge50_pct = result(
        fraction >= 0.50
    )

    ge75_n, ge75_pct = result(
        fraction >= 0.75
    )

    ge90_n, ge90_pct = result(
        fraction >= 0.90
    )

    near_complete_n, near_complete_pct = result(
        (fraction >= 0.90)
        & (fraction < 1.00)
    )

    complete_n, complete_pct = result(
        fraction == 1.00
    )

    no_missing_n, no_missing_pct = result(
        fraction == 0
    )

    return {
        "pass": label,
        "n_expected_retrievals": n_expected,
        "n_available_files": n_available,
        "n_absent_processed_files": (
            n_expected - n_available
        ),
        "available_file_pct": (
            100 * n_available / n_expected
        ),
        "mean_missing_pct": (
            100 * fraction.mean()
        ),
        "median_missing_pct": (
            100 * fraction.median()
        ),
        "q25_missing_pct": (
            100 * fraction.quantile(0.25)
        ),
        "q75_missing_pct": (
            100 * fraction.quantile(0.75)
        ),
        "n_ge_50_pct_missing": ge50_n,
        "pct_ge_50_of_available": ge50_pct,
        "n_ge_75_pct_missing": ge75_n,
        "pct_ge_75_of_available": ge75_pct,
        "n_ge_90_pct_missing": ge90_n,
        "pct_ge_90_of_available": ge90_pct,
        "n_90_to_lt_100_pct_missing": (
            near_complete_n
        ),
        "pct_90_to_lt_100_of_available": (
            near_complete_pct
        ),
        "n_100_pct_missing": complete_n,
        "pct_100_of_available": complete_pct,
        "n_no_missing": no_missing_n,
        "pct_no_missing_of_available": (
            no_missing_pct
        ),
    }


def create_overall_summary(
    retrievals: pd.DataFrame,
    archive_audit: pd.DataFrame,
) -> pd.DataFrame:
    """Create separate AM, PM, and combined summaries."""

    rows = []

    for satellite_pass in ["AM", "PM"]:
        subset = retrievals.loc[
            retrievals["pass"] == satellite_pass
        ]

        expected = int(
            (
                archive_audit["pass"]
                == satellite_pass
            ).sum()
        )

        rows.append(
            summarize_subset(
                subset,
                satellite_pass,
                expected,
            )
        )

    rows.append(
        summarize_subset(
            retrievals,
            "Combined",
            len(archive_audit),
        )
    )

    return pd.DataFrame(rows)


def create_category_summary(
    retrievals: pd.DataFrame,
) -> pd.DataFrame:
    """Count missingness categories by pass."""

    rows = []

    for label, subset in [
        (
            "AM",
            retrievals.loc[
                retrievals["pass"] == "AM"
            ],
        ),
        (
            "PM",
            retrievals.loc[
                retrievals["pass"] == "PM"
            ],
        ),
        ("Combined", retrievals),
    ]:
        counts = (
            subset["missingness_category"]
            .value_counts(sort=False)
            .reindex(
                CATEGORY_ORDER,
                fill_value=0,
            )
        )

        for category in CATEGORY_ORDER:
            count = int(counts.loc[category])

            rows.append(
                {
                    "pass": label,
                    "missingness_category": category,
                    "n_retrievals": count,
                    "percent_of_available": (
                        100 * count / len(subset)
                    ),
                }
            )

    return pd.DataFrame(rows)


def create_monthly_summary(
    retrievals: pd.DataFrame,
) -> pd.DataFrame:
    """Calculate monthly statistics by pass."""

    monthly = (
        retrievals
        .groupby(
            ["pass", "month"],
            as_index=False,
        )
        .agg(
            n_available_files=(
                "missing_fraction",
                "size",
            ),
            mean_missing_fraction=(
                "missing_fraction",
                "mean",
            ),
            median_missing_fraction=(
                "missing_fraction",
                "median",
            ),
            n_high_stress=(
                "high_stress",
                "sum",
            ),
            n_complete_absence=(
                "complete_domain_absence",
                "sum",
            ),
        )
    )

    monthly["mean_missing_pct"] = (
        100
        * monthly["mean_missing_fraction"]
    )

    monthly["median_missing_pct"] = (
        100
        * monthly["median_missing_fraction"]
    )

    monthly["pct_high_stress"] = (
        100
        * monthly["n_high_stress"]
        / monthly["n_available_files"]
    )

    monthly["pct_complete_absence"] = (
        100
        * monthly["n_complete_absence"]
        / monthly["n_available_files"]
    )

    monthly["month_name"] = pd.to_datetime(
        monthly["month"],
        format="%m",
    ).dt.strftime("%b")

    return monthly


def create_annual_summary(
    retrievals: pd.DataFrame,
) -> pd.DataFrame:
    """Calculate annual statistics by pass."""

    annual = (
        retrievals
        .groupby(
            ["year", "pass"],
            as_index=False,
        )
        .agg(
            n_available_files=(
                "missing_fraction",
                "size",
            ),
            mean_missing_fraction=(
                "missing_fraction",
                "mean",
            ),
            median_missing_fraction=(
                "missing_fraction",
                "median",
            ),
            n_high_stress=(
                "high_stress",
                "sum",
            ),
            n_complete_absence=(
                "complete_domain_absence",
                "sum",
            ),
        )
    )

    annual["mean_missing_pct"] = (
        100
        * annual["mean_missing_fraction"]
    )

    annual["median_missing_pct"] = (
        100
        * annual["median_missing_fraction"]
    )

    annual["pct_high_stress"] = (
        100
        * annual["n_high_stress"]
        / annual["n_available_files"]
    )

    annual["pct_complete_absence"] = (
        100
        * annual["n_complete_absence"]
        / annual["n_available_files"]
    )

    return annual


# ============================================================
# CONSECUTIVE PERIODS
# ============================================================

def longest_streak(
    retrievals: pd.DataFrame,
    satellite_pass: str,
    condition_column: str,
    condition_label: str,
) -> dict:
    """Find the longest consecutive calendar-day run."""

    subset = (
        retrievals.loc[
            retrievals["pass"] == satellite_pass
        ]
        .sort_values("date")
    )

    best: list[pd.Timestamp] = []
    current: list[pd.Timestamp] = []
    previous_date = None

    for row in subset.itertuples(index=False):
        date = row.date
        condition = bool(
            getattr(row, condition_column)
        )

        if not condition:
            current = []
            previous_date = date
            continue

        consecutive = (
            previous_date is not None
            and date - previous_date
            == pd.Timedelta(days=1)
        )

        if consecutive and current:
            current.append(date)
        else:
            current = [date]

        if len(current) > len(best):
            best = current.copy()

        previous_date = date

    return {
        "pass": satellite_pass,
        "condition": condition_label,
        "n_consecutive_days": len(best),
        "start_date": (
            best[0] if best else pd.NaT
        ),
        "end_date": (
            best[-1] if best else pd.NaT
        ),
    }


def create_streak_summary(
    retrievals: pd.DataFrame,
) -> pd.DataFrame:
    """Summarize high-stress and complete-absence runs."""

    rows = []

    for satellite_pass in ["AM", "PM"]:
        rows.append(
            longest_streak(
                retrievals,
                satellite_pass,
                "high_stress",
                "At least 90% missing",
            )
        )

        rows.append(
            longest_streak(
                retrievals,
                satellite_pass,
                "complete_domain_absence",
                "100% missing",
            )
        )

    return pd.DataFrame(rows)


# ============================================================
# VISUALIZATION
# ============================================================

def create_descriptive_figure(
    monthly: pd.DataFrame,
    categories: pd.DataFrame,
) -> None:
    """Create manuscript-ready availability visualization."""

    fig, axes = plt.subplots(
        1,
        2,
        figsize=(13.5, 5.3),
        constrained_layout=True,
    )

    pass_colors = {
        "AM": plt.cm.viridis(0.25),
        "PM": plt.cm.viridis(0.75),
    }

    # --------------------------------------------------------
    # Panel A: monthly missingness
    # --------------------------------------------------------

    ax = axes[0]

    for satellite_pass in ["AM", "PM"]:
        subset = monthly.loc[
            monthly["pass"] == satellite_pass
        ].sort_values("month")

        ax.plot(
            subset["month"],
            subset["mean_missing_pct"],
            color=pass_colors[satellite_pass],
            marker="o",
            markersize=5,
            linewidth=2.2,
            label=satellite_pass,
        )

    ax.axhline(
        90,
        color="0.4",
        linestyle="--",
        linewidth=1.2,
        label="High-stress threshold",
    )

    ax.set_xticks(range(1, 13))
    ax.set_xticklabels(
        [
            "Jan", "Feb", "Mar", "Apr",
            "May", "Jun", "Jul", "Aug",
            "Sep", "Oct", "Nov", "Dec",
        ]
    )

    ax.set_ylim(0, 105)
    ax.set_xlabel("Month")
    ax.set_ylabel("Mean domain missingness (%)")
    ax.set_title(
        "(a) Monthly original SMAP SM missingness"
    )
    ax.grid(alpha=0.25)
    ax.legend(frameon=False)

    # --------------------------------------------------------
    # Panel B: category composition
    # --------------------------------------------------------

    ax = axes[1]

    pass_labels = ["AM", "PM"]
    x = np.arange(len(pass_labels))
    bottom = np.zeros(len(pass_labels))

    category_colors = plt.cm.viridis(
        np.linspace(
            0.05,
            0.95,
            len(CATEGORY_ORDER),
        )
    )

    for category, color in zip(
        CATEGORY_ORDER,
        category_colors,
    ):
        values = []

        for satellite_pass in pass_labels:
            selected = categories.loc[
                (
                    categories["pass"]
                    == satellite_pass
                )
                & (
                    categories[
                        "missingness_category"
                    ]
                    == category
                ),
                "percent_of_available",
            ]

            values.append(
                float(selected.iloc[0])
                if not selected.empty
                else 0.0
            )

        values = np.asarray(values)

        ax.bar(
            x,
            values,
            bottom=bottom,
            width=0.65,
            color=color,
            label=category,
        )

        bottom += values

    ax.set_xticks(x)
    ax.set_xticklabels(pass_labels)
    ax.set_ylim(0, 100)
    ax.set_ylabel(
        "Available retrievals (%)"
    )
    ax.set_title(
        "(b) Retrieval missingness categories"
    )

    ax.legend(
        frameon=False,
        fontsize=8,
        loc="upper left",
        bbox_to_anchor=(1.01, 1),
    )

    save_figure(
        fig,
        OUTPUT_DIR
        / "smap_availability_descriptive_figure",
        save_png=True,
        save_pdf=True,
        dpi=400,
    )


# ============================================================
# MAIN
# ============================================================

def main() -> None:
    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    retrievals = collect_retrievals()

    retrievals["missing_pct"] = (
        100
        * retrievals["missing_fraction"]
    )

    retrievals["observed_pct"] = (
        100
        * retrievals["observed_fraction"]
    )

    retrievals["missingness_category"] = (
        classify_missingness(
            retrievals["missing_fraction"]
        )
    )

    retrievals["high_stress"] = (
        retrievals["missing_fraction"]
        >= HIGH_STRESS_THRESHOLD
    )

    retrievals["complete_domain_absence"] = (
        retrievals["missing_fraction"]
        == 1.0
    )

    archive_audit = create_archive_audit(
        retrievals
    )

    summary = create_overall_summary(
        retrievals,
        archive_audit,
    )

    categories = create_category_summary(
        retrievals
    )

    monthly = create_monthly_summary(
        retrievals
    )

    annual = create_annual_summary(
        retrievals
    )

    streaks = create_streak_summary(
        retrievals
    )

    high_stress = retrievals.loc[
        retrievals["high_stress"]
    ].copy()

    complete_absence = retrievals.loc[
        retrievals["complete_domain_absence"]
    ].copy()

    absent_files = archive_audit.loc[
        ~archive_audit["file_available"]
    ].copy()

    # --------------------------------------------------------
    # Save CSV outputs
    # --------------------------------------------------------

    retrievals.to_csv(
        OUTPUT_DIR
        / "retrieval_missingness_by_date_pass.csv",
        index=False,
    )

    summary.to_csv(
        OUTPUT_DIR
        / "retrieval_missingness_summary.csv",
        index=False,
    )

    categories.to_csv(
        OUTPUT_DIR
        / "retrieval_missingness_categories.csv",
        index=False,
    )

    monthly.to_csv(
        OUTPUT_DIR
        / "retrieval_missingness_monthly.csv",
        index=False,
    )

    annual.to_csv(
        OUTPUT_DIR
        / "retrieval_missingness_annual.csv",
        index=False,
    )

    high_stress.to_csv(
        OUTPUT_DIR
        / "high_stress_retrievals.csv",
        index=False,
    )

    complete_absence.to_csv(
        OUTPUT_DIR
        / "complete_domain_absence_retrievals.csv",
        index=False,
    )

    archive_audit.to_csv(
        OUTPUT_DIR
        / "expected_date_pass_audit.csv",
        index=False,
    )

    absent_files.to_csv(
        OUTPUT_DIR
        / "absent_processed_date_pass_files.csv",
        index=False,
    )

    streaks.to_csv(
        OUTPUT_DIR
        / "longest_missingness_streaks.csv",
        index=False,
    )

    create_descriptive_figure(
        monthly,
        categories,
    )

    # --------------------------------------------------------
    # Terminal summary
    # --------------------------------------------------------

    print("\nRetrieval-level summary")
    print(
        summary.round(2).to_string(
            index=False
        )
    )

    print("\nLongest missingness periods")
    print(
        streaks.to_string(index=False)
    )

    print("\nArchive audit")
    print(
        f"Expected date-pass records: "
        f"{len(archive_audit):,}"
    )
    print(
        f"Available processed files: "
        f"{int(archive_audit['file_available'].sum()):,}"
    )
    print(
        f"Absent processed files: "
        f"{len(absent_files):,}"
    )

    print(
        f"\nAll results saved in:\n"
        f"{OUTPUT_DIR}"
    )


if __name__ == "__main__":
    main()
    