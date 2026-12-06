#!/usr/bin/env python3
"""
04_validate_full_smap_iem.py

Check the daily complete tables written by 03 before any model uses them.
Nothing is changed; the script only reads files and reports problems.

Checks on every complete table (fast; reads only the 03 outputs)
    A. Structure      one row per lattice pixel, the same pixel keys as the
                      lattice, and the required columns present.
    B. Status         smap_status is "observed" exactly where soil_moisture has
                      a value and "original_NA" everywhere else, and
                      retrieval_qual_flag is blank wherever soil_moisture is.
    C. Value ranges   observed SMAP values lie between 0 and 1 m3/m3, and every
                      <variable>_pta value lies inside the plausible range of
                      its variable (IEM_VALID_RANGES; 02 clips to it).
    D. IEM columns    all 20 <variable>_pta columns are present; the number of
                      pixels with a missing value is recorded per variable.

Checks on a random sample of retrievals (slower; reads the inputs of 03 again)
    E. SMAP values    the detrended SMAP file is matched to the lattice again,
                      independently of 03 (nearest centroid in the complete table's
                      own x and y), and every observed value, its quality flag,
                      and its sm_for_kriging must equal the file. No file pixel
                      inside the lattice may be lost, and no value may appear
                      that is not in the file.
    F. IEM values     the IEM values equal those in the point-to-area table of
                      the same date (from 02).

Coverage
    Every date and pass of the study years must have a complete table: either
    built from its SMAP file, or written by 03 with every pixel missing because
    SMAP delivered no file that day. A date and pass without a complete table
    is a problem (failed when a SMAP file exists, absent otherwise). Runs of 3
    or more consecutive days with no SMAP file for either pass are listed in
    the report, so outages such as the 2022 SMAP safe mode are visible.

Not counted as problems, but reported
    - Dates on which an IEM variable is missing for every pixel (too few
      stations, or kriging failed in 02), per variable.
    - Dates with no SMAP file (they have all-missing tables).
    - The share of observed pixels whose quality flag says "not recommended",
      per pass and calendar month, and the number of observed pixels with no
      flag. Flagged pixels still count as observed in this workflow (see 03).

Assumptions and constraints
    - The lattice of 01 and the IEM tables of 02 are the reference. A problem
      in those is found only where it makes a complete table disagree with them.
    - Checks E and F read N_SAMPLE_RETRIEVALS retrievals (60), not all of them,
      because rereading every SMAP file through Rscript takes hours. The
      sample is drawn with RANDOM_SEED, so a rerun checks the same retrievals.
    - Values are compared after both went through CSV text, so they must be
      identical (VALUE_TOLERANCE is only there for floating-point noise).

Inputs
    03_full_smap_iem_data/<pass>/complete/*.csv                       from 03
    03_full_smap_iem_data/full_smap_iem_build_summary*.csv            from 03
    processed/smap_detrended/<pass>/{csv,rds}/                        SMAP files read by 03 (check E)
    02_iem_point_to_area/iem_pta_smap_lattice_YYYYMMDD.csv            from 02 (check F)
    01_smap_lattice/smap_lattice_iowa.parquet                         from 01

Outputs (04_full_smap_iem_validation/)
    structure_checks.csv        checks A to D, one row per complete table
    sample_value_checks.csv     checks E and F, one row per sampled retrieval
    value_mismatches.csv        every mismatching pixel found by check E (only when there are any)
    retrieval_coverage.csv      expected retrievals and whether each is present
    validation_report.txt       counts of problems; "PASSED" when there are none

    The script ends with exit code 1 when any problem is found, so Slurm marks
    the job as FAILED and the problem cannot go unnoticed.

Run
    python src/code/smap_gap_filling/04_validate_full_smap_iem.py
"""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
from scipy.spatial import cKDTree


# =============================================================================
# Configuration and the reading functions of 03
# =============================================================================

def load_module(file_name: str, module_name: str):
    """Load a script from this folder as a module (its main() is not run)."""
    path = Path(__file__).resolve().with_name(name=file_name)
    spec = importlib.util.spec_from_file_location(name=module_name, location=path)
    module = importlib.util.module_from_spec(spec=spec)
    sys.modules[module_name] = module      # needed by the dataclasses defined in the scripts
    spec.loader.exec_module(module=module)
    return module


cfg = load_module(file_name="00_config.py", module_name="cfg")

# 03 is used only for reading the detrended SMAP files and the dates in file names.
# The matching in check E is written again here, so it checks 03 independently.
full_tables = load_module(file_name="03_full_smap_iem.py", module_name="full_smap_iem")


# =============================================================================
# Settings used only by this script
# =============================================================================

# Retrievals checked against the inputs (checks E and F), drawn at random with
# the project seed from the retrievals that have observed pixels.
N_SAMPLE_RETRIEVALS = 60

# Largest allowed difference between a value in the complete table and the same
# value in its input. Both pass through CSV text, so they should be identical.
VALUE_TOLERANCE = 1e-12

# Range of a valid SMAP soil moisture value, m3/m3. The SMAP extraction outside
# this folder already sets values outside it to NA, so any value found outside
# it here means the inputs changed.
SMAP_VALID_RANGE = (0.0, 1.0)

# Shortest run of consecutive dates without any SMAP file that the report lists.
MIN_ABSENT_RUN_DAYS = 3

OUT_DIR = cfg.FULL_SMAP_IEM_VALIDATION_DIR
QUALITY_FLAG_COLUMN = full_tables.QUALITY_FLAG_COLUMN
REQUIRED_COLUMNS = ["date", "pass", cfg.KEY, "smap_status", cfg.TARGET, QUALITY_FLAG_COLUMN, "x", "y"]
IEM_PTA_COLUMNS = [f"{variable}_pta" for variable in cfg.IEM_PTA_VARIABLES]


# =============================================================================
# Checks A to D on one complete table
# =============================================================================

def check_structure(pass_name: str, date_yyyymmdd: str, lattice_keys: set[str]) -> dict:
    """Structure, status, value-range, and IEM-column checks of one retrieval."""
    complete_path = cfg.get_complete_file_path(pass_name=pass_name, date_yyyymmdd=date_yyyymmdd)

    complete = pd.read_csv(filepath_or_buffer=complete_path, low_memory=False, dtype={cfg.KEY: str})
    keys = complete[cfg.KEY]
    smap_values = pd.to_numeric(arg=complete[cfg.TARGET], errors="coerce")
    has_value = smap_values.notna()
    if QUALITY_FLAG_COLUMN in complete.columns:
        quality_flag = pd.to_numeric(arg=complete[QUALITY_FLAG_COLUMN], errors="coerce")
    else:
        quality_flag = pd.Series(data=np.nan, index=complete.index)
    has_flag = quality_flag.notna()

    row = {
        "date": pd.to_datetime(arg=date_yyyymmdd, format="%Y%m%d").strftime("%Y-%m-%d"),
        "pass": pass_name,
        "n_rows": len(complete),
        "n_observed": int(has_value.sum()),
        "missing_required_columns": ";".join(column for column in REQUIRED_COLUMNS if column not in complete.columns),
        # A. Structure
        "one_row_per_pixel": bool(keys.is_unique and len(complete) == len(lattice_keys)),
        "same_keys_as_lattice": set(keys) == lattice_keys,
        # B. Status, and a flag only where there is a value
        "status_matches_values": bool(
            ((complete["smap_status"] == "observed") == has_value).all()
            and complete["smap_status"].isin(values=["observed", "original_NA"]).all()
        ),
        "flag_without_value": int((has_flag & ~has_value).sum()),
        # Reported, not checked: observed pixels flagged "not recommended" (bit 0
        # set, an odd value) and observed pixels without any flag.
        "n_observed_not_recommended": int((has_value & has_flag & (quality_flag % 2 == 1)).sum()),
        "n_observed_without_flag": int((has_value & ~has_flag).sum()),
    }

    # C. Value ranges
    lowest_smap, highest_smap = SMAP_VALID_RANGE
    row["smap_min"] = float(smap_values.min()) if has_value.any() else np.nan
    row["smap_max"] = float(smap_values.max()) if has_value.any() else np.nan
    row["smap_values_out_of_range"] = int((has_value & ~smap_values.between(left=lowest_smap, right=highest_smap)).sum())

    iem_out_of_range = 0
    for variable in cfg.IEM_PTA_VARIABLES:
        column = f"{variable}_pta"
        if column in complete.columns:
            lowest_valid, highest_valid = cfg.IEM_VALID_RANGES[variable]
            values = pd.to_numeric(arg=complete[column], errors="coerce")
            iem_out_of_range += int((values.notna() & ~values.between(left=lowest_valid, right=highest_valid)).sum())
    row["iem_values_out_of_range"] = iem_out_of_range

    # D. IEM columns
    absent = [column for column in IEM_PTA_COLUMNS if column not in complete.columns]
    row["missing_iem_columns"] = ";".join(absent)
    for column in IEM_PTA_COLUMNS:
        if column in complete.columns:
            row[f"pixels_without_{column}"] = int(pd.to_numeric(arg=complete[column], errors="coerce").isna().sum())

    row["structure_ok"] = bool(
        row["missing_required_columns"] == ""
        and row["one_row_per_pixel"]
        and row["same_keys_as_lattice"]
        and row["status_matches_values"]
        and row["flag_without_value"] == 0
        and row["smap_values_out_of_range"] == 0
        and row["iem_values_out_of_range"] == 0
        and row["missing_iem_columns"] == ""
    )
    return row


# =============================================================================
# Checks E and F on one sampled retrieval
# =============================================================================

def check_values(pass_name: str, date_yyyymmdd: str, smap_path: Path) -> tuple[dict, pd.DataFrame]:
    """Compare a complete table with its two inputs. Returns a summary row and any mismatching pixels."""
    complete = pd.read_csv(
        filepath_or_buffer=cfg.get_complete_file_path(pass_name=pass_name, date_yyyymmdd=date_yyyymmdd),
        low_memory=False,
        dtype={cfg.KEY: str},
    )
    complete[cfg.TARGET] = pd.to_numeric(arg=complete[cfg.TARGET], errors="coerce")
    complete[QUALITY_FLAG_COLUMN] = pd.to_numeric(arg=complete[QUALITY_FLAG_COLUMN], errors="coerce")

    # E. Match the detrended pixels to the complete table's own centroids.
    smap = full_tables.read_detrended_file(path=smap_path).dropna(subset=[cfg.TARGET, "x", "y"])
    smap["sm_for_kriging"] = pd.to_numeric(arg=smap["sm_for_kriging"], errors="coerce")
    complete["sm_for_kriging"] = pd.to_numeric(arg=complete["sm_for_kriging"], errors="coerce")

    if len(smap):
        tree = cKDTree(data=complete[["x", "y"]].to_numpy(dtype=float))
        distances, rows = tree.query(x=smap[["x", "y"]].to_numpy(dtype=float), k=1)
        smap = smap.assign(**{cfg.KEY: complete[cfg.KEY].to_numpy()[rows], "match_distance_m": distances})
        smap = smap[smap["match_distance_m"] <= cfg.SMAP_MATCH_MAX_DISTANCE_M]
        smap = smap.sort_values(by="match_distance_m").drop_duplicates(subset=[cfg.KEY], keep="first")

    compared_columns = {cfg.TARGET: "value", QUALITY_FLAG_COLUMN: "flag", "sm_for_kriging": "kriging_value"}
    expected = smap[[cfg.KEY, *compared_columns]].rename(columns={column: f"input_{name}" for column, name in compared_columns.items()})
    actual = complete.loc[complete[cfg.TARGET].notna(), [cfg.KEY, *compared_columns]].rename(
        columns={column: f"complete_{name}" for column, name in compared_columns.items()}
    )
    joined = expected.merge(right=actual, on=cfg.KEY, how="outer", indicator=True)
    joined["absolute_difference"] = (joined["input_value"] - joined["complete_value"]).abs()
    flags_differ = ~(
        (joined["input_flag"] == joined["complete_flag"])
        | (joined["input_flag"].isna() & joined["complete_flag"].isna())
    )
    kriging_values_differ = ~(
        ((joined["input_kriging_value"] - joined["complete_kriging_value"]).abs() <= VALUE_TOLERANCE)
        | (joined["input_kriging_value"].isna() & joined["complete_kriging_value"].isna())
    )

    mismatches = joined[
        (joined["_merge"] != "both")
        | (joined["absolute_difference"] > VALUE_TOLERANCE)
        | flags_differ
        | kriging_values_differ
    ].copy()
    mismatches["problem"] = np.where(
        mismatches["_merge"] == "left_only",
        "input value missing from complete table",
        np.where(mismatches["_merge"] == "right_only", "complete table value not in input", "values, flags, or sm_for_kriging differ"),
    )
    mismatches.insert(loc=0, column="date", value=date_yyyymmdd)
    mismatches.insert(loc=1, column="pass", value=pass_name)

    # F. IEM values against the point-to-area table of the same date.
    iem = pd.read_csv(filepath_or_buffer=cfg.get_iem_pta_daily_path(date_yyyymmdd=date_yyyymmdd), dtype={cfg.KEY: str})
    shared_columns = [column for column in IEM_PTA_COLUMNS if column in iem.columns and column in complete.columns]
    paired = complete[[cfg.KEY, *shared_columns]].merge(
        right=iem[[cfg.KEY, *shared_columns]], on=cfg.KEY, how="inner", suffixes=("_complete", "_iem")
    )
    iem_missing_mismatches = 0
    largest_iem_difference = 0.0
    for column in shared_columns:
        complete_values = paired[f"{column}_complete"]
        iem_values = paired[f"{column}_iem"]
        iem_missing_mismatches += int((complete_values.isna() != iem_values.isna()).sum())
        both = complete_values.notna() & iem_values.notna()
        if both.any():
            largest_iem_difference = max(largest_iem_difference, float((complete_values[both] - iem_values[both]).abs().max()))

    row = {
        "date": date_yyyymmdd,
        "pass": pass_name,
        "smap_file": smap_path.name,
        "n_input_inside_lattice": len(expected),
        "n_observed_in_complete": len(actual),
        "n_value_mismatches": len(mismatches),
        "largest_value_difference": float(joined["absolute_difference"].max()) if len(joined) else 0.0,
        "largest_iem_difference": largest_iem_difference,
        "iem_missing_mismatches": iem_missing_mismatches,
        "values_ok": len(mismatches) == 0,
        "iem_ok": iem_missing_mismatches == 0 and largest_iem_difference <= VALUE_TOLERANCE,
    }
    return row, mismatches.drop(columns="_merge")


# =============================================================================
# Coverage of the expected retrievals
# =============================================================================

def read_build_summaries() -> pd.DataFrame:
    """All summary files written by 03 (one for all years, or one per year group)."""
    paths = sorted(cfg.FULL_SMAP_IEM_DIR.glob(pattern="full_smap_iem_build_summary*.csv"), key=lambda path: path.stat().st_mtime)
    if not paths:
        return pd.DataFrame(columns=["date", "pass", "status", "file_name"])
    summaries = pd.concat(objs=[pd.read_csv(filepath_or_buffer=path) for path in paths], ignore_index=True)
    # When a retrieval was processed more than once, the most recent run counts.
    return summaries.drop_duplicates(subset=["date", "pass"], keep="last")


def smap_files_by_retrieval() -> dict[tuple[str, str], Path]:
    """Detrended SMAP file (CSV or RDS) of every (YYYYMMDD, pass)."""
    files = {}
    for pass_name in cfg.PASSES:
        for subfolder in ["csv", "rds"]:
            for path in sorted((cfg.SMAP_DETRENDED_DIR / pass_name / subfolder).glob(pattern="*")):
                if path.suffix.lower() in {".csv", ".rds"}:
                    try:
                        key = (full_tables.date_from_filename(path=path).strftime("%Y%m%d"), pass_name)
                    except ValueError:
                        continue
                    files.setdefault(key, path)
    return files


def retrieval_coverage(smap_files: dict[tuple[str, str], Path], summaries: pd.DataFrame) -> pd.DataFrame:
    """Status of every expected date and pass in the study years."""
    status_of = {
        (str(date_text), str(pass_name)): status
        for date_text, pass_name, status in zip(summaries["date"], summaries["pass"], summaries["status"])
    }
    rows = []
    for date in pd.date_range(start=f"{min(cfg.ALL_YEARS)}-01-01", end=f"{max(cfg.ALL_YEARS)}-12-31", freq="D"):
        date_yyyymmdd = date.strftime("%Y%m%d")
        for pass_name in cfg.PASSES:
            has_complete = cfg.get_complete_file_path(pass_name=pass_name, date_yyyymmdd=date_yyyymmdd).is_file()
            has_input = (date_yyyymmdd, pass_name) in smap_files
            if has_complete and has_input:
                coverage = "present"
            elif has_complete:
                coverage = "present, no SMAP file (all pixels missing)"
            elif has_input:
                coverage = "failed (SMAP file exists, no complete table)"
            else:
                coverage = "absent (no SMAP file and no complete table)"
            rows.append(
                {
                    "date": date.strftime("%Y-%m-%d"),
                    "pass": pass_name,
                    "has_smap_file": has_input,
                    "coverage": coverage,
                    "build_status": status_of.get((date.strftime("%Y-%m-%d"), pass_name), ""),
                }
            )
    return pd.DataFrame(data=rows)


def absent_runs(coverage: pd.DataFrame) -> list[str]:
    """Runs of at least MIN_ABSENT_RUN_DAYS consecutive dates with no SMAP file for either pass.

    Returns one text line per run, for example "2022-08-08 to 2022-09-19 (43 days)".
    """
    absent_by_date = (
        coverage.assign(absent=~coverage["has_smap_file"])
        .groupby(by="date")["absent"]
        .all()
        .sort_index()
    )
    absent_dates = pd.to_datetime(arg=absent_by_date.index[absent_by_date.to_numpy()])
    if len(absent_dates) == 0:
        return []

    # A new run starts wherever the gap to the previous absent date is more than one day.
    run_number = (absent_dates.to_series().diff() != pd.Timedelta(days=1)).cumsum()
    lines = []
    for _, run in absent_dates.to_series().groupby(by=run_number.to_numpy()):
        if len(run) >= MIN_ABSENT_RUN_DAYS:
            lines.append(f"{run.iloc[0]:%Y-%m-%d} to {run.iloc[-1]:%Y-%m-%d} ({len(run)} days)")
    return lines


def not_recommended_share(structure: pd.DataFrame) -> list[str]:
    """Share of observed pixels flagged "not recommended", per pass and calendar month.

    Returns report lines, one row per month with the AM and PM shares in percent.
    """
    months = pd.to_datetime(arg=structure["date"]).dt.month
    totals = structure.assign(month=months).groupby(by=["month", "pass"])[["n_observed", "n_observed_not_recommended"]].sum()
    share = (100.0 * totals["n_observed_not_recommended"] / totals["n_observed"].where(cond=totals["n_observed"] > 0)).unstack(level="pass")

    lines = ["  month    " + "".join(f"{pass_name.upper():>8}" for pass_name in share.columns)]
    for month, values in share.iterrows():
        lines.append(f"  {month:>5}    " + "".join(f"{value:>7.1f}%" if np.isfinite(value) else f"{'-':>8}" for value in values))
    return lines


def dates_without_iem_variable(structure: pd.DataFrame) -> pd.Series:
    """Number of dates on which each IEM variable is missing for every pixel.

    The AM and PM tables of a date share the IEM values, so each date counts once.
    """
    counts = {}
    for column in IEM_PTA_COLUMNS:
        missing_column = f"pixels_without_{column}"
        if missing_column in structure.columns:
            all_missing = structure[missing_column] == structure["n_rows"]
            counts[column] = int(structure.loc[all_missing, "date"].nunique())
    return pd.Series(data=counts, name="dates_missing_everywhere", dtype=int)


# =============================================================================
# Main
# =============================================================================

def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    print("04: Validate the complete SMAP + IEM tables")
    print("=" * 78)

    lattice_keys = set(gpd.read_parquet(path=cfg.SMAP_LATTICE_PATH)[cfg.KEY].astype(dtype=str))
    summaries = read_build_summaries()
    smap_files = smap_files_by_retrieval()

    # Coverage
    coverage = retrieval_coverage(smap_files=smap_files, summaries=summaries)
    coverage.to_csv(path_or_buf=OUT_DIR / "retrieval_coverage.csv", index=False)
    present = coverage[coverage["coverage"].str.startswith("present")]
    print(f"Expected retrievals: {len(coverage)}; present: {len(present)}")

    # Checks A to D on every complete table
    structure_rows = []
    for number, (date_text, pass_name) in enumerate(zip(present["date"], present["pass"]), start=1):
        date_yyyymmdd = date_text.replace("-", "")
        structure_rows.append(check_structure(pass_name=pass_name, date_yyyymmdd=date_yyyymmdd, lattice_keys=lattice_keys))
        if number % 500 == 0:
            print(f"  structure checked: {number}/{len(present)}")
    structure = pd.DataFrame(data=structure_rows)
    structure.to_csv(path_or_buf=OUT_DIR / "structure_checks.csv", index=False)

    # Checks E and F on a random sample of retrievals with observed pixels
    candidates = structure[structure["n_observed"] > 0][["date", "pass"]]
    sample = candidates.sample(n=min(N_SAMPLE_RETRIEVALS, len(candidates)), random_state=cfg.RANDOM_SEED).sort_values(by=["date", "pass"])
    value_rows, mismatch_parts = [], []
    for date_text, pass_name in zip(sample["date"], sample["pass"]):
        date_yyyymmdd = date_text.replace("-", "")
        smap_path = smap_files.get((date_yyyymmdd, pass_name))
        if smap_path is None:
            value_rows.append({"date": date_yyyymmdd, "pass": pass_name, "values_ok": False, "iem_ok": False, "smap_file": "not found"})
            continue
        value_row, mismatches = check_values(pass_name=pass_name, date_yyyymmdd=date_yyyymmdd, smap_path=smap_path)
        value_rows.append(value_row)
        if len(mismatches):
            mismatch_parts.append(mismatches)
    values = pd.DataFrame(data=value_rows)
    values.to_csv(path_or_buf=OUT_DIR / "sample_value_checks.csv", index=False)
    if mismatch_parts:
        pd.concat(objs=mismatch_parts, ignore_index=True).to_csv(path_or_buf=OUT_DIR / "value_mismatches.csv", index=False)

    # Report
    problems = {
        "complete tables failing checks A-D": int((~structure["structure_ok"]).sum()),
        "  of which with SMAP values outside 0 to 1": int((structure["smap_values_out_of_range"] > 0).sum()),
        "  of which with a quality flag on a missing pixel": int((structure["flag_without_value"] > 0).sum()),
        "  of which with IEM values outside their plausible range": int((structure["iem_values_out_of_range"] > 0).sum()),
        "dates and passes without a complete table": int(coverage["coverage"].str.startswith(("failed", "absent")).sum()),
        "sampled retrievals failing check E (SMAP values)": int((~values["values_ok"]).sum()) if len(values) else 0,
        "sampled retrievals failing check F (IEM values)": int((~values["iem_ok"]).sum()) if len(values) else 0,
    }
    problem_total = sum(count for label, count in problems.items() if not label.startswith("  "))
    runs = absent_runs(coverage=coverage)
    iem_gaps = dates_without_iem_variable(structure=structure)
    lines = [
        "Validation of the complete SMAP + IEM tables",
        "=" * 78,
        f"Expected retrievals ({min(cfg.ALL_YEARS)}-{max(cfg.ALL_YEARS)}, AM and PM): {len(coverage)}",
        *[f"  {label}: {count}" for label, count in coverage["coverage"].value_counts().items()],
        f"Complete tables checked (A-D): {len(structure)}",
        f"Retrievals checked against inputs (E-F): {len(values)}",
        f"Retrievals with no observed pixel: {int((structure['n_observed'] == 0).sum())}",
        f"Observed SMAP range: {structure['smap_min'].min():.4f} to {structure['smap_max'].max():.4f} m3/m3",
        "",
        "Observed pixels flagged \"not recommended\" by SMAP (still used as observed):",
        f"  {int(structure['n_observed_not_recommended'].sum())} of {int(structure['n_observed'].sum())} observed pixels; "
        f"{int(structure['n_observed_without_flag'].sum())} observed pixels have no flag",
        *not_recommended_share(structure=structure),
        "",
        f"Periods of {MIN_ABSENT_RUN_DAYS} or more days with no SMAP file (AM and PM):",
        *([f"  {line}" for line in runs] or ["  none"]),
        "",
        "Dates on which an IEM variable is missing for every pixel (from 02):",
        *[f"  {column:<16} {count}" for column, count in iem_gaps.items()],
        "",
        "Problems",
        "-" * 78,
        *[f"  {label}: {count}" for label, count in problems.items()],
        "",
        "PASSED" if problem_total == 0 else "FAILED: see structure_checks.csv, sample_value_checks.csv, and retrieval_coverage.csv",
    ]
    report = "\n".join(lines) + "\n"
    cfg.FULL_SMAP_IEM_VALIDATION_REPORT_PATH.write_text(data=report, encoding="utf-8")
    print("\n" + report)

    if problem_total > 0:
        sys.exit(1)


if __name__ == "__main__":
    main()
