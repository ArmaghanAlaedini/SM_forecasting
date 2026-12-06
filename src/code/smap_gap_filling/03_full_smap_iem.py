#!/usr/bin/env python3
"""
03_full_smap_iem.py

Build one complete table per retrieval (one date and one pass) that holds every
lattice pixel, its observed SMAP soil moisture (or NA), its detrending columns,
and its daily IEM point-to-area predictors.

Why
    The detrended SMAP file of a retrieval holds only the pixels SMAP reported.
    Every later step needs all lattice pixels on every date, with observed and
    missing pixels side by side and the IEM predictors attached. This script
    does not krige anything: the IEM predictors were kriged to the pixels by 02,
    and here they are joined to the SMAP values of the same date.

What the script does
    For every AM and PM detrended file
    1. Reads the reported pixels (from CSV when a CSV folder exists, otherwise
       from RDS through Rscript, because pyreadr cannot read these sf objects).
    2. Matches each reported pixel to the nearest lattice centroid using the
       projected EASE-Grid 2.0 coordinates x and y of the file. A match is
       accepted only within SMAP_MATCH_MAX_DISTANCE_M (55% of a cell width);
       pixels farther away lie outside the Iowa lattice and are dropped. If two
       reported pixels match the same lattice pixel, the closer one is kept.
    3. Starts from all lattice pixels and left-joins the IEM point-to-area table
       of the same date (from 02) and the matched SMAP columns. Lattice pixels
       with no matched SMAP value keep soil_moisture = NA.
    4. Labels every pixel smap_status = "observed" or "original_NA" and writes
       the complete table.
    For every date and pass of the study years without a SMAP file
    5. Writes a complete table in which every pixel is "original_NA" and
       source_file is "none", with the IEM predictors of that date. These are
       the days SMAP did not deliver at all (48 dates in 2020-2025, mostly the
       SMAP safe mode of 2022-08-07 to 2022-09-19). The gated stacking decides
       how to fill them, as for any other field with no observed pixel.

    A retrieval that fails (for example, its IEM table is missing) gets no
    table and is listed as "failed" in the summary.

Columns of a complete table, in order
    date, pass, smap_pixel_key, smap_status, soil_moisture,
    retrieval_qual_flag, source_file, lon, lat, x, y,
    IEM columns (<variable>_pta, <variable>_pta_var, <variable>_n_samples),
    trend columns (trend_hat, resid, sm_for_kriging, trend_removed, p_trend,
    r2_trend, trend_ind), nearest_lattice_distance_m.
    source_file is the raw SMAP file of the retrieval, on every row, or "none".
    nearest_lattice_distance_m is the distance from the reported pixel center
    to the matched lattice centroid (NA for missing pixels).
    Fixed pixel attributes (cell outline, cell area, raw array position) are
    not repeated in every table; they are in the lattice file of 01 and can be
    joined on smap_pixel_key.

retrieval_qual_flag
    The SMAP quality flag of the soil moisture value, copied unchanged from the
    raw file by src/code/smap/01_smap_nc4_extract.r. It is a set of bits, and a
    bit set to 1 means the condition did not hold:
        bit 0 (value 1)   not recommended quality: the retrieval was made, but a
                          surface condition (for example dense vegetation, open
                          water, or radio interference) was in the range where
                          its accuracy is uncertain
        bit 1 (value 2)   retrieval skipped
        bit 2 (value 4)   retrieval not successful
        bit 3 (value 8)   freeze/thaw retrieval not successful
    For an observed pixel the value is usually 0 (recommended quality), 1 (not
    recommended), 8, or 9 (the same two with the freeze/thaw bit). Recommended
    quality means an even value: retrieval_qual_flag % 2 == 0. It is NA where
    soil_moisture is NA.
    Every script of this workflow treats a pixel with a soil moisture value as
    observed, whatever this flag says: flagged pixels are used as training
    rows, as artificial-gap targets, and as source pixels for the interpolation
    methods. The column is carried so results can also be reported for
    recommended-quality pixels only.

Trend columns
    Written by src/code/smap/03_detrend_check.r for the observed pixels of each
    retrieval and kept for the kriging steps:
        trend_hat        value of the retrieval's coordinate trend at the pixel
        resid            soil_moisture - trend_hat
        sm_for_kriging   resid when the trend was kept, soil_moisture otherwise
        trend_removed    TRUE when the trend was kept (trend_ind is the same as 0/1)
        p_trend          p-value of the trend against the mean (one per retrieval)
        r2_trend         R-squared of the trend (one per retrieval)
    They are NA for missing pixels. pixel_id of the detrended file (its row
    number) is not copied, because it means nothing after matching.
    Constraint: the trend was fitted to every observed pixel of the retrieval.
    That is right for filling the original gaps, where every observed pixel is
    a source. When observed pixels are hidden as artificial gaps (07 onward),
    the trend has to be fitted again from the remaining source pixels, because
    the stored one has seen the hidden values; 09 does that. These columns are
    not ML predictors.

Assumptions and constraints
    - The SMAP values come from src/code/smap/01_smap_nc4_extract.r, which
      copies soil_moisture (AM) and soil_moisture_pm (PM) and their quality
      flags from the raw SPL3SMP_E files, turns fill values into NA, sets values
      outside 0 to 1 m3/m3 to NA, and keeps only the pixels with a value.
      "Observed" therefore means "SMAP reported a value".
    - The x and y of the detrended files are EASE-Grid 2.0 meters (EPSG:6933),
      the coordinates of the lattice.
    - One detrended file per date and pass is expected, with the date written
      as YYYYMMDD in its name.
    - The IEM predictors of a date are the same for the AM and the PM table of
      that date (see 02).

Inputs
    processed/smap_detrended/<pass>/rds/*.rds  (or <pass>/csv/*.csv)  from the R scripts above
    02_iem_point_to_area/iem_pta_smap_lattice_YYYYMMDD.csv             from 02
    01_smap_lattice/smap_lattice_iowa.parquet                          from 01

Outputs (03_full_smap_iem_data/)
    <pass>/complete/smap_iem_<pass>_complete_YYYYMMDD.csv   one per date and pass
    full_smap_iem_build_summary.csv                          one row per retrieval (read by 04)

    The observed and missing pixels are not written to separate files; select
    them from the complete table with smap_status.

Run
    python src/code/smap_gap_filling/03_full_smap_iem.py
    python src/code/smap_gap_filling/03_full_smap_iem.py --years 2020        (one year, as a Slurm array task)
    SMAP_MAX_FILES=5 python src/code/smap_gap_filling/03_full_smap_iem.py   (quick test; skips step 5)

    With --years, only those years are processed and the summary is written as
    full_smap_iem_build_summary_<years>.csv; 04 reads every summary file.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import re
import subprocess
import tempfile
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
from scipy.spatial import cKDTree


# =============================================================================
# Configuration
# =============================================================================

def load_config():
    """Load 00_config.py from this folder.

    A file name that starts with a number cannot be imported with a normal
    import statement, so the file is loaded from its path instead.
    """
    config_path = Path(__file__).resolve().with_name(name="00_config.py")
    spec = importlib.util.spec_from_file_location(name="cfg", location=config_path)
    cfg = importlib.util.module_from_spec(spec=spec)
    spec.loader.exec_module(module=cfg)
    return cfg


cfg = load_config()


# =============================================================================
# Settings used only by this script
# =============================================================================

# Lattice columns copied into every complete table.
LATTICE_COLUMNS = ["smap_pixel_key", "lon", "lat", "x", "y"]

# Quality flag written by the R extraction (see the header for its values).
QUALITY_FLAG_COLUMN = "retrieval_qual_flag"

# Trend columns written by 03_detrend_check.r (see the header).
TREND_COLUMNS = ["trend_hat", "resid", "sm_for_kriging", "trend_removed", "p_trend", "r2_trend", "trend_ind"]

# Columns every detrended file must have. A file written before the quality flag
# was added to the R extraction stops the script with a message to rerun R.
SMAP_REQUIRED_COLUMNS = [cfg.TARGET, QUALITY_FLAG_COLUMN, "x", "y", *TREND_COLUMNS]

# Pixel columns copied from the detrended file into the complete table.
SMAP_COLUMNS_COPIED = [cfg.TARGET, QUALITY_FLAG_COLUMN, *TREND_COLUMNS]

# source_file of a table written for a date without a SMAP file.
NO_SMAP_FILE = "none"

# Columns placed first in every complete table, in this order. The IEM columns
# follow, then the trend columns and nearest_lattice_distance_m.
FIRST_COLUMNS = [
    "date",
    "pass",
    "smap_pixel_key",
    "smap_status",
    cfg.TARGET,
    QUALITY_FLAG_COLUMN,
    "source_file",
    "lon",
    "lat",
    "x",
    "y",
]

# Suffixes of the IEM point-to-area columns produced by 02.
IEM_PTA_SUFFIXES = ("_pta", "_pta_var", "_n_samples")


# =============================================================================
# Small helpers
# =============================================================================

def date_from_filename(path: Path) -> pd.Timestamp:
    """Read the YYYYMMDD date written in a file name."""
    match = re.search(pattern=r"(20\d{6})", string=path.name)
    if match is None:
        raise ValueError(f"No YYYYMMDD date in the file name {path.name}")
    return pd.to_datetime(arg=match.group(1), format="%Y%m%d")


def date_text_or_blank(path: Path) -> str:
    """Date of a file as YYYY-MM-DD, or an empty string when the name has no date."""
    try:
        return date_from_filename(path=path).strftime("%Y-%m-%d")
    except ValueError:
        return ""


def list_detrended_files(pass_name: str, years: list[int] | None) -> list[Path]:
    """List the detrended SMAP files of one pass, optionally for some years only.

    CSV files are used when the CSV folder has any; otherwise the RDS files are
    used. SMAP_MAX_FILES limits the number of files for quick tests.
    """
    csv_files = sorted((cfg.SMAP_DETRENDED_DIR / pass_name / "csv").glob(pattern="*.csv"))
    rds_files = sorted((cfg.SMAP_DETRENDED_DIR / pass_name / "rds").glob(pattern="*.rds"))
    files = csv_files if csv_files else rds_files

    if years is not None:
        files = [path for path in files if date_from_filename(path=path).year in years]

    if cfg.MAX_FILES is not None:
        files = files[: cfg.MAX_FILES]

    if not files:
        raise FileNotFoundError(f"No detrended SMAP files for {pass_name} under {cfg.SMAP_DETRENDED_DIR}")

    return files


# =============================================================================
# Reading one detrended SMAP file
# =============================================================================

# R code that reads an RDS file (an sf data frame) and writes it as CSV.
# List columns, such as the sf geometry, are written as text joined by ";".
# Rscript runs with --vanilla, so the project's .Rprofile (renv) is not loaded
# and only base R is needed.
R_EXPORT_CODE = """
x <- readRDS({rds_path})
if (!is.data.frame(x)) stop("The RDS object is not a data frame")
x <- as.data.frame(x)
flatten_one <- function(value) {{
  if (length(value) == 0) return(NA_character_)
  paste(as.character(unlist(value)), collapse = ";")
}}
for (column in names(x)) {{
  if (is.list(x[[column]])) x[[column]] <- vapply(x[[column]], flatten_one, character(1))
}}
write.csv(x, {csv_path}, row.names = FALSE, na = "")
"""


def read_rds_with_rscript(rds_path: Path) -> pd.DataFrame:
    """Read one RDS file by asking R to write it as a temporary CSV."""
    with tempfile.TemporaryDirectory() as temporary_folder:
        csv_path = Path(temporary_folder) / "rds_export.csv"
        r_code = R_EXPORT_CODE.format(rds_path=json.dumps(obj=str(rds_path)), csv_path=json.dumps(obj=str(csv_path)))

        result = subprocess.run(
            args=["Rscript", "--vanilla", "-e", r_code],
            capture_output=True,
            text=True,
        )
        if result.returncode != 0:
            raise RuntimeError(f"Rscript could not read {rds_path}\n{result.stderr}")

        return pd.read_csv(filepath_or_buffer=csv_path)


def read_detrended_file(path: Path) -> pd.DataFrame:
    """Read one detrended SMAP file (CSV or RDS) and check its columns."""
    if path.suffix.lower() == ".csv":
        smap = pd.read_csv(filepath_or_buffer=path)
    elif path.suffix.lower() == ".rds":
        smap = read_rds_with_rscript(rds_path=path)
    else:
        raise ValueError(f"Unsupported file type: {path}")

    missing_columns = [column for column in SMAP_REQUIRED_COLUMNS if column not in smap.columns]
    if missing_columns:
        raise ValueError(
            f"{path.name} has no column(s) {missing_columns}. Rerun src/code/smap/02_run_extract_parallel.r "
            "and src/code/smap/03_detrend_check.r."
        )

    for column in [cfg.TARGET, QUALITY_FLAG_COLUMN, "x", "y"]:
        smap[column] = pd.to_numeric(arg=smap[column], errors="coerce")

    return smap


def raw_file_name(smap: pd.DataFrame, path: Path) -> str:
    """Raw SMAP file of a retrieval: the source_file column, or the detrended file name."""
    if "source_file" in smap.columns and smap["source_file"].notna().any():
        return str(smap["source_file"].dropna().iloc[0])
    return path.name


# =============================================================================
# Lattice
# =============================================================================

def load_lattice() -> pd.DataFrame:
    """Load the pixel keys and coordinates of the lattice from 01."""
    if not cfg.SMAP_LATTICE_PATH.is_file():
        raise FileNotFoundError(f"SMAP lattice not found (run 01 first):\n{cfg.SMAP_LATTICE_PATH}")

    lattice_cells = gpd.read_parquet(path=cfg.SMAP_LATTICE_PATH)
    lattice = pd.DataFrame(data=lattice_cells[LATTICE_COLUMNS]).drop_duplicates(subset=["smap_pixel_key"])
    lattice["x"] = pd.to_numeric(arg=lattice["x"], errors="coerce")
    lattice["y"] = pd.to_numeric(arg=lattice["y"], errors="coerce")

    if lattice[["x", "y"]].isna().any().any():
        raise ValueError("The lattice has missing x or y coordinates.")

    return lattice.reset_index(drop=True)


# =============================================================================
# Matching observed SMAP pixels to the lattice
# =============================================================================

def match_observed_pixels(
    smap: pd.DataFrame,
    file_name: str,
    lattice: pd.DataFrame,
    lattice_tree: cKDTree,
) -> tuple[pd.DataFrame, dict]:
    """Attach a lattice pixel key to every observed SMAP pixel of one retrieval.

    Returns one row per matched lattice pixel with the copied SMAP columns and
    nearest_lattice_distance_m, plus a dictionary for the build summary.
    """
    output_columns = ["smap_pixel_key", *SMAP_COLUMNS_COPIED, "nearest_lattice_distance_m"]
    observed = smap.dropna(subset=[cfg.TARGET, "x", "y"]).copy()

    info = {
        "file_name": file_name,
        "raw_rows": len(smap),
        "valid_observed_rows": len(observed),
        "matched_rows": 0,
        "unmatched_rows": 0,
        "max_distance_all_observed_m": np.nan,
        "max_distance_matched_m": np.nan,
        "mean_distance_matched_m": np.nan,
        "note": "",
    }

    if observed.empty:
        info["note"] = "No observed pixels; every lattice pixel is original_NA."
        return pd.DataFrame(columns=output_columns), info

    distances, nearest_rows = lattice_tree.query(x=observed[["x", "y"]].to_numpy(), k=1)
    observed["nearest_lattice_distance_m"] = distances
    observed["smap_pixel_key"] = lattice["smap_pixel_key"].to_numpy()[nearest_rows]

    matched = observed[observed["nearest_lattice_distance_m"] <= cfg.SMAP_MATCH_MAX_DISTANCE_M]
    n_unmatched = len(observed) - len(matched)

    # When two observed pixels fall on the same lattice pixel, keep the closer one.
    matched = (
        matched.sort_values(by="nearest_lattice_distance_m")
        .drop_duplicates(subset=["smap_pixel_key"], keep="first")
        .reset_index(drop=True)
    )

    info.update(
        {
            "matched_rows": len(matched),
            "unmatched_rows": n_unmatched,
            "max_distance_all_observed_m": float(observed["nearest_lattice_distance_m"].max()),
            "max_distance_matched_m": float(matched["nearest_lattice_distance_m"].max()) if len(matched) else np.nan,
            "mean_distance_matched_m": float(matched["nearest_lattice_distance_m"].mean()) if len(matched) else np.nan,
            "note": f"Dropped {n_unmatched} observed pixels outside the lattice.",
        }
    )

    return matched[output_columns], info


# =============================================================================
# IEM point-to-area table of one date
# =============================================================================

def load_iem_pta(date_yyyymmdd: str) -> pd.DataFrame:
    """Load the IEM point-to-area columns of one date (from 02)."""
    path = cfg.get_iem_pta_daily_path(date_yyyymmdd=date_yyyymmdd)

    if not path.is_file():
        raise FileNotFoundError(f"IEM point-to-area table not found:\n{path}")

    iem = pd.read_csv(filepath_or_buffer=path)
    iem_columns = [column for column in iem.columns if column.endswith(IEM_PTA_SUFFIXES)]

    if not iem_columns:
        raise ValueError(f"No IEM point-to-area columns in {path}")

    return iem[["smap_pixel_key", *iem_columns]].drop_duplicates(subset=["smap_pixel_key"])


# =============================================================================
# Complete table of one retrieval
# =============================================================================

def build_complete_table(
    lattice: pd.DataFrame,
    iem_pta: pd.DataFrame,
    matched_smap: pd.DataFrame,
    date_text: str,
    pass_name: str,
    source_file: str,
) -> pd.DataFrame:
    """All lattice pixels with IEM predictors and observed SMAP columns (or NA)."""
    complete = lattice.merge(right=iem_pta, on="smap_pixel_key", how="left", validate="one_to_one")
    complete = complete.merge(right=matched_smap, on="smap_pixel_key", how="left", validate="one_to_one")

    complete["date"] = date_text
    complete["pass"] = pass_name
    complete["source_file"] = source_file
    complete["smap_status"] = np.where(complete[cfg.TARGET].notna(), "observed", "original_NA")

    # Whole numbers with NA for missing pixels, so the CSV shows 0, 1, 8, 9 or blank.
    complete[QUALITY_FLAG_COLUMN] = pd.to_numeric(arg=complete[QUALITY_FLAG_COLUMN], errors="coerce").astype(dtype="Int64")

    iem_columns = [column for column in complete.columns if column.endswith(IEM_PTA_SUFFIXES)]
    ordered = [*FIRST_COLUMNS, *iem_columns, *TREND_COLUMNS, "nearest_lattice_distance_m"]
    return complete[ordered]


def save_complete_table(complete: pd.DataFrame, pass_name: str, date_yyyymmdd: str) -> dict:
    """Write the complete table and return its counts for the build summary."""
    complete_path = cfg.get_complete_file_path(pass_name=pass_name, date_yyyymmdd=date_yyyymmdd)
    complete.to_csv(path_or_buf=complete_path, index=False)

    n_observed = int((complete["smap_status"] == "observed").sum())
    return {
        "complete_file": str(complete_path),
        "n_lattice_pixels": len(complete),
        "n_observed": n_observed,
        "n_missing": len(complete) - n_observed,
        "n_iem_columns": sum(column.endswith(IEM_PTA_SUFFIXES) for column in complete.columns),
    }


# =============================================================================
# Processing
# =============================================================================

def process_one_file(path: Path, pass_name: str, lattice: pd.DataFrame, lattice_tree: cKDTree) -> dict:
    """Build and save the complete table of one retrieval and return its summary row."""
    date_value = date_from_filename(path=path)
    date_text = date_value.strftime("%Y-%m-%d")
    date_yyyymmdd = date_value.strftime("%Y%m%d")

    smap = read_detrended_file(path=path)
    matched_smap, match_info = match_observed_pixels(
        smap=smap,
        file_name=path.name,
        lattice=lattice,
        lattice_tree=lattice_tree,
    )
    iem_pta = load_iem_pta(date_yyyymmdd=date_yyyymmdd)

    complete = build_complete_table(
        lattice=lattice,
        iem_pta=iem_pta,
        matched_smap=matched_smap,
        date_text=date_text,
        pass_name=pass_name,
        source_file=raw_file_name(smap=smap, path=path),
    )
    save_info = save_complete_table(complete=complete, pass_name=pass_name, date_yyyymmdd=date_yyyymmdd)

    return {"date": date_text, "pass": pass_name, "status": "ok", "message": "", **match_info, **save_info}


def process_date_without_smap(date_value: pd.Timestamp, pass_name: str, lattice: pd.DataFrame) -> dict:
    """Write the all-missing complete table of a date and pass that has no SMAP file (step 5)."""
    date_text = date_value.strftime("%Y-%m-%d")
    date_yyyymmdd = date_value.strftime("%Y%m%d")

    no_pixels = pd.DataFrame(columns=["smap_pixel_key", *SMAP_COLUMNS_COPIED, "nearest_lattice_distance_m"])
    complete = build_complete_table(
        lattice=lattice,
        iem_pta=load_iem_pta(date_yyyymmdd=date_yyyymmdd),
        matched_smap=no_pixels,
        date_text=date_text,
        pass_name=pass_name,
        source_file=NO_SMAP_FILE,
    )
    save_info = save_complete_table(complete=complete, pass_name=pass_name, date_yyyymmdd=date_yyyymmdd)

    return {
        "date": date_text,
        "pass": pass_name,
        "status": "ok_no_smap_file",
        "message": "No SMAP file for this date and pass; every pixel is original_NA.",
        "file_name": "",
        **save_info,
    }


def process_pass(pass_name: str, lattice: pd.DataFrame, lattice_tree: cKDTree, years: list[int] | None) -> list[dict]:
    """Process every detrended file of one pass (AM or PM), then the dates without one."""
    files = list_detrended_files(pass_name=pass_name, years=years)
    summaries: list[dict] = []

    print(f"\nProcessing {pass_name.upper()} files: {len(files)}")
    print("-" * 78)

    for file_number, path in enumerate(files, start=1):
        try:
            summary = process_one_file(path=path, pass_name=pass_name, lattice=lattice, lattice_tree=lattice_tree)
            print(
                f"[{file_number}/{len(files)}] {summary['date']} {pass_name.upper()} | "
                f"observed={summary['n_observed']} missing={summary['n_missing']} "
                f"outside lattice={summary['unmatched_rows']}"
            )
        except Exception as error:
            summary = {
                "date": date_text_or_blank(path=path),
                "pass": pass_name,
                "status": "failed",
                "message": str(error),
                "file_name": path.name,
            }
            print(f"[{file_number}/{len(files)}] FAILED {path.name} | {error}")

        summaries.append(summary)

    # Step 5: dates of the requested years that have no SMAP file for this pass.
    if cfg.MAX_FILES is not None:
        print("SMAP_MAX_FILES is set (quick test), so dates without a SMAP file are skipped.")
        return summaries

    wanted_years = cfg.ALL_YEARS if years is None else years
    dates_with_file = {date_from_filename(path=path) for path in files}
    all_dates = pd.date_range(start=f"{min(wanted_years)}-01-01", end=f"{max(wanted_years)}-12-31", freq="D")
    dates_without_file = [date for date in all_dates if date.year in wanted_years and date not in dates_with_file]

    print(f"\n{pass_name.upper()} dates without a SMAP file: {len(dates_without_file)}")
    for date_value in dates_without_file:
        try:
            summary = process_date_without_smap(date_value=date_value, pass_name=pass_name, lattice=lattice)
            print(f"  {summary['date']} {pass_name.upper()} | no SMAP file, all {summary['n_missing']} pixels missing")
        except Exception as error:
            summary = {
                "date": date_value.strftime("%Y-%m-%d"),
                "pass": pass_name,
                "status": "failed",
                "message": f"No SMAP file, and the all-missing table failed: {error}",
                "file_name": "",
            }
            print(f"  FAILED {summary['date']} {pass_name.upper()} | {error}")
        summaries.append(summary)

    return summaries


def main() -> None:
    parser = argparse.ArgumentParser(description="Daily complete SMAP + IEM tables.")
    parser.add_argument("--years", type=int, nargs="+", default=None, help="process only these years (default: all study years)")
    arguments = parser.parse_args()

    if arguments.years is None:
        summary_path = cfg.FULL_SMAP_IEM_SUMMARY_PATH
    else:
        summary_path = cfg.FULL_SMAP_IEM_DIR / f"full_smap_iem_build_summary_{'_'.join(str(year) for year in arguments.years)}.csv"

    cfg.print_config_summary()

    lattice = load_lattice()
    lattice_tree = cKDTree(data=lattice[["x", "y"]].to_numpy())

    print("\nBuilding complete SMAP + IEM tables")
    print("=" * 78)
    print(f"Lattice pixels:  {len(lattice)}")
    print(f"SMAP files:      {cfg.SMAP_DETRENDED_DIR}")
    print(f"IEM PTA folder:  {cfg.IEM_PTA_DIR}")
    print(f"Output folder:   {cfg.FULL_SMAP_IEM_DIR}")

    for pass_name in cfg.PASSES:
        (cfg.FULL_SMAP_IEM_DIR / pass_name / "complete").mkdir(parents=True, exist_ok=True)

    all_summaries: list[dict] = []
    for pass_name in cfg.PASSES:
        all_summaries.extend(process_pass(pass_name=pass_name, lattice=lattice, lattice_tree=lattice_tree, years=arguments.years))

    summary = pd.DataFrame(data=all_summaries)
    summary.to_csv(path_or_buf=summary_path, index=False)

    print("\nDone.")
    print(f"Summary: {summary_path}")
    print("\nStatus counts:")
    print(summary.groupby(by=["pass", "status"]).size())
    if "n_observed" in summary.columns:
        print("\nObserved pixels per retrieval:")
        print(summary.groupby(by="pass")["n_observed"].describe())


if __name__ == "__main__":
    main()
