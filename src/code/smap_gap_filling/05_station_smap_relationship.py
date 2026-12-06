#!/usr/bin/env python3
"""
05_station_smap_relationship.py

IEM station soil water versus SMAP at the pixels that contain the stations.

Questions
    1. Seasonal agreement. In each year, how do the monthly means of three
       series compare when all three are taken on the same days?
           IEM          station soil water at 12 in
           SMAP pixel   SMAP at the pixel that contains the station
           SMAP around  SMAP in the 8 pixels around that pixel
    2. Lag. Between August and November, how many days after SMAP does the
       station soil water at 12, 24, and 50 in respond, and is the answer the
       same for the station pixel and the pixels around it?

Steps
    1  Station rows. stations_full.csv is cleaned the same way as in 02 (the
       IEM code -99 and values outside IEM_VALID_RANGES in 00_config.py become
       missing). Soil water is converted from percent to m3/m3, soil
       temperature from degrees F to C, and precipitation from inches to mm.
       Every row is placed in the lattice pixel that contains the station on
       that day. Rows outside the lattice are left out.
    2  Station pixels. Stations in the same pixel are combined day by day, so
       the unit of the analysis is the station pixel, not the station. Soil
       water is the mean of the stations with a value. Soil temperature is the
       lowest and precipitation the highest of the stations that reported
       them that day, so a day filter passes only when it passes at every
       reporting station in the pixel.
    3  SMAP. Soil moisture, quality flag, and source file of every complete
       table from 03 are read into one matrix per pass (days by lattice
       pixels). The matrices are cached in cache/ and rebuilt automatically
       whenever a complete table is added, removed, or rewritten.
    4  Surrounding pixels. For every station pixel and day, the median of the
       observed SMAP values among the 8 pixels around it, used only when at
       least half of them are observed.
    5  Monthly means (figure per year). A station pixel day is used when all
       three series exist, the soil is warm, and the day and the day before
       are dry (settings below). Each station pixel gets a monthly mean of
       each series over the same days, and the figure shows the median of
       those monthly means across station pixels.
    6  Lag. In the window August 1 to November 30 of every year, warm days only
       and rain days kept (rain events are what moves the soil water), the
       slow seasonal drift of every daily series is removed with a centered
       running mean. For every lag k in LAG_DAYS, SMAP on day t is correlated
       with the station soil water on day t + k, separately at every station
       pixel, and the median across station pixels gives one curve per year
       and one for all years together. The lag with the highest median
       correlation is the estimated lag. A positive lag means the station soil
       water changes k days after SMAP.
    7  Tables, figures, and a short report.

Assumptions and constraints
    - Depth and support differ. SMAP senses about the top 5 cm averaged over a
      9-km pixel; a station measures one point at 12 in (30 cm) or deeper. A
      level difference between the lines is expected and is not an error. The
      figures compare seasonal shape and timing.
    - Every observed SMAP pixel counts, whatever its quality flag, as in the
      rest of the workflow. USE_RECOMMENDED_QUALITY_ONLY = True keeps only
      pixels of recommended quality, to check whether the flagged retrievals
      change the result.
    - Dates. SMAP is paired by file date with the IEM local calendar day. Over
      Iowa the AM overpass is near 6:00 and the PM overpass near 18:00 local
      solar time, so the IEM daily mean (centered at noon) is about 6 hours
      after the AM retrieval and about 6 hours before the PM retrieval. The lag
      resolution is one day. The PM overpass falls near 00 UTC; if the SMAP
      product assigns it to the previous UTC day, the PM lag would come out one
      day different from the AM lag, which the report makes easy to see.
    - Soil temperature is the daily minimum at 4 in (soil04tn), the shallowest
      station temperature. SMAP over frozen or nearly frozen soil is
      unreliable and the station sensors read only liquid water, so days at or
      below MIN_SOIL_TEMPERATURE_C are left out of both analyses. Winter months
      are therefore mostly empty in the figures.
    - Precipitation is the station gauge total of the local calendar day. A
      day missing the soil temperature or the precipitation is left out, never
      guessed. The kriged values from 02 are not used here, because the
      station's own record is the best estimate at the station.
    - A station that moved is handled, because every row is placed in a pixel
      on its own; the report lists stations found in more than one pixel.
    - Station pixels at the lattice edge have fewer than 8 surrounding pixels;
      "at least half observed" then applies to the pixels that exist.
    - Lags much longer than half the running-mean window are damped by the
      drift removal, so the window (41 days) is about twice the longest lag
      tried (20 days).
    - The analysis is descriptive. No significance test is made, because daily
      soil water is strongly autocorrelated and the station pixels share
      weather.

Adding another station variable
    The yearly figures use MONTHLY_IEM_COLUMN, and the lag uses every column in
    LAG_IEM_COLUMNS. To add a soil water column, for example a SoilVue column
    sv_vwc<depth>,
        1. add it to IEM_SOIL_WATER_LABELS below with the label to print,
        2. give it a plausible range in IEM_VALID_RANGES in 00_config.py, in the
           units of the station file (this script expects percent; check the
           unit of a new column before adding it),
        3. add it to LAG_IEM_COLUMNS, or set MONTHLY_IEM_COLUMN to it.
    A variable that is not soil water (a temperature, for example) needs its
    own unit conversion in read_station_rows before it can be compared with
    SMAP.

Inputs
    01_smap_lattice/smap_lattice_iowa.parquet                   from 01
    03_full_smap_iem_data/<pass>/complete/*.csv                 from 03
    isu_stations/stations_full.csv                              IEM station records

Outputs (05_station_smap_relationship/)
    station_pixel_match.csv          one row per station and pixel it was in:
                                     location, dates, stations sharing the pixel
    daily_station_pixel_series.csv   one row per station pixel, day, and pass:
                                     every series, the day filters, and whether
                                     the day entered the monthly means
    monthly_by_station_pixel.csv     monthly means of each station pixel over
                                     the used days
    monthly_summary.csv              median and quartiles across station pixels
                                     (the medians are the lines of the figures)
    lag_curves.csv                   median correlation at every lag, by pass,
                                     period, station depth, and SMAP series
    lag_best.csv                     the lag with the highest median correlation
    station_smap_relationship_report.txt
    figures/monthly_<year>.png/.pdf  one figure per year, AM and PM panels
    figures/lag_curves.png/.pdf      12 in lag curves, AM and PM panels
    cache/smap_<pass>_matrix.npz     SMAP read from the complete tables

Run (from the project root)
    python src/code/smap_gap_filling/05_station_smap_relationship.py
    python src/code/smap_gap_filling/05_station_smap_relationship.py --rebuild-cache
    python src/code/smap_gap_filling/05_station_smap_relationship.py --workers 4
    On Nova
    sbatch src/code/smap_gap_filling/hpc/run_05_station_smap_relationship.sbatch
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import warnings
import zipfile
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from pathlib import Path

import matplotlib

# Nova has no display. The Agg backend draws figures straight to files; it has
# to be chosen before pyplot is imported.
matplotlib.use(backend="Agg")

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402
from pyproj import Transformer  # noqa: E402
from scipy.spatial import cKDTree  # noqa: E402

from gapfill_workflow_common import (  # noqa: E402
    PASS_LABELS,
    POINT_SENSOR_COLOR,
    REFERENCE_LINE_COLOR,
    SOIL_MOISTURE_UNIT,
    VIRIDIS,
    apply_figure_style,
    cfg,
    list_complete_files,
    load_lattice_with_grid,
    parse_date_from_filename,
    save_figure,
    viridis_colors,
)


# =============================================================================
# Settings of this script
# =============================================================================

# Years analyzed. One figure is drawn per year.
ANALYSIS_YEARS = list(cfg.ALL_YEARS)

# --- Station soil water -------------------------------------------------------
# Station soil water columns and their labels. The station file stores percent;
# the values are divided by 100 to give m3/m3 like SMAP.
IEM_SOIL_WATER_LABELS = {
    "soil12vwc": "12 in",
    "soil24vwc": "24 in",
    "soil50vwc": "50 in",
}
# Column compared month by month with SMAP in the yearly figures. 12 in is the
# shallowest soil water depth of the ISU network, the closest to the 5 cm SMAP
# senses.
MONTHLY_IEM_COLUMN = "soil12vwc"
# Columns whose lag behind SMAP is estimated. A column missing from the station
# file is skipped, with a note in the report.
LAG_IEM_COLUMNS = ["soil12vwc", "soil24vwc", "soil50vwc"]
PERCENT_TO_FRACTION = 0.01

# --- Day filters --------------------------------------------------------------
# Warm days. A day counts only when the daily minimum soil temperature at 4 in
# is above this at every station in the pixel that reported it (see
# "Assumptions" above).
SOIL_TEMPERATURE_COLUMN = "soil04tn"
MIN_SOIL_TEMPERATURE_C = 4.0

# Dry days (monthly means only). Rain wets the top 5 cm that SMAP senses hours
# to days before it reaches 12 in, so on and right after rain days the two
# disagree because of depth, not quality. A day is dry when the day and the day
# before each had less than this much precipitation at every station in the
# pixel that reported it. Two days are needed because the AM overpass (6:00) sees the rain of
# the evening before, and the PM overpass (18:00) the rain of the same day.
PRECIP_COLUMN = "precip"
DRY_DAY_MAX_PRECIP_MM = 1.0
MM_PER_INCH = 25.4

# SMAP quality. False keeps every observed pixel, as the rest of the workflow
# does. True keeps only pixels of recommended quality (bit 0 of
# retrieval_qual_flag not set, that is an even flag value); observed values
# without a flag are then dropped too. Changing this does not need a new cache.
USE_RECOMMENDED_QUALITY_ONLY = False

# --- Surrounding pixels -------------------------------------------------------
# Ring of pixels around the station pixel: 1 gives the 8 pixels of the 3 x 3
# block, 2 the 24 pixels of the 5 x 5 block. The station pixel itself is never
# part of the ring.
SURROUNDING_RING_WIDTH = 1
# The daily median of the ring is used only when at least this share of the
# ring pixels that exist in the lattice is observed. Near a swath edge only a
# few may be, and a median of one or two pixels is not "the surroundings".
MIN_OBSERVED_SURROUNDING_FRACTION = 0.5

# --- Monthly means ------------------------------------------------------------
# Each pass sees a pixel every 2 to 3 days and the dry-day filter keeps roughly
# half of those days, so a station pixel has about 3 to 8 used days in a
# summer month.
MIN_DAYS_PER_PIXEL_MONTH = 3
# A month is drawn only when at least this many station pixels have a monthly
# mean; otherwise the line has a gap there.
MIN_PIXELS_PER_MONTH = 5

# --- Lag ----------------------------------------------------------------------
# Window of every year (month, day), both ends included. Late summer and fall
# have warm soil and rain events separated by drydowns.
LAG_WINDOW_START = (8, 1)
LAG_WINDOW_END = (11, 30)
# Lags tried, in days. Lag k pairs SMAP on day t with the station on day t + k.
LAG_DAYS = list(range(-5, 21))
# Drift removal. Every daily series minus its centered running mean, so the
# correlation follows wetting and drying events, not the shared seasonal cycle.
# The mean needs at least MIN_VALUES_IN_RUNNING_MEAN values in the window
# (SMAP of one pass has about 15 in 41 days).
RUNNING_MEAN_WINDOW_DAYS = 41
MIN_VALUES_IN_RUNNING_MEAN = 8
# A station pixel enters a curve only when it has at least this many SMAP and
# station pairs at every lag, so all points of a curve use the same pixels.
MIN_PAIRS_PER_PIXEL = 20
# A curve and its best lag need at least this many station pixels.
MIN_PIXELS_FOR_LAG = 5

# --- Figures ------------------------------------------------------------------
# Runs of at least this many days without SMAP data (no SMAP file, or no complete
# table) are shaded, for example the outage of August and September 2022.
MIN_DAYS_TO_SHADE = 3
FIGURE_WIDTH_IN = 7.2            # two-column journal width
FIGURE_HEIGHT_IN = 2.6
FONT_SIZE_PT = 8
NO_SMAP_SHADE_COLOR = "0.90"
MONTH_LETTERS = ["J", "F", "M", "A", "M", "J", "J", "A", "S", "O", "N", "D"]

# The three series keep the same look in every panel and every year. AM and PM
# are not colored differently; the panels are labeled instead. Markers differ as
# well, so the figures still read in grayscale.
IEM_SERIES = "iem"
PIXEL_SERIES = "smap_pixel"
SURROUNDING_SERIES = "smap_surrounding"
SERIES_ORDER = [IEM_SERIES, PIXEL_SERIES, SURROUNDING_SERIES]
SERIES_STYLE = {
    IEM_SERIES: {"color": POINT_SENSOR_COLOR, "linestyle": "-", "marker": "o"},
    PIXEL_SERIES: {"color": VIRIDIS[0.25], "linestyle": "-", "marker": "s"},
    SURROUNDING_SERIES: {"color": VIRIDIS[0.65], "linestyle": "--", "marker": "^"},
}
SERIES_LABELS = {
    IEM_SERIES: f"IEM station, {IEM_SOIL_WATER_LABELS[MONTHLY_IEM_COLUMN]}",
    PIXEL_SERIES: "SMAP, station pixel",
    SURROUNDING_SERIES: "SMAP, surrounding pixels",
}
# Column of the daily table that holds each SMAP series (the IEM column depends
# on the depth, see iem_column_name).
SMAP_SERIES_COLUMNS = {PIXEL_SERIES: "smap_pixel", SURROUNDING_SERIES: "smap_surrounding_median"}

# --- Names written by 03 ------------------------------------------------------
FLAG_COLUMN = "retrieval_qual_flag"
SOURCE_FILE_COLUMN = "source_file"
NO_SMAP_FILE = "none"            # source_file of the all-missing tables 03 writes for dates without a SMAP file

# --- Station file -------------------------------------------------------------
STATION_COLUMNS = ["station", "valid", "lat", "lon"]
OPTIONAL_STATION_COLUMNS = ["station_name"]
OUTSIDE_LATTICE = "outside lattice"
# A station on the boundary between two pixels is inside either one; 1 m absorbs
# rounding in the projection.
PIXEL_EDGE_TOLERANCE_M = 1.0

# --- Paths ----------------------------------------------------------------------
OUT_DIR = cfg.STATION_SMAP_ANALYSIS_DIR
FIG_DIR = OUT_DIR / "figures"
CACHE_DIR = OUT_DIR / "cache"
REPORT_PATH = OUT_DIR / "station_smap_relationship_report.txt"
# Change when the layout of the cache changes, so old caches are never reused.
CACHE_VERSION = "05-cache-2"

# Every calendar day of the analysis years, the row order of all daily matrices.
DATES = pd.date_range(start=f"{min(ANALYSIS_YEARS)}-01-01", end=f"{max(ANALYSIS_YEARS)}-12-31", freq="D")
ALL_YEARS_PERIOD = f"{min(ANALYSIS_YEARS)}-{max(ANALYSIS_YEARS)}"


# =============================================================================
# Settings check
# =============================================================================

def check_settings() -> None:
    """Stop early with a clear message when the settings above cannot work."""
    problems: list[str] = []

    if MONTHLY_IEM_COLUMN not in IEM_SOIL_WATER_LABELS:
        problems.append(f"MONTHLY_IEM_COLUMN {MONTHLY_IEM_COLUMN} has no label in IEM_SOIL_WATER_LABELS.")
    for column in LAG_IEM_COLUMNS:
        if column not in IEM_SOIL_WATER_LABELS:
            problems.append(f"LAG_IEM_COLUMNS entry {column} has no label in IEM_SOIL_WATER_LABELS.")
    for column in [*IEM_SOIL_WATER_LABELS, SOIL_TEMPERATURE_COLUMN, PRECIP_COLUMN]:
        if column not in cfg.IEM_VALID_RANGES:
            problems.append(f"{column} has no plausible range in IEM_VALID_RANGES (00_config.py).")
    if 0 not in LAG_DAYS:
        problems.append("LAG_DAYS must include 0 (the same-day correlation is reported).")
    if LAG_DAYS != sorted(set(LAG_DAYS)):
        problems.append("LAG_DAYS must be sorted and without repeats.")
    if RUNNING_MEAN_WINDOW_DAYS < 3 or RUNNING_MEAN_WINDOW_DAYS % 2 == 0:
        problems.append("RUNNING_MEAN_WINDOW_DAYS must be odd and at least 3, so the window is centered.")
    if not 1 <= MIN_VALUES_IN_RUNNING_MEAN <= RUNNING_MEAN_WINDOW_DAYS:
        problems.append("MIN_VALUES_IN_RUNNING_MEAN must be between 1 and RUNNING_MEAN_WINDOW_DAYS.")
    if not 0.0 < MIN_OBSERVED_SURROUNDING_FRACTION <= 1.0:
        problems.append("MIN_OBSERVED_SURROUNDING_FRACTION must be above 0 and at most 1.")
    if SURROUNDING_RING_WIDTH < 1:
        problems.append("SURROUNDING_RING_WIDTH must be at least 1.")
    for name, value in [
        ("MIN_DAYS_PER_PIXEL_MONTH", MIN_DAYS_PER_PIXEL_MONTH),
        ("MIN_PIXELS_PER_MONTH", MIN_PIXELS_PER_MONTH),
        ("MIN_PAIRS_PER_PIXEL", MIN_PAIRS_PER_PIXEL),
        ("MIN_PIXELS_FOR_LAG", MIN_PIXELS_FOR_LAG),
        ("MIN_DAYS_TO_SHADE", MIN_DAYS_TO_SHADE),
    ]:
        if int(value) < 1:
            problems.append(f"{name} must be at least 1.")
    if MIN_PAIRS_PER_PIXEL < 3:
        problems.append("MIN_PAIRS_PER_PIXEL must be at least 3 for a correlation to mean anything.")

    window_start = pd.Timestamp(year=2001, month=LAG_WINDOW_START[0], day=LAG_WINDOW_START[1])
    window_end = pd.Timestamp(year=2001, month=LAG_WINDOW_END[0], day=LAG_WINDOW_END[1])
    if window_end <= window_start:
        problems.append("LAG_WINDOW_END must come after LAG_WINDOW_START within the same year.")
    elif (window_end - window_start).days + 1 <= max(abs(lag) for lag in LAG_DAYS):
        problems.append("The lag window is shorter than the longest lag in LAG_DAYS.")
    # The "all years" lag curve joins the windows of all years. A pair never
    # crosses from one year's window into the next only while the gap between
    # windows (from LAG_WINDOW_END to the next LAG_WINDOW_START) is longer than
    # the longest lag.
    gap_days = 365 - ((window_end - window_start).days + 1)
    if gap_days <= max(abs(lag) for lag in LAG_DAYS):
        problems.append("The gap between the lag windows of two years must be longer than the longest lag.")

    if problems:
        raise ValueError("Settings of 05 cannot work:\n  " + "\n  ".join(problems))


# =============================================================================
# Step 1. Station rows
# =============================================================================

def iem_column_name(column: str) -> str:
    """Name of a station soil water column in the output tables, for example iem_soil12vwc."""
    return f"iem_{column}"


def read_station_rows() -> tuple[pd.DataFrame, list[str], dict]:
    """Daily station rows of the analysis years, cleaned, in m3/m3, degrees C, and mm.

    Returns the rows, the soil water columns found in the file, and notes for
    the report.
    """
    path = cfg.IEM_STATIONS_FULL_PATH
    if not path.is_file():
        raise FileNotFoundError(f"Station file not found: {path}")

    # Read the header first, to check the columns before loading the whole file.
    header = list(pd.read_csv(filepath_or_buffer=path, nrows=0).columns)
    required = [*STATION_COLUMNS, MONTHLY_IEM_COLUMN, SOIL_TEMPERATURE_COLUMN, PRECIP_COLUMN]
    missing_required = [column for column in required if column not in header]
    if missing_required:
        raise ValueError(f"The station file lacks the columns {missing_required}: {path}")

    wanted_soil_water = list(dict.fromkeys([MONTHLY_IEM_COLUMN, *LAG_IEM_COLUMNS]))
    soil_water_columns = [column for column in wanted_soil_water if column in header]
    optional_columns = [column for column in OPTIONAL_STATION_COLUMNS if column in header]
    value_columns = [*soil_water_columns, SOIL_TEMPERATURE_COLUMN, PRECIP_COLUMN]

    # Only the columns used here are loaded (usecols), and the station
    # identifier stays text even when it looks like a number.
    rows = pd.read_csv(
        filepath_or_buffer=path,
        usecols=[*STATION_COLUMNS, *optional_columns, *value_columns],
        dtype={"station": str},
        low_memory=False,
    )
    notes: dict = {
        "station_file": str(path),
        "rows_read": int(len(rows)),
        "soil_water_columns": soil_water_columns,
        "soil_water_columns_skipped": [column for column in wanted_soil_water if column not in header],
    }

    # "valid" is the local calendar day of the record. Text that is not a date,
    # and coordinates that are not numbers, become missing (errors="coerce")
    # and those rows are dropped.
    rows["date"] = pd.to_datetime(arg=rows["valid"], errors="coerce").dt.normalize()
    rows["lat"] = pd.to_numeric(arg=rows["lat"], errors="coerce")
    rows["lon"] = pd.to_numeric(arg=rows["lon"], errors="coerce")
    unusable = rows["date"].isna() | rows["lat"].isna() | rows["lon"].isna() | rows["station"].isna()
    notes["rows_without_date_station_or_location"] = int(unusable.sum())
    rows = rows.loc[~unusable]

    # The analysis years, plus the day before the first one, whose
    # precipitation decides whether January 1 of the first year is dry.
    first_day = DATES[0] - pd.Timedelta(days=1)
    rows = rows.loc[(rows["date"] >= first_day) & (rows["date"] <= DATES[-1])]

    # A station and day that appears twice keeps its first row, as in 02.
    duplicated = rows.duplicated(subset=["station", "date"], keep="first")
    notes["duplicate_station_days_removed"] = int(duplicated.sum())
    rows = rows.loc[~duplicated].copy()
    notes["rows_used"] = int(len(rows))

    # The IEM missing code and implausible values become missing. The ranges
    # are in the station file's units (percent, degrees F, inches).
    for column in value_columns:
        values = pd.to_numeric(arg=rows[column], errors="coerce")
        is_missing_code = values == cfg.IEM_MISSING_VALUE
        lowest_valid, highest_valid = cfg.IEM_VALID_RANGES[column]
        out_of_range = values.notna() & ~is_missing_code & ~values.between(left=lowest_valid, right=highest_valid)
        rows[column] = values.mask(cond=is_missing_code | out_of_range)
        notes[f"{column}_missing_code"] = int(is_missing_code.sum())
        notes[f"{column}_out_of_range"] = int(out_of_range.sum())

    # Unit conversions. The station columns keep their names, now in m3/m3.
    for column in soil_water_columns:
        rows[column] = rows[column] * PERCENT_TO_FRACTION
    rows["soil_temperature_c"] = (rows[SOIL_TEMPERATURE_COLUMN] - 32.0) * 5.0 / 9.0
    rows["precip_mm"] = rows[PRECIP_COLUMN] * MM_PER_INCH

    if rows[MONTHLY_IEM_COLUMN].notna().sum() == 0:
        raise ValueError(
            f"No valid {MONTHLY_IEM_COLUMN} value in the analysis years. The station file must store soil water "
            f"in percent; values outside {cfg.IEM_VALID_RANGES[MONTHLY_IEM_COLUMN]} are removed."
        )

    return rows, soil_water_columns, notes


def assign_rows_to_pixels(rows: pd.DataFrame, lattice: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """Place every station row in the lattice pixel that contains it.

    The station is projected to the SMAP grid (EASE-Grid 2.0, meters). The
    nearest lattice centroid is the candidate, and the station is inside that
    pixel when it lies within half a cell width of the centroid in both x and
    y. Rows outside every pixel get no pixel key.
    """
    # always_xy=True makes the transformer take (longitude, latitude) in that
    # order, whatever the axis order of the coordinate system definition.
    transformer = Transformer.from_crs(crs_from=cfg.CRS_WGS84, crs_to=cfg.CRS_EASE, always_xy=True)
    station_x, station_y = transformer.transform(xx=rows["lon"].to_numpy(dtype=float), yy=rows["lat"].to_numpy(dtype=float))
    station_x = np.asarray(a=station_x, dtype=float)
    station_y = np.asarray(a=station_y, dtype=float)

    centroids = lattice[["x", "y"]].to_numpy(dtype=float)
    finite = np.isfinite(station_x) & np.isfinite(station_y)
    nearest = np.zeros(shape=len(rows), dtype=int)
    if finite.any():
        # cKDTree finds the nearest centroid of every station quickly.
        _, nearest_finite = cKDTree(data=centroids).query(x=np.column_stack(tup=(station_x[finite], station_y[finite])), k=1)
        nearest[finite] = nearest_finite

    half_cell = lattice.attrs["spacing_m"] / 2.0 + PIXEL_EDGE_TOLERANCE_M
    offset_x = np.abs(station_x - centroids[nearest, 0])
    offset_y = np.abs(station_y - centroids[nearest, 1])
    inside = finite & (offset_x <= half_cell) & (offset_y <= half_cell)

    out = rows.copy()
    out["station_x"] = station_x
    out["station_y"] = station_y
    out["lattice_index"] = np.where(inside, nearest, -1)
    out[cfg.KEY] = pd.Series(data=lattice[cfg.KEY].to_numpy()[nearest], index=out.index).where(cond=inside)

    notes = {
        "station_rows_inside_lattice": int(inside.sum()),
        "station_rows_outside_lattice": int((~inside).sum()),
    }
    return out, notes


def station_pixel_table(rows: pd.DataFrame) -> pd.DataFrame:
    """One row per station and pixel it was in (a station that moved has several)."""
    frame = rows.assign(pixel=rows[cfg.KEY].fillna(value=OUTSIDE_LATTICE))
    aggregations = {
        "lat": ("lat", "median"),
        "lon": ("lon", "median"),
        "first_date": ("date", "min"),
        "last_date": ("date", "max"),
        "n_days": ("date", "nunique"),
        f"n_days_with_{MONTHLY_IEM_COLUMN}": (MONTHLY_IEM_COLUMN, "count"),
    }
    if "station_name" in frame.columns:
        aggregations = {"station_name": ("station_name", "first"), **aggregations}

    table = frame.groupby(by=["station", "pixel"], as_index=False).agg(**aggregations)
    table = table.rename(columns={"pixel": cfg.KEY})

    # Stations that share a pixel (outside the lattice nothing is shared).
    inside = table[cfg.KEY] != OUTSIDE_LATTICE
    stations_in_pixel = table.loc[inside].groupby(by=cfg.KEY)["station"].agg(func=lambda names: "+".join(sorted(set(names))))
    table["stations_in_pixel"] = table[cfg.KEY].map(stations_in_pixel).fillna(value="")
    table["n_stations_in_pixel"] = table["stations_in_pixel"].map(lambda text: len(text.split(sep="+")) if text else 0)
    table["first_date"] = table["first_date"].dt.strftime(date_format="%Y-%m-%d")
    table["last_date"] = table["last_date"].dt.strftime(date_format="%Y-%m-%d")

    return table.sort_values(by=["station", "first_date"]).reset_index(drop=True)


# =============================================================================
# Step 2. Station pixels
# =============================================================================

@dataclass
class StationPixels:
    """Daily station values per station pixel. Every matrix is days (DATES) by station pixels."""

    keys: list[str]                      # pixel keys, the column order of every matrix
    lattice_index: np.ndarray            # row of each pixel in the lattice table
    stations: list[str]                  # stations in each pixel, joined with "+"
    soil_water: dict[str, np.ndarray]    # station soil water column -> mean of the stations, m3/m3
    n_stations: np.ndarray               # stations with a MONTHLY_IEM_COLUMN value
    soil_temperature_min_c: np.ndarray   # lowest daily minimum at 4 in among the stations
    precip_mm: np.ndarray                # highest daily precipitation among the stations
    precip_previous_day_mm: np.ndarray   # the same for the day before
    warm: np.ndarray                     # soil temperature above MIN_SOIL_TEMPERATURE_C
    dry: np.ndarray                      # the day and the day before below DRY_DAY_MAX_PRECIP_MM


def build_station_pixels(rows: pd.DataFrame, soil_water_columns: list[str]) -> StationPixels:
    """Combine the stations of every pixel into one daily series per variable."""
    inside = rows.loc[rows[cfg.KEY].notna()]
    if inside.empty:
        raise ValueError("No station row falls inside the SMAP lattice.")

    keys = sorted(inside[cfg.KEY].unique().tolist())
    lattice_index = inside.groupby(by=cfg.KEY)["lattice_index"].first().reindex(index=keys).to_numpy(dtype=int)
    stations = inside.groupby(by=cfg.KEY)["station"].agg(func=lambda names: "+".join(sorted(set(names)))).reindex(index=keys).tolist()

    # One extra day at the start holds the day before January 1 of the first
    # year, needed for the previous-day precipitation.
    extended_dates = pd.date_range(start=DATES[0] - pd.Timedelta(days=1), end=DATES[-1], freq="D")
    grouped = inside.groupby(by=[cfg.KEY, "date"])

    def to_matrix(series: pd.Series) -> np.ndarray:
        """(pixel, date) values as a days-by-pixels matrix over extended_dates, NaN where absent."""
        return series.unstack(level=cfg.KEY).reindex(index=extended_dates, columns=keys).to_numpy(dtype=float)

    # pandas mean, min, max, and count skip missing values, and a group whose
    # values are all missing gives NaN (count gives 0).
    soil_water = {column: to_matrix(series=grouped[column].mean())[1:] for column in soil_water_columns}
    n_stations = np.nan_to_num(x=to_matrix(series=grouped[MONTHLY_IEM_COLUMN].count())[1:], nan=0.0).astype(dtype=int)
    soil_temperature = to_matrix(series=grouped["soil_temperature_c"].min())[1:]
    precip_extended = to_matrix(series=grouped["precip_mm"].max())
    precip = precip_extended[1:]
    precip_previous_day = precip_extended[:-1]

    # Comparisons with NaN are False, so a missing temperature or precipitation
    # fails its filter (the day is left out rather than guessed).
    with np.errstate(invalid="ignore"):
        warm = soil_temperature > MIN_SOIL_TEMPERATURE_C
        dry = (precip < DRY_DAY_MAX_PRECIP_MM) & (precip_previous_day < DRY_DAY_MAX_PRECIP_MM)

    return StationPixels(
        keys=keys,
        lattice_index=lattice_index,
        stations=stations,
        soil_water=soil_water,
        n_stations=n_stations,
        soil_temperature_min_c=soil_temperature,
        precip_mm=precip,
        precip_previous_day_mm=precip_previous_day,
        warm=warm,
        dry=dry,
    )


# =============================================================================
# Step 3. SMAP from the complete tables (cached)
# =============================================================================

@dataclass
class SmapPass:
    """SMAP of one pass. Matrices are days (DATES) by lattice pixels (lattice order)."""

    values: np.ndarray          # soil moisture, NaN where not observed
    flags: np.ndarray           # retrieval_qual_flag, NaN where none
    has_table: np.ndarray       # per day, True where 03 wrote a complete table
    has_smap_file: np.ndarray   # per day, 1 SMAP file, 0 no SMAP file, NaN unknown (no table, or no source_file column)
    notes: dict


# Lattice key -> column of the matrix. Set once in every worker process by
# set_reader_key_index, so it is not sent again with every file.
_READER_KEY_INDEX: dict[str, int] = {}


def set_reader_key_index(key_index: dict[str, int]) -> None:
    """Initializer of the worker processes that read the complete tables."""
    global _READER_KEY_INDEX
    _READER_KEY_INDEX = key_index


def read_smap_columns(path: Path) -> dict:
    """Read the SMAP columns of one complete table into arrays in lattice order.

    Runs in a worker process. Only four columns are loaded (usecols); the
    quality flag and source file columns are optional, so complete tables
    written by an older 03 can still be read.
    """
    wanted = {cfg.KEY, cfg.TARGET, FLAG_COLUMN, SOURCE_FILE_COLUMN}
    try:
        table = pd.read_csv(
            filepath_or_buffer=path,
            usecols=lambda column: column in wanted,
            dtype={cfg.KEY: str, SOURCE_FILE_COLUMN: str},
            low_memory=False,
        )
    except Exception as error:
        # Name the file, so a damaged table is easy to find and rebuild with 03.
        raise RuntimeError(f"Could not read the complete table {path}: {error}") from error
    if cfg.KEY not in table.columns or cfg.TARGET not in table.columns:
        raise ValueError(f"{path} has no {cfg.KEY} or {cfg.TARGET} column.")

    n_pixels = len(_READER_KEY_INDEX)
    position = table[cfg.KEY].map(_READER_KEY_INDEX)
    known = position.notna().to_numpy()
    columns = position[known].astype(dtype=int).to_numpy()

    values = np.full(shape=n_pixels, fill_value=np.nan, dtype=np.float32)
    values[columns] = pd.to_numeric(arg=table[cfg.TARGET], errors="coerce").to_numpy(dtype=float)[known]

    flags = np.full(shape=n_pixels, fill_value=np.nan, dtype=np.float32)
    has_flag_column = FLAG_COLUMN in table.columns
    if has_flag_column:
        flags[columns] = pd.to_numeric(arg=table[FLAG_COLUMN], errors="coerce").to_numpy(dtype=float)[known]

    # 03 writes source_file = "none" on every row of the table of a date and
    # pass without a SMAP file. A table with any other name came from a file.
    if SOURCE_FILE_COLUMN in table.columns:
        names = table[SOURCE_FILE_COLUMN].fillna(value=NO_SMAP_FILE).astype(dtype=str).str.strip().str.lower()
        has_smap_file = float((names != NO_SMAP_FILE).any())
    else:
        has_smap_file = np.nan

    return {
        "date": parse_date_from_filename(path=path),
        "values": values,
        "flags": flags,
        "has_smap_file": has_smap_file,
        "has_flag_column": has_flag_column,
        "unknown_keys": int((~known).sum()),
    }


def complete_tables_fingerprint(files: list[Path], lattice_keys: list[str]) -> str:
    """Fingerprint of the inputs of the cache: file names, sizes, and modification times.

    Any new, missing, or rewritten complete table, a different lattice, or
    different analysis years changes the fingerprint and the cache is rebuilt.
    """
    digest = hashlib.sha256()
    digest.update(CACHE_VERSION.encode(encoding="utf-8"))
    digest.update(f"{DATES[0]:%Y%m%d}-{DATES[-1]:%Y%m%d}".encode(encoding="utf-8"))
    digest.update("|".join(lattice_keys).encode(encoding="utf-8"))
    for path in files:
        status = path.stat()
        digest.update(f"{path.name}|{status.st_size}|{status.st_mtime_ns}\n".encode(encoding="utf-8"))
    return digest.hexdigest()


def read_cache(cache_path: Path, fingerprint: str, n_pixels: int) -> SmapPass | None:
    """The cached SMAP of one pass, or None when the cache is missing, outdated, or damaged."""
    if not cache_path.is_file():
        return None
    try:
        with np.load(file=cache_path, allow_pickle=False) as cached:
            if str(cached["fingerprint"]) != fingerprint:
                return None
            smap = SmapPass(
                values=cached["values"],
                flags=cached["flags"],
                has_table=cached["has_table"],
                has_smap_file=cached["has_smap_file"],
                notes=json.loads(s=str(cached["notes"])),
            )
    except (OSError, ValueError, KeyError, zipfile.BadZipFile):
        # A damaged or partial file (for example from a job that was stopped
        # while writing) is ignored and rebuilt.
        return None
    if smap.values.shape != (len(DATES), n_pixels):
        return None
    smap.notes["read_from_cache"] = True
    return smap


def write_cache(cache_path: Path, fingerprint: str, smap: SmapPass) -> None:
    """Save the SMAP of one pass. Written to a temporary file first, so a stopped job never leaves half a cache."""
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = cache_path.with_name(name=f"{cache_path.stem}.partial.npz")
    np.savez_compressed(
        file=temporary_path,
        fingerprint=np.array(object=fingerprint),
        values=smap.values,
        flags=smap.flags,
        has_table=smap.has_table,
        has_smap_file=smap.has_smap_file,
        notes=np.array(object=json.dumps(obj=smap.notes)),
    )
    os.replace(src=temporary_path, dst=cache_path)


def load_smap_pass(pass_name: str, lattice_keys: list[str], rebuild_cache: bool, workers: int) -> SmapPass:
    """SMAP of one pass as a days-by-lattice-pixels matrix, from the cache or the complete tables."""
    files = [path for _, path in list_complete_files(years=ANALYSIS_YEARS, passes=[pass_name])]
    fingerprint = complete_tables_fingerprint(files=files, lattice_keys=lattice_keys)
    cache_path = CACHE_DIR / f"smap_{pass_name}_matrix.npz"

    if not rebuild_cache:
        cached = read_cache(cache_path=cache_path, fingerprint=fingerprint, n_pixels=len(lattice_keys))
        if cached is not None:
            print(f"  {PASS_LABELS[pass_name]}: SMAP read from the cache ({cache_path.name})")
            return cached

    print(f"  {PASS_LABELS[pass_name]}: reading {len(files)} complete tables with {workers} worker(s) ...")
    key_index = {key: column for column, key in enumerate(lattice_keys)}
    row_of_date = {date: row for row, date in enumerate(DATES)}

    values = np.full(shape=(len(DATES), len(lattice_keys)), fill_value=np.nan, dtype=np.float32)
    flags = np.full(shape=(len(DATES), len(lattice_keys)), fill_value=np.nan, dtype=np.float32)
    has_table = np.zeros(shape=len(DATES), dtype=bool)
    has_smap_file = np.full(shape=len(DATES), fill_value=np.nan, dtype=float)
    notes = {
        "complete_tables": len(files),
        "duplicate_dates_skipped": 0,
        "tables_without_flag_column": 0,
        "rows_with_unknown_pixel_key": 0,
        "read_from_cache": False,
    }

    def store(result: dict) -> None:
        """Put one table's arrays into the matrices."""
        row = row_of_date.get(result["date"])
        if row is None:
            return
        if has_table[row]:
            # Two tables for the same date and pass; the first one is kept.
            notes["duplicate_dates_skipped"] += 1
            return
        has_table[row] = True
        values[row] = result["values"]
        flags[row] = result["flags"]
        has_smap_file[row] = result["has_smap_file"]
        notes["tables_without_flag_column"] += int(not result["has_flag_column"])
        notes["rows_with_unknown_pixel_key"] += result["unknown_keys"]

    if workers <= 1:
        set_reader_key_index(key_index=key_index)
        for file_number, path in enumerate(files, start=1):
            store(result=read_smap_columns(path=path))
            if file_number % 500 == 0:
                print(f"    {file_number}/{len(files)}")
    else:
        # Every worker gets the key index once (initializer) and then reads
        # files in chunks; map returns the results in the order of the files.
        with ProcessPoolExecutor(max_workers=workers, initializer=set_reader_key_index, initargs=(key_index,)) as executor:
            for file_number, result in enumerate(executor.map(read_smap_columns, files, chunksize=16), start=1):
                store(result=result)
                if file_number % 500 == 0:
                    print(f"    {file_number}/{len(files)}")

    smap = SmapPass(values=values, flags=flags, has_table=has_table, has_smap_file=has_smap_file, notes=notes)
    write_cache(cache_path=cache_path, fingerprint=fingerprint, smap=smap)
    return smap


def screen_smap_values(smap: SmapPass) -> np.ndarray:
    """SMAP values used here: inside 0 to 1 m3/m3, and of recommended quality when asked.

    04 already checks the range; the check is repeated so a bad value can never
    reach a mean. The counts go into the report.
    """
    values = smap.values.astype(dtype=float)
    with np.errstate(invalid="ignore"):
        out_of_range = np.isfinite(values) & ((values < 0.0) | (values > 1.0))
    values[out_of_range] = np.nan
    smap.notes["values_outside_0_1_removed"] = int(out_of_range.sum())

    if USE_RECOMMENDED_QUALITY_ONLY:
        observed = np.isfinite(values)
        no_flag = observed & ~np.isfinite(smap.flags)
        # Bit 0 set (an odd flag) means "not recommended quality".
        flag_values = np.nan_to_num(x=smap.flags, nan=0.0).astype(dtype=np.int64)
        not_recommended = observed & np.isfinite(smap.flags) & (np.bitwise_and(flag_values, 1) == 1)
        values[no_flag | not_recommended] = np.nan
        smap.notes["not_recommended_removed"] = int(not_recommended.sum())
        smap.notes["values_without_flag_removed"] = int(no_flag.sum())

    return values


# =============================================================================
# Step 4. Surrounding pixels
# =============================================================================

def surrounding_indices(lattice: pd.DataFrame, center_index: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Lattice rows of the ring around every station pixel.

    Returns a station pixels by ring positions array (-1 where the position is
    outside the lattice) and the number of ring pixels that exist per station
    pixel.
    """
    grid_row = lattice["lattice_row"].to_numpy(dtype=int)
    grid_col = lattice["lattice_col"].to_numpy(dtype=int)
    index_of_position = {(row, col): index for index, (row, col) in enumerate(zip(grid_row, grid_col))}

    width = SURROUNDING_RING_WIDTH
    offsets = [(d_row, d_col) for d_row in range(-width, width + 1) for d_col in range(-width, width + 1) if (d_row, d_col) != (0, 0)]

    indices = np.full(shape=(len(center_index), len(offsets)), fill_value=-1, dtype=int)
    for pixel, center in enumerate(center_index):
        for position, (d_row, d_col) in enumerate(offsets):
            indices[pixel, position] = index_of_position.get((grid_row[center] + d_row, grid_col[center] + d_col), -1)

    return indices, (indices >= 0).sum(axis=1)


def surrounding_median(values: np.ndarray, indices: np.ndarray, n_existing: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Daily median of the observed ring pixels of every station pixel, and how many were observed.

    values is days by lattice pixels. The median is missing where fewer than
    MIN_OBSERVED_SURROUNDING_FRACTION of the existing ring pixels are observed.
    """
    # An extra all-missing column stands in for ring positions outside the
    # lattice (index -1), so one fancy-indexing step gathers every ring.
    padded = np.concatenate((values, np.full(shape=(values.shape[0], 1), fill_value=np.nan)), axis=1)
    safe_indices = np.where(indices >= 0, indices, values.shape[1])
    ring = padded[:, safe_indices]                       # days x station pixels x ring positions

    n_observed = np.isfinite(ring).sum(axis=2)
    with warnings.catch_warnings():
        # nanmedian warns on an all-missing ring; those days are masked below anyway.
        warnings.simplefilter(action="ignore", category=RuntimeWarning)
        median = np.nanmedian(a=ring, axis=2)

    required = np.maximum(np.ceil(MIN_OBSERVED_SURROUNDING_FRACTION * n_existing), 1)
    median[n_observed < required[np.newaxis, :]] = np.nan
    return median, n_observed


# =============================================================================
# Step 5. Daily table and monthly means
# =============================================================================

def build_daily_table(
    pass_name: str,
    pixels: StationPixels,
    smap_pixel: np.ndarray,
    smap_flag: np.ndarray,
    smap_surrounding: np.ndarray,
    n_surrounding_observed: np.ndarray,
    n_surrounding_existing: np.ndarray,
    has_smap_file: np.ndarray,
) -> pd.DataFrame:
    """One row per day and station pixel of one pass, with every series and filter."""
    n_days, n_pixels = smap_pixel.shape

    # Matrices are flattened row by row (day by day), so the date repeats
    # n_pixels times and the pixel list repeats n_days times.
    columns: dict[str, np.ndarray] = {
        "date": np.repeat(a=DATES.to_numpy(), repeats=n_pixels),
        "pass": np.full(shape=n_days * n_pixels, fill_value=pass_name),
        cfg.KEY: np.tile(A=np.asarray(a=pixels.keys, dtype=object), reps=n_days),
        "stations": np.tile(A=np.asarray(a=pixels.stations, dtype=object), reps=n_days),
        f"n_stations_{MONTHLY_IEM_COLUMN}": pixels.n_stations.ravel(),
    }
    for column, matrix in pixels.soil_water.items():
        columns[iem_column_name(column=column)] = matrix.ravel()
    columns.update(
        {
            f"{SOIL_TEMPERATURE_COLUMN}_min_c": pixels.soil_temperature_min_c.ravel(),
            "precip_mm": pixels.precip_mm.ravel(),
            "precip_previous_day_mm": pixels.precip_previous_day_mm.ravel(),
            "warm": pixels.warm.ravel(),
            "dry": pixels.dry.ravel(),
            "smap_pixel": smap_pixel.ravel(),
            FLAG_COLUMN: smap_flag.ravel(),
            "smap_surrounding_median": smap_surrounding.ravel(),
            "n_surrounding_observed": n_surrounding_observed.ravel(),
            "n_surrounding_pixels": np.tile(A=n_surrounding_existing, reps=n_days),
            "has_smap_file": np.repeat(a=has_smap_file, repeats=n_pixels),
        }
    )
    daily = pd.DataFrame(data=columns)

    iem_monthly = daily[iem_column_name(column=MONTHLY_IEM_COLUMN)]
    daily["used_in_monthly_means"] = (
        iem_monthly.notna()
        & daily["smap_pixel"].notna()
        & daily["smap_surrounding_median"].notna()
        & daily["warm"]
        & daily["dry"]
    )
    daily["year"] = daily["date"].dt.year
    daily["month"] = daily["date"].dt.month

    # Keep the rows that hold at least one soil water value; the others carry
    # nothing to compare.
    value_columns = [iem_column_name(column=column) for column in pixels.soil_water] + ["smap_pixel", "smap_surrounding_median"]
    return daily.loc[daily[value_columns].notna().any(axis=1)].reset_index(drop=True)


def monthly_by_station_pixel(daily: pd.DataFrame) -> pd.DataFrame:
    """Monthly mean of each series per station pixel, over the days used for the monthly means."""
    iem_column = iem_column_name(column=MONTHLY_IEM_COLUMN)
    used = daily.loc[daily["used_in_monthly_means"]]
    if used.empty:
        return pd.DataFrame(columns=["pass", "year", "month", cfg.KEY, "stations", "n_days", IEM_SERIES, PIXEL_SERIES, SURROUNDING_SERIES, "enough_days"])

    monthly = used.groupby(by=["pass", "year", "month", cfg.KEY], as_index=False).agg(
        stations=("stations", "first"),
        n_days=("date", "size"),
        **{
            IEM_SERIES: (iem_column, "mean"),
            PIXEL_SERIES: (SMAP_SERIES_COLUMNS[PIXEL_SERIES], "mean"),
            SURROUNDING_SERIES: (SMAP_SERIES_COLUMNS[SURROUNDING_SERIES], "mean"),
        },
    )
    monthly["enough_days"] = monthly["n_days"] >= MIN_DAYS_PER_PIXEL_MONTH
    return monthly


def monthly_summary(by_pixel: pd.DataFrame) -> pd.DataFrame:
    """Median and quartiles across station pixels, for every pass, year, and month.

    Only station pixel months with at least MIN_DAYS_PER_PIXEL_MONTH days
    count. A month with fewer than MIN_PIXELS_PER_MONTH such pixels keeps its
    counts, but its values are left empty and it is not drawn.
    """
    grid = pd.MultiIndex.from_product(iterables=[cfg.PASSES, ANALYSIS_YEARS, range(1, 13)], names=["pass", "year", "month"])
    enough = by_pixel.loc[by_pixel["enough_days"]] if not by_pixel.empty else by_pixel
    groups = enough.groupby(by=["pass", "year", "month"])

    summary = pd.DataFrame(index=grid)
    summary["n_station_pixels"] = groups.size().reindex(index=grid).fillna(value=0).astype(dtype=int)
    summary["n_days_total"] = groups["n_days"].sum().reindex(index=grid).fillna(value=0).astype(dtype=int)
    summary["median_days_per_pixel"] = groups["n_days"].median().reindex(index=grid)
    for series in SERIES_ORDER:
        summary[f"{series}_median"] = groups[series].median().reindex(index=grid)
        summary[f"{series}_q25"] = groups[series].quantile(q=0.25).reindex(index=grid)
        summary[f"{series}_q75"] = groups[series].quantile(q=0.75).reindex(index=grid)

    summary["drawn"] = summary["n_station_pixels"] >= MIN_PIXELS_PER_MONTH
    value_columns = [f"{series}_{statistic}" for series in SERIES_ORDER for statistic in ["median", "q25", "q75"]]
    summary.loc[~summary["drawn"], value_columns] = np.nan
    return summary.reset_index()


# =============================================================================
# Step 6. Lag
# =============================================================================

def drift_removed(matrix: np.ndarray, keep: np.ndarray) -> np.ndarray:
    """Each column minus its centered running mean, after removing the days that are not kept.

    Removing the cold days first keeps them out of the running mean as well.
    """
    kept = np.where(keep, matrix, np.nan)
    running_mean = (
        pd.DataFrame(data=kept)
        .rolling(window=RUNNING_MEAN_WINDOW_DAYS, center=True, min_periods=MIN_VALUES_IN_RUNNING_MEAN)
        .mean()
        .to_numpy(dtype=float)
    )
    return kept - running_mean


def shift_days(values: np.ndarray, lag: int, fill) -> np.ndarray:
    """values moved so that result[t] = values[t + lag]; days beyond the ends get fill."""
    result = np.full_like(values, fill_value=fill)
    if lag > 0:
        result[:-lag] = values[lag:]
    elif lag < 0:
        result[-lag:] = values[:lag]
    else:
        result[:] = values
    return result


def correlation_by_column(first: np.ndarray, second: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Pearson correlation of every column pair over the rows where both are finite.

    Returns the correlation (NaN with fewer than 3 pairs or no variation) and
    the number of pairs, per column.
    """
    valid = np.isfinite(first) & np.isfinite(second)
    n_pairs = valid.sum(axis=0)
    safe_n = np.maximum(n_pairs, 1)

    first_valid = np.where(valid, first, 0.0)
    second_valid = np.where(valid, second, 0.0)
    first_centered = np.where(valid, first_valid - first_valid.sum(axis=0) / safe_n, 0.0)
    second_centered = np.where(valid, second_valid - second_valid.sum(axis=0) / safe_n, 0.0)

    covariance = (first_centered * second_centered).sum(axis=0)
    spread = np.sqrt((first_centered ** 2).sum(axis=0) * (second_centered ** 2).sum(axis=0))
    with np.errstate(invalid="ignore", divide="ignore"):
        correlation = np.where((n_pairs >= 3) & (spread > 0), covariance / spread, np.nan)
    return correlation, n_pairs


def lag_window(year: int | None) -> np.ndarray:
    """Days of DATES inside the lag window of one year, or of every year when year is None."""
    in_window = np.zeros(shape=len(DATES), dtype=bool)
    for window_year in ANALYSIS_YEARS if year is None else [year]:
        start = pd.Timestamp(year=window_year, month=LAG_WINDOW_START[0], day=LAG_WINDOW_START[1])
        end = pd.Timestamp(year=window_year, month=LAG_WINDOW_END[0], day=LAG_WINDOW_END[1])
        in_window |= np.asarray((DATES >= start) & (DATES <= end))
    return in_window


def lag_correlations(smap_anomaly: np.ndarray, iem_anomaly: np.ndarray, in_window: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Correlation of SMAP on day t with the station on day t + lag, per lag and station pixel.

    Both days of a pair must be inside the window. Returns lags by station
    pixels arrays of correlations and pair counts.
    """
    correlations = np.full(shape=(len(LAG_DAYS), smap_anomaly.shape[1]), fill_value=np.nan)
    pair_counts = np.zeros(shape=(len(LAG_DAYS), smap_anomaly.shape[1]), dtype=int)

    for lag_number, lag in enumerate(LAG_DAYS):
        iem_later = shift_days(values=iem_anomaly, lag=lag, fill=np.nan)
        later_in_window = shift_days(values=in_window, lag=lag, fill=False)
        both_in_window = (in_window & later_in_window)[:, np.newaxis]
        correlations[lag_number], pair_counts[lag_number] = correlation_by_column(
            first=np.where(both_in_window, smap_anomaly, np.nan),
            second=np.where(both_in_window, iem_later, np.nan),
        )

    return correlations, pair_counts


def best_lag(lags: list[int], correlations: np.ndarray) -> tuple[float, float]:
    """The lag with the highest correlation (ties go to the shortest lag), and that correlation."""
    candidates = [(-correlation, abs(lag), lag) for lag, correlation in zip(lags, correlations) if np.isfinite(correlation)]
    if not candidates:
        return np.nan, np.nan
    _, _, lag = min(candidates)
    return float(lag), float(correlations[lags.index(lag)])


LAG_CURVE_COLUMNS = [
    "pass", "period", "iem_column", "smap_series", "lag_days", "median_correlation",
    "q25_correlation", "q75_correlation", "n_station_pixels", "median_pairs_per_pixel",
]
LAG_BEST_COLUMNS = [
    "pass", "period", "iem_column", "smap_series", "best_lag_days", "median_correlation_at_best_lag",
    "median_correlation_at_lag_0", "n_station_pixels", "pixel_best_lag_q25", "pixel_best_lag_median", "pixel_best_lag_q75",
]


def lag_analysis(
    pass_name: str,
    pixels: StationPixels,
    lag_columns: list[str],
    smap_series: dict[str, np.ndarray],
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Lag curves and best lags of one pass, for every station depth, SMAP series, and period."""
    curve_rows: list[dict] = []
    best_rows: list[dict] = []
    periods: list[tuple[str, int | None]] = [(str(year), year) for year in ANALYSIS_YEARS] + [(ALL_YEARS_PERIOD, None)]

    for iem_column in lag_columns:
        # Each series keeps only its own warm days, so a pair (t, t + lag)
        # needs warm soil on both days.
        iem_anomaly = drift_removed(matrix=pixels.soil_water[iem_column], keep=pixels.warm)
        for series, smap_values in smap_series.items():
            smap_anomaly = drift_removed(matrix=smap_values, keep=pixels.warm)

            for period, year in periods:
                correlations, pair_counts = lag_correlations(
                    smap_anomaly=smap_anomaly, iem_anomaly=iem_anomaly, in_window=lag_window(year=year)
                )
                # The same station pixels at every lag: those with enough pairs at all of them.
                common = (pair_counts >= MIN_PAIRS_PER_PIXEL).all(axis=0)
                n_common = int(common.sum())

                if n_common >= MIN_PIXELS_FOR_LAG:
                    selected = correlations[:, common]          # lags x common station pixels
                    with warnings.catch_warnings():
                        # A lag where every pixel's correlation is missing gives a
                        # missing median; the warning about it is not needed.
                        warnings.simplefilter(action="ignore", category=RuntimeWarning)
                        median_curve = np.nanmedian(a=selected, axis=1)
                        q25_curve = np.nanquantile(a=selected, q=0.25, axis=1)
                        q75_curve = np.nanquantile(a=selected, q=0.75, axis=1)
                    # The best lag of every station pixel on its own shows whether
                    # the station pixels agree with the median curve.
                    pixel_best = np.asarray(
                        a=[best_lag(lags=LAG_DAYS, correlations=selected[:, column])[0] for column in range(n_common)],
                        dtype=float,
                    )
                    pixel_best = pixel_best[np.isfinite(pixel_best)]
                else:
                    median_curve = np.full(shape=len(LAG_DAYS), fill_value=np.nan)
                    q25_curve = median_curve
                    q75_curve = median_curve
                    pixel_best = np.empty(shape=0)

                for lag_number, lag in enumerate(LAG_DAYS):
                    curve_rows.append(
                        {
                            "pass": pass_name,
                            "period": period,
                            "iem_column": iem_column,
                            "smap_series": series,
                            "lag_days": lag,
                            "median_correlation": median_curve[lag_number],
                            "q25_correlation": q25_curve[lag_number],
                            "q75_correlation": q75_curve[lag_number],
                            "n_station_pixels": n_common,
                            "median_pairs_per_pixel": float(np.median(a=pair_counts[lag_number, common])) if n_common else np.nan,
                        }
                    )

                lag, correlation = best_lag(lags=LAG_DAYS, correlations=median_curve)
                best_rows.append(
                    {
                        "pass": pass_name,
                        "period": period,
                        "iem_column": iem_column,
                        "smap_series": series,
                        "best_lag_days": lag,
                        "median_correlation_at_best_lag": correlation,
                        "median_correlation_at_lag_0": median_curve[LAG_DAYS.index(0)],
                        "n_station_pixels": n_common,
                        "pixel_best_lag_q25": float(np.quantile(a=pixel_best, q=0.25)) if pixel_best.size else np.nan,
                        "pixel_best_lag_median": float(np.median(a=pixel_best)) if pixel_best.size else np.nan,
                        "pixel_best_lag_q75": float(np.quantile(a=pixel_best, q=0.75)) if pixel_best.size else np.nan,
                    }
                )

    return pd.DataFrame(data=curve_rows, columns=LAG_CURVE_COLUMNS), pd.DataFrame(data=best_rows, columns=LAG_BEST_COLUMNS)


# =============================================================================
# Periods without SMAP data
# =============================================================================

def runs_of_true(mask: np.ndarray) -> list[tuple[int, int]]:
    """First and last index of every run of consecutive True values."""
    padded = np.concatenate(([False], np.asarray(a=mask, dtype=bool), [False]))
    changes = np.flatnonzero(a=padded[1:] != padded[:-1])
    return [(int(start), int(stop) - 1) for start, stop in zip(changes[0::2], changes[1::2])]


def periods_without_smap(smap: SmapPass) -> list[tuple[pd.Timestamp, pd.Timestamp]]:
    """Runs of at least MIN_DAYS_TO_SHADE days with no SMAP file or no complete table.

    A day whose table exists but has no observed pixel is a normal revisit gap
    of the swath, not an outage, and is not part of a run.
    """
    no_data = ~smap.has_table | (smap.has_smap_file == 0.0)
    return [
        (DATES[start], DATES[stop])
        for start, stop in runs_of_true(mask=no_data)
        if stop - start + 1 >= MIN_DAYS_TO_SHADE
    ]


# =============================================================================
# Step 7. Figures
# =============================================================================

def journal_style() -> dict:
    """matplotlib settings for figures at journal size (8 pt text)."""
    return {
        "font.size": FONT_SIZE_PT,
        "axes.labelsize": FONT_SIZE_PT,
        "xtick.labelsize": FONT_SIZE_PT - 0.5,
        "ytick.labelsize": FONT_SIZE_PT - 0.5,
        "legend.fontsize": FONT_SIZE_PT - 0.5,
        "axes.linewidth": 0.6,
        "xtick.major.width": 0.6,
        "ytick.major.width": 0.6,
        "grid.linewidth": 0.4,
    }


def month_position(date: pd.Timestamp) -> float:
    """Position of a date on the month axis, where month m spans m - 0.5 to m + 0.5."""
    return date.month - 0.5 + (date.day - 1) / date.days_in_month


def lag_text(row: pd.Series | None) -> str:
    """Panel text of the 12 in lag at the station pixel, for example "IEM lags by 2 d (r = 0.71)"."""
    if row is None or not np.isfinite(row["best_lag_days"]):
        return "Lag not estimated"
    lag = int(row["best_lag_days"])
    correlation = f"(r = {row['median_correlation_at_best_lag']:.2f})"
    if lag > 0:
        return f"IEM lags by {lag} d {correlation}"
    if lag < 0:
        return f"IEM leads by {-lag} d {correlation}"
    return f"No lag {correlation}"


def shared_y_limits(summary: pd.DataFrame) -> tuple[float, float] | None:
    """One y range for every yearly figure, with room at the top for the panel text."""
    columns = [f"{series}_median" for series in SERIES_ORDER]
    values = summary[columns].to_numpy(dtype=float)
    values = values[np.isfinite(values)]
    if values.size == 0:
        return None
    low, high = float(values.min()), float(values.max())
    span = max(high - low, 0.05)
    return low - 0.08 * span, high + 0.35 * span


def plot_year(
    year: int,
    summary: pd.DataFrame,
    lag_best: pd.DataFrame,
    no_smap_runs: dict[str, list[tuple[pd.Timestamp, pd.Timestamp]]],
    y_limits: tuple[float, float],
) -> list[Path]:
    """Monthly medians of the three series in one year, AM and PM side by side."""
    with plt.rc_context(rc=journal_style()):
        figure, axes = plt.subplots(nrows=1, ncols=len(cfg.PASSES), figsize=(FIGURE_WIDTH_IN, FIGURE_HEIGHT_IN), sharey=True)
        axes = np.ravel(a=axes)
        any_shading = False

        for axis, pass_name in zip(axes, cfg.PASSES):
            rows = summary.loc[(summary["pass"] == pass_name) & (summary["year"] == year)].sort_values(by="month")

            # Shade every run without SMAP data that touches this year, clipped to the year.
            for start, end in no_smap_runs.get(pass_name, []):
                if end.year < year or start.year > year:
                    continue
                start = max(start, pd.Timestamp(year=year, month=1, day=1))
                end = min(end, pd.Timestamp(year=year, month=12, day=31))
                axis.axvspan(
                    xmin=month_position(date=start),
                    xmax=month_position(date=end) + 1.0 / end.days_in_month,
                    color=NO_SMAP_SHADE_COLOR,
                    linewidth=0,
                    zorder=0,
                )
                any_shading = True

            # NaN months break the line, so months without enough data show as gaps.
            for series in SERIES_ORDER:
                axis.plot(
                    rows["month"].to_numpy(),
                    rows[f"{series}_median"].to_numpy(dtype=float),
                    linewidth=1.0,
                    markersize=3.2,
                    markeredgewidth=0.6,
                    zorder=3,
                    **SERIES_STYLE[series],
                )

            match = lag_best.loc[
                (lag_best["pass"] == pass_name)
                & (lag_best["period"] == str(year))
                & (lag_best["iem_column"] == MONTHLY_IEM_COLUMN)
                & (lag_best["smap_series"] == PIXEL_SERIES)
            ]
            axis.text(x=0.03, y=0.95, s=PASS_LABELS[pass_name], transform=axis.transAxes, ha="left", va="top", fontweight="bold")
            axis.text(
                x=0.97, y=0.95, s=lag_text(row=match.iloc[0] if not match.empty else None),
                transform=axis.transAxes, ha="right", va="top", fontsize=FONT_SIZE_PT - 1,
            )

            axis.set_xlim(left=0.5, right=12.5)
            axis.set_xticks(ticks=range(1, 13), labels=MONTH_LETTERS)
            axis.set_xlabel(xlabel=str(year))
            axis.set_ylim(bottom=y_limits[0], top=y_limits[1])
            axis.grid(visible=True, axis="y", alpha=0.25)
            axis.grid(visible=False, axis="x")

        axes[0].set_ylabel(ylabel=f"Soil moisture ({SOIL_MOISTURE_UNIT})")

        handles = [
            Line2D(xdata=[], ydata=[], linewidth=1.0, markersize=3.2, label=SERIES_LABELS[series], **SERIES_STYLE[series])
            for series in SERIES_ORDER
        ]
        if any_shading:
            handles.append(Patch(facecolor=NO_SMAP_SHADE_COLOR, edgecolor="none", label="No SMAP data"))
        figure.tight_layout(w_pad=0.6)
        figure.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, 0.0), ncol=len(handles), frameon=False)

        return save_figure(figure=figure, output_stem=FIG_DIR / f"monthly_{year}")


def plot_lag_curves(curves: pd.DataFrame) -> list[Path] | None:
    """Median lag curves of the 12 in station soil water against SMAP at the station pixel."""
    selected = curves.loc[(curves["iem_column"] == MONTHLY_IEM_COLUMN) & (curves["smap_series"] == PIXEL_SERIES)]
    if selected["median_correlation"].notna().sum() == 0:
        return None

    # Colors are fixed per year (the same year has the same color in every run);
    # only years with a curve in at least one panel get a legend entry.
    year_colors = dict(zip([str(year) for year in ANALYSIS_YEARS], viridis_colors(n=len(ANALYSIS_YEARS), start=0.0, stop=0.85)))
    drawn_periods: set[str] = set()

    with plt.rc_context(rc=journal_style()):
        figure, axes = plt.subplots(nrows=1, ncols=len(cfg.PASSES), figsize=(FIGURE_WIDTH_IN, FIGURE_HEIGHT_IN), sharey=True)
        axes = np.ravel(a=axes)

        for axis, pass_name in zip(axes, cfg.PASSES):
            rows = selected.loc[selected["pass"] == pass_name]
            axis.axvline(x=0, color=REFERENCE_LINE_COLOR, linewidth=0.6, zorder=1)
            for period, color in [*year_colors.items(), (ALL_YEARS_PERIOD, POINT_SENSOR_COLOR)]:
                curve = rows.loc[rows["period"] == period].sort_values(by="lag_days")
                if curve["median_correlation"].notna().sum() == 0:
                    continue
                is_all_years = period == ALL_YEARS_PERIOD
                drawn_periods.add(period)
                axis.plot(
                    curve["lag_days"].to_numpy(),
                    curve["median_correlation"].to_numpy(dtype=float),
                    color=color,
                    linewidth=1.6 if is_all_years else 0.8,
                    zorder=4 if is_all_years else 3,
                )
                if is_all_years:
                    lag, correlation = best_lag(lags=curve["lag_days"].tolist(), correlations=curve["median_correlation"].to_numpy(dtype=float))
                    axis.plot([lag], [correlation], color=color, marker="o", markersize=3.5, linestyle="none", zorder=5)
            axis.text(x=0.03, y=0.95, s=PASS_LABELS[pass_name], transform=axis.transAxes, ha="left", va="top", fontweight="bold")
            axis.set_xlabel(xlabel=f"Days the IEM {IEM_SOIL_WATER_LABELS[MONTHLY_IEM_COLUMN]} soil water follows SMAP")
            axis.set_xlim(left=min(LAG_DAYS), right=max(LAG_DAYS))
            axis.grid(visible=True, alpha=0.25)

        axes[0].set_ylabel(ylabel="Median correlation")
        handles = [
            Line2D(xdata=[], ydata=[], color=color, linewidth=0.8, label=period)
            for period, color in year_colors.items()
            if period in drawn_periods
        ]
        if ALL_YEARS_PERIOD in drawn_periods:
            handles.append(
                Line2D(xdata=[], ydata=[], color=POINT_SENSOR_COLOR, linewidth=1.6, marker="o", markersize=3.5, label=f"{ALL_YEARS_PERIOD}, best lag marked")
            )
        figure.tight_layout(w_pad=0.6)
        figure.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, 0.0), ncol=min(len(handles), 7), frameon=False)

        return save_figure(figure=figure, output_stem=FIG_DIR / "lag_curves")


# =============================================================================
# Report
# =============================================================================

def format_table(frame: pd.DataFrame) -> list[str]:
    """A table as indented text lines."""
    if frame.empty:
        return ["    (none)"]
    return ["    " + line for line in frame.to_string(index=False).splitlines()]


def write_report(
    station_notes: dict,
    assignment_notes: dict,
    station_table: pd.DataFrame,
    pixels: StationPixels,
    smap_notes: dict[str, dict],
    no_smap_runs: dict[str, list[tuple[pd.Timestamp, pd.Timestamp]]],
    daily: pd.DataFrame,
    summary: pd.DataFrame,
    lag_best: pd.DataFrame,
    lag_columns: list[str],
    figures: list[Path],
) -> None:
    """Write station_smap_relationship_report.txt."""
    lines: list[str] = ["05 IEM stations versus SMAP at their pixels", "=" * 78, ""]

    lines += [
        "1. Settings",
        "-" * 78,
        f"    years                          {ALL_YEARS_PERIOD}",
        f"    monthly comparison             IEM {MONTHLY_IEM_COLUMN} ({IEM_SOIL_WATER_LABELS[MONTHLY_IEM_COLUMN]})",
        f"    lag depths                     {', '.join(lag_columns)}",
        f"    warm day                       {SOIL_TEMPERATURE_COLUMN} above {MIN_SOIL_TEMPERATURE_C} C at every reporting station in the pixel",
        f"    dry day (monthly means only)   {PRECIP_COLUMN} below {DRY_DAY_MAX_PRECIP_MM} mm on the day and the day before "
        "at every reporting station",
        "    a day missing the temperature or the precipitation at every station of the pixel is left out",
        f"    SMAP quality                   {'recommended quality only' if USE_RECOMMENDED_QUALITY_ONLY else 'every observed pixel'}",
        f"    surrounding pixels             ring width {SURROUNDING_RING_WIDTH}, median when at least "
        f"{MIN_OBSERVED_SURROUNDING_FRACTION:.0%} observed",
        f"    monthly mean                   at least {MIN_DAYS_PER_PIXEL_MONTH} days per station pixel, "
        f"drawn with at least {MIN_PIXELS_PER_MONTH} station pixels",
        f"    lag window                     {LAG_WINDOW_START[0]:02d}-{LAG_WINDOW_START[1]:02d} to "
        f"{LAG_WINDOW_END[0]:02d}-{LAG_WINDOW_END[1]:02d}, lags {min(LAG_DAYS)} to {max(LAG_DAYS)} days",
        f"    drift removal                  centered {RUNNING_MEAN_WINDOW_DAYS}-day running mean "
        f"(at least {MIN_VALUES_IN_RUNNING_MEAN} values)",
        f"    lag curve                      at least {MIN_PAIRS_PER_PIXEL} pairs per station pixel at every lag, "
        f"at least {MIN_PIXELS_FOR_LAG} station pixels",
        "",
    ]

    inside = station_table.loc[station_table[cfg.KEY] != OUTSIDE_LATTICE]
    outside = station_table.loc[station_table[cfg.KEY] == OUTSIDE_LATTICE]
    moved = station_table.loc[station_table[cfg.KEY] != OUTSIDE_LATTICE].groupby(by="station")[cfg.KEY].nunique()
    shared = inside.loc[inside["n_stations_in_pixel"] > 1, [cfg.KEY, "stations_in_pixel"]].drop_duplicates()
    lines += [
        "2. Stations and station pixels",
        "-" * 78,
        f"    station file                   {station_notes['station_file']}",
        f"    rows read                      {station_notes['rows_read']}",
        f"    rows without date, station, or location removed   {station_notes['rows_without_date_station_or_location']}",
        f"    repeated station days removed  {station_notes['duplicate_station_days_removed']}",
        f"    rows in the analysis years     {station_notes['rows_used']} "
        f"({assignment_notes['station_rows_inside_lattice']} inside the lattice, "
        f"{assignment_notes['station_rows_outside_lattice']} outside)",
        f"    stations                       {station_table['station'].nunique()} "
        f"({inside['station'].nunique()} inside the lattice)",
        f"    station pixels                 {len(pixels.keys)}",
        f"    stations outside the lattice   {', '.join(sorted(set(outside['station']))) or 'none'}",
        f"    stations in more than one pixel (moved)   {', '.join(moved[moved > 1].index) or 'none'}",
        "    pixels with more than one station (averaged)",
        *format_table(frame=shared),
        "    values removed (IEM code -99, outside IEM_VALID_RANGES)",
    ]
    for column in [*station_notes["soil_water_columns"], SOIL_TEMPERATURE_COLUMN, PRECIP_COLUMN]:
        lines.append(
            f"        {column:<12} {station_notes[f'{column}_missing_code']:>8} code -99   "
            f"{station_notes[f'{column}_out_of_range']:>8} out of range"
        )
    if station_notes["soil_water_columns_skipped"]:
        lines.append(f"    soil water columns not in the station file (skipped)   {', '.join(station_notes['soil_water_columns_skipped'])}")
    lines.append("")

    lines += ["3. SMAP and days used", "-" * 78]
    for pass_name in cfg.PASSES:
        notes = smap_notes[pass_name]
        rows = daily.loc[daily["pass"] == pass_name]
        iem = rows[iem_column_name(column=MONTHLY_IEM_COLUMN)].notna()
        smap = rows["smap_pixel"].notna()
        both = iem & smap
        lines += [
            f"    {PASS_LABELS[pass_name]}",
            f"        complete tables read               {notes['complete_tables']} "
            f"({'from the cache' if notes.get('read_from_cache') else 'read now'})",
            f"        dates with two tables (first kept) {notes['duplicate_dates_skipped']}",
            f"        tables without a flag column       {notes['tables_without_flag_column']}",
            f"        rows with an unknown pixel key     {notes['rows_with_unknown_pixel_key']}",
            f"        SMAP values outside 0 to 1 removed {notes.get('values_outside_0_1_removed', 0)}",
        ]
        if USE_RECOMMENDED_QUALITY_ONLY:
            lines += [
                f"        not recommended quality removed    {notes.get('not_recommended_removed', 0)}",
                f"        observed without a flag removed    {notes.get('values_without_flag_removed', 0)}",
            ]
        lines += [
            f"        station pixel days with IEM {MONTHLY_IEM_COLUMN}          {int(iem.sum())}",
            f"        ... and SMAP at the station pixel             {int(both.sum())}",
            f"        ... and the surrounding median                {int((both & rows['smap_surrounding_median'].notna()).sum())}",
            f"        ... and warm                                   {int((both & rows['smap_surrounding_median'].notna() & rows['warm']).sum())}",
            f"        ... and dry (used in the monthly means)       {int(rows['used_in_monthly_means'].sum())}",
        ]
        flagged = rows.loc[rows["used_in_monthly_means"], FLAG_COLUMN]
        if flagged.notna().any():
            odd = (np.nan_to_num(x=flagged.to_numpy(dtype=float), nan=0.0).astype(dtype=np.int64) & 1) == 1
            lines.append(f"        used days with a not-recommended flag         {int(odd.sum())} ({odd.mean():.0%})")
        runs = no_smap_runs.get(pass_name, [])
        lines.append(f"        runs of {MIN_DAYS_TO_SHADE} or more days without SMAP data (shaded)")
        lines += [f"            {start:%Y-%m-%d} to {end:%Y-%m-%d} ({(end - start).days + 1} days)" for start, end in runs] or ["            none"]
    lines.append("")

    lines += [
        "4. Station pixels per month (monthly means with enough days; '.' = none, months drawn need "
        f"{MIN_PIXELS_PER_MONTH})",
        "-" * 78,
    ]
    for pass_name in cfg.PASSES:
        counts = summary.loc[summary["pass"] == pass_name].pivot(index="year", columns="month", values="n_station_pixels")
        counts = counts.reindex(columns=range(1, 13)).fillna(value=0).astype(dtype=int)
        lines.append(f"    {PASS_LABELS[pass_name]}        " + " ".join(f"{letter:>3}" for letter in MONTH_LETTERS))
        for year, row in counts.iterrows():
            lines.append(f"    {year}      " + " ".join(f"{value:>3}" if value else "  ." for value in row.to_numpy()))
    lines.append("")

    lines += [
        "5. Monthly means, SMAP minus IEM (median across drawn months of the station-pixel medians)",
        "-" * 78,
    ]
    for pass_name in cfg.PASSES:
        rows = summary.loc[(summary["pass"] == pass_name) & summary["drawn"]]
        if rows.empty:
            lines.append(f"    {PASS_LABELS[pass_name]}  no month drawn")
            continue
        pixel_minus_iem = (rows[f"{PIXEL_SERIES}_median"] - rows[f"{IEM_SERIES}_median"]).median()
        around_minus_iem = (rows[f"{SURROUNDING_SERIES}_median"] - rows[f"{IEM_SERIES}_median"]).median()
        around_minus_pixel = (rows[f"{SURROUNDING_SERIES}_median"] - rows[f"{PIXEL_SERIES}_median"]).median()
        lines.append(
            f"    {PASS_LABELS[pass_name]}  station pixel minus IEM {pixel_minus_iem:+.3f}   "
            f"surrounding minus IEM {around_minus_iem:+.3f}   surrounding minus station pixel {around_minus_pixel:+.3f} m3/m3"
        )
    lines.append("")

    lines += [
        "6. Lag of the station soil water behind SMAP (positive = the station follows SMAP)",
        "-" * 78,
    ]
    shown = lag_best.loc[:, LAG_BEST_COLUMNS].rename(columns={
        "best_lag_days": "lag_d",
        "median_correlation_at_best_lag": "r_best",
        "median_correlation_at_lag_0": "r_lag0",
        "n_station_pixels": "pixels",
        "pixel_best_lag_q25": "pix_q25",
        "pixel_best_lag_median": "pix_med",
        "pixel_best_lag_q75": "pix_q75",
    })
    all_years = shown.loc[shown["period"] == ALL_YEARS_PERIOD].drop(columns="period")
    lines.append(f"    {ALL_YEARS_PERIOD} (all windows together)")
    lines += format_table(frame=all_years.round(decimals=2))
    by_year = shown.loc[(shown["period"] != ALL_YEARS_PERIOD) & (shown["iem_column"] == MONTHLY_IEM_COLUMN)]
    lines.append(f"    by year, IEM {MONTHLY_IEM_COLUMN}")
    lines += format_table(frame=by_year.round(decimals=2))
    lines += [
        "    pix_q25, pix_med, pix_q75 are quartiles of the best lag of each station pixel on its own.",
        "    A one-day difference between AM and PM can come from the overpass times (see the script header).",
        "",
        "7. Figures",
        "-" * 78,
        *[f"    {path.relative_to(OUT_DIR)}" for path in figures if path.suffix == ".png"],
        "    Yearly figures. Lines are medians across station pixels of monthly means taken over the same warm, dry",
        "    days for all three series; gaps are months with too few station pixels. The panel text is the lag of",
        f"    the IEM {IEM_SOIL_WATER_LABELS[MONTHLY_IEM_COLUMN]} soil water behind SMAP at the station pixel in that year's lag window.",
        "",
    ]

    REPORT_PATH.write_text(data="\n".join(lines), encoding="utf-8")


# =============================================================================
# Main
# =============================================================================

def parse_arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="IEM station soil water versus SMAP at the station pixels: monthly means and lag.")
    parser.add_argument("--rebuild-cache", action="store_true", help="read the complete tables again even when the cache is up to date")
    parser.add_argument(
        "--workers",
        type=int,
        default=max(1, min(cfg.N_CPUS, 8)),
        help="processes that read the complete tables (default: the CPU cores of the job, at most 8)",
    )
    return parser.parse_args()


def main() -> None:
    arguments = parse_arguments()
    check_settings()
    apply_figure_style()
    for folder in [OUT_DIR, FIG_DIR, CACHE_DIR]:
        folder.mkdir(parents=True, exist_ok=True)

    print("05 IEM stations versus SMAP at their pixels")
    print(f"Output folder: {OUT_DIR}")

    # The lattice with each pixel's grid row and column (from 01).
    lattice = load_lattice_with_grid()
    if abs(lattice.attrs["spacing_m"] - cfg.SMAP_CELL_SIZE_M) > 0.01 * cfg.SMAP_CELL_SIZE_M:
        raise ValueError(f"Lattice spacing {lattice.attrs['spacing_m']:.1f} m differs from SMAP_CELL_SIZE_M; rerun 01.")
    lattice_keys = lattice[cfg.KEY].tolist()

    print("\nStep 1-2: station rows and station pixels")
    rows, soil_water_columns, station_notes = read_station_rows()
    rows, assignment_notes = assign_rows_to_pixels(rows=rows, lattice=lattice)
    station_table = station_pixel_table(rows=rows)
    pixels = build_station_pixels(rows=rows, soil_water_columns=soil_water_columns)
    lag_columns = [column for column in LAG_IEM_COLUMNS if column in soil_water_columns]
    print(f"  {station_table['station'].nunique()} stations, {len(pixels.keys)} station pixels")

    print("\nStep 3-5: SMAP, surrounding pixels, and daily table")
    ring_indices, ring_existing = surrounding_indices(lattice=lattice, center_index=pixels.lattice_index)
    smap_notes: dict[str, dict] = {}
    no_smap_runs: dict[str, list[tuple[pd.Timestamp, pd.Timestamp]]] = {}
    daily_parts: list[pd.DataFrame] = []
    curve_parts: list[pd.DataFrame] = []
    best_parts: list[pd.DataFrame] = []

    for pass_name in cfg.PASSES:
        smap = load_smap_pass(pass_name=pass_name, lattice_keys=lattice_keys, rebuild_cache=arguments.rebuild_cache, workers=arguments.workers)
        values = screen_smap_values(smap=smap)
        smap_notes[pass_name] = smap.notes
        no_smap_runs[pass_name] = periods_without_smap(smap=smap)

        smap_pixel = values[:, pixels.lattice_index]
        smap_around, n_around = surrounding_median(values=values, indices=ring_indices, n_existing=ring_existing)
        daily_parts.append(
            build_daily_table(
                pass_name=pass_name,
                pixels=pixels,
                smap_pixel=smap_pixel,
                smap_flag=smap.flags[:, pixels.lattice_index].astype(dtype=float),
                smap_surrounding=smap_around,
                n_surrounding_observed=n_around,
                n_surrounding_existing=ring_existing,
                has_smap_file=smap.has_smap_file,
            )
        )

        print(f"  {PASS_LABELS[pass_name]}: lag curves")
        curves, best = lag_analysis(
            pass_name=pass_name,
            pixels=pixels,
            lag_columns=lag_columns,
            smap_series={PIXEL_SERIES: smap_pixel, SURROUNDING_SERIES: smap_around},
        )
        curve_parts.append(curves)
        best_parts.append(best)

    daily = pd.concat(objs=daily_parts, ignore_index=True)
    lag_curves = pd.concat(objs=curve_parts, ignore_index=True)
    lag_best = pd.concat(objs=best_parts, ignore_index=True)

    print("\nStep 5: monthly means")
    by_pixel = monthly_by_station_pixel(daily=daily)
    summary = monthly_summary(by_pixel=by_pixel)

    print("\nWriting tables")
    station_table.to_csv(path_or_buf=OUT_DIR / "station_pixel_match.csv", index=False)
    daily.assign(date=daily["date"].dt.strftime(date_format="%Y-%m-%d")).to_csv(
        path_or_buf=OUT_DIR / "daily_station_pixel_series.csv", index=False, float_format="%.5g"
    )
    by_pixel.to_csv(path_or_buf=OUT_DIR / "monthly_by_station_pixel.csv", index=False, float_format="%.5g")
    summary.to_csv(path_or_buf=OUT_DIR / "monthly_summary.csv", index=False, float_format="%.5g")
    lag_curves.to_csv(path_or_buf=OUT_DIR / "lag_curves.csv", index=False, float_format="%.4g")
    lag_best.to_csv(path_or_buf=OUT_DIR / "lag_best.csv", index=False, float_format="%.4g")

    print("\nStep 7: figures")
    figures: list[Path] = []
    y_limits = shared_y_limits(summary=summary)
    for year in ANALYSIS_YEARS:
        if y_limits is None or not summary.loc[summary["year"] == year, "drawn"].any():
            print(f"  {year}: no month with enough data, no figure")
            continue
        figures += plot_year(year=year, summary=summary, lag_best=lag_best, no_smap_runs=no_smap_runs, y_limits=y_limits)
    lag_figure = plot_lag_curves(curves=lag_curves)
    if lag_figure is None:
        print("  lag curves: no curve with enough station pixels, no figure")
    else:
        figures += lag_figure

    write_report(
        station_notes=station_notes,
        assignment_notes=assignment_notes,
        station_table=station_table,
        pixels=pixels,
        smap_notes=smap_notes,
        no_smap_runs=no_smap_runs,
        daily=daily,
        summary=summary,
        lag_best=lag_best,
        lag_columns=lag_columns,
        figures=figures,
    )
    print(f"\nReport: {REPORT_PATH}")
    print(REPORT_PATH.read_text(encoding="utf-8"))


if __name__ == "__main__":
    main()
