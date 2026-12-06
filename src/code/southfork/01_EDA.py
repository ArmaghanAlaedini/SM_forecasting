#!/usr/bin/env python3
"""Exploratory analysis of the South Fork 20-station hourly in situ file.

The input is the hourly network file for one SMAP 36 km pixel, e.g.
``1607_3601_20130101.csv``.  Row 1 holds the column names, row 2 holds the
station number that each per-station column belongs to, and row 3 holds the
metadata line: the UTC offset under ``Hr`` and ``TOY`` (-6, so timestamps are
CST with no daylight saving) and the areal weight of each station under its
own column block.  Data start on row 4 and run hourly with no gaps.

Layout of the 104 data columns:

* 24 network columns: ID, Yr, Mo, Day, Hr, Min, TOY, WASM, WASM2..WASM6, WAST,
  ASM, AST, SWASM, SWAST, SASM, SAST, PA_1, PA_2, Count_SM, Count_ST.
* 20 station blocks of 4 columns each: SM5, ST5, P_1, P_2.

WASM and WASM2 are the weighted areal soil moisture series that the network
validation is quoted at, PA_1 and PA_2 are the weighted areal precipitation
series, SM5 is station soil moisture at 5 cm and ST5 is station soil
temperature at 5 cm.  Fill values are -88 for soil moisture, -99 for soil
temperature and precipitation, and -999 for the unused WASM3..WASM6 slots.  A
network aggregate is also missing, not zero, whenever its station count is
zero, which this script converts to NaN before anything else happens.

What the script produces
------------------------
Tables (CSV)
    01_column_inventory.csv      coverage and range of every network column
    02_station_inventory.csv     weight, coverage and period of every station
    03_daily_network.csv         daily WASM, WASM2, WAST, PA_1, PA_2, rain flag
    04_rainy_day_counts.csv      rainy days and precipitation totals by month
    05_overpass_wasm.csv         WASM at the target UTC hours, exact and window
    06_station_sm_st_relation.csv  SM5 against ST5 per station, all and unfrozen
    07_station_sm_st_lag.csv     lagged correlation of SM5 against ST5
    08_rain_response.csv         daily precipitation against the change in WASM
    09_wasm_variants.csv         WASM2 and ASM checked against WASM
    10_hourly_tidy.csv           optional tidy long station table (--write-tidy)

Figures (PNG)
    01_wasm_precip_timeseries.png   WASM and WASM2 with precipitation, by year
    02_rainy_days.png               rainy days and totals by month
    03_overpass_wasm.png            the two target UTC hours, series and scatter
    04_station_sm_st_scatter.png    20 station panels of SM5 against ST5
    05_station_coverage.png         station by month coverage of SM5
    06_rain_response.png            precipitation against the change in WASM
    07_diurnal_cycle.png            mean diurnal cycle with target hours marked
    08_wasm_variants.png            WASM2 and ASM against WASM, with residuals
    09_station_map.png              only when station coordinates are supplied

report.md collects the headline numbers.

A note on the target hours
--------------------------
The file is in CST, so 06 and 18 UTC are 00 and 12 CST.  SMAP overpasses fall
near 06:00 and 18:00 local solar time, which for this pixel is closer to 12 and
00 UTC.  The default here follows the requested 06 and 18 UTC; pass
``--utc-hours 12 0`` to switch to the local overpass times instead.

Dependencies: pandas, numpy, matplotlib.

Usage
-----
    python 01_explore_southfork_insitu.py
    python 01_explore_southfork_insitu.py --csv /path/1607_3601_20130101.csv
    python 01_explore_southfork_insitu.py --start-year 2020 --utc-hours 6 18
    python 01_explore_southfork_insitu.py --station-coords coords.csv
"""

from __future__ import annotations

import argparse
import os
import re
import sys
from dataclasses import dataclass
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


# ============================================================================
# Schema constants
# ============================================================================

NETWORK_COLUMNS = [
    "ID", "Yr", "Mo", "Day", "Hr", "Min", "TOY",
    "WASM", "WASM2", "WASM3", "WASM4", "WASM5", "WASM6",
    "WAST", "ASM", "AST", "SWASM", "SWAST", "SASM", "SAST",
    "PA_1", "PA_2", "Count_SM", "Count_ST",
]
STATION_BLOCK = ["SM5", "ST5", "P_1", "P_2"]
N_STATIONS = 20
N_DATA_COLUMNS = len(NETWORK_COLUMNS) + N_STATIONS * len(STATION_BLOCK)

FILL_VALUES = (-88.0, -99.0, -999.0)
FILL_TOLERANCE = 0.5

SOIL_MOISTURE_COLUMNS = ["WASM", "WASM2", "ASM", "SWASM", "SASM"]
SOIL_TEMPERATURE_COLUMNS = ["WAST", "AST", "SWAST", "SAST"]
PRECIPITATION_COLUMNS = ["PA_1", "PA_2"]
UNUSED_COLUMNS = ["WASM3", "WASM4", "WASM5", "WASM6"]

LOCAL_UTC_OFFSET_HOURS = -6  # CST, fixed, no daylight saving
FROZEN_SOIL_THRESHOLD_C = 1.0

SEASONS = {
    12: "DJF", 1: "DJF", 2: "DJF",
    3: "MAM", 4: "MAM", 5: "MAM",
    6: "JJA", 7: "JJA", 8: "JJA",
    9: "SON", 10: "SON", 11: "SON",
}
SEASON_ORDER = ["DJF", "MAM", "JJA", "SON"]
SEASON_COLORS = {
    "DJF": "#3B6EA5",
    "MAM": "#4C9A52",
    "JJA": "#C4642B",
    "SON": "#8C5AA8",
}

PLOT_STYLE = {
    "figure.dpi": 120,
    "savefig.dpi": 200,
    "savefig.bbox": "tight",
    "font.size": 9,
    "axes.titlesize": 10,
    "axes.labelsize": 9,
    "axes.grid": True,
    "grid.alpha": 0.25,
    "grid.linewidth": 0.6,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "legend.frameon": False,
}


# ============================================================================
# Configuration
# ============================================================================

@dataclass(frozen=True)
class Settings:
    """Everything the run needs, resolved once from the command line."""

    csv_path: Path
    out_dir: Path
    start_year: int
    end_year: int | None
    rain_threshold_mm: float
    utc_hours: tuple[int, ...]
    window_hours: int
    station_coords: Path | None
    write_tidy: bool

    @property
    def table_dir(self) -> Path:
        return self.out_dir / "tables"

    @property
    def figure_dir(self) -> Path:
        return self.out_dir / "figures"


def find_project_root(start: Path | None = None) -> Path | None:
    """Return the repository root, or None when the script runs standalone."""
    env_root = os.environ.get("SMAP_PROJECT_ROOT")
    if env_root:
        root = Path(env_root).expanduser().resolve()
        return root if root.exists() else None

    base = (start or Path(__file__).resolve()).parent
    for folder in [base, *base.parents]:
        has_src = (folder / "src").is_dir()
        marker = (
            (folder / ".git").exists()
            or (folder / "renv").is_dir()
            or (folder / "environment.yml").exists()
        )
        if has_src and marker:
            return folder
    return None


def default_paths() -> tuple[Path, Path]:
    """Return the default raw and processed South Fork directories."""
    root = find_project_root()
    data_root = (
        Path(os.environ["SMAP_DATA_ROOT"]).expanduser().resolve()
        if os.environ.get("SMAP_DATA_ROOT")
        else (root / "src" / "data" if root else Path.cwd() / "data")
    )
    return data_root / "raw" / "southfork", data_root / "processed" / "southfork"


def resolve_csv_path(explicit: Path | None, raw_dir: Path) -> Path:
    """Use the supplied file, otherwise the newest match in the raw folder."""
    if explicit is not None:
        path = explicit.expanduser().resolve()
        if not path.is_file():
            raise FileNotFoundError(f"Input file not found: {path}")
        return path

    # The network files are named <network>_<pixel>_<start date>.csv, all digits.
    # A bare *_*_*.csv also matched companion files such as south_fork_sites.csv.
    candidates = sorted(
        path for path in raw_dir.glob("*_*_*.csv")
        if re.fullmatch(r"\d+_\d+_\d+", path.stem)
    )
    if not candidates:
        raise FileNotFoundError(
            f"No station files found in {raw_dir}. Pass --csv with an explicit path."
        )
    return candidates[-1]


def parse_args(argv: list[str] | None = None) -> Settings:
    raw_dir, processed_dir = default_paths()

    parser = argparse.ArgumentParser(
        description="Explore the South Fork 20-station hourly in situ file.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--csv", type=Path, default=None, help="Input hourly CSV.")
    parser.add_argument("--raw-dir", type=Path, default=raw_dir, help="Folder searched when --csv is omitted.")
    parser.add_argument("--out-dir", type=Path, default=processed_dir, help="Output folder.")
    parser.add_argument("--start-year", type=int, default=2020, help="First year kept.")
    parser.add_argument("--end-year", type=int, default=None, help="Last year kept; omit for the end of record.")
    parser.add_argument("--rain-threshold", type=float, default=0.2, help="Daily total in mm at or above which a day counts as rainy.")
    parser.add_argument("--utc-hours", type=int, nargs="+", default=[6, 18], help="Target UTC hours for the overpass extraction.")
    parser.add_argument("--window-hours", type=int, default=1, help="Half width in hours of the averaging window around each target hour.")
    parser.add_argument("--station-coords", type=Path, default=None, help="Optional CSV with station, lat, lon for the map.")
    parser.add_argument("--write-tidy", action="store_true", help="Also write the tidy long station table, which is large.")

    args = parser.parse_args(argv)
    return Settings(
        csv_path=resolve_csv_path(args.csv, args.raw_dir.expanduser().resolve()),
        out_dir=args.out_dir.expanduser().resolve(),
        start_year=args.start_year,
        end_year=args.end_year,
        rain_threshold_mm=args.rain_threshold,
        utc_hours=tuple(dict.fromkeys(int(h) % 24 for h in args.utc_hours)),
        window_hours=max(0, args.window_hours),
        station_coords=args.station_coords.expanduser().resolve() if args.station_coords else None,
        write_tidy=args.write_tidy,
    )


# ============================================================================
# Reading
# ============================================================================

def station_column(variable: str, station: int) -> str:
    return f"{variable}_{station:02d}"


def build_column_names() -> list[str]:
    names = list(NETWORK_COLUMNS)
    for station in range(1, N_STATIONS + 1):
        names.extend(station_column(variable, station) for variable in STATION_BLOCK)
    return names


def read_station_weights(csv_path: Path) -> pd.DataFrame:
    """Read station numbers from header row 2 and areal weights from row 3."""
    with csv_path.open() as handle:
        header = [field.strip() for field in handle.readline().split(",")]
        station_row = [field.strip() for field in handle.readline().split(",")]
        meta_row = [field.strip() for field in handle.readline().split(",")]

    if len(header) < N_DATA_COLUMNS:
        raise ValueError(
            f"{csv_path.name}: header has {len(header)} fields, expected at least {N_DATA_COLUMNS}."
        )

    records = []
    for index, station in enumerate(range(1, N_STATIONS + 1)):
        block_start = len(NETWORK_COLUMNS) + 4 * index
        label = station_row[block_start] if block_start < len(station_row) else ""
        weight = meta_row[block_start] if block_start < len(meta_row) else ""
        records.append(
            {
                "station": station,
                "station_label": label or str(station),
                "areal_weight": float(weight) if weight else np.nan,
            }
        )

    weights = pd.DataFrame.from_records(records)
    total = weights["areal_weight"].sum()
    if np.isfinite(total) and not np.isclose(total, 1.0, atol=5e-3):
        print(f"  note: station weights sum to {total:.4f}, not 1.0", file=sys.stderr)
    return weights


def blank_fill_values(frame: pd.DataFrame, columns: list[str]) -> pd.DataFrame:
    """Replace the sentinel fill values with NaN in the given columns."""
    for column in columns:
        values = frame[column].to_numpy(dtype="float64", copy=True)
        mask = np.zeros(values.shape, dtype=bool)
        for fill in FILL_VALUES:
            mask |= np.abs(values - fill) < FILL_TOLERANCE
        values[mask] = np.nan
        frame[column] = values
    return frame


def read_hourly_file(csv_path: Path) -> pd.DataFrame:
    """Read one hourly file into a wide frame with UTC and CST timestamps."""
    names = build_column_names()
    frame = pd.read_csv(
        csv_path,
        skiprows=3,
        header=None,
        skipinitialspace=True,
        usecols=range(N_DATA_COLUMNS),
        names=names,
        dtype={0: "string"},
    )
    frame["ID"] = frame["ID"].str.strip()

    numeric = [column for column in frame.columns if column != "ID"]
    frame[numeric] = frame[numeric].apply(pd.to_numeric, errors="coerce")
    frame = blank_fill_values(frame, numeric)

    time_cst = pd.to_datetime(
        dict(
            year=frame["Yr"].astype(int),
            month=frame["Mo"].astype(int),
            day=frame["Day"].astype(int),
            hour=frame["Hr"].astype(int),
            minute=frame["Min"].fillna(0).astype(int),
        )
    )
    time_utc = time_cst - pd.Timedelta(hours=LOCAL_UTC_OFFSET_HOURS)
    derived = pd.DataFrame(
        {
            "time_cst": time_cst,
            "time_utc": time_utc,
            "date_cst": time_cst.dt.normalize(),
            "hour_utc": time_utc.dt.hour,
            "season": frame["Mo"].astype(int).map(SEASONS),
            "month_start": time_cst.values.astype("datetime64[M]"),
        }
    )
    frame = pd.concat([frame, derived], axis=1)

    # A network aggregate reported with no contributing station is missing.
    no_moisture = frame["Count_SM"].fillna(0) <= 0
    no_temperature = frame["Count_ST"].fillna(0) <= 0
    frame.loc[no_moisture, SOIL_MOISTURE_COLUMNS] = np.nan
    frame.loc[no_temperature, SOIL_TEMPERATURE_COLUMNS] = np.nan

    return frame.sort_values("time_utc").reset_index(drop=True)


def restrict_period(frame: pd.DataFrame, settings: Settings) -> pd.DataFrame:
    keep = frame["Yr"] >= settings.start_year
    if settings.end_year is not None:
        keep &= frame["Yr"] <= settings.end_year
    subset = frame.loc[keep].reset_index(drop=True)
    if subset.empty:
        raise ValueError(
            f"No rows between {settings.start_year} and {settings.end_year or 'end of record'}."
        )
    return subset


# ============================================================================
# Tables
# ============================================================================

def column_inventory(frame: pd.DataFrame) -> pd.DataFrame:
    """Coverage and range of the network columns, with a short description."""
    descriptions = {
        "WASM": "Weighted areal soil moisture, primary (m3/m3)",
        "WASM2": "Weighted areal soil moisture, alternate weighting (m3/m3)",
        "WAST": "Weighted areal soil temperature (degC)",
        "ASM": "Unweighted areal soil moisture (m3/m3)",
        "AST": "Unweighted areal soil temperature (degC)",
        "SWASM": "Standard deviation of weighted areal soil moisture",
        "SWAST": "Standard deviation of weighted areal soil temperature",
        "SASM": "Standard deviation of unweighted areal soil moisture",
        "SAST": "Standard deviation of unweighted areal soil temperature",
        "PA_1": "Weighted areal precipitation, gauge 1 (mm/h)",
        "PA_2": "Weighted areal precipitation, gauge 2 (mm/h)",
        "Count_SM": "Stations reporting soil moisture",
        "Count_ST": "Stations reporting soil temperature",
    }
    for column in UNUSED_COLUMNS:
        descriptions[column] = "Unused slot, fill value only"

    rows = []
    total = len(frame)
    for column, description in descriptions.items():
        series = frame[column]
        valid = series.notna()
        rows.append(
            {
                "column": column,
                "description": description,
                "n_hours": total,
                "n_valid": int(valid.sum()),
                "pct_valid": round(100.0 * valid.mean(), 2),
                "min": series.min(),
                "median": series.median(),
                "mean": series.mean(),
                "max": series.max(),
            }
        )
    return pd.DataFrame(rows)


def station_inventory(
    frame: pd.DataFrame, weights: pd.DataFrame, settings: Settings
) -> pd.DataFrame:
    """Per-station coverage, weight, ranges and rainy-day count."""
    rows = []
    hours = len(frame)
    for station in range(1, N_STATIONS + 1):
        moisture = frame[station_column("SM5", station)]
        temperature = frame[station_column("ST5", station)]
        gauge_1 = frame[station_column("P_1", station)]
        gauge_2 = frame[station_column("P_2", station)]

        valid = moisture.notna()
        daily_rain = frame.groupby("date_cst")[station_column("P_1", station)].sum(min_count=1)
        rows.append(
            {
                "station": station,
                "areal_weight": float(weights.loc[weights["station"] == station, "areal_weight"].iloc[0]),
                "n_hours": hours,
                "sm_valid_hours": int(valid.sum()),
                "sm_pct_valid": round(100.0 * valid.mean(), 2),
                "st_pct_valid": round(100.0 * temperature.notna().mean(), 2),
                "p1_pct_valid": round(100.0 * gauge_1.notna().mean(), 2),
                "p2_pct_valid": round(100.0 * gauge_2.notna().mean(), 2),
                "sm_first": frame.loc[valid, "time_utc"].min(),
                "sm_last": frame.loc[valid, "time_utc"].max(),
                "sm_min": moisture.min(),
                "sm_mean": moisture.mean(),
                "sm_max": moisture.max(),
                "st_min": temperature.min(),
                "st_mean": temperature.mean(),
                "st_max": temperature.max(),
                "p1_total_mm": gauge_1.sum(min_count=1),
                "p2_total_mm": gauge_2.sum(min_count=1),
                "rainy_days_p1": int((daily_rain >= settings.rain_threshold_mm).sum()),
            }
        )
    return pd.DataFrame(rows)


def daily_network(frame: pd.DataFrame, settings: Settings) -> pd.DataFrame:
    """Collapse the hourly network series to CST calendar days."""
    grouped = frame.groupby("date_cst")
    daily = pd.DataFrame(
        {
            "wasm_mean": grouped["WASM"].mean(),
            "wasm_min": grouped["WASM"].min(),
            "wasm_max": grouped["WASM"].max(),
            "wasm_hours": grouped["WASM"].count(),
            "wasm2_mean": grouped["WASM2"].mean(),
            "wast_mean": grouped["WAST"].mean(),
            "asm_mean": grouped["ASM"].mean(),
            "swasm_mean": grouped["SWASM"].mean(),
            "pa1_total_mm": grouped["PA_1"].sum(min_count=1),
            "pa2_total_mm": grouped["PA_2"].sum(min_count=1),
            "pa1_max_hourly_mm": grouped["PA_1"].max(),
            "wet_hours_pa1": grouped["PA_1"].apply(lambda s: int((s > 0).sum())),
            "stations_sm": grouped["Count_SM"].max(),
            "stations_st": grouped["Count_ST"].max(),
        }
    ).reset_index()

    daily["year"] = daily["date_cst"].dt.year
    daily["month"] = daily["date_cst"].dt.month
    daily["season"] = daily["month"].map(SEASONS)
    daily["rainy_pa1"] = daily["pa1_total_mm"] >= settings.rain_threshold_mm
    daily["rainy_pa2"] = daily["pa2_total_mm"] >= settings.rain_threshold_mm
    daily["wasm_change"] = daily["wasm_mean"].diff()
    return daily


def rainy_day_counts(daily: pd.DataFrame, settings: Settings) -> pd.DataFrame:
    """Rainy days and precipitation totals by year and month."""
    grouped = daily.groupby(["year", "month"])
    table = pd.DataFrame(
        {
            "n_days": grouped.size(),
            "rainy_days_pa1": grouped["rainy_pa1"].sum(),
            "rainy_days_pa2": grouped["rainy_pa2"].sum(),
            "pa1_total_mm": grouped["pa1_total_mm"].sum(min_count=1),
            "pa2_total_mm": grouped["pa2_total_mm"].sum(min_count=1),
            "pa1_max_daily_mm": grouped["pa1_total_mm"].max(),
            "wasm_mean": grouped["wasm_mean"].mean(),
            "wasm2_mean": grouped["wasm2_mean"].mean(),
        }
    ).reset_index()
    table["rain_threshold_mm"] = settings.rain_threshold_mm
    table["pct_rainy_pa1"] = (100.0 * table["rainy_days_pa1"] / table["n_days"]).round(2)
    return table


def overpass_table(frame: pd.DataFrame, settings: Settings) -> pd.DataFrame:
    """WASM and WASM2 at each target UTC hour, exact value and window mean."""
    pieces = []
    for hour in settings.utc_hours:
        offsets = range(-settings.window_hours, settings.window_hours + 1)
        window_hours = [(hour + offset) % 24 for offset in offsets]
        window = frame[frame["hour_utc"].isin(window_hours)].copy()

        # Anchor every window on the date of its own target hour, so a window
        # that straddles midnight UTC stays attached to one overpass.
        anchor = window["time_utc"].dt.floor("h")
        shift = ((window["hour_utc"] - hour + 12) % 24) - 12
        window["overpass_utc"] = anchor - pd.to_timedelta(shift, unit="h")

        grouped = window.groupby("overpass_utc")
        piece = pd.DataFrame(
            {
                "wasm_window_mean": grouped["WASM"].mean(),
                "wasm_window_sd": grouped["WASM"].std(),
                "wasm_window_n": grouped["WASM"].count(),
                "wasm2_window_mean": grouped["WASM2"].mean(),
                "wast_window_mean": grouped["WAST"].mean(),
                "pa1_window_mm": grouped["PA_1"].sum(min_count=1),
            }
        ).reset_index()

        exact = frame.loc[
            frame["hour_utc"] == hour,
            ["time_utc", "WASM", "WASM2", "WAST", "Count_SM", "PA_1"],
        ].rename(
            columns={
                "time_utc": "overpass_utc",
                "WASM": "wasm_exact",
                "WASM2": "wasm2_exact",
                "WAST": "wast_exact",
                "Count_SM": "stations_sm",
                "PA_1": "pa1_exact_mm",
            }
        )

        piece = exact.merge(piece, on="overpass_utc", how="outer").sort_values("overpass_utc")
        piece.insert(0, "utc_hour", hour)
        piece.insert(1, "local_hour_cst", (hour + LOCAL_UTC_OFFSET_HOURS) % 24)
        piece["date_utc"] = piece["overpass_utc"].dt.normalize()
        pieces.append(piece)

    table = pd.concat(pieces, ignore_index=True)
    return table.sort_values(["overpass_utc", "utc_hour"]).reset_index(drop=True)


def _fit_and_correlate(x: pd.Series, y: pd.Series) -> dict[str, float]:
    """Pearson, Spearman and an ordinary least squares line of y on x."""
    pair = pd.concat([x.rename("x"), y.rename("y")], axis=1).dropna()
    result = {
        "n": int(len(pair)),
        "pearson_r": np.nan,
        "spearman_r": np.nan,
        "slope": np.nan,
        "intercept": np.nan,
        "r_squared": np.nan,
    }
    if len(pair) < 30 or pair["x"].nunique() < 3:
        return result

    result["pearson_r"] = float(pair["x"].corr(pair["y"]))
    result["spearman_r"] = float(pair["x"].corr(pair["y"], method="spearman"))
    slope, intercept = np.polyfit(pair["x"].to_numpy(), pair["y"].to_numpy(), 1)
    result["slope"] = float(slope)
    result["intercept"] = float(intercept)
    result["r_squared"] = float(result["pearson_r"] ** 2)
    return result


def station_sm_st_relation(frame: pd.DataFrame) -> pd.DataFrame:
    """Soil moisture against soil temperature per station, overall and by season.

    The all-hours fit is reported next to an unfrozen fit, because a 5 cm probe
    reads a frozen-soil artefact rather than liquid water content below about
    1 degC, and that artefact dominates the winter half of the scatter.
    """
    rows = []
    for station in range(1, N_STATIONS + 1):
        moisture = frame[station_column("SM5", station)]
        temperature = frame[station_column("ST5", station)]

        subsets = {"all_hours": slice(None), "unfrozen": temperature >= FROZEN_SOIL_THRESHOLD_C}
        for label, mask in subsets.items():
            stats = _fit_and_correlate(temperature[mask], moisture[mask])
            rows.append({"station": station, "subset": label, **stats})

        for season in SEASON_ORDER:
            mask = frame["season"] == season
            stats = _fit_and_correlate(temperature[mask], moisture[mask])
            rows.append({"station": station, "subset": season, **stats})

    table = pd.DataFrame(rows)
    order = ["all_hours", "unfrozen", *SEASON_ORDER]
    table["subset"] = pd.Categorical(table["subset"], categories=order, ordered=True)
    return table.sort_values(["station", "subset"]).reset_index(drop=True)


def station_sm_st_lag(frame: pd.DataFrame, max_lag: int = 12) -> pd.DataFrame:
    """Correlation of SM5 with ST5 shifted by a range of hourly lags.

    A positive lag means soil temperature leads soil moisture. The series is
    hourly and complete, so a plain shift is a true lag in hours.
    """
    lags = range(-max_lag, max_lag + 1)
    rows = []
    for station in range(1, N_STATIONS + 1):
        moisture = frame[station_column("SM5", station)]
        temperature = frame[station_column("ST5", station)]
        unfrozen = temperature >= FROZEN_SOIL_THRESHOLD_C
        moisture = moisture.where(unfrozen)
        temperature = temperature.where(unfrozen)

        for lag in lags:
            pair = pd.concat(
                [moisture.rename("sm"), temperature.shift(lag).rename("st")], axis=1
            ).dropna()
            correlation = float(pair["sm"].corr(pair["st"])) if len(pair) >= 30 else np.nan
            rows.append(
                {"station": station, "lag_hours": lag, "n": int(len(pair)), "pearson_r": correlation}
            )

    table = pd.DataFrame(rows)
    best = (
        table.dropna(subset=["pearson_r"])
        .assign(abs_r=lambda d: d["pearson_r"].abs())
        .sort_values(["station", "abs_r"], ascending=[True, False])
        .groupby("station")
        .head(1)[["station", "lag_hours", "pearson_r"]]
        .rename(columns={"lag_hours": "best_lag_hours", "pearson_r": "best_r"})
    )
    return table.merge(best, on="station", how="left")


def rain_response(daily: pd.DataFrame) -> pd.DataFrame:
    """Relate daily precipitation to the same-day and next-day change in WASM."""
    table = daily[
        ["date_cst", "year", "season", "pa1_total_mm", "pa2_total_mm", "rainy_pa1", "wasm_mean", "wasm_change"]
    ].copy()
    table["wasm_change_next"] = table["wasm_change"].shift(-1)
    table["wasm_prev"] = table["wasm_mean"].shift(1)

    rows = []
    for label, subset in [("all_days", table), ("rainy_days", table[table["rainy_pa1"]])]:
        for response, name in [
            (subset["wasm_change"], "same_day_wasm_change"),
            (subset["wasm_change_next"], "next_day_wasm_change"),
        ]:
            stats = _fit_and_correlate(subset["pa1_total_mm"], response)
            rows.append({"subset": label, "response": name, **stats})

    summary = pd.DataFrame(rows)
    return summary


def wasm_variant_comparison(frame: pd.DataFrame) -> pd.DataFrame:
    """Check each areal soil moisture variant against WASM.

    WASM2 is worth this check specifically: if it turns out to be an affine
    rescaling of WASM rather than a separate aggregation, the two series carry
    the same information and only one of them belongs in a model.
    """
    rows = []
    reference = frame["WASM"]
    for column in ["WASM2", "ASM"]:
        pair = pd.concat([reference.rename("ref"), frame[column].rename("other")], axis=1).dropna()
        record = {
            "variant": column,
            "n": int(len(pair)),
            "mean": float(pair["other"].mean()) if len(pair) else np.nan,
            "mean_minus_wasm": float((pair["other"] - pair["ref"]).mean()) if len(pair) else np.nan,
            "pearson_r": np.nan,
            "slope_on_wasm": np.nan,
            "intercept_on_wasm": np.nan,
            "r_squared": np.nan,
            "max_abs_residual": np.nan,
            "is_affine_rescaling": False,
        }
        if len(pair) >= 30:
            slope, intercept = np.polyfit(pair["ref"].to_numpy(), pair["other"].to_numpy(), 1)
            residual = pair["other"] - (slope * pair["ref"] + intercept)
            record["pearson_r"] = float(pair["ref"].corr(pair["other"]))
            record["slope_on_wasm"] = float(slope)
            record["intercept_on_wasm"] = float(intercept)
            record["r_squared"] = float(record["pearson_r"] ** 2)
            record["max_abs_residual"] = float(residual.abs().max())
            record["is_affine_rescaling"] = bool(record["r_squared"] > 0.999 and record["max_abs_residual"] < 0.005)
        rows.append(record)
    return pd.DataFrame(rows)


def tidy_station_table(frame: pd.DataFrame, weights: pd.DataFrame) -> pd.DataFrame:
    """Long format: one row per station-hour, only where something is recorded."""
    pieces = []
    for station in range(1, N_STATIONS + 1):
        columns = {station_column(variable, station): variable.lower() for variable in STATION_BLOCK}
        piece = frame[["time_utc", "time_cst", "season", *columns]].rename(columns=columns)
        piece.insert(0, "station", station)
        pieces.append(piece.dropna(subset=["sm5", "st5", "p_1", "p_2"], how="all"))

    tidy = pd.concat(pieces, ignore_index=True)
    return tidy.merge(weights[["station", "areal_weight"]], on="station", how="left")


# ============================================================================
# Figures
# ============================================================================

def figure_wasm_precip(daily: pd.DataFrame, path: Path) -> None:
    """Daily WASM and WASM2 under precipitation bars, one panel per year."""
    years = sorted(daily["year"].unique())
    fig, axes = plt.subplots(len(years), 1, figsize=(11, 2.6 * len(years)), squeeze=False)

    for axis, year in zip(axes[:, 0], years):
        panel = daily[daily["year"] == year]
        axis.plot(panel["date_cst"], panel["wasm_mean"], color="#1F4E79", lw=1.2, label="WASM")
        axis.plot(panel["date_cst"], panel["wasm2_mean"], color="#C4642B", lw=1.0, ls="--", label="WASM2")
        axis.set_ylabel("Soil moisture (m3/m3)")
        axis.set_ylim(0, max(0.45, float(panel[["wasm_mean", "wasm2_mean"]].max().max() or 0.45) * 1.05))
        axis.set_title(f"{year}: daily mean areal soil moisture and precipitation")
        axis.xaxis.set_major_locator(mdates.MonthLocator())
        axis.xaxis.set_major_formatter(mdates.DateFormatter("%b"))

        rain_axis = axis.twinx()
        rain_axis.bar(panel["date_cst"], panel["pa1_total_mm"], color="#6BA3D6", width=1.0, alpha=0.85)
        rain_axis.set_ylim(0, max(10.0, float(panel["pa1_total_mm"].max() or 10.0)) * 3.2)
        rain_axis.invert_yaxis()
        rain_axis.set_ylabel("PA_1 (mm/day)")
        rain_axis.grid(False)

    handles = [
        plt.Line2D([], [], color="#1F4E79", lw=1.4, label="WASM"),
        plt.Line2D([], [], color="#C4642B", lw=1.2, ls="--", label="WASM2"),
        plt.Rectangle((0, 0), 1, 1, color="#6BA3D6", label="PA_1 daily total (right axis, inverted)"),
    ]
    fig.legend(handles=handles, loc="lower center", ncol=3, bbox_to_anchor=(0.5, -0.012))
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    fig.savefig(path)
    plt.close(fig)


MONTH_LABELS = [
    "Jan", "Feb", "Mar", "Apr", "May", "Jun",
    "Jul", "Aug", "Sep", "Oct", "Nov", "Dec",
]
YEAR_COLORS = ["#1F4E79", "#C4642B", "#4C9A52", "#8C5AA8", "#7A7A7A"]


def _year_color(index: int) -> str:
    return YEAR_COLORS[index % len(YEAR_COLORS)]


def _grouped_year_bars(axis, pivot: pd.DataFrame, positions: np.ndarray) -> None:
    """Draw one bar group per month, one bar per year, in a stable colour order."""
    n_years = max(1, pivot.shape[1])
    width = 0.78 / n_years
    for index, year in enumerate(pivot.columns):
        offset = (index - (n_years - 1) / 2) * width
        axis.bar(
            positions + offset,
            pivot[year],
            width=width,
            label=str(year),
            color=_year_color(index),
            edgecolor="white",
            linewidth=0.4,
        )
    axis.set_xticks(positions)
    axis.set_xticklabels(MONTH_LABELS, fontsize=8)
    axis.set_xlim(positions[0] - 0.6, positions[-1] + 0.6)
    axis.margins(x=0.01)


def figure_rainy_days(monthly: pd.DataFrame, daily: pd.DataFrame, path: Path) -> None:
    """Rainy days per month, totals per month, and the daily rainfall spectrum."""
    fig, axes = plt.subplots(1, 3, figsize=(14.5, 4.8), layout="constrained")
    positions = np.arange(1, 13)

    counts = monthly.pivot(index="month", columns="year", values="rainy_days_pa1")
    counts = counts.reindex(positions)
    _grouped_year_bars(axes[0], counts, positions)
    axes[0].set_ylabel("Rainy days")
    axes[0].set_title("Rainy days per month (PA_1)")

    totals = monthly.pivot(index="month", columns="year", values="pa1_total_mm")
    totals = totals.reindex(positions)
    _grouped_year_bars(axes[1], totals, positions)
    axes[1].set_ylabel("Precipitation (mm)")
    axes[1].set_title("Monthly precipitation total")

    # One shared legend under the two bar panels, so no bar is covered.
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(
        handles, labels, loc="outside lower center",
        ncol=max(1, len(labels)), fontsize=9,
    )

    wet = daily.loc[daily["rainy_pa1"], "pa1_total_mm"].dropna()
    bins = np.logspace(
        np.log10(max(wet.min(), 0.1)), np.log10(max(wet.max(), 1.0)), 25
    )
    axes[2].hist(wet, bins=bins, color="#6BA3D6", edgecolor="white", linewidth=0.5)
    axes[2].set_xscale("log")
    median = float(wet.median())
    axes[2].axvline(median, color="#C4642B", linewidth=1.4, linestyle="--")
    axes[2].annotate(
        f"median {median:.1f} mm\n{len(wet)} rainy days",
        xy=(0.97, 0.95), xycoords="axes fraction", ha="right", va="top", fontsize=8.5,
    )
    axes[2].set_xlabel("Daily total (mm, log scale)")
    axes[2].set_ylabel("Days")
    axes[2].set_title("Distribution of rainy-day totals")

    for axis in axes:
        axis.grid(axis="y", alpha=0.25, linewidth=0.6)
        axis.set_axisbelow(True)

    fig.savefig(path)
    plt.close(fig)


def figure_overpass(overpass: pd.DataFrame, settings: Settings, path: Path) -> None:
    """Target-hour WASM as a series, plus exact against window and hour against hour."""
    fig, axes = plt.subplots(1, 3, figsize=(14.5, 4.8), layout="constrained")
    colors = YEAR_COLORS

    for color, hour in zip(colors, settings.utc_hours):
        panel = overpass[overpass["utc_hour"] == hour]
        local = (hour + LOCAL_UTC_OFFSET_HOURS) % 24
        axes[0].plot(
            panel["overpass_utc"], panel["wasm_window_mean"], lw=0.8, color=color,
            label=f"{hour:02d} UTC ({local:02d} CST)",
        )
        axes[1].scatter(
            panel["wasm_exact"], panel["wasm_window_mean"],
            s=7, alpha=0.35, linewidths=0, color=color, label=f"{hour:02d} UTC",
        )

    axes[0].set_ylabel("WASM (m3/m3)")
    axes[0].set_title(f"WASM at the target hours, mean over +/-{settings.window_hours} h")
    axes[0].legend(fontsize=8, loc="upper right")
    # Year ticks with month minor ticks: the quarterly "%Y-%m" labels had to be
    # rotated to fit, which made the axis hard to read.
    axes[0].xaxis.set_major_locator(mdates.YearLocator())
    axes[0].xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    axes[0].xaxis.set_minor_locator(mdates.MonthLocator(bymonth=(4, 7, 10)))
    axes[0].tick_params(axis="x", which="minor", length=3)
    axes[0].set_xlabel("")

    limits = [0, float(np.nanmax(overpass[["wasm_exact", "wasm_window_mean"]].to_numpy()) or 0.4) * 1.05]
    axes[1].plot(limits, limits, color="0.4", lw=0.8, ls="--")
    axes[1].set_xlabel("WASM at the exact hour")
    axes[1].set_ylabel("WASM, window mean")
    axes[1].set_title("Exact hour against window mean")
    axes[1].legend(fontsize=8, loc="upper left")
    axes[1].set_aspect("equal", adjustable="box")

    if len(settings.utc_hours) >= 2:
        first, second = settings.utc_hours[0], settings.utc_hours[1]
        wide = overpass.pivot_table(index="date_utc", columns="utc_hour", values="wasm_window_mean")
        if first in wide and second in wide:
            pair = wide[[first, second]].dropna()
            axes[2].scatter(
                pair[first], pair[second], s=7, alpha=0.35,
                linewidths=0, color="#1F4E79",
            )
            axes[2].plot(limits, limits, color="0.4", lw=0.8, ls="--")
            bias = float((pair[second] - pair[first]).mean())
            correlation = float(pair[first].corr(pair[second]))
            axes[2].set_xlabel(f"WASM at {first:02d} UTC")
            axes[2].set_ylabel(f"WASM at {second:02d} UTC")
            axes[2].set_title(
                f"AM against PM overpass\nn={len(pair)}, r={correlation:.3f}, "
                f"mean diff={bias:+.4f}"
            )
            axes[2].set_aspect("equal", adjustable="box")

    for axis in axes:
        axis.grid(alpha=0.25, linewidth=0.6)
        axis.set_axisbelow(True)

    fig.savefig(path)
    plt.close(fig)


def figure_station_sm_st(frame: pd.DataFrame, relation: pd.DataFrame, path: Path) -> None:
    """One scatter panel per station, colored by season, with the unfrozen fit."""
    fig, axes = plt.subplots(4, 5, figsize=(16, 11), sharex=True, sharey=True)

    for station, axis in zip(range(1, N_STATIONS + 1), axes.ravel()):
        moisture = frame[station_column("SM5", station)]
        temperature = frame[station_column("ST5", station)]

        plotted = False
        for season in SEASON_ORDER:
            mask = frame["season"] == season
            axis.scatter(
                temperature[mask], moisture[mask], s=1.5, alpha=0.25,
                color=SEASON_COLORS[season], linewidths=0, label=season,
            )
            plotted |= bool(moisture[mask].notna().any())

        fit = relation[(relation["station"] == station) & (relation["subset"] == "unfrozen")]
        if not fit.empty and np.isfinite(fit["slope"].iloc[0]):
            slope = fit["slope"].iloc[0]
            intercept = fit["intercept"].iloc[0]
            grid = np.linspace(FROZEN_SOIL_THRESHOLD_C, float(np.nanmax(temperature)), 50)
            axis.plot(grid, slope * grid + intercept, color="black", lw=1.2)
            axis.set_title(
                f"Station {station}  r={fit['pearson_r'].iloc[0]:.2f}  n={int(fit['n'].iloc[0])}",
                fontsize=9,
            )
        else:
            axis.set_title(f"Station {station}  no data", fontsize=9, color="0.45")

        axis.axvline(FROZEN_SOIL_THRESHOLD_C, color="0.6", lw=0.7, ls=":")
        if not plotted:
            axis.set_facecolor("#F5F5F5")

    for axis in axes[-1, :]:
        axis.set_xlabel("ST5 (degC)")
    for axis in axes[:, 0]:
        axis.set_ylabel("SM5 (m3/m3)")

    handles = [
        plt.Line2D([], [], marker="o", ls="", color=SEASON_COLORS[season], label=season, markersize=5)
        for season in SEASON_ORDER
    ]
    handles.append(plt.Line2D([], [], color="black", lw=1.2, label=f"fit, ST5 >= {FROZEN_SOIL_THRESHOLD_C:.0f} degC"))
    fig.legend(handles=handles, loc="lower center", ncol=5, bbox_to_anchor=(0.5, -0.01))
    fig.suptitle("Station soil moisture against soil temperature at 5 cm", y=0.995)
    fig.tight_layout(rect=(0, 0.02, 1, 0.98))
    fig.savefig(path)
    plt.close(fig)


def figure_station_coverage(frame: pd.DataFrame, path: Path) -> None:
    """Station by month heat map of the share of hours with valid SM5."""
    months = sorted(frame["month_start"].unique())
    matrix = np.full((N_STATIONS, len(months)), np.nan)
    for row, station in enumerate(range(1, N_STATIONS + 1)):
        grouped = frame.groupby("month_start")[station_column("SM5", station)].apply(lambda s: s.notna().mean())
        matrix[row, :] = grouped.reindex(months).to_numpy()

    # Months after the last reading are all empty and were eating a third of the
    # width, so the map stops at the last month any station reported.
    reported = np.where(np.nan_to_num(matrix).sum(axis=0) > 0)[0]
    if reported.size:
        last = int(reported[-1])
        matrix = matrix[:, : last + 1]
        months = months[: last + 1]

    fig, axis = plt.subplots(
        figsize=(min(16, 0.30 * len(months) + 4), 6.4), layout="constrained"
    )
    image = axis.imshow(
        100.0 * matrix, aspect="auto", cmap="YlGnBu", vmin=0, vmax=100,
        interpolation="nearest",
    )
    axis.set_yticks(range(N_STATIONS))
    axis.set_yticklabels([f"S{station:02d}" for station in range(1, N_STATIONS + 1)], fontsize=8)
    # Faint cell separators, so a single missing month is visible as a gap.
    axis.set_yticks(np.arange(-0.5, N_STATIONS, 1), minor=True)
    axis.set_xticks(np.arange(-0.5, len(months), 1), minor=True)
    axis.grid(which="major", visible=False)
    axis.grid(which="minor", color="white", linewidth=0.4)
    axis.tick_params(which="minor", length=0)

    labels = pd.to_datetime(months)
    ticks = [index for index, stamp in enumerate(labels) if stamp.month in (1, 4, 7, 10)]
    axis.set_xticks(ticks)
    axis.set_xticklabels([labels[index].strftime("%Y-%m") for index in ticks], rotation=90, fontsize=8)
    axis.set_title("Share of hours with valid SM5, by station and month")
    fig.colorbar(image, ax=axis, label="Valid hours (%)", pad=0.01)
    fig.savefig(path)
    plt.close(fig)


def figure_rain_response(daily: pd.DataFrame, path: Path) -> None:
    """How the daily change in WASM depends on the daily precipitation total."""
    fig, axes = plt.subplots(1, 3, figsize=(14.5, 4.8), layout="constrained")

    wet = daily[daily["pa1_total_mm"] > 0].dropna(subset=["wasm_change"])
    axes[0].scatter(
        wet["pa1_total_mm"], wet["wasm_change"],
        s=9, alpha=0.4, linewidths=0, color="#1F4E79",
    )
    axes[0].axhline(0, color="0.5", lw=0.8)
    # Every point here has rain > 0, so a plain log axis is honest and avoids the
    # negative decade that symlog was drawing on the left of the axis.
    axes[0].set_xscale("log")
    axes[0].set_xlabel("PA_1 daily total (mm, log scale)")
    axes[0].set_ylabel("Change in daily mean WASM")
    axes[0].set_title("Wetting response to rainfall")

    bins = [0, 0.2, 2, 5, 10, 20, 50, 1000]
    labels = ["<0.2", "0.2-2", "2-5", "5-10", "10-20", "20-50", ">50"]
    grouped = daily.dropna(subset=["wasm_change"]).copy()
    grouped["bin"] = pd.cut(grouped["pa1_total_mm"], bins=bins, labels=labels, right=False)
    summary = grouped.groupby("bin", observed=False)["wasm_change"].agg(["mean", "count"])
    axes[1].bar(range(len(summary)), summary["mean"], color="#6BA3D6", edgecolor="white")
    axes[1].set_xticks(range(len(summary)))
    axes[1].set_xticklabels(summary.index.astype(str), fontsize=8)
    axes[1].axhline(0, color="0.5", lw=0.8)
    # The class counts are what make the last bars trustworthy or not.
    for position, (mean, count) in enumerate(
        zip(summary["mean"], summary["count"])
    ):
        if np.isfinite(mean):
            axes[1].annotate(
                f"n={int(count)}",
                xy=(position, mean),
                xytext=(0, 3 if mean >= 0 else -11),
                textcoords="offset points",
                ha="center", fontsize=7, color="0.35",
            )
    axes[1].set_xlabel("PA_1 daily total (mm)")
    axes[1].set_ylabel("Mean change in WASM")
    axes[1].set_title("Mean response by rainfall class")

    for season in SEASON_ORDER:
        panel = daily[daily["season"] == season]
        axes[2].scatter(
            panel["wast_mean"], panel["wasm_mean"],
            s=9, alpha=0.4, linewidths=0,
            color=SEASON_COLORS[season], label=season,
        )
    axes[2].set_xlabel("WAST (degC)")
    axes[2].set_ylabel("WASM (m3/m3)")
    axes[2].set_title("Areal soil moisture against areal soil temperature")
    axes[2].legend(
        fontsize=8, ncol=4, loc="upper center",
        bbox_to_anchor=(0.5, -0.16), markerscale=1.6,
    )

    for axis in axes:
        axis.grid(alpha=0.25, linewidth=0.6)
        axis.set_axisbelow(True)

    fig.savefig(path)
    plt.close(fig)


def figure_diurnal(frame: pd.DataFrame, settings: Settings, path: Path) -> None:
    """Mean diurnal cycle of WASM and WAST in UTC, with the target hours marked."""
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.6), layout="constrained")

    for season in SEASON_ORDER:
        panel = frame[frame["season"] == season]
        moisture = panel.groupby("hour_utc")["WASM"].mean()
        temperature = panel.groupby("hour_utc")["WAST"].mean()
        axes[0].plot(moisture.index, moisture.to_numpy(), color=SEASON_COLORS[season], lw=1.4, label=season)
        axes[1].plot(temperature.index, temperature.to_numpy(), color=SEASON_COLORS[season], lw=1.4, label=season)

    for axis, label in zip(axes, ["WASM (m3/m3)", "WAST (degC)"]):
        for hour in settings.utc_hours:
            axis.axvline(hour, color="0.35", lw=0.9, ls="--")
            axis.annotate(
                f"{hour:02d} UTC = {(hour + LOCAL_UTC_OFFSET_HOURS) % 24:02d} CST",
                xy=(hour, 0.02), xycoords=("data", "axes fraction"),
                rotation=90, fontsize=7, color="0.35", ha="right", va="bottom",
            )
        axis.set_xlabel("Hour (UTC)")
        axis.set_ylabel(label)
        axis.set_xticks(range(0, 24, 3))
    axes[0].set_title("Mean diurnal cycle of areal soil moisture")
    axes[1].set_title("Mean diurnal cycle of areal soil temperature")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside lower center", ncol=len(labels), fontsize=9)

    fig.savefig(path)
    plt.close(fig)


def figure_wasm_variants(frame: pd.DataFrame, variants: pd.DataFrame, path: Path) -> None:
    """WASM against WASM2 and ASM, with the fitted line and its residuals."""
    fig, axes = plt.subplots(1, 3, figsize=(14.5, 4.8), layout="constrained")

    for axis, column, color in [(axes[0], "WASM2", "#C4642B"), (axes[1], "ASM", "#4C9A52")]:
        pair = frame[["WASM", column]].dropna()
        axis.scatter(pair["WASM"], pair[column], s=4, alpha=0.25, color=color, linewidths=0)
        row = variants[variants["variant"] == column]
        if not row.empty and np.isfinite(row["slope_on_wasm"].iloc[0]):
            slope = row["slope_on_wasm"].iloc[0]
            intercept = row["intercept_on_wasm"].iloc[0]
            grid = np.linspace(float(pair["WASM"].min()), float(pair["WASM"].max()), 50)
            axis.plot(grid, slope * grid + intercept, color="black", lw=1.1)
            axis.set_title(
                f"{column} = {slope:.4f} x WASM {intercept:+.4f}\n"
                f"r2={row['r_squared'].iloc[0]:.5f}, max residual {row['max_abs_residual'].iloc[0]:.4f}",
                fontsize=9,
            )
        limits = [0, float(max(pair.max()) if len(pair) else 0.4) * 1.05]
        axis.plot(limits, limits, color="0.55", lw=0.8, ls="--", label="1:1")
        axis.set_xlabel("WASM (m3/m3)")
        axis.set_ylabel(f"{column} (m3/m3)")
        axis.set_aspect("equal", adjustable="box")
        axis.legend(fontsize=8, loc="lower right")

    pair = frame[["WASM", "WASM2"]].dropna()
    row = variants[variants["variant"] == "WASM2"]
    if not pair.empty and not row.empty and np.isfinite(row["slope_on_wasm"].iloc[0]):
        residual = pair["WASM2"] - (row["slope_on_wasm"].iloc[0] * pair["WASM"] + row["intercept_on_wasm"].iloc[0])
        # Residuals are order 1e-4, so plain axis labels ran into each other.
        # Rescaling to units of 1e-4 keeps the ticks to readable integers.
        axes[2].hist(residual * 1e4, bins=60, color="#C4642B", edgecolor="white", linewidth=0.3)
        axes[2].set_xlabel("WASM2 minus its fit on WASM (units of 1e-4 m3/m3)")
        axes[2].set_ylabel("Hours")
        axes[2].set_title(
            "Residual of the WASM2 fit\n"
            f"std {residual.std() * 1e4:.2f}e-4, max |residual| "
            f"{residual.abs().max() * 1e4:.2f}e-4"
        )

    for axis in axes:
        axis.grid(alpha=0.25, linewidth=0.6)
        axis.set_axisbelow(True)

    fig.savefig(path)
    plt.close(fig)


def figure_station_map(stations: pd.DataFrame, coords_path: Path, path: Path) -> bool:
    """Plot stations in plain lon/lat when a coordinate file is supplied."""
    coords = pd.read_csv(coords_path)
    lowered = {column.lower().strip(): column for column in coords.columns}
    station_key = next((lowered[key] for key in ("station", "station_id", "id", "site") if key in lowered), None)
    lat_key = next((lowered[key] for key in ("lat", "latitude", "y") if key in lowered), None)
    lon_key = next((lowered[key] for key in ("lon", "long", "longitude", "x") if key in lowered), None)

    if not all([station_key, lat_key, lon_key]):
        print("  station coordinate file lacks station/lat/lon columns, skipping the map", file=sys.stderr)
        return False

    coords = coords.rename(columns={station_key: "station", lat_key: "lat", lon_key: "lon"})
    coords["station"] = pd.to_numeric(coords["station"], errors="coerce")
    merged = stations.merge(coords[["station", "lat", "lon"]], on="station", how="left").dropna(subset=["lat", "lon"])
    if merged.empty:
        print("  no station in the coordinate file matched, skipping the map", file=sys.stderr)
        return False

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    for axis, column, label, cmap in [
        (axes[0], "sm_mean", "Mean SM5 (m3/m3)", "YlGnBu"),
        (axes[1], "sm_pct_valid", "Valid SM5 hours (%)", "viridis"),
    ]:
        points = axis.scatter(
            merged["lon"], merged["lat"],
            c=merged[column], s=40 + 2400 * merged["areal_weight"].fillna(0),
            cmap=cmap, edgecolor="black", linewidth=0.5,
        )
        for _, row in merged.iterrows():
            axis.annotate(f"{int(row['station'])}", (row["lon"], row["lat"]), fontsize=7, xytext=(4, 4), textcoords="offset points")
        axis.set_xlabel("Longitude")
        axis.set_ylabel("Latitude")
        axis.set_title(label)
        axis.set_aspect("equal", adjustable="datalim")
        fig.colorbar(points, ax=axis, label=label, pad=0.02)

    fig.suptitle("South Fork stations, marker size scaled by areal weight")
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)
    return True


# ============================================================================
# Report
# ============================================================================

def write_report(
    settings: Settings,
    frame: pd.DataFrame,
    daily: pd.DataFrame,
    monthly: pd.DataFrame,
    stations: pd.DataFrame,
    relation: pd.DataFrame,
    lag: pd.DataFrame,
    overpass: pd.DataFrame,
    response: pd.DataFrame,
    variants: pd.DataFrame,
    mapped: bool,
) -> Path:
    lines: list[str] = []
    add = lines.append

    add("# South Fork 20-station in situ exploration")
    add("")
    add(f"* Source file: `{settings.csv_path.name}`")
    add(f"* Pixel ID: {frame['ID'].iloc[0]}")
    add(f"* Period kept: {frame['time_cst'].min():%Y-%m-%d} to {frame['time_cst'].max():%Y-%m-%d} CST")
    add(f"* Hourly records: {len(frame):,} over {daily['date_cst'].nunique():,} days")
    add(f"* Timestamps are CST (UTC{LOCAL_UTC_OFFSET_HOURS:+d}), converted to UTC for the overpass work")
    add(f"* Rain threshold: {settings.rain_threshold_mm} mm per day on PA_1")
    add("")

    add("## Network coverage")
    add("")
    add(f"* WASM present in {100 * frame['WASM'].notna().mean():.1f}% of hours, WASM2 in {100 * frame['WASM2'].notna().mean():.1f}%")
    add(f"* Median stations reporting soil moisture when any report: {frame.loc[frame['Count_SM'] > 0, 'Count_SM'].median():.0f} of {N_STATIONS}")
    add(f"* WASM range {frame['WASM'].min():.3f} to {frame['WASM'].max():.3f}, mean {frame['WASM'].mean():.3f} m3/m3")
    add(f"* WASM2 range {frame['WASM2'].min():.3f} to {frame['WASM2'].max():.3f}, mean {frame['WASM2'].mean():.3f} m3/m3")
    last_moisture = frame.loc[frame["WASM"].notna(), "time_utc"].max()
    if pd.notna(last_moisture) and last_moisture < frame["time_utc"].max() - pd.Timedelta(days=30):
        add(
            f"* Areal soil moisture stops at {last_moisture:%Y-%m-%d %H:%M} UTC even though the file "
            f"runs to {frame['time_utc'].max():%Y-%m-%d}, so the usable soil moisture record is shorter "
            "than the file suggests"
        )
    for _, row in variants.iterrows():
        add(
            f"* {row['variant']} against WASM: r2={row['r_squared']:.5f}, "
            f"{row['variant']} = {row['slope_on_wasm']:.4f} x WASM {row['intercept_on_wasm']:+.4f}, "
            f"largest residual {row['max_abs_residual']:.4f} m3/m3, n={int(row['n']):,}"
        )
        if row["is_affine_rescaling"]:
            add(
                f"  * {row['variant']} is an affine rescaling of WASM, not an independent aggregation. "
                "The two series rank identically, so use one of them as a predictor and keep the other "
                "only if the calibration itself matters."
            )
    add("* WASM3 to WASM6 hold fill values only and carry no information in this period")
    add("")

    add("## Rainfall")
    add("")
    add(f"* Rainy days on PA_1: {int(daily['rainy_pa1'].sum()):,} of {len(daily):,} days ({100 * daily['rainy_pa1'].mean():.1f}%)")
    add(f"* Rainy days on PA_2: {int(daily['rainy_pa2'].sum()):,} ({100 * daily['rainy_pa2'].mean():.1f}%)")
    add("")
    add("| Year | Rainy days (PA_1) | PA_1 total (mm) | PA_2 total (mm) | Wettest day (mm) |")
    add("| --- | --- | --- | --- | --- |")
    for year, group in daily.groupby("year"):
        add(
            f"| {year} | {int(group['rainy_pa1'].sum())} | {group['pa1_total_mm'].sum():.1f} | "
            f"{group['pa2_total_mm'].sum():.1f} | {group['pa1_total_mm'].max():.1f} |"
        )
    add("")

    add("## Target overpass hours")
    add("")
    for hour in settings.utc_hours:
        panel = overpass[overpass["utc_hour"] == hour]
        local = (hour + LOCAL_UTC_OFFSET_HOURS) % 24
        window = panel["wasm_window_mean"]
        add(
            f"* {hour:02d} UTC ({local:02d} CST): {int(window.notna().sum()):,} days with a window mean, "
            f"mean WASM {window.mean():.3f} m3/m3"
        )
    if len(settings.utc_hours) >= 2:
        wide = overpass.pivot_table(index="date_utc", columns="utc_hour", values="wasm_window_mean")
        first, second = settings.utc_hours[0], settings.utc_hours[1]
        if first in wide and second in wide:
            both = wide[[first, second]].dropna()
            add(
                f"* Days with both hours: {len(both):,}, r={both[first].corr(both[second]):.3f}, "
                f"mean {second:02d}-minus-{first:02d} difference {float((both[second] - both[first]).mean()):+.4f} m3/m3"
            )
    add("")

    add("## Station soil moisture against soil temperature")
    add("")
    active = stations[stations["sm_valid_hours"] > 0]
    add(f"* Stations with any SM5 in this period: {len(active)} of {N_STATIONS}")
    empty = stations.loc[stations["sm_valid_hours"] == 0, "station"].tolist()
    if empty:
        add(f"* Stations with no SM5 at all: {', '.join(str(station) for station in empty)}")
    add("")
    add("| Station | Weight | Valid SM5 (%) | r all hours | r unfrozen | Slope unfrozen | Best lag (h) |")
    add("| --- | --- | --- | --- | --- | --- | --- |")
    lag_best = lag.groupby("station")[["best_lag_hours", "best_r"]].first()
    for station in active["station"]:
        row = stations[stations["station"] == station].iloc[0]
        all_hours = relation[(relation["station"] == station) & (relation["subset"] == "all_hours")].iloc[0]
        unfrozen = relation[(relation["station"] == station) & (relation["subset"] == "unfrozen")].iloc[0]
        best = lag_best.loc[station] if station in lag_best.index else pd.Series({"best_lag_hours": np.nan})
        add(
            f"| {int(station)} | {row['areal_weight']:.4f} | {row['sm_pct_valid']:.1f} | "
            f"{all_hours['pearson_r']:.3f} | {unfrozen['pearson_r']:.3f} | {unfrozen['slope']:+.5f} | "
            f"{'' if pd.isna(best['best_lag_hours']) else int(best['best_lag_hours'])} |"
        )
    add("")
    add(
        "The unfrozen column restricts to hours with ST5 at or above "
        f"{FROZEN_SOIL_THRESHOLD_C:.0f} degC, because a 5 cm probe reports an apparent "
        "moisture drop when the soil freezes rather than a real change in liquid water."
    )
    add("")

    add("## Rainfall against the change in areal soil moisture")
    add("")
    add("| Subset | Response | n | Pearson r | Slope per mm |")
    add("| --- | --- | --- | --- | --- |")
    for _, row in response.iterrows():
        add(f"| {row['subset']} | {row['response']} | {int(row['n'])} | {row['pearson_r']:.3f} | {row['slope']:+.6f} |")
    add("")

    add("## Outputs")
    add("")
    for path in sorted(settings.table_dir.glob("*.csv")):
        add(f"* `tables/{path.name}`")
    for path in sorted(settings.figure_dir.glob("*.png")):
        add(f"* `figures/{path.name}`")
    if not mapped:
        add("* No map: this file carries no station coordinates. Pass `--station-coords` to add one.")
    add("")

    report_path = settings.out_dir / "report.md"
    report_path.write_text("\n".join(lines))
    return report_path


# ============================================================================
# Driver
# ============================================================================

def main(argv: list[str] | None = None) -> int:
    settings = parse_args(argv)
    plt.rcParams.update(PLOT_STYLE)
    settings.table_dir.mkdir(parents=True, exist_ok=True)
    settings.figure_dir.mkdir(parents=True, exist_ok=True)

    print(f"Reading {settings.csv_path}")
    weights = read_station_weights(settings.csv_path)
    full = read_hourly_file(settings.csv_path)
    print(f"  {len(full):,} hourly rows, {int(full['Yr'].min())} to {int(full['Yr'].max())}")

    frame = restrict_period(full, settings)
    print(f"  kept {len(frame):,} rows from {settings.start_year} onward")

    print("Building tables")
    columns = column_inventory(frame)
    stations = station_inventory(frame, weights, settings)
    daily = daily_network(frame, settings)
    monthly = rainy_day_counts(daily, settings)
    overpass = overpass_table(frame, settings)
    relation = station_sm_st_relation(frame)
    lag = station_sm_st_lag(frame)
    response = rain_response(daily)
    variants = wasm_variant_comparison(frame)

    outputs = {
        "01_column_inventory.csv": columns,
        "02_station_inventory.csv": stations,
        "03_daily_network.csv": daily,
        "04_rainy_day_counts.csv": monthly,
        "05_overpass_wasm.csv": overpass,
        "06_station_sm_st_relation.csv": relation,
        "07_station_sm_st_lag.csv": lag,
        "08_rain_response.csv": response,
        "09_wasm_variants.csv": variants,
    }
    if settings.write_tidy:
        outputs["10_hourly_tidy.csv"] = tidy_station_table(frame, weights)

    for name, table in outputs.items():
        table.to_csv(settings.table_dir / name, index=False)
        print(f"  tables/{name}  ({len(table):,} rows)")

    print("Drawing figures")
    figure_wasm_precip(daily, settings.figure_dir / "01_wasm_precip_timeseries.png")
    figure_rainy_days(monthly, daily, settings.figure_dir / "02_rainy_days.png")
    figure_overpass(overpass, settings, settings.figure_dir / "03_overpass_wasm.png")
    figure_station_sm_st(frame, relation, settings.figure_dir / "04_station_sm_st_scatter.png")
    figure_station_coverage(frame, settings.figure_dir / "05_station_coverage.png")
    figure_rain_response(daily, settings.figure_dir / "06_rain_response.png")
    figure_diurnal(frame, settings, settings.figure_dir / "07_diurnal_cycle.png")
    figure_wasm_variants(frame, variants, settings.figure_dir / "08_wasm_variants.png")

    mapped = False
    if settings.station_coords is not None and settings.station_coords.is_file():
        mapped = figure_station_map(stations, settings.station_coords, settings.figure_dir / "09_station_map.png")
    elif settings.station_coords is not None:
        print(f"  station coordinate file not found: {settings.station_coords}", file=sys.stderr)
    else:
        print("  no station coordinates in this file, skipping the map")

    for path in sorted(settings.figure_dir.glob("*.png")):
        print(f"  figures/{path.name}")

    report_path = write_report(
        settings, frame, daily, monthly, stations, relation, lag, overpass, response, variants, mapped
    )
    print(f"Wrote {report_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())