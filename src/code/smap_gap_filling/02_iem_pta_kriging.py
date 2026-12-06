#!/usr/bin/env python3
"""
02_iem_pta_kriging.py

Translate daily IEM station measurements to SMAP pixel support.

Why
    The IEM soil-monitoring stations measure at points, while each SMAP value
    describes a 9-km cell. Before the station data can be used as predictors
    for SMAP pixels, every daily station variable is interpolated to every
    lattice pixel and averaged over the pixel. This is a point-to-area (PTA)
    approximation.

How, for each date and each of the 20 IEM variables
    1. Keep the stations that have a finite value and valid coordinates on that
       date. The IEM missing code -99 counts as missing, and so does a value
       outside the plausible range of its variable (IEM_VALID_RANGES in
       00_config.py; for example relative humidity above 100% or the failed
       soil water reading of 1.0%). If fewer than MIN_STATIONS_FOR_IEM_KRIGING
       stations remain (8), the variable is left missing for every pixel on
       that date.
    2. If every remaining station reports the same value, every pixel gets that
       value and nothing is kriged. This happens mostly with precipitation on a
       dry day, when all stations report 0. Kriging cannot fit a variogram to
       identical values (PyKrige stops with an error), so without this step
       precipitation would be missing on every dry day instead of 0.
    3. Describe the large-scale pattern with a quadratic trend in the projected
       station coordinates, value ~ x + y + x^2 + y^2 + xy (coordinates in km,
       centered on the station mean). The trend is used only when its overall
       F-test p-value is below 0.05 and its R-squared is above 0.01. Otherwise
       the large-scale pattern is the mean of the stations.
    4. Subtract the trend from each station value and ordinary-krige these
       residuals with a spherical variogram. PyKrige estimates the variogram
       (nugget, sill, range) from the station residuals of that date and
       variable. Predictions are made at five sample points in every pixel: the
       centroid and four points moved east, west, north, and south by 30% of the
       cell width.
    5. Add the trend back at each sample point and average the five values. The
       result is the pixel value "<variable>_pta". A pixel value outside the
       plausible range of its variable is set to the nearest limit (for example
       a slightly negative rain amount becomes 0), and the number of such
       pixels is logged. The mean kriging variance ("<variable>_pta_var") and
       the number of sample points used ("<variable>_n_samples") are kept for
       auditing only; they are not predictors.

    Averaging five points approximates the cell average without integrating
    over the whole cell, so this is an approximation of block kriging.

Assumptions and constraints
    - The station file holds one value per station and local calendar day
      (column valid). The same daily value is paired with both the AM (about
      6 am) and the PM (about 6 pm) retrieval of that date, so a daily total
      such as precip includes rain that fell after the AM overpass.
    - Units are those of the station file and are not converted: degrees F,
      percent (relative humidity and soil water), inches, and mph. Soil water
      is therefore in percent by volume, not m3/m3 like SMAP.
    - Every date and variable is kriged on its own. Nothing is shared between
      days, so a day with few stations is not helped by its neighbors in time.
    - The variogram is fitted automatically from about 20 to 28 stations in
      six distance bins. With so few stations the fitted range and sill are
      uncertain, which is why the kriging variance is kept for auditing only.
    - The quadratic trend has six coefficients. On a day with only 8 to 10
      stations it has very few degrees of freedom left, so the F-test seldom
      accepts it and the station mean is used instead.
    - All stations are in Iowa, so the parts of the box outside Iowa (see
      IOWA_BBOX in 00_config.py) get extrapolated values. The trend can drift
      there, which is one reason for the clipping in step 5.
    - Precipitation is mostly zeros with a few large values. Kriging treats it
      as a smooth field, so a small rain cell can be spread over neighboring
      pixels and dry areas next to a wet station can get small amounts. Treat
      precip_pta as an approximate regional rain signal, not a rain gauge.

Inputs
    processed/isu_stations/stations_full.csv          daily station data with
                                                      station, valid (date), lat, lon
                                                      (from src/code/iem_stations/isu_stations.py)
    01_smap_lattice/smap_lattice_iowa.parquet         lattice from 01

Outputs (02_iem_point_to_area/)
    iem_pta_smap_lattice_YYYYMMDD.csv   one table per date, one row per lattice pixel
                                        (pixel key, lon, lat, x, y, date, IEM columns;
                                        the cell outlines stay in the lattice file)
    iem_pta_kriging_summary.csv         one row per date and variable: stations used,
                                        values removed by the range check, trend
                                        decision, pixels clipped, and status
                                        (ok, ok_constant_field,
                                        skipped_too_few_stations,
                                        skipped_missing_column, or failed)

Run
    python src/code/smap_gap_filling/02_iem_pta_kriging.py
    python src/code/smap_gap_filling/02_iem_pta_kriging.py --years 2020        (one year, as a Slurm array task)
    SMAP_MAX_DAYS=3 python src/code/smap_gap_filling/02_iem_pta_kriging.py   (quick test)

    With --years, only those years are processed and the run log is written as
    iem_pta_kriging_summary_<years>.csv, so parallel year jobs never overwrite
    each other's log.
"""

from __future__ import annotations

import argparse
import importlib.util
import os
import warnings
from dataclasses import dataclass
from pathlib import Path

# Some environments cannot find the PROJ database that pyproj needs for
# coordinate transformations. Pointing PROJ_DATA at pyproj's own copy avoids it.
try:
    from pyproj import datadir

    os.environ["PROJ_DATA"] = datadir.get_data_dir()
except Exception:
    pass

import geopandas as gpd
import numpy as np
import pandas as pd
import statsmodels.api as sm
from pykrige.ok import OrdinaryKriging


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

# Number of distance bins PyKrige uses to build the empirical variogram before
# fitting the spherical model (the PyKrige default, written out here).
PYKRIGE_N_LAGS = 6

# Station values that differ by no more than this (in the variable's own unit)
# count as identical, and the field is filled with their mean (step 2).
CONSTANT_FIELD_TOLERANCE = 1e-9


def summary_path_for(years: list[int] | None) -> Path:
    """Run log of all years, or of the requested years only."""
    if years is None:
        return cfg.IEM_PTA_DIR / "iem_pta_kriging_summary.csv"
    return cfg.IEM_PTA_DIR / f"iem_pta_kriging_summary_{'_'.join(str(year) for year in years)}.csv"


# =============================================================================
# Loading inputs
# =============================================================================

def load_lattice() -> gpd.GeoDataFrame:
    """Load the lattice cells built by 01."""
    if not cfg.SMAP_LATTICE_PATH.is_file():
        raise FileNotFoundError(f"SMAP lattice not found (run 01 first):\n{cfg.SMAP_LATTICE_PATH}")

    lattice = gpd.read_parquet(path=cfg.SMAP_LATTICE_PATH)

    if lattice.crs is None:
        lattice = lattice.set_crs(epsg=cfg.CRS_EASE)

    return lattice


def load_stations() -> pd.DataFrame:
    """Load the daily station table and keep the study years.

    Rows without a date or coordinates cannot be used and are dropped. Stations
    whose records end before 2020 (for example Adel, REFI4) drop out here.
    """
    path = cfg.IEM_STATIONS_FULL_PATH

    if not path.is_file():
        raise FileNotFoundError(f"Station file not found:\n{path}")

    stations = pd.read_csv(filepath_or_buffer=path, low_memory=False)

    required_columns = ["station", "valid", "lat", "lon"]
    missing_columns = [column for column in required_columns if column not in stations.columns]
    if missing_columns:
        raise ValueError(f"Station file is missing columns {missing_columns}:\n{path}")

    stations["valid"] = pd.to_datetime(arg=stations["valid"], errors="coerce")
    stations = stations.dropna(subset=["valid", "lat", "lon"])
    stations = stations[stations["valid"].dt.year.isin(values=cfg.ALL_YEARS)].copy()

    return stations


def make_pixel_sample_points(lattice: gpd.GeoDataFrame) -> pd.DataFrame:
    """Return the sample points of every pixel (one row per point).

    In "five_point" mode each pixel gets its centroid plus four points moved
    east, west, north, and south by IEM_PTA_SAMPLE_OFFSET_FRACTION of the cell
    width. In "centroid" mode each pixel gets its centroid only.
    """
    if cfg.IEM_PTA_SAMPLE_MODE == "centroid":
        offsets = [("center", 0.0, 0.0)]
    elif cfg.IEM_PTA_SAMPLE_MODE == "five_point":
        offset_m = cfg.IEM_PTA_SAMPLE_OFFSET_FRACTION * cfg.SMAP_CELL_SIZE_M
        offsets = [
            ("center", 0.0, 0.0),
            ("east", offset_m, 0.0),
            ("west", -offset_m, 0.0),
            ("north", 0.0, offset_m),
            ("south", 0.0, -offset_m),
        ]
    else:
        raise ValueError("IEM_PTA_SAMPLE_MODE must be 'five_point' or 'centroid'.")

    rows = [
        {
            "smap_pixel_key": pixel.smap_pixel_key,
            "sample_label": label,
            "sample_x": pixel.x + x_offset_m,
            "sample_y": pixel.y + y_offset_m,
        }
        for pixel in lattice.itertuples(index=False)
        for label, x_offset_m, y_offset_m in offsets
    ]

    return pd.DataFrame(data=rows)


# =============================================================================
# Station values for one date and one variable
# =============================================================================

def prepare_station_values(stations_on_date: pd.DataFrame, variable: str) -> tuple[pd.DataFrame, int, int]:
    """Return the usable stations for one variable on one date, in EASE meters.

    The returned table has columns station, x, y (meters), and z (the value).
    The second value returned is the number of repeated station rows dropped,
    and the third the number of values removed because they lie outside the
    plausible range of the variable (IEM_VALID_RANGES).
    A station should appear once per date. If it appears more than once (for
    example, because its metadata row was repeated when coordinates were
    attached), only the first row is kept. Otherwise that station would count
    twice in the trend and in the variogram fit, and two identical points make
    the kriging equations ill-conditioned. PyKrige does not stop with an error
    in that case; it silently returns different values.
    """
    day = stations_on_date[["station", "lat", "lon", variable]].copy()
    day[variable] = pd.to_numeric(arg=day[variable], errors="coerce")
    day[variable] = day[variable].replace(to_replace=cfg.IEM_MISSING_VALUE, value=np.nan)

    lowest_valid, highest_valid = cfg.IEM_VALID_RANGES[variable]
    out_of_range = day[variable].notna() & ~day[variable].between(left=lowest_valid, right=highest_valid)
    n_out_of_range = int(out_of_range.sum())
    day.loc[out_of_range, variable] = np.nan

    day = day.dropna(subset=["lat", "lon", variable])
    day = day[
        day["lon"].between(left=-180, right=180)
        & day["lat"].between(left=-90, right=90)
    ]

    n_before = len(day)
    day = day.drop_duplicates(subset=["station"], keep="first")
    n_repeated_rows_dropped = n_before - len(day)

    projected = gpd.points_from_xy(x=day["lon"], y=day["lat"], crs=cfg.CRS_WGS84).to_crs(epsg=cfg.CRS_EASE)

    values = pd.DataFrame(
        data={
            "station": day["station"].to_numpy(),
            "x": projected.x,
            "y": projected.y,
            "z": day[variable].to_numpy(dtype=float),
        }
    )
    return values, n_repeated_rows_dropped, n_out_of_range


# =============================================================================
# Large-scale trend
# =============================================================================

@dataclass
class TrendFit:
    """Large-scale pattern of one variable on one date."""

    model: object               # fitted statsmodels OLS result
    use_trend: bool             # True: quadratic trend; False: station mean
    x_center_km: float          # mean station easting, km
    y_center_km: float          # mean station northing, km
    station_mean: float         # mean station value
    r_squared: float
    f_test_pvalue: float


def make_trend_design(x_m: np.ndarray, y_m: np.ndarray, x_center_km: float, y_center_km: float) -> pd.DataFrame:
    """Design matrix of the quadratic trend: constant, x, y, x^2, y^2, xy (km, centered)."""
    x_km = x_m / 1000.0 - x_center_km
    y_km = y_m / 1000.0 - y_center_km

    design = pd.DataFrame(
        data={
            "x": x_km,
            "y": y_km,
            "x2": x_km ** 2,
            "y2": y_km ** 2,
            "xy": x_km * y_km,
        }
    )
    return sm.add_constant(data=design, has_constant="add")


def fit_trend(station_values: pd.DataFrame) -> TrendFit:
    """Fit the quadratic trend and decide whether to use it or the station mean."""
    x_m = station_values["x"].to_numpy()
    y_m = station_values["y"].to_numpy()
    z = station_values["z"].to_numpy()

    x_center_km = float(np.nanmean(a=x_m / 1000.0))
    y_center_km = float(np.nanmean(a=y_m / 1000.0))

    design = make_trend_design(x_m=x_m, y_m=y_m, x_center_km=x_center_km, y_center_km=y_center_km)
    model = sm.OLS(endog=z, exog=design).fit()

    f_test_pvalue = float(model.f_pvalue) if np.isfinite(model.f_pvalue) else np.nan
    use_trend = (
        np.isfinite(f_test_pvalue)
        and f_test_pvalue < cfg.IEM_PTA_TREND_MAX_PVALUE
        and model.rsquared > cfg.IEM_PTA_TREND_MIN_R_SQUARED
    )

    return TrendFit(
        model=model,
        use_trend=bool(use_trend),
        x_center_km=x_center_km,
        y_center_km=y_center_km,
        station_mean=float(np.nanmean(a=z)),
        r_squared=float(model.rsquared),
        f_test_pvalue=f_test_pvalue,
    )


def predict_trend(trend: TrendFit, x_m: np.ndarray, y_m: np.ndarray) -> np.ndarray:
    """Value of the large-scale pattern at new points."""
    if not trend.use_trend:
        return np.full(shape=len(x_m), fill_value=trend.station_mean, dtype=float)

    design = make_trend_design(
        x_m=x_m,
        y_m=y_m,
        x_center_km=trend.x_center_km,
        y_center_km=trend.y_center_km,
    )
    return np.asarray(a=trend.model.predict(exog=design), dtype=float)


# =============================================================================
# Point-to-area kriging of one variable on one date
# =============================================================================

def missing_pixel_values(pixel_keys: pd.Series, variable: str) -> pd.DataFrame:
    """All-missing result for a variable that could not be kriged on a date."""
    return pd.DataFrame(
        data={
            "smap_pixel_key": pixel_keys.to_numpy(),
            f"{variable}_pta": np.nan,
            f"{variable}_pta_var": np.nan,
            f"{variable}_n_samples": 0,
        }
    )


def constant_pixel_values(sample_points: pd.DataFrame, variable: str, value: float) -> pd.DataFrame:
    """Every pixel set to one value, for a date when all stations agree (step 2).

    The kriging variance is 0 because there is no variation to interpolate.
    """
    pixel_values = sample_points.groupby(by="smap_pixel_key", as_index=False, sort=True).agg(
        **{f"{variable}_n_samples": ("sample_label", "count")}
    )
    pixel_values.insert(loc=1, column=f"{variable}_pta", value=value)
    pixel_values.insert(loc=2, column=f"{variable}_pta_var", value=0.0)
    return pixel_values


def clip_to_valid_range(values: pd.Series, variable: str) -> tuple[pd.Series, int]:
    """Set values outside the plausible range of the variable to the nearest limit.

    Returns the clipped values and how many were outside the range.
    """
    lowest_valid, highest_valid = cfg.IEM_VALID_RANGES[variable]
    outside = values.notna() & ~values.between(left=lowest_valid, right=highest_valid)
    return values.clip(lower=lowest_valid, upper=highest_valid), int(outside.sum())


def krige_one_variable(
    stations_on_date: pd.DataFrame,
    sample_points: pd.DataFrame,
    pixel_keys: pd.Series,
    date_text: str,
    variable: str,
) -> tuple[pd.DataFrame, dict]:
    """Point-to-area estimate of one variable on one date for every pixel.

    Returns one row per pixel and a summary row for the run log.
    """
    summary = {
        "date": date_text,
        "variable": variable,
        "n_stations": 0,
        "n_repeated_station_rows_dropped": 0,
        "n_out_of_range_removed": 0,
        "n_pixels_clipped": 0,
        "status": "ok",
        "message": "",
        "trend_used": pd.NA,
        "trend_r2": pd.NA,
        "trend_f_pvalue": pd.NA,
    }

    if variable not in stations_on_date.columns:
        summary["status"] = "skipped_missing_column"
        summary["message"] = f"{variable} is not a column of the station file"
        return missing_pixel_values(pixel_keys=pixel_keys, variable=variable), summary

    station_values, n_repeated, n_out_of_range = prepare_station_values(stations_on_date=stations_on_date, variable=variable)
    summary["n_stations"] = len(station_values)
    summary["n_repeated_station_rows_dropped"] = n_repeated
    summary["n_out_of_range_removed"] = n_out_of_range

    if len(station_values) < cfg.MIN_STATIONS_FOR_IEM_KRIGING:
        summary["status"] = "skipped_too_few_stations"
        summary["message"] = f"Only {len(station_values)} stations with a valid value"
        return missing_pixel_values(pixel_keys=pixel_keys, variable=variable), summary

    station_range = float(station_values["z"].max() - station_values["z"].min())
    if station_range <= CONSTANT_FIELD_TOLERANCE:
        constant_value = float(station_values["z"].mean())
        summary["status"] = "ok_constant_field"
        summary["message"] = f"All {len(station_values)} stations report {constant_value:g}"
        summary["trend_used"] = False
        pixel_values = constant_pixel_values(sample_points=sample_points, variable=variable, value=constant_value)
        return pixel_values, summary

    try:
        trend = fit_trend(station_values=station_values)
        summary["trend_used"] = trend.use_trend
        summary["trend_r2"] = trend.r_squared
        summary["trend_f_pvalue"] = trend.f_test_pvalue

        # Residuals at the stations, after removing the large-scale pattern.
        station_trend = predict_trend(trend=trend, x_m=station_values["x"].to_numpy(), y_m=station_values["y"].to_numpy())
        residuals = station_values["z"].to_numpy() - station_trend

        # Ordinary kriging of the residuals to every sample point.
        kriging = OrdinaryKriging(
            x=station_values["x"].to_numpy(),
            y=station_values["y"].to_numpy(),
            z=residuals,
            variogram_model=cfg.IEM_PTA_VARIOGRAM_MODEL,
            nlags=PYKRIGE_N_LAGS,
            weight=False,
            exact_values=True,
            coordinates_type="euclidean",
            verbose=False,
            enable_plotting=False,
        )
        residual_prediction, residual_variance = kriging.execute(
            style="points",
            xpoints=sample_points["sample_x"].to_numpy(),
            ypoints=sample_points["sample_y"].to_numpy(),
            backend="vectorized",
        )

        # Add the large-scale pattern back at the sample points.
        sample_trend = predict_trend(
            trend=trend,
            x_m=sample_points["sample_x"].to_numpy(),
            y_m=sample_points["sample_y"].to_numpy(),
        )
        samples = sample_points[["smap_pixel_key"]].copy()
        samples["prediction"] = sample_trend + np.asarray(a=residual_prediction, dtype=float)
        samples["variance"] = np.asarray(a=residual_variance, dtype=float)

        # Average the sample points of each pixel.
        pixel_values = samples.groupby(by="smap_pixel_key", as_index=False, sort=True).agg(
            **{
                f"{variable}_pta": ("prediction", "mean"),
                f"{variable}_pta_var": ("variance", "mean"),
                f"{variable}_n_samples": ("prediction", "count"),
            }
        )

        # Keep pixel values inside the plausible range of the variable.
        pixel_values[f"{variable}_pta"], summary["n_pixels_clipped"] = clip_to_valid_range(
            values=pixel_values[f"{variable}_pta"],
            variable=variable,
        )
        return pixel_values, summary

    except Exception as error:
        summary["status"] = "failed"
        summary["message"] = str(error)
        return missing_pixel_values(pixel_keys=pixel_keys, variable=variable), summary


# =============================================================================
# One date
# =============================================================================

def process_one_date(
    stations_on_date: pd.DataFrame,
    pixel_table: pd.DataFrame,
    sample_points: pd.DataFrame,
    date_text: str,
) -> tuple[pd.DataFrame, list[dict]]:
    """Krige every IEM variable for one date and join them to the lattice pixels."""
    daily = pixel_table.copy()
    daily.insert(loc=5, column="date", value=date_text)

    summaries: list[dict] = []

    for variable in cfg.IEM_PTA_VARIABLES:
        pixel_values, summary = krige_one_variable(
            stations_on_date=stations_on_date,
            sample_points=sample_points,
            pixel_keys=pixel_table["smap_pixel_key"],
            date_text=date_text,
            variable=variable,
        )
        daily = daily.merge(right=pixel_values, on="smap_pixel_key", how="left", validate="one_to_one")
        summaries.append(summary)

    return daily, summaries


# =============================================================================
# Main
# =============================================================================

def main() -> None:
    parser = argparse.ArgumentParser(description="IEM station data to SMAP pixel support.")
    parser.add_argument("--years", type=int, nargs="+", default=None, help="process only these years (default: all study years)")
    arguments = parser.parse_args()
    summary_path = summary_path_for(years=arguments.years)

    cfg.print_config_summary()

    lattice = load_lattice()
    stations = load_stations()
    sample_points = make_pixel_sample_points(lattice=lattice)

    # Lattice columns copied to every daily table; the date is inserted after y.
    # The cell outlines are not copied: they never change and stay in the lattice file.
    pixel_table = pd.DataFrame(data=lattice[["smap_pixel_key", "lon", "lat", "x", "y"]])

    dates = sorted(stations["valid"].unique())
    if arguments.years is not None:
        dates = [date for date in dates if pd.Timestamp(date).year in arguments.years]
    if cfg.MAX_DAYS is not None:
        dates = dates[: cfg.MAX_DAYS]

    print("\nInputs")
    print("-" * 60)
    print(f"SMAP pixels:            {len(lattice)}")
    print(f"Sample points:          {len(sample_points)}")
    print(f"Station-day records:    {len(stations)}")
    print(f"Dates to process:       {len(dates)}")
    print("-" * 60)

    cfg.IEM_PTA_DIR.mkdir(parents=True, exist_ok=True)
    all_summaries: list[dict] = []

    for date_number, date_value in enumerate(dates, start=1):
        date_value = pd.Timestamp(date_value)
        date_text = date_value.strftime("%Y-%m-%d")
        print(f"[{date_number}/{len(dates)}] {date_text}")

        stations_on_date = stations[stations["valid"] == date_value]
        daily, summaries = process_one_date(
            stations_on_date=stations_on_date,
            pixel_table=pixel_table,
            sample_points=sample_points,
            date_text=date_text,
        )

        output_path = cfg.get_iem_pta_daily_path(date_yyyymmdd=date_value.strftime("%Y%m%d"))
        daily.to_csv(path_or_buf=output_path, index=False)
        all_summaries.extend(summaries)

        n_ok = sum(summary["status"].startswith("ok") for summary in summaries)
        print(f"  {n_ok}/{len(summaries)} variables filled; saved {output_path.name}")

    summary_table = pd.DataFrame(data=all_summaries)
    summary_table.to_csv(path_or_buf=summary_path, index=False)

    print("\nDone.")
    print(f"Daily tables: {cfg.IEM_PTA_DIR}")
    print(f"Summary:      {summary_path}")
    print("\nStatus counts:")
    print(summary_table["status"].value_counts())


if __name__ == "__main__":
    # statsmodels and PyKrige print many warnings for small station counts
    # (for example, normality tests that need more observations). They do not
    # affect the estimates, so they are silenced to keep the log readable.
    with warnings.catch_warnings():
        warnings.simplefilter(action="ignore")
        main()
