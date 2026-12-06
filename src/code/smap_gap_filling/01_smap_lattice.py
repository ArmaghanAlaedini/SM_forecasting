#!/usr/bin/env python3
"""
01_smap_lattice.py

Build the fixed Iowa SMAP pixel lattice that every later step uses.

Why a fixed lattice
    Each SMAP retrieval covers a different set of pixels. If every table were
    built from whatever pixels happened to be observed, a pixel could appear on
    one date and be absent on the next. Instead, every later table is built on
    this one set of pixels: a pixel keeps the same key on every date and pass,
    and a missing value is a row with soil_moisture = NA rather than a missing row.

What the script does
    1. Lists the raw daily SMAP files (SPL3SMP_E, 9-km EASE-Grid 2.0). Each file
       holds an AM (descending) and a PM (ascending) retrieval.
    2. Reads the first LATTICE_SCAN_FILES files (00_config.py, default 100) and,
       for each AM and PM retrieval, keeps the pixels that have a valid soil
       moisture value and valid coordinates inside the Iowa bounding box.
    3. Picks the retrieval with the most such pixels. Its pixel centroids
       define the lattice. When two retrievals tie, the first one found is kept.
    4. Projects the centroids to EASE-Grid 2.0 meters (EPSG:6933), draws a square
       cell of width SMAP_CELL_SIZE_M around each centroid, and names each pixel
       by its rounded projected coordinates, "<x>_<y>" (smap_pixel_key).
    5. Adds one pixel that is surrounded by lattice pixels but has no value in
       the selected retrieval (KNOWN_MISSING_PIXEL below), so the lattice has no
       hole.
    6. Checks that the result is a complete rectangle of cells spaced one cell
       width apart and stops if it is not. The Iowa lattice is 42 rows by 86
       columns, 3,612 pixels.

Assumptions and constraints
    - The raw files are SPL3SMP_E (enhanced 9-km) daily files on the global
      EASE-Grid 2.0 (EPSG:6933), where neighboring pixel centers are
      SMAP_CELL_SIZE_M = 9008.055 m apart. A different SMAP product or grid
      would need a different cell width.
    - The lattice is a rectangle around Iowa (IOWA_BBOX), not the state
      outline, so it also covers parts of the neighboring states. Pixels far
      from the IEM stations get extrapolated IEM predictors in 02.
    - At least one scanned retrieval must cover the whole box except the one
      known missing pixel. The scan reads the first LATTICE_SCAN_FILES files;
      if those files are all partial (for example a run that starts in winter),
      raise SMAP_LATTICE_SCAN_FILES. The rectangle check in step 6 stops the
      script when the coverage is not complete.
    - Pixel centers come from the latitude and longitude stored in the file
      (32-bit floats), projected to EASE-Grid 2.0. They are within about a
      meter of the exact grid node, so the key "<x>_<y>" (rounded meters) is
      stable as long as every script uses the coordinates of the lattice.
    - Only the presence of a soil moisture value decides coverage here. SMAP
      quality flags are not read; they do not change where the grid cells are.
    - grid_row and grid_col are positions in the arrays of the raw files as
      they were downloaded. They are kept for tracing a pixel back to the raw
      file, not for locating pixels (use x and y, or the key).

Inputs
    RAW_SMAP_NC_DIR/*.nc4 (or .nc)          raw daily SMAP files

Outputs (01_smap_lattice/)
    smap_lattice_iowa.parquet               lattice cells (read by 02, 03, 04, and every later step)
    smap_lattice_iowa.csv                   the same table with cells as WKT text, for inspection
    smap_lattice_scan_summary.csv           valid Iowa pixel count of every scanned retrieval

Run
    python src/code/smap_gap_filling/01_smap_lattice.py
"""

from __future__ import annotations

import importlib.util
import os
from pathlib import Path

# Some environments cannot find the PROJ database that pyproj needs for
# coordinate transformations. Pointing PROJ_DATA at pyproj's own copy avoids it.
try:
    from pyproj import datadir

    os.environ["PROJ_DATA"] = datadir.get_data_dir()
except Exception:
    pass

import geopandas as gpd
import netCDF4
import numpy as np
import pandas as pd
from scipy.spatial import cKDTree
from shapely.geometry import box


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

# File name patterns of the raw SMAP files.
NETCDF_PATTERNS = ["*.nc4", "*.NC4", "*.nc", "*.NC"]

# Variable paths inside a raw file, as "<group>/<variable>". For each quantity
# the first path that exists in the file is used.
AM_VARIABLE_CANDIDATES = {
    "soil_moisture": [
        "Soil_Moisture_Retrieval_Data_AM/soil_moisture",
        "Soil_Moisture_Retrieval_Data_AM/soil_moisture_dca",
        "Soil_Moisture_Retrieval_Data_AM/soil_moisture_scah",
        "Soil_Moisture_Retrieval_Data_AM/soil_moisture_scav",
    ],
    "longitude": [
        "Soil_Moisture_Retrieval_Data_AM/longitude",
        "Soil_Moisture_Retrieval_Data_AM/longitude_centroid",
    ],
    "latitude": [
        "Soil_Moisture_Retrieval_Data_AM/latitude",
        "Soil_Moisture_Retrieval_Data_AM/latitude_centroid",
    ],
}

PM_VARIABLE_CANDIDATES = {
    "soil_moisture": [
        "Soil_Moisture_Retrieval_Data_PM/soil_moisture_pm",
        "Soil_Moisture_Retrieval_Data_PM/soil_moisture_dca_pm",
        "Soil_Moisture_Retrieval_Data_PM/soil_moisture_scah_pm",
        "Soil_Moisture_Retrieval_Data_PM/soil_moisture_scav_pm",
        "Soil_Moisture_Retrieval_Data_PM/soil_moisture",
    ],
    "longitude": [
        "Soil_Moisture_Retrieval_Data_PM/longitude_pm",
        "Soil_Moisture_Retrieval_Data_PM/longitude_centroid_pm",
        "Soil_Moisture_Retrieval_Data_PM/longitude",
    ],
    "latitude": [
        "Soil_Moisture_Retrieval_Data_PM/latitude_pm",
        "Soil_Moisture_Retrieval_Data_PM/latitude_centroid_pm",
        "Soil_Moisture_Retrieval_Data_PM/latitude",
    ],
}

# One pixel west of Omaha that is surrounded by lattice pixels but has no value
# in the selected retrieval. It is added when it is missing so the lattice is
# continuous. grid_row and grid_col are array indices in the raw files.
KNOWN_MISSING_PIXEL = {
    "smap_pixel_key": "-9264785_4823814",
    "grid_row": 29,
    "grid_col": 10,
    "lon": -96.02178192138672,
    "lat": 41.19828414916992,
    "x": -9264784.560657388,
    "y": 4823813.511327039,
}

# Columns of the saved lattice, in order.
LATTICE_COLUMNS = [
    "smap_pixel_key",
    "grid_row",
    "grid_col",
    "lon",
    "lat",
    "x",              # EASE-Grid 2.0 easting of the cell centroid, m
    "y",              # EASE-Grid 2.0 northing of the cell centroid, m
    "cell_area_m2",
    "pass",           # pass of the retrieval that defined the lattice
    "source_file",    # raw file that defined the lattice
    "sm_variable",    # variable paths used from that file
    "lon_variable",
    "lat_variable",
    "geometry",
]

LATTICE_CSV_PATH = cfg.SMAP_LATTICE_DIR / "smap_lattice_iowa.csv"
SCAN_SUMMARY_PATH = cfg.SMAP_LATTICE_DIR / "smap_lattice_scan_summary.csv"

# Largest allowed difference between the measured spacing of neighboring pixel
# centers and SMAP_CELL_SIZE_M, as a fraction of the cell width. A larger
# difference means the raw files are not on the grid this workflow assumes.
SPACING_TOLERANCE_FRACTION = 0.01


# =============================================================================
# Reading the raw SMAP files
# =============================================================================

def list_raw_smap_files() -> list[Path]:
    """Return the raw SMAP files to scan, sorted by name (so by date)."""
    raw_dir = cfg.RAW_SMAP_NC_DIR

    if not raw_dir.is_dir():
        raise FileNotFoundError(f"Raw SMAP folder does not exist:\n{raw_dir}")

    files: set[Path] = set()
    for pattern in NETCDF_PATTERNS:
        files.update(raw_dir.glob(pattern=pattern))

    files_sorted = sorted(files)

    if cfg.LATTICE_SCAN_FILES is not None:
        files_sorted = files_sorted[: cfg.LATTICE_SCAN_FILES]

    if not files_sorted:
        raise FileNotFoundError(f"No SMAP NetCDF files found in:\n{raw_dir}")

    return files_sorted


def list_variable_paths(group, prefix: str = "") -> list[str]:
    """List every variable in a NetCDF file or group as "<group>/<variable>"."""
    paths: list[str] = []

    for variable_name in group.variables:
        paths.append(f"{prefix}/{variable_name}" if prefix else variable_name)

    for group_name, subgroup in group.groups.items():
        subgroup_prefix = f"{prefix}/{group_name}" if prefix else group_name
        paths.extend(list_variable_paths(group=subgroup, prefix=subgroup_prefix))

    return paths


def get_variable(dataset, variable_path: str):
    """Return the NetCDF variable at "<group>/<variable>"."""
    *group_names, variable_name = variable_path.split(sep="/")
    group = dataset
    for group_name in group_names:
        group = group.groups[group_name]
    return group.variables[variable_name]


def first_available(available_paths: list[str], candidate_paths: list[str]) -> str | None:
    """Return the first candidate path that exists in the file, or None."""
    for candidate in candidate_paths:
        if candidate in available_paths:
            return candidate
    return None


def to_float_array(values) -> np.ndarray:
    """Turn NetCDF values into a float array, with masked fill values as NaN."""
    if np.ma.isMaskedArray(x=values):
        values = np.ma.filled(a=values, fill_value=np.nan)
    return np.squeeze(a=np.asarray(a=values, dtype=float))


def read_retrieval(nc_path: Path, pass_name: str) -> pd.DataFrame | None:
    """Read the valid Iowa pixels of one AM or PM retrieval.

    A pixel is kept when its soil moisture is finite, its longitude and latitude
    are valid, and it lies inside IOWA_BBOX. Returns None when the file cannot
    be read, a needed variable is missing, or no pixel is kept.
    """
    candidates = AM_VARIABLE_CANDIDATES if pass_name == "am" else PM_VARIABLE_CANDIDATES

    try:
        with netCDF4.Dataset(filename=str(nc_path), mode="r") as dataset:
            available_paths = list_variable_paths(group=dataset)

            soil_moisture_path = first_available(
                available_paths=available_paths,
                candidate_paths=candidates["soil_moisture"],
            )
            longitude_path = first_available(
                available_paths=available_paths,
                candidate_paths=candidates["longitude"],
            )
            latitude_path = first_available(
                available_paths=available_paths,
                candidate_paths=candidates["latitude"],
            )

            if soil_moisture_path is None or longitude_path is None or latitude_path is None:
                return None

            soil_moisture = to_float_array(values=get_variable(dataset=dataset, variable_path=soil_moisture_path)[:])
            longitude = to_float_array(values=get_variable(dataset=dataset, variable_path=longitude_path)[:])
            latitude = to_float_array(values=get_variable(dataset=dataset, variable_path=latitude_path)[:])

    except Exception as error:
        print(f"Failed reading {nc_path.name} {pass_name.upper()}: {error}")
        return None

    # Some files store the coordinate arrays transposed relative to soil moisture.
    if soil_moisture.shape != longitude.shape or soil_moisture.shape != latitude.shape:
        if soil_moisture.T.shape == longitude.shape and soil_moisture.T.shape == latitude.shape:
            soil_moisture = soil_moisture.T
        elif longitude.T.shape == soil_moisture.shape and latitude.T.shape == soil_moisture.shape:
            longitude = longitude.T
            latitude = latitude.T
        else:
            return None

    grid_rows, grid_cols = np.indices(dimensions=soil_moisture.shape)

    west, south, east, north = cfg.IOWA_BBOX
    valid_coordinates = (
        np.isfinite(longitude)
        & np.isfinite(latitude)
        & (longitude >= -180) & (longitude <= 180)
        & (latitude >= -90) & (latitude <= 90)
    )
    inside_iowa_box = (
        (longitude >= west) & (longitude <= east)
        & (latitude >= south) & (latitude <= north)
    )
    keep = np.isfinite(soil_moisture) & valid_coordinates & inside_iowa_box

    if keep.sum() == 0:
        return None

    return pd.DataFrame(
        data={
            "grid_row": grid_rows[keep],
            "grid_col": grid_cols[keep],
            "soil_moisture": soil_moisture[keep],
            "lon": longitude[keep],
            "lat": latitude[keep],
            "pass": pass_name,
            "source_file": nc_path.name,
            "sm_variable": soil_moisture_path,
            "lon_variable": longitude_path,
            "lat_variable": latitude_path,
        }
    )


def find_max_coverage_retrieval() -> tuple[pd.DataFrame, pd.DataFrame]:
    """Scan the raw files and return the retrieval with the most valid Iowa pixels.

    Returns the pixels of that retrieval and a summary with one row per scanned
    retrieval.
    """
    files = list_raw_smap_files()
    summary_rows: list[dict] = []
    best_pixels: pd.DataFrame | None = None
    best_count = -1

    print(f"Raw files scanned: {len(files)}")
    print("Searching for the retrieval with the most valid Iowa pixels ...")

    for file_number, nc_path in enumerate(files, start=1):
        for pass_name in cfg.PASSES:
            pixels = read_retrieval(nc_path=nc_path, pass_name=pass_name)
            n_pixels = 0 if pixels is None else len(pixels)

            summary_rows.append({"file": nc_path.name, "pass": pass_name, "valid_iowa_pixels": n_pixels})
            print(f"[{file_number}/{len(files)}] {nc_path.name} {pass_name.upper()} | valid pixels: {n_pixels}")

            # Strictly greater, so the first retrieval wins a tie.
            if pixels is not None and n_pixels > best_count:
                best_pixels = pixels
                best_count = n_pixels

    if best_pixels is None or best_count <= 0:
        raise RuntimeError("No usable SMAP retrieval was found in the scanned files.")

    print("\nSelected retrieval")
    print("-" * 60)
    print(f"Source file: {best_pixels['source_file'].iloc[0]}")
    print(f"Pass:        {best_pixels['pass'].iloc[0].upper()}")
    print(f"Pixels:      {best_count}")
    print("-" * 60)

    return best_pixels, pd.DataFrame(data=summary_rows)


# =============================================================================
# Building the lattice
# =============================================================================

def make_cell(x_center: float, y_center: float) -> box:
    """Square cell of width SMAP_CELL_SIZE_M centered on (x_center, y_center)."""
    half_width = cfg.SMAP_CELL_SIZE_M / 2.0
    return box(
        minx=x_center - half_width,
        miny=y_center - half_width,
        maxx=x_center + half_width,
        maxy=y_center + half_width,
    )


def build_lattice(selected_pixels: pd.DataFrame) -> gpd.GeoDataFrame:
    """Turn the pixels of the selected retrieval into lattice cells."""
    centroids = gpd.GeoDataFrame(
        data=selected_pixels.copy(),
        geometry=gpd.points_from_xy(x=selected_pixels["lon"], y=selected_pixels["lat"]),
        crs=cfg.CRS_WGS84,
    ).to_crs(epsg=cfg.CRS_EASE)

    centroids["x"] = centroids.geometry.x
    centroids["y"] = centroids.geometry.y

    # The pixel key is the projected centroid rounded to whole meters.
    centroids["smap_pixel_key"] = (
        centroids["x"].round(decimals=0).astype(dtype="int64").astype(dtype=str)
        + "_"
        + centroids["y"].round(decimals=0).astype(dtype="int64").astype(dtype=str)
    )

    cells = [make_cell(x_center=x, y_center=y) for x, y in zip(centroids["x"], centroids["y"])]

    lattice = gpd.GeoDataFrame(
        data=centroids.drop(columns="geometry"),
        geometry=cells,
        crs=cfg.CRS_EASE,
    )
    lattice["cell_area_m2"] = lattice.geometry.area
    lattice = lattice.drop_duplicates(subset=["smap_pixel_key"]).copy()

    # Fill the one known hole in the lattice.
    if KNOWN_MISSING_PIXEL["smap_pixel_key"] not in set(lattice["smap_pixel_key"]):
        missing_row = {
            **KNOWN_MISSING_PIXEL,
            "cell_area_m2": cfg.SMAP_CELL_SIZE_M ** 2,
            "pass": lattice["pass"].iloc[0],
            "source_file": lattice["source_file"].iloc[0],
            "sm_variable": lattice["sm_variable"].iloc[0],
            "lon_variable": lattice["lon_variable"].iloc[0],
            "lat_variable": lattice["lat_variable"].iloc[0],
            "geometry": make_cell(x_center=KNOWN_MISSING_PIXEL["x"], y_center=KNOWN_MISSING_PIXEL["y"]),
        }
        missing_cell = gpd.GeoDataFrame(data=[missing_row], geometry="geometry", crs=cfg.CRS_EASE)
        lattice = pd.concat(objs=[lattice, missing_cell], ignore_index=True)
        print(f"Added the known missing pixel {KNOWN_MISSING_PIXEL['smap_pixel_key']}.")

    # Order cells from south to north, then west to east.
    lattice = lattice[LATTICE_COLUMNS].sort_values(by=["y", "x"]).reset_index(drop=True)

    return lattice


def check_lattice_is_rectangle(lattice: gpd.GeoDataFrame) -> tuple[int, int, float]:
    """Stop unless the lattice is a complete rectangle of evenly spaced cells.

    Later steps (the holdout designs in particular) treat the lattice as a grid
    of rows and columns, so a hole or a stray pixel would break them. Returns
    the number of rows, the number of columns, and the measured spacing (m).
    """
    centroids = lattice[["x", "y"]].to_numpy(dtype=float)
    neighbor_distances, _ = cKDTree(data=centroids).query(x=centroids, k=2)
    spacing_m = float(np.median(a=neighbor_distances[:, 1]))

    if abs(spacing_m - cfg.SMAP_CELL_SIZE_M) > SPACING_TOLERANCE_FRACTION * cfg.SMAP_CELL_SIZE_M:
        raise RuntimeError(
            f"Neighboring pixel centers are {spacing_m:.1f} m apart, but SMAP_CELL_SIZE_M is "
            f"{cfg.SMAP_CELL_SIZE_M:.1f} m. The raw files are not on the grid this workflow assumes."
        )

    columns = np.rint((lattice["x"] - lattice["x"].min()) / spacing_m).astype(dtype=int)
    rows = np.rint((lattice["y"].max() - lattice["y"]) / spacing_m).astype(dtype=int)
    n_rows = int(rows.max()) + 1
    n_cols = int(columns.max()) + 1
    n_positions = len(set(zip(rows, columns)))

    if n_positions != len(lattice) or len(lattice) != n_rows * n_cols:
        raise RuntimeError(
            f"The lattice has {len(lattice)} pixels on {n_positions} grid positions, but a complete "
            f"{n_rows} x {n_cols} rectangle has {n_rows * n_cols}. The selected retrieval does not cover "
            "the whole box; raise SMAP_LATTICE_SCAN_FILES so the scan reaches a fuller retrieval."
        )

    return n_rows, n_cols, spacing_m


# =============================================================================
# Saving
# =============================================================================

def save_outputs(lattice: gpd.GeoDataFrame, scan_summary: pd.DataFrame) -> None:
    """Write the lattice (GeoParquet and CSV) and the scan summary."""
    cfg.SMAP_LATTICE_DIR.mkdir(parents=True, exist_ok=True)

    lattice.to_parquet(path=cfg.SMAP_LATTICE_PATH, index=False)

    lattice_text = pd.DataFrame(data=lattice.drop(columns="geometry"))
    lattice_text["geometry_wkt"] = lattice.geometry.to_wkt()
    lattice_text.to_csv(path_or_buf=LATTICE_CSV_PATH, index=False)

    scan_summary.to_csv(path_or_buf=SCAN_SUMMARY_PATH, index=False)

    print("\nSaved")
    print("-" * 60)
    print(f"GeoParquet:   {cfg.SMAP_LATTICE_PATH}")
    print(f"CSV with WKT: {LATTICE_CSV_PATH}")
    print(f"Scan summary: {SCAN_SUMMARY_PATH}")
    print("-" * 60)


# =============================================================================
# Main
# =============================================================================

def main() -> None:
    cfg.print_config_summary()

    selected_pixels, scan_summary = find_max_coverage_retrieval()
    lattice = build_lattice(selected_pixels=selected_pixels)
    n_rows, n_cols, spacing_m = check_lattice_is_rectangle(lattice=lattice)

    print("\nLattice summary")
    print("-" * 60)
    print(f"Pixels:      {len(lattice)} ({n_rows} rows x {n_cols} columns)")
    print(f"Spacing:     {spacing_m:.3f} m (cell width setting {cfg.SMAP_CELL_SIZE_M:.3f} m)")
    print(f"CRS:         EPSG:{cfg.CRS_EASE}")
    print(f"Lon range:   {lattice['lon'].min():.4f} to {lattice['lon'].max():.4f}")
    print(f"Lat range:   {lattice['lat'].min():.4f} to {lattice['lat'].max():.4f}")
    print(f"Source file: {lattice['source_file'].iloc[0]}")
    print(f"Source pass: {lattice['pass'].iloc[0].upper()}")
    print("-" * 60)

    save_outputs(lattice=lattice, scan_summary=scan_summary)
    print("\nDone.")


if __name__ == "__main__":
    main()
