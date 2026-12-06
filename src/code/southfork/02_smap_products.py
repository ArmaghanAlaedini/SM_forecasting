#!/usr/bin/env python3
"""Draw the EASE-Grid 2.0 lattice of the 36 km and 9 km SMAP products.

The question this answers is purely geometric: how do the 9 km cells of the
enhanced product (SPL3SMP_E) sit on top of one 36 km cell of the standard
product (SPL3SMP)?  Nothing here plots a soil moisture value -- only cell
borders.

The target 36 km cell is the South Fork core validation pixel, the one the
in situ network file ``1607_3601_20130101.csv`` is aggregated to.  Note that
``1607_3601`` is a site label, not an EASE row/column pair: M09 row 1607 sits
in Antarctica.  The cell is therefore chosen as the one holding the most
stations from ``south_fork_sites.csv`` rather than by parsing the name.

That choice matters, because the 21 station network is not contained in a
single 36 km pixel.  Thirteen stations fall in M36 row 65, column 231, and the
remaining eight fall in three neighbouring cells, so the areal average the
network is quoted at is not a clean match to any one SMAP pixel.  Both figures
draw that split rather than hiding it.

Grid geometry
-------------
Both products use EASE-Grid 2.0 global cylindrical (EPSG:6933).  The grid
parameters below are not hard coded from a specification document, they are
fitted from the ``latitude``/``longitude`` arrays of the files themselves and
then checked, so the figure can never silently disagree with the data:

    M36   406 x 964    36032.2209 m
    M09  1624 x 3856    9008.0552 m

Both share the same upper left origin and 36032.2209 / 9008.0552 == 4 exactly,
so every 36 km cell (i, j) is tiled by exactly the 16 nine km cells
(4i .. 4i+3, 4j .. 4j+3) with no overhang and no gap.  The script asserts this
rather than assuming it.

Because EASE-Grid 2.0 global is a normal cylindrical projection, x depends only
on longitude and y only on latitude, so the cells stay rectangles in lon/lat
as well -- equal area, so their height in degrees shrinks toward the poles.
That is why the two panels look slightly different in aspect.

Output
------
    figures/02_grid_lattice_southfork_pixel.png   the two lattices, in EASE2
    figures/02_southfork_pixel_world_map.png      where the pixel is, on a map

Dependencies: h5py, numpy, pandas, matplotlib, pyproj, cartopy.

Cartopy downloads its Natural Earth coastline and state outlines on first use
and caches them, so the very first run needs network access.

Usage
-----
    python 02_smap_products.py
    python 02_smap_products.py --lat 42.45 --lon -93.40
    python 02_smap_products.py --context 5
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path

import cartopy.crs as ccrs
import cartopy.feature as cfeature
import h5py
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import Rectangle
from pyproj import Transformer

# ============================================================================
# Configuration
# ============================================================================

FILE_36KM = "SMAP_L3_SM_P_20260914_R19240_001.h5"
FILE_9KM = "SMAP_L3_SM_P_E_20260914_R19240_001.h5"
FILE_SITES = "south_fork_sites.csv"

EASE2_GLOBAL = "EPSG:6933"

COLOR_36KM = "#C4642B"
COLOR_9KM = "#3B6EA5"
COLOR_POINT = "#4C9A52"
COLOR_OUTSIDE = "#8C5AA8"

PLOT_STYLE = {
    "figure.dpi": 120,
    "savefig.dpi": 200,
    "savefig.bbox": "tight",
    "font.size": 9,
    "axes.titlesize": 10,
    "axes.labelsize": 9,
    "axes.grid": False,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "legend.frameon": False,
}


@dataclass(frozen=True)
class Grid:
    """An EASE-Grid 2.0 lattice fitted from a product's own coordinate arrays."""

    name: str
    n_rows: int
    n_cols: int
    cell: float  # cell size in metres, square
    x0: float  # left edge of column 0
    y0: float  # top edge of row 0

    def cell_of(self, x: float, y: float) -> tuple[int, int]:
        """Return the (row, col) whose square contains the projected point."""
        col = int(np.floor((x - self.x0) / self.cell))
        row = int(np.floor((self.y0 - y) / self.cell))
        if not (0 <= row < self.n_rows and 0 <= col < self.n_cols):
            raise ValueError(f"point falls outside the {self.name} grid")
        return row, col

    def edges(self, row: int, col: int) -> tuple[float, float, float, float]:
        """Return (left, right, bottom, top) of one cell, in metres."""
        left = self.x0 + col * self.cell
        top = self.y0 - row * self.cell
        return left, left + self.cell, top - self.cell, top


# ============================================================================
# Grid fitting
# ============================================================================


def fit_grid(path: Path, name: str, transformer: Transformer) -> Grid:
    """Recover the lattice of a SMAP product from its latitude/longitude arrays.

    The arrays carry ``_FillValue`` wherever there is no retrieval, so only the
    populated cells are used.  A first order fit against the array indices
    recovers the cell size and origin; the residual is reported by the caller's
    assertion so a bad fit cannot pass silently.
    """
    with h5py.File(path, "r") as handle:
        group = handle["Soil_Moisture_Retrieval_Data_AM"]
        lat = group["latitude"][:]
        lon = group["longitude"][:]

    valid = (
        np.isfinite(lat)
        & np.isfinite(lon)
        & (np.abs(lat) <= 90.0)
        & (np.abs(lon) <= 180.0)
    )
    rows, cols = np.where(valid)
    x, y = transformer.transform(lon[valid], lat[valid])

    # Cell centres sit at x0 + (col + 0.5) * cell and y0 - (row + 0.5) * cell.
    cell_x = float(np.polyfit(cols, x, 1)[0])
    cell_y = float(-np.polyfit(rows, y, 1)[0])
    cell = 0.5 * (cell_x + cell_y)
    x0 = float(np.median(x - (cols + 0.5) * cell))
    y0 = float(np.median(y + (rows + 0.5) * cell))

    residual = max(
        float(np.abs(x - (x0 + (cols + 0.5) * cell)).max()),
        float(np.abs(y - (y0 - (rows + 0.5) * cell)).max()),
    )
    if residual > 5.0:
        raise RuntimeError(f"{name}: lattice fit residual {residual:.2f} m is too large")

    n_rows, n_cols = lat.shape
    print(
        f"{name}: {n_rows} x {n_cols}  cell={cell:.4f} m  "
        f"origin=({x0:.2f}, {y0:.2f})  fit residual={residual:.2f} m"
    )
    return Grid(name, n_rows, n_cols, cell, x0, y0)


def check_nesting(coarse: Grid, fine: Grid) -> int:
    """Assert that the fine grid tiles the coarse one exactly, return the ratio."""
    ratio = coarse.cell / fine.cell
    nearest = int(round(ratio))
    if abs(ratio - nearest) > 1e-6:
        raise RuntimeError(f"cell size ratio {ratio} is not an integer")
    if abs(coarse.x0 - fine.x0) > 1.0 or abs(coarse.y0 - fine.y0) > 1.0:
        raise RuntimeError("the two grids do not share an origin, they cannot nest")
    if coarse.n_rows * nearest != fine.n_rows or coarse.n_cols * nearest != fine.n_cols:
        raise RuntimeError("grid dimensions are not an exact multiple")
    print(
        f"nesting: {nearest} x {nearest} = {nearest ** 2} fine cells per coarse cell, "
        f"shared origin, exact"
    )
    return nearest


# ============================================================================
# In situ network
# ============================================================================


def load_sites(path: Path, m36: Grid, m09: Grid, transformer: Transformer) -> pd.DataFrame:
    """Read the station table and tag each station with the cells it falls in.

    ``south_fork_sites.csv`` carries ``Site ID``, ``ID``, ``Latitude`` and
    ``Longitude``.  The returned frame adds the EASE row/column on both grids,
    so the figures can show which stations share a pixel.
    """
    sites = pd.read_csv(path)
    missing = {"ID", "Latitude", "Longitude"} - set(sites.columns)
    if missing:
        raise RuntimeError(f"{path.name} is missing column(s) {sorted(missing)}")

    x, y = transformer.transform(sites["Longitude"].values, sites["Latitude"].values)
    sites["x"], sites["y"] = x, y
    for grid, tag in ((m36, "36"), (m09, "09")):
        sites[f"row{tag}"] = np.floor((grid.y0 - y) / grid.cell).astype(int)
        sites[f"col{tag}"] = np.floor((x - grid.x0) / grid.cell).astype(int)
    return sites


def pick_target_cell(sites: pd.DataFrame) -> tuple[int, int]:
    """Return the 36 km cell holding the most stations.

    The network is not contained in a single 36 km pixel, so the validation
    pixel is the one the bulk of the stations fall in rather than whichever
    cell happens to contain the bounding box centre.
    """
    counts = sites.groupby(["row36", "col36"]).size().sort_values(ascending=False)
    (row, col), best = counts.index[0], counts.iloc[0]
    print(f"\nstations per 36 km cell (most populated first):")
    for (r, c), n in counts.items():
        marker = "  <- target" if (r, c) == (row, col) else ""
        ids = ", ".join(sorted(sites.loc[(sites.row36 == r) & (sites.col36 == c), "ID"]))
        print(f"  row {r} col {c}: {n:2d}  {ids}{marker}")
    print(f"target holds {best} of {len(sites)} stations")
    return int(row), int(col)


# ============================================================================
# Plotting
# ============================================================================


def draw_lattice(
    ax,
    grid: Grid,
    rows: range,
    cols: range,
    *,
    to_degrees: Transformer | None,
    color: str,
    linewidth: float,
    zorder: int,
    label: str | None = None,
) -> None:
    """Outline every cell of ``grid`` in the given row/column span."""
    first = True
    for row in rows:
        for col in cols:
            left, right, bottom, top = grid.edges(row, col)
            if to_degrees is not None:
                (left, right), (bottom, top) = to_degrees.transform(
                    (left, right), (bottom, top)
                )
            ax.add_patch(
                Rectangle(
                    (left, bottom),
                    right - left,
                    top - bottom,
                    facecolor="none",
                    edgecolor=color,
                    linewidth=linewidth,
                    zorder=zorder,
                    label=label if first else None,
                )
            )
            first = False


def plot_zoom(
    ax,
    m36: Grid,
    m09: Grid,
    target: tuple[int, int],
    ratio: int,
    sites: pd.DataFrame,
) -> None:
    """One 36 km cell with its nested 9 km cells, in projected kilometres."""
    row36, col36 = target
    left, right, bottom, top = m36.edges(row36, col36)
    cx, cy = 0.5 * (left + right), 0.5 * (bottom + top)

    # Plot in kilometres relative to the 36 km cell centre so the axes read cleanly.
    def to_km(x, y):
        return (np.asarray(x) - cx) / 1000.0, (np.asarray(y) - cy) / 1000.0

    inside = sites[(sites.row36 == row36) & (sites.col36 == col36)]
    occupied = set(zip(inside["row09"], inside["col09"]))

    x_centres, y_centres = [], []
    for k_row in range(ratio):
        for k_col in range(ratio):
            row09 = row36 * ratio + k_row
            col09 = col36 * ratio + k_col
            fl, fr, fb, ft = m09.edges(row09, col09)
            x_lo, y_lo = to_km(fl, fb)
            x_hi, y_hi = to_km(fr, ft)
            if k_row == 0:
                x_centres.append((0.5 * (x_lo + x_hi), col09))
            if k_col == 0:
                y_centres.append((0.5 * (y_lo + y_hi), row09))
            # Shade the children that actually hold a station: 6 of 16 here.
            if (row09, col09) in occupied:
                ax.add_patch(
                    Rectangle(
                        (x_lo, y_lo), x_hi - x_lo, y_hi - y_lo,
                        facecolor=COLOR_POINT, alpha=0.10, edgecolor="none",
                        zorder=1,
                        label=(
                            "9 km cell holding a station"
                            if (row09, col09) == sorted(occupied)[0] else None
                        ),
                    )
                )
            ax.add_patch(
                Rectangle(
                    (x_lo, y_lo),
                    x_hi - x_lo,
                    y_hi - y_lo,
                    facecolor="none",
                    edgecolor=COLOR_9KM,
                    linewidth=1.1,
                    zorder=2,
                    label="9 km cell (SPL3SMP_E)" if (k_row, k_col) == (0, 0) else None,
                )
            )

    # The 9 km row/column indices go on the axes, not inside the cells, so they
    # cannot collide with a station label.
    ax_top = ax.secondary_xaxis("top")
    ax_top.set_xticks([c for c, _ in x_centres], [str(n) for _, n in x_centres])
    ax_top.set_xlabel("M09 column", fontsize=8, color=COLOR_9KM)
    ax_top.tick_params(labelsize=7.5, colors=COLOR_9KM, length=0)
    ax_right = ax.secondary_yaxis("right")
    ax_right.set_yticks([c for c, _ in y_centres], [str(n) for _, n in y_centres])
    ax_right.set_ylabel("M09 row", fontsize=8, color=COLOR_9KM)
    ax_right.tick_params(labelsize=7.5, colors=COLOR_9KM, length=0)

    sx, sy = to_km(inside["x"].values, inside["y"].values)
    ax.plot(
        sx, sy, marker="o", markersize=5, linestyle="none",
        color=COLOR_POINT, markeredgecolor="white", markeredgewidth=0.6,
        zorder=6, label=f"in situ station ({len(inside)} here)",
    )
    for label, px, py in zip(inside["ID"], sx, sy):
        ax.annotate(
            label, (px, py), textcoords="offset points", xytext=(5, 3),
            fontsize=6.5, color="#2F5E33", zorder=7,
            bbox=dict(boxstyle="round,pad=0.12", facecolor="white",
                      edgecolor="none", alpha=0.65),
        )

    x_lo, y_lo = to_km(left, bottom)
    x_hi, y_hi = to_km(right, top)
    ax.add_patch(
        Rectangle(
            (x_lo, y_lo),
            x_hi - x_lo,
            y_hi - y_lo,
            facecolor="none",
            edgecolor=COLOR_36KM,
            linewidth=2.6,
            zorder=4,
            label="36 km cell (SPL3SMP)",
        )
    )

    pad = 0.12 * m36.cell / 1000.0
    ax.set_xlim(x_lo - pad, x_hi + pad)
    ax.set_ylim(y_lo - pad, y_hi + pad)
    ax.set_aspect("equal")
    ax.set_xlabel("easting from 36 km cell centre (km)")
    ax.set_ylabel("northing from 36 km cell centre (km)")
    ax.set_title(
        f"South Fork 36 km pixel (M36 row {row36}, col {col36})\n"
        f"tiled by {ratio}x{ratio} = {ratio ** 2} nine km cells, "
        f"{len(occupied)} of which hold a station"
    )
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.11), ncol=3)


def plot_context(
    ax,
    m36: Grid,
    m09: Grid,
    target: tuple[int, int],
    ratio: int,
    half_width: int,
    sites: pd.DataFrame,
    to_degrees: Transformer,
) -> None:
    """A neighbourhood of 36 km cells with the full 9 km lattice, in lon/lat."""
    row36, col36 = target
    rows36 = range(row36 - half_width, row36 + half_width + 1)
    cols36 = range(col36 - half_width, col36 + half_width + 1)
    rows09 = range(rows36.start * ratio, rows36.stop * ratio)
    cols09 = range(cols36.start * ratio, cols36.stop * ratio)

    # Shade the target cell first so every border stays visible on top of it.
    left, right, bottom, top = m36.edges(row36, col36)
    (fill_w, fill_e), (fill_s, fill_n) = to_degrees.transform(
        (left, right), (bottom, top)
    )
    ax.add_patch(
        Rectangle(
            (fill_w, fill_s),
            fill_e - fill_w,
            fill_n - fill_s,
            facecolor=COLOR_36KM,
            alpha=0.13,
            edgecolor="none",
            zorder=1,
            label="South Fork pixel",
        )
    )

    draw_lattice(
        ax, m09, rows09, cols09,
        to_degrees=to_degrees, color=COLOR_9KM, linewidth=0.4, zorder=2,
        label="9 km cell (SPL3SMP_E)",
    )
    # Its own 16 children heavier, so which 9 km cells belong to it is unambiguous.
    draw_lattice(
        ax, m09,
        range(row36 * ratio, (row36 + 1) * ratio),
        range(col36 * ratio, (col36 + 1) * ratio),
        to_degrees=to_degrees, color=COLOR_9KM, linewidth=1.3, zorder=3,
        label="its 16 nested 9 km cells",
    )
    draw_lattice(
        ax, m36, rows36, cols36,
        to_degrees=to_degrees, color=COLOR_36KM, linewidth=1.8, zorder=4,
        label="36 km cell (SPL3SMP)",
    )

    # Split the network by whether a station actually falls in the target pixel.
    in_pixel = (sites.row36 == row36) & (sites.col36 == col36)
    ax.plot(
        sites.loc[in_pixel, "Longitude"], sites.loc[in_pixel, "Latitude"],
        marker="o", markersize=5.5, linestyle="none", color=COLOR_POINT,
        markeredgecolor="white", markeredgewidth=0.6, zorder=6,
        label=f"station in the pixel ({int(in_pixel.sum())})",
    )
    ax.plot(
        sites.loc[~in_pixel, "Longitude"], sites.loc[~in_pixel, "Latitude"],
        marker="s", markersize=5.0, linestyle="none", color=COLOR_OUTSIDE,
        markeredgecolor="white", markeredgewidth=0.6, zorder=6,
        label=f"station in a neighbour ({int((~in_pixel).sum())})",
    )

    west, _, _, north = m36.edges(rows36.start, cols36.start)
    _, east, south, _ = m36.edges(rows36.stop - 1, cols36.stop - 1)
    (x_lo, x_hi), (y_lo, y_hi) = to_degrees.transform((west, east), (south, north))
    pad_x = 0.03 * (x_hi - x_lo)
    pad_y = 0.03 * (y_hi - y_lo)
    ax.set_xlim(x_lo - pad_x, x_hi + pad_x)
    ax.set_ylim(y_lo - pad_y, y_hi + pad_y)
    ax.set_xlabel("longitude (deg)")
    ax.set_ylabel("latitude (deg)")
    ax.set_title(
        f"{len(rows36)}x{len(cols36)} block of 36 km cells in lon/lat\n"
        "the network spills out of the pixel it is quoted at"
    )
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.11), ncol=2)


def plot_world_map(
    fig,
    m36: Grid,
    target: tuple[int, int],
    sites: pd.DataFrame,
    to_degrees: Transformer,
) -> None:
    """Locate the pixel on the globe, in geographic projections rather than EASE2.

    Three steps of zoom, each an ordinary map projection: Robinson for the
    globe, Lambert conformal for the United States, plate carree for the
    watershed.  At global scale a 36 km box is far smaller than a line width,
    so the first panel marks it rather than drawing it to scale.
    """
    row36, col36 = target
    left, right, bottom, top = m36.edges(row36, col36)
    (lon_w, lon_e), (lat_s, lat_n) = to_degrees.transform((left, right), (bottom, top))
    lon_c, lat_c = 0.5 * (lon_w + lon_e), 0.5 * (lat_s + lat_n)
    geo = ccrs.PlateCarree()

    # Two small locator panels stacked on the left, the detail map on the right.
    spec = fig.add_gridspec(2, 2, width_ratios=[1.0, 1.35])

    # ---- (a) the globe ----------------------------------------------------
    ax_a = fig.add_subplot(spec[0, 0], projection=ccrs.Robinson(central_longitude=lon_c))
    ax_a.set_global()
    ax_a.add_feature(cfeature.OCEAN, facecolor="#EAF1F7")
    ax_a.add_feature(cfeature.LAND, facecolor="#F4F1EA")
    ax_a.add_feature(cfeature.COASTLINE, linewidth=0.35, edgecolor="#7A7A7A")
    ax_a.gridlines(linewidth=0.3, color="#BBBBBB", alpha=0.7)
    ax_a.plot(
        lon_c, lat_c, marker="o", markersize=7, transform=geo,
        color=COLOR_36KM, markeredgecolor="white", markeredgewidth=1.0, zorder=5,
    )
    ax_a.set_title("(a) on the globe, Robinson", fontsize=9.5)

    # ---- (b) the United States -------------------------------------------
    ax_b = fig.add_subplot(
        spec[1, 0],
        projection=ccrs.LambertConformal(central_longitude=-96, central_latitude=39),
    )
    ax_b.set_extent([-125, -66, 24, 50], crs=geo)
    ax_b.add_feature(cfeature.OCEAN, facecolor="#EAF1F7")
    ax_b.add_feature(cfeature.LAND, facecolor="#F4F1EA")
    ax_b.add_feature(cfeature.STATES, linewidth=0.35, edgecolor="#AAAAAA")
    ax_b.add_feature(cfeature.COASTLINE, linewidth=0.4, edgecolor="#7A7A7A")
    ax_b.plot(
        lon_c, lat_c, marker="o", markersize=8, transform=geo,
        color=COLOR_36KM, markeredgecolor="white", markeredgewidth=1.0, zorder=5,
    )
    ax_b.annotate(
        "South Fork,\ncentral Iowa",
        xy=(0.52, 0.60), xycoords="axes fraction", ha="center", va="top",
        fontsize=8, color="#7A3D18",
    )
    ax_b.set_title("(b) in the United States, Lambert conformal", fontsize=9.5)

    # ---- (c) the watershed ------------------------------------------------
    ax_c = fig.add_subplot(spec[:, 1], projection=geo)
    # Frame on the pixel and every station, so the spill-over is visible.
    pad = 0.06
    ax_c.set_extent(
        [
            min(lon_w, sites["Longitude"].min()) - pad,
            max(lon_e, sites["Longitude"].max()) + pad,
            min(lat_s, sites["Latitude"].min()) - pad,
            max(lat_n, sites["Latitude"].max()) + pad,
        ],
        crs=geo,
    )
    ax_c.add_feature(
        cfeature.RIVERS.with_scale("10m"), linewidth=0.7, edgecolor="#6FA8C7"
    )
    # The neighbouring 36 km cells, so it is clear which pixel a station belongs to.
    for d_row in (-1, 0, 1):
        for d_col in (-1, 0, 1):
            if (d_row, d_col) == (0, 0):
                continue
            nl, nr, nb, nt = m36.edges(row36 + d_row, col36 + d_col)
            (nw, ne), (ns, nn) = to_degrees.transform((nl, nr), (nb, nt))
            ax_c.add_patch(
                Rectangle(
                    (nw, ns), ne - nw, nn - ns, facecolor="none",
                    edgecolor=COLOR_36KM, linewidth=0.8, alpha=0.45,
                    transform=geo, zorder=2,
                    label="neighbouring 36 km cell" if (d_row, d_col) == (-1, -1) else None,
                )
            )
    ax_c.add_patch(
        Rectangle(
            (lon_w, lat_s), lon_e - lon_w, lat_n - lat_s,
            facecolor=COLOR_36KM, alpha=0.15, edgecolor=COLOR_36KM,
            linewidth=2.0, transform=geo, zorder=3,
            label="the 36 km pixel",
        )
    )
    in_pixel = (sites.row36 == row36) & (sites.col36 == col36)
    ax_c.plot(
        sites.loc[in_pixel, "Longitude"], sites.loc[in_pixel, "Latitude"],
        marker="o", markersize=5.5, linestyle="none", transform=geo,
        color=COLOR_POINT, markeredgecolor="white", markeredgewidth=0.6, zorder=5,
        label=f"station in the pixel ({int(in_pixel.sum())})",
    )
    ax_c.plot(
        sites.loc[~in_pixel, "Longitude"], sites.loc[~in_pixel, "Latitude"],
        marker="s", markersize=5.0, linestyle="none", transform=geo,
        color=COLOR_OUTSIDE, markeredgecolor="white", markeredgewidth=0.6, zorder=5,
        label=f"station in a neighbour ({int((~in_pixel).sum())})",
    )
    grid_lines = ax_c.gridlines(
        draw_labels=True, linewidth=0.3, color="#BBBBBB", alpha=0.8
    )
    grid_lines.top_labels = False
    grid_lines.right_labels = False
    for label, lon_s, lat_st in zip(sites["ID"], sites["Longitude"], sites["Latitude"]):
        ax_c.text(
            lon_s + 0.008, lat_st + 0.006, label, transform=geo,
            fontsize=6.5, color="#444444", zorder=6,
        )
    ax_c.set_title("(c) the watershed, plate carree", fontsize=9.5)
    ax_c.text(
        0.015, 0.985,
        f"pixel spans lon {lon_w:.3f} to {lon_e:.3f}\nlat {lat_s:.3f} to {lat_n:.3f}",
        transform=ax_c.transAxes, ha="left", va="top", fontsize=7.5,
        color="#7A3D18", zorder=7,
    )
    ax_c.legend(loc="upper right", fontsize=8, frameon=True, framealpha=0.92)


# ============================================================================
# Entry point
# ============================================================================


def default_paths() -> tuple[Path, Path]:
    """Return the raw and processed South Fork directories."""
    # .../src/code/southfork/02_SMAP-products.py -> .../src/data
    data_root = Path(__file__).resolve().parents[2] / "data"
    return data_root / "raw" / "southfork", data_root / "processed" / "southfork"


def main() -> None:
    raw_dir, processed_dir = default_paths()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw-dir", type=Path, default=raw_dir, help="Folder with the two .h5 granules.")
    parser.add_argument("--out-dir", type=Path, default=processed_dir, help="Output folder.")
    parser.add_argument("--lat", type=float, default=None, help="Override: latitude used to pick the 36 km cell.")
    parser.add_argument("--lon", type=float, default=None, help="Override: longitude used to pick the 36 km cell.")
    parser.add_argument("--context", type=int, default=1, help="Half width, in 36 km cells, of the context panel.")
    args = parser.parse_args()

    to_metres = Transformer.from_crs("EPSG:4326", EASE2_GLOBAL, always_xy=True)
    to_degrees = Transformer.from_crs(EASE2_GLOBAL, "EPSG:4326", always_xy=True)

    m36 = fit_grid(args.raw_dir / FILE_36KM, "M36", to_metres)
    m09 = fit_grid(args.raw_dir / FILE_9KM, "M09", to_metres)
    ratio = check_nesting(m36, m09)

    sites = load_sites(args.raw_dir / FILE_SITES, m36, m09, to_metres)
    if (args.lat is None) != (args.lon is None):
        parser.error("--lat and --lon must be given together")
    if args.lat is not None:
        target = m36.cell_of(*to_metres.transform(args.lon, args.lat))
        print(f"target 36 km cell from --lat/--lon: row {target[0]}, col {target[1]}")
    else:
        target = pick_target_cell(sites)

    row36, col36 = target
    left, right, bottom, top = m36.edges(row36, col36)
    (lon_w, lon_e), (lat_s, lat_n) = to_degrees.transform((left, right), (bottom, top))
    print(
        f"target 36 km cell: row {row36}, col {col36}  "
        f"lon {lon_w:.4f}..{lon_e:.4f}  lat {lat_s:.4f}..{lat_n:.4f}"
    )
    print(
        f"  its 9 km children: rows {row36 * ratio}..{row36 * ratio + ratio - 1}, "
        f"cols {col36 * ratio}..{col36 * ratio + ratio - 1}"
    )
    in_pixel = sites[(sites.row36 == row36) & (sites.col36 == col36)]
    print(
        f"  stations inside it occupy {in_pixel.groupby(['row09', 'col09']).ngroups} "
        f"of the {ratio ** 2} nested 9 km cells"
    )

    figures_dir = args.out_dir / "figures"
    figures_dir.mkdir(parents=True, exist_ok=True)

    with plt.rc_context(PLOT_STYLE):
        fig, axes = plt.subplots(1, 2, figsize=(13.5, 7.2), layout="constrained")
        plot_zoom(axes[0], m36, m09, target, ratio, sites)
        plot_context(
            axes[1], m36, m09, target, ratio, args.context, sites, to_degrees,
        )
        fig.suptitle(
            "EASE-Grid 2.0 lattice: 9 km enhanced cells nested in one 36 km cell",
            fontsize=12,
        )
        lattice_path = figures_dir / "02_grid_lattice_southfork_pixel.png"
        fig.savefig(lattice_path)
        plt.close(fig)
        print(f"wrote {lattice_path}")

        # Cartopy axes hold a fixed aspect, which tight_layout cannot reconcile;
        # constrained layout packs them without the titles colliding.
        fig = plt.figure(figsize=(12.5, 6.8), layout="constrained")
        plot_world_map(fig, m36, target, sites, to_degrees)
        fig.suptitle(
            "Where the South Fork 36 km SMAP pixel sits, in geographic projections",
            fontsize=12,
        )
        world_path = figures_dir / "02_southfork_pixel_world_map.png"
        fig.savefig(world_path)
        plt.close(fig)
        print(f"wrote {world_path}")


if __name__ == "__main__":
    main()
