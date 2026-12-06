#!/usr/bin/env python3
"""
07_generate_holdout_manifests.py

Make the artificial gaps (holdouts) that every method is scored on. Each
holdout hides some observed SMAP pixels of one date-pass field (one
retrieval). The hidden pixels are the targets, the observed pixels left are
the source pixels that same-day methods may use, and the hidden observed values
score the predictions. ML, GI, and the stacks all predict exactly the same
targets, so their scores compare directly, and every target is written with
its context (distance to the nearest source pixel, source pixels around it,
quality flag, position in the cut), so later analyses can ask when which method
does better.

Designs (settings in 00_config.py)
    random_cell     25% of the observed pixels, drawn at random with a seed per
                    field. Every target keeps observed neighbors around it.
    spatial_block   one rectangle of whole lattice rows and columns. The
                    observed pixels are split into 4 bands of rows and 4 bands
                    of columns with about equal counts, and the 2 x 2 group of
                    bands closest to 25% of the observed pixels is hidden.
    swath_cut_<w>   the real swath edge moved w pixels inward, row by row (see
                    below). One design per width in SWATH_CUT_WIDTHS_PX
                    (2, 5, 10, 20), each scored on its own.
    whole_field     every observed pixel of every field with at least one. No
                    same-day SMAP is left, so only the ML fallback can predict;
                    this checks the fallback against observations.

How a swath cut is made
    1. The lattice is a rectangle of rows (north to south) and columns (west to
       east). Every row is read from the east border and from the west border.
       A row has an edge on that side when its border pixel is missing, the
       missing run that starts at the border is at least SWATH_MIN_GAP_RUN_PIXELS
       long, and an observed pixel ends the run. That observed pixel is the
       real edge of the row.
    2. The side with more edge rows is the gap side of the field. A field with
       fewer than SWATH_MIN_EDGE_ROWS edge rows on its gap side has no swath
       edge and gets no cut.
    3. In every edge row, the observed pixels in the w columns next to the gap
       (starting with the real edge pixel) are hidden. Rows without an edge are
       not cut. No line is fitted, so the cut keeps the exact staircase shape
       of the real edge, and the source pixels lie on one side, as in a real
       swath gap.
    4. All widths use the same fields: a field gets cuts only when its widest
       cut still leaves MIN_SOURCE_PIXELS source pixels and its narrowest cut
       hides at least MIN_HOLDOUT_PIXELS. The cuts are therefore nested (the
       2 px targets are also targets of the 5, 10, and 20 px cuts), and the
       widths can be compared on the same pixels.

Assumptions and constraints
    - The lattice is the fixed 42 x 86 rectangle of 01. Over Iowa, the gap
      between two SMAP swaths of the same pass is wider than the lattice, so a
      field shows at most one real swath edge, running roughly north to south;
      reading rows from the borders finds it. A field whose missing pixels have
      another shape (scattered quality problems, frozen ground, interference)
      usually has too few edge rows and gets no cut.
    - Rows where the border run is shorter than SWATH_MIN_GAP_RUN_PIXELS are
      not cut, so a few missing border pixels are never mistaken for a swath
      gap. Near the ends of an edge this leaves a few rows uncut.
    - Missing pixels inside a cut stay missing; only observed pixels become
      targets. A row whose observed run is narrower than w is hidden entirely.
    - Every observed pixel counts, whatever its quality flag; the flag of each
      target is written so it can be analyzed later.
    - Distances are between pixel centroids in EASE-Grid 2.0 meters, so a side
      neighbor is 9 km away and a diagonal neighbor 12.7 km.
    - Original gaps (pixels missing in the real retrieval) are measured the same
      way, from each missing pixel of a partially observed field to its nearest
      observed pixel, so every design can be compared with the gaps that are
      filled in production.

GI tuning sample (2020-2023, read by 09)
    For every year, pass, and design family, GI_TUNING_FIELDS_PER_YEAR_PASS
    fields are drawn with a seed from the fields that can hold the design, and
    their gaps are made by the same functions. random_cell and spatial_block
    draw their own fields (the same draw as the earlier version, so the same
    fields), and the swath cuts draw one set of fields used by every width.
    2024 and 2025 are never used for tuning.

Reproducibility
    Every random choice uses a seed made from the split, pass, date (or year),
    and design (stable_seed in gapfill_workflow_common.py), so a rerun on the
    same complete tables gives the same targets. random_cell draws exactly as
    the earlier version did.

Inputs
    01_smap_lattice/smap_lattice_iowa.parquet          lattice (from 01)
    03_full_smap_iem_data/<pass>/complete/*.csv        observed SMAP and quality flag (from 03)

Outputs (07_holdout_manifests/)
    holdouts_<split>_<year>_<design>.csv    one row per target pixel, for example
                                            holdouts_validation_2024_swath_cut_05.csv
                                            (split validation 2024 and test 2025; every design)
    holdouts_tuning_2020-2023_<design>.csv  GI tuning sample (every design except whole_field)
    holdout_field_summary.csv               one row per field and design (all splits): targets,
                                            sources, distances, or why the field was skipped
    holdout_design_summary.csv              fields, targets, and distance percentiles per split,
                                            pass, and design, and the same for the original gaps
    holdout_report.txt                      the summary in words
    figures/holdout_examples.png/.pdf       one 2024 AM field: observed and every design
    figures/distance_to_source.png/.pdf     distance to the nearest source pixel, every design
                                            and the original gaps (2024)

Manifest columns
    split, year, date, pass, file_id, holdout_mode, smap_pixel_key
    observed                        the hidden SMAP value (m3/m3)
    retrieval_qual_flag             its SMAP quality flag (empty when the complete table has none)
    x, y                            pixel centroid (EASE-Grid 2.0, m)
    lattice_row, lattice_col        position in the lattice grid
    distance_to_nearest_source_km   empty for whole_field (no source pixel)
    source_neighbors_3x3            source pixels among the 8 neighbors (0 to 8)
    cut_width_px                    swath cuts only: the width w
    cut_column                      swath cuts only: 1 for the real edge pixel next to the
                                    original gap, w for the column next to the source pixels

Run (from the project root)
    python src/code/smap_gap_filling/07_generate_holdout_manifests.py
    On Nova
    sbatch src/code/smap_gap_filling/hpc/run_07_generate_holdout_manifests.sbatch
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

# Nova has no display. The Agg backend draws figures straight to files; it has
# to be chosen before pyplot is imported.
matplotlib.use(backend="Agg")

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.colors import Normalize  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402
from scipy.spatial import cKDTree  # noqa: E402

from gapfill_workflow_common import (  # noqa: E402
    HOLDOUT_MODE_LABELS,
    MISSING_PIXEL_COLOR,
    PASS_LABELS,
    POINT_SENSOR_COLOR,
    SM_CMAP,
    SOIL_MOISTURE_UNIT,
    TARGET_PIXEL_COLOR,
    VIRIDIS,
    apply_figure_style,
    cfg,
    file_id_from_path,
    list_complete_files,
    load_lattice_with_grid,
    parse_date_from_filename,
    save_figure,
    stable_seed,
)


# =============================================================================
# Settings of this script
# =============================================================================

# Column names written by 03.
FLAG_COLUMN = "retrieval_qual_flag"

# Name of the swath-cut family in seeds, tuning draws, and the report.
SWATH_CUT_FAMILY = "swath_cut"
WIDTH_OF_MODE = dict(zip(cfg.SWATH_CUT_MODES, cfg.SWATH_CUT_WIDTHS_PX))

# Pseudo-design used in the summaries for the pixels missing in the real
# retrievals of partially observed fields.
ORIGINAL_GAPS = "original_gaps"
ORIGINAL_GAPS_LABEL = "Original gaps"

# The example figure shows the 2024 field of this pass that holds every design
# and whose observed share is closest to EXAMPLE_OBSERVED_SHARE, so the real
# gap and the cuts are both large enough to see.
EXAMPLE_PASS = "am"
EXAMPLE_OBSERVED_SHARE = 0.60

# Percentiles of the distance to the nearest source pixel kept in the design
# summary and drawn in the distance figure.
DISTANCE_PERCENTILES = [5, 25, 50, 75, 95]

# Figure size and fonts (two-column journal width, 8 pt text).
FIGURE_WIDTH_IN = 7.2
DISTANCE_FIGURE_WIDTH_IN = 3.5
FONT_SIZE_PT = 8

OUT_DIR = cfg.HOLDOUT_DIR
FIG_DIR = OUT_DIR / "figures"
FIELD_SUMMARY_PATH = cfg.HOLDOUT_FIELD_SUMMARY_PATH
DESIGN_SUMMARY_PATH = OUT_DIR / "holdout_design_summary.csv"
REPORT_PATH = OUT_DIR / "holdout_report.txt"

MANIFEST_COLUMNS = [
    "split", "year", "date", "pass", "file_id", "holdout_mode", cfg.KEY, "observed", FLAG_COLUMN,
    "x", "y", "lattice_row", "lattice_col", "distance_to_nearest_source_km", "source_neighbors_3x3",
    "cut_width_px", "cut_column",
]


# =============================================================================
# Lattice and fields
# =============================================================================

class Lattice:
    """Lattice arrays used for every field: keys, grid positions, and coordinates."""

    def __init__(self) -> None:
        cells = load_lattice_with_grid()
        self.keys = cells[cfg.KEY].to_numpy()
        self.rows = cells["lattice_row"].to_numpy(dtype=int)
        self.cols = cells["lattice_col"].to_numpy(dtype=int)
        self.x = cells["x"].to_numpy(dtype=float)
        self.y = cells["y"].to_numpy(dtype=float)
        self.xy_km = np.column_stack(tup=(self.x, self.y)) / 1000.0
        self.n_rows = int(cells.attrs["n_rows"])
        self.n_cols = int(cells.attrs["n_cols"])
        self.spacing_km = float(cells.attrs["spacing_m"]) / 1000.0
        self.n_pixels = len(cells)
        self.index_of_key = {key: index for index, key in enumerate(self.keys)}
        if self.n_pixels != self.n_rows * self.n_cols:
            raise ValueError("The lattice is not a full rectangle of rows and columns; rerun 01.")


def read_field(path: Path, lattice: Lattice) -> dict:
    """Observed SMAP of one retrieval, in file order and on the lattice.

    Returns
        observed_file_rows   row numbers (in the complete table) of the observed pixels
        observed_index       lattice index of each observed pixel (same order)
        value_by_index       SMAP value of every lattice pixel (NaN where missing)
        flag_by_index        quality flag of every lattice pixel (NaN where none)
        observed_grid        True where observed, as a lattice_row x lattice_col array
    """
    header = pd.read_csv(filepath_or_buffer=path, nrows=0).columns
    columns = [cfg.KEY, cfg.TARGET] + ([FLAG_COLUMN] if FLAG_COLUMN in header else [])
    table = pd.read_csv(filepath_or_buffer=path, usecols=columns, dtype={cfg.KEY: str})
    values = pd.to_numeric(arg=table[cfg.TARGET], errors="coerce").to_numpy(dtype=float)

    index_of_row = table[cfg.KEY].map(lattice.index_of_key)
    if index_of_row.isna().any():
        unknown = table.loc[index_of_row.isna(), cfg.KEY].head(n=3).tolist()
        raise ValueError(f"{path.name} has pixel keys that are not in the lattice, for example {unknown}.")
    index_of_row = index_of_row.to_numpy(dtype=int)

    observed_file_rows = np.flatnonzero(np.isfinite(values))
    observed_index = index_of_row[observed_file_rows]

    value_by_index = np.full(shape=lattice.n_pixels, fill_value=np.nan)
    value_by_index[observed_index] = values[observed_file_rows]
    flag_by_index = np.full(shape=lattice.n_pixels, fill_value=np.nan)
    if FLAG_COLUMN in table.columns:
        flag_by_index[index_of_row] = pd.to_numeric(arg=table[FLAG_COLUMN], errors="coerce").to_numpy(dtype=float)

    observed_grid = np.zeros(shape=(lattice.n_rows, lattice.n_cols), dtype=bool)
    observed_grid[lattice.rows[observed_index], lattice.cols[observed_index]] = True

    return {
        "observed_file_rows": observed_file_rows,
        "observed_index": observed_index,
        "value_by_index": value_by_index,
        "flag_by_index": flag_by_index,
        "observed_grid": observed_grid,
    }


# =============================================================================
# Swath edge
# =============================================================================

def edge_rows_from_side(observed_grid: np.ndarray, side: str) -> tuple[np.ndarray, np.ndarray]:
    """Rows with a swath edge on one side ("east" or "west") and the column of their edge pixel."""
    n_cols = observed_grid.shape[1]
    # Read every row from the chosen border: flipping the columns makes the
    # east border the first column.
    from_border = observed_grid if side == "west" else observed_grid[:, ::-1]

    row_has_observed = from_border.any(axis=1)
    # argmax of a boolean row is the position of its first True, which is the
    # length of the missing run that starts at the border (0 when the border
    # pixel is observed).
    missing_run_length = from_border.argmax(axis=1)
    is_edge_row = row_has_observed & (missing_run_length >= cfg.SWATH_MIN_GAP_RUN_PIXELS)

    edge_rows = np.flatnonzero(a=is_edge_row)
    run = missing_run_length[edge_rows]
    edge_cols = run if side == "west" else n_cols - 1 - run
    return edge_rows, edge_cols


def find_swath_edge(observed_grid: np.ndarray) -> dict:
    """The real swath edge of a field: gap side, edge rows, and the edge column of each.

    The side with more edge rows is the gap side (east wins a tie). The edge is
    usable when that side has at least SWATH_MIN_EDGE_ROWS edge rows.
    """
    sides = {side: edge_rows_from_side(observed_grid=observed_grid, side=side) for side in ["east", "west"]}
    gap_side = "east" if len(sides["east"][0]) >= len(sides["west"][0]) else "west"
    edge_rows, edge_cols = sides[gap_side]
    return {
        "gap_side": gap_side,
        "edge_rows": edge_rows,
        "edge_cols": edge_cols,
        "n_edge_rows": len(edge_rows),
        "usable": len(edge_rows) >= cfg.SWATH_MIN_EDGE_ROWS,
    }


def swath_cut_targets(field: dict, edge: dict, lattice: Lattice, width: int) -> tuple[np.ndarray, np.ndarray]:
    """Targets of one swath cut and the cut column of each (1 = the real edge pixel).

    In every edge row, the observed pixels in the width columns that start at
    the edge pixel and go inward (away from the gap) are hidden.
    """
    observed_index = field["observed_index"]
    rows, cols = lattice.rows[observed_index], lattice.cols[observed_index]

    edge_col_of_row = np.full(shape=lattice.n_rows, fill_value=np.nan)
    edge_col_of_row[edge["edge_rows"]] = edge["edge_cols"]
    edge_col = edge_col_of_row[rows]

    # Columns from the edge pixel inward: 0 for the edge pixel, 1 for the next
    # pixel away from the gap, and so on. Rows without an edge give NaN.
    columns_inward = (edge_col - cols) if edge["gap_side"] == "east" else (cols - edge_col)
    with np.errstate(invalid="ignore"):
        in_cut = (columns_inward >= 0) & (columns_inward < width)

    return observed_index[in_cut], columns_inward[in_cut].astype(dtype=int) + 1


def swath_cut_status(field: dict, edge: dict, lattice: Lattice) -> str:
    """Whether a field gets swath cuts ("created") or why not.

    Every width uses the same fields, so the field must hold the narrowest cut
    (at least MIN_HOLDOUT_PIXELS targets) and the widest (at least
    MIN_SOURCE_PIXELS source pixels left). The cuts are nested, so checking
    these two is enough.
    """
    n_observed = len(field["observed_index"])
    if n_observed == 0:
        return "skipped_no_observed_pixels"
    if n_observed < cfg.MIN_OBSERVED_PIXELS_FOR_HOLDOUT:
        return "skipped_too_few_observed"
    if not edge["usable"]:
        return "skipped_no_swath_edge"
    narrowest, _ = swath_cut_targets(field=field, edge=edge, lattice=lattice, width=min(cfg.SWATH_CUT_WIDTHS_PX))
    if len(narrowest) < cfg.MIN_HOLDOUT_PIXELS:
        return "skipped_narrowest_cut_too_few_targets"
    widest, _ = swath_cut_targets(field=field, edge=edge, lattice=lattice, width=max(cfg.SWATH_CUT_WIDTHS_PX))
    if n_observed - len(widest) < cfg.MIN_SOURCE_PIXELS:
        return "skipped_widest_cut_too_few_sources"
    return "created"


# =============================================================================
# Random cell and spatial block (the same rules as the earlier version)
# =============================================================================

def holdout_size(n_observed: int) -> int:
    """Number of targets wanted (random_cell and spatial_block).

    HOLDOUT_FRACTION of the observed pixels, at least MIN_HOLDOUT_PIXELS, and
    never so many that fewer than MIN_SOURCE_PIXELS remain.
    """
    desired = max(cfg.MIN_HOLDOUT_PIXELS, int(round(cfg.HOLDOUT_FRACTION * n_observed)))
    return min(desired, n_observed - cfg.MIN_SOURCE_PIXELS)


def random_cell_targets(field: dict, split: str, pass_name: str, date: pd.Timestamp) -> tuple[np.ndarray | None, str]:
    """Randomly drawn targets.

    The draw is taken from the row numbers of the observed pixels in the
    complete table with the seed of the earlier version, so identical inputs
    give identical targets.
    """
    size = holdout_size(n_observed=len(field["observed_file_rows"]))
    if size < cfg.MIN_HOLDOUT_PIXELS:
        return None, "skipped_too_few_sources_after_hiding"

    generator = np.random.default_rng(seed=stable_seed(split, pass_name, date.date(), "random_cell"))
    chosen_file_rows = generator.choice(a=field["observed_file_rows"], size=size, replace=False)
    position_of_file_row = {file_row: position for position, file_row in enumerate(field["observed_file_rows"])}
    chosen_positions = np.array(object=[position_of_file_row[file_row] for file_row in np.sort(a=chosen_file_rows)])
    return field["observed_index"][chosen_positions], "created"


def equal_count_bands(positions: np.ndarray, n_bands: int) -> np.ndarray:
    """Group whole lattice rows (or columns) into n_bands contiguous bands.

    Each band holds about the same number of observed pixels. A row belongs to
    the band that contains the middle of its share of the cumulative count, so a
    row is never split between two bands.
    """
    unique_positions, counts = np.unique(ar=positions, return_counts=True)
    count_before = np.cumsum(a=counts) - counts
    middle_share = (count_before + counts / 2.0) / counts.sum()
    band_of_unique = np.minimum((middle_share * n_bands).astype(dtype=int), n_bands - 1)
    return band_of_unique[np.searchsorted(a=unique_positions, v=positions)]


def spatial_block_targets(field: dict, lattice: Lattice, split: str, pass_name: str, date: pd.Timestamp) -> tuple[np.ndarray | None, str, str]:
    """One contiguous block of whole row and column bands.

    Every SPATIAL_BLOCK_WIDTH x SPATIAL_BLOCK_WIDTH group of bands is a
    candidate. The candidate whose size is closest to the wanted size is
    hidden; ties are broken with a seed per field. Returns the targets, the
    status, and the bands used (for example "rows 1-2, columns 0-1").
    """
    observed_index = field["observed_index"]
    n_observed = len(observed_index)
    size = holdout_size(n_observed=n_observed)
    grid_size, width = cfg.SPATIAL_BLOCK_GRID_SIZE, cfg.SPATIAL_BLOCK_WIDTH

    row_band = equal_count_bands(positions=lattice.rows[observed_index], n_bands=grid_size)
    col_band = equal_count_bands(positions=lattice.cols[observed_index], n_bands=grid_size)

    candidates = []
    for row_start in range(grid_size - width + 1):
        for col_start in range(grid_size - width + 1):
            inside = (
                (row_band >= row_start) & (row_band < row_start + width)
                & (col_band >= col_start) & (col_band < col_start + width)
            )
            n_inside = int(inside.sum())
            if cfg.MIN_HOLDOUT_PIXELS <= n_inside <= n_observed - cfg.MIN_SOURCE_PIXELS:
                candidates.append((abs(n_inside - size), row_start, col_start, inside))

    if not candidates:
        return None, "skipped_no_valid_block", ""

    best_score = min(candidate[0] for candidate in candidates)
    best = [candidate for candidate in candidates if candidate[0] == best_score]
    generator = np.random.default_rng(seed=stable_seed(split, pass_name, date.date(), "spatial_block"))
    _, row_start, col_start, inside = best[int(generator.integers(low=0, high=len(best)))]
    bands = f"rows {row_start}-{row_start + width - 1}, columns {col_start}-{col_start + width - 1}"
    return observed_index[inside], "created", bands


# =============================================================================
# Target context
# =============================================================================

def distance_to_nearest_source_km(targets: np.ndarray, sources: np.ndarray, lattice: Lattice) -> np.ndarray:
    """Distance from every target centroid to the nearest source centroid (km); NaN without sources."""
    if len(sources) == 0 or len(targets) == 0:
        return np.full(shape=len(targets), fill_value=np.nan)
    # cKDTree answers "nearest source" for all targets at once.
    distances, _ = cKDTree(data=lattice.xy_km[sources]).query(x=lattice.xy_km[targets], k=1)
    return distances


def source_neighbor_count(targets: np.ndarray, sources: np.ndarray, lattice: Lattice) -> np.ndarray:
    """Number of source pixels among the 8 neighbors of every target (0 to 8)."""
    source_grid = np.zeros(shape=(lattice.n_rows + 2, lattice.n_cols + 2), dtype=int)
    # The grid has a one-pixel frame of zeros, so the shifts below never wrap
    # around the lattice border.
    source_grid[lattice.rows[sources] + 1, lattice.cols[sources] + 1] = 1
    neighbors = np.zeros(shape=(lattice.n_rows, lattice.n_cols), dtype=int)
    for d_row in (-1, 0, 1):
        for d_col in (-1, 0, 1):
            if (d_row, d_col) != (0, 0):
                neighbors += source_grid[1 + d_row: 1 + d_row + lattice.n_rows, 1 + d_col: 1 + d_col + lattice.n_cols]
    return neighbors[lattice.rows[targets], lattice.cols[targets]]


def make_manifest_rows(targets: np.ndarray, field: dict, lattice: Lattice, context: dict, cut_columns: np.ndarray | None) -> pd.DataFrame:
    """Manifest rows of one field and one design, with the context of every target."""
    observed_index = field["observed_index"]
    sources = np.setdiff1d(ar1=observed_index, ar2=targets, assume_unique=True)
    width = WIDTH_OF_MODE.get(context["holdout_mode"])

    rows = pd.DataFrame(
        data={
            "split": context["split"],
            "year": context["year"],
            "date": context["date_text"],
            "pass": context["pass"],
            "file_id": context["file_id"],
            "holdout_mode": context["holdout_mode"],
            cfg.KEY: lattice.keys[targets],
            "observed": field["value_by_index"][targets],
            # Nullable integers, so a missing flag is written as an empty cell, not as NaN or 0.
            FLAG_COLUMN: pd.array(data=field["flag_by_index"][targets], dtype="Int64"),
            "x": lattice.x[targets],
            "y": lattice.y[targets],
            "lattice_row": lattice.rows[targets],
            "lattice_col": lattice.cols[targets],
            "distance_to_nearest_source_km": np.round(distance_to_nearest_source_km(targets=targets, sources=sources, lattice=lattice), decimals=3),
            "source_neighbors_3x3": source_neighbor_count(targets=targets, sources=sources, lattice=lattice),
            "cut_width_px": pd.array(data=[width] * len(targets), dtype="Int64"),
            "cut_column": pd.array(data=cut_columns if cut_columns is not None else [None] * len(targets), dtype="Int64"),
        }
    )
    return rows[MANIFEST_COLUMNS]


# =============================================================================
# All designs of one field
# =============================================================================

def build_field_holdouts(field: dict, lattice: Lattice, context: dict, holdout_modes: list[str]) -> tuple[dict[str, pd.DataFrame], list[dict]]:
    """The requested designs for one field: manifest rows per design and one summary row per design."""
    split, pass_name, date = context["split"], context["pass"], context["date"]
    observed_index = field["observed_index"]
    n_observed = len(observed_index)
    edge = find_swath_edge(observed_grid=field["observed_grid"])
    cut_status = swath_cut_status(field=field, edge=edge, lattice=lattice) if any(mode in WIDTH_OF_MODE for mode in holdout_modes) else ""

    manifests: dict[str, pd.DataFrame] = {}
    summary_rows: list[dict] = []
    for holdout_mode in holdout_modes:
        targets, cut_columns, block_bands = None, None, ""

        if n_observed == 0:
            status = "skipped_no_observed_pixels"
        elif holdout_mode == "whole_field":
            targets, status = observed_index, "created"
        elif n_observed < cfg.MIN_OBSERVED_PIXELS_FOR_HOLDOUT:
            status = "skipped_too_few_observed"
        elif holdout_mode == "random_cell":
            targets, status = random_cell_targets(field=field, split=split, pass_name=pass_name, date=date)
        elif holdout_mode == "spatial_block":
            targets, status, block_bands = spatial_block_targets(field=field, lattice=lattice, split=split, pass_name=pass_name, date=date)
        elif holdout_mode in WIDTH_OF_MODE:
            status = cut_status
            if status == "created":
                targets, cut_columns = swath_cut_targets(field=field, edge=edge, lattice=lattice, width=WIDTH_OF_MODE[holdout_mode])
        else:
            raise ValueError(f"Unknown holdout design {holdout_mode!r}.")

        row = {
            "split": split,
            "year": context["year"],
            "date": context["date_text"],
            "pass": pass_name,
            "file_id": context["file_id"],
            "holdout_mode": holdout_mode,
            "n_observed": n_observed,
            "observed_share": n_observed / lattice.n_pixels,
            "status": status,
            "n_targets": 0,
            "n_sources": n_observed,
            "target_share": 0.0,
            "median_distance_km": np.nan,
            "max_distance_km": np.nan,
            "block_bands": block_bands,
            "cut_gap_side": edge["gap_side"] if holdout_mode in WIDTH_OF_MODE and edge["n_edge_rows"] else "",
            "cut_edge_rows": edge["n_edge_rows"] if holdout_mode in WIDTH_OF_MODE else np.nan,
        }

        if targets is not None and len(targets) > 0:
            rows = make_manifest_rows(targets=targets, field=field, lattice=lattice, context={**context, "holdout_mode": holdout_mode}, cut_columns=cut_columns)
            manifests[holdout_mode] = rows
            distances = rows["distance_to_nearest_source_km"].to_numpy(dtype=float)
            row.update(
                {
                    "n_targets": len(targets),
                    "n_sources": n_observed - len(targets),
                    "target_share": len(targets) / n_observed,
                    "median_distance_km": float(np.nanmedian(a=distances)) if np.isfinite(distances).any() else np.nan,
                    "max_distance_km": float(np.nanmax(a=distances)) if np.isfinite(distances).any() else np.nan,
                }
            )
        summary_rows.append(row)

    return manifests, summary_rows


def original_gap_distances(field: dict, lattice: Lattice) -> np.ndarray | None:
    """Distance from every missing pixel of a partially observed field to its nearest observed pixel.

    These are the pixels the stacks fill in production. None for an empty or a
    complete field.
    """
    observed_index = field["observed_index"]
    if len(observed_index) == 0 or len(observed_index) == lattice.n_pixels:
        return None
    missing_index = np.flatnonzero(~np.isfinite(field["value_by_index"]))
    return distance_to_nearest_source_km(targets=missing_index, sources=observed_index, lattice=lattice)


def field_context(split: str, pass_name: str, path: Path) -> dict:
    """Identifiers of one field, repeated on every manifest and summary row."""
    date = parse_date_from_filename(path=path)
    return {
        "split": split,
        "year": date.year,
        "date": date,
        "date_text": date.strftime("%Y-%m-%d"),
        "pass": pass_name,
        "file_id": file_id_from_path(pass_name=pass_name, path=path),
    }


# =============================================================================
# Building everything
# =============================================================================

def process_all_fields(lattice: Lattice) -> dict:
    """Read every complete table once.

    2024 and 2025 fields get every design. 2020-2023 fields are only described
    (observed pixels and swath-cut status), so the tuning sample can be drawn
    from them afterwards.
    """
    split_of_year = {year: split for split, year in cfg.HOLDOUT_SPLIT_YEARS.items()}
    files = list_complete_files(years=cfg.ALL_YEARS)

    manifest_parts: dict[tuple[str, str], list[pd.DataFrame]] = {
        (split, holdout_mode): [] for split in cfg.HOLDOUT_SPLIT_YEARS for holdout_mode in cfg.HOLDOUT_MODES
    }
    field_rows: list[dict] = []
    tuning_candidates: list[dict] = []
    gap_distances: dict[tuple[str, str], list[np.ndarray]] = {}

    print(f"Reading {len(files):,} complete tables ...")
    for number, (pass_name, path) in enumerate(files, start=1):
        date = parse_date_from_filename(path=path)
        field = read_field(path=path, lattice=lattice)
        split = split_of_year.get(date.year)

        if split is not None:
            context = field_context(split=split, pass_name=pass_name, path=path)
            manifests, rows = build_field_holdouts(field=field, lattice=lattice, context=context, holdout_modes=cfg.HOLDOUT_MODES)
            for holdout_mode, manifest in manifests.items():
                manifest_parts[(split, holdout_mode)].append(manifest)
            field_rows.extend(rows)
            distances = original_gap_distances(field=field, lattice=lattice)
            if distances is not None:
                gap_distances.setdefault((split, pass_name), []).append(distances)
        elif date.year in cfg.GI_TUNING_YEARS:
            edge = find_swath_edge(observed_grid=field["observed_grid"])
            tuning_candidates.append(
                {
                    "year": date.year,
                    "pass": pass_name,
                    "file_id": file_id_from_path(pass_name=pass_name, path=path),
                    "n_observed": len(field["observed_index"]),
                    "cut_status": swath_cut_status(field=field, edge=edge, lattice=lattice),
                }
            )

        if number % 500 == 0 or number == len(files):
            print(f"  {number:,} of {len(files):,} tables")

    return {
        "manifests": {key: pd.concat(objs=parts, ignore_index=True) if parts else pd.DataFrame(columns=MANIFEST_COLUMNS) for key, parts in manifest_parts.items()},
        "field_rows": field_rows,
        "tuning_candidates": pd.DataFrame(data=tuning_candidates, columns=["year", "pass", "file_id", "n_observed", "cut_status"]),
        "gap_distances": {key: np.concatenate(values) for key, values in gap_distances.items()},
    }


def build_tuning_holdouts(candidates: pd.DataFrame, lattice: Lattice) -> tuple[dict[str, pd.DataFrame], list[dict]]:
    """Artificial gaps of the GI tuning sample (2020-2023), read by 09.

    For every year and pass, GI_TUNING_FIELDS_PER_YEAR_PASS fields are drawn
    with a seed. random_cell and spatial_block each draw from the fields with at
    least MIN_OBSERVED_PIXELS_FOR_HOLDOUT observed pixels (the same draw as the
    earlier version). The swath cuts draw once from the fields that hold every
    width and use those fields for every width.
    """
    families = [("random_cell", ["random_cell"]), ("spatial_block", ["spatial_block"]), (SWATH_CUT_FAMILY, cfg.SWATH_CUT_MODES)]
    parts: dict[str, list[pd.DataFrame]] = {holdout_mode: [] for holdout_mode in cfg.GI_HOLDOUT_MODES}
    field_rows: list[dict] = []

    for (year, pass_name), fields in candidates.groupby(by=["year", "pass"], sort=True):
        for family, holdout_modes in families:
            if family == SWATH_CUT_FAMILY:
                pool = fields[fields["cut_status"] == "created"]
            else:
                pool = fields[fields["n_observed"] >= cfg.MIN_OBSERVED_PIXELS_FOR_HOLDOUT]
            pool = pool.sort_values(by="file_id").reset_index(drop=True)
            n_fields = min(cfg.GI_TUNING_FIELDS_PER_YEAR_PASS, len(pool))
            if n_fields == 0:
                print(f"  tuning {year} {pass_name.upper()} {family}: no field can hold this design")
                continue
            generator = np.random.default_rng(seed=stable_seed(cfg.GI_TUNING_SPLIT, int(year), pass_name, family))
            chosen = pool.iloc[np.sort(a=generator.choice(a=len(pool), size=n_fields, replace=False))]
            for file_id in chosen["file_id"]:
                path = cfg.get_complete_file_path_from_file_id(file_id=file_id)
                field = read_field(path=path, lattice=lattice)
                context = field_context(split=cfg.GI_TUNING_SPLIT, pass_name=pass_name, path=path)
                manifests, rows = build_field_holdouts(field=field, lattice=lattice, context=context, holdout_modes=holdout_modes)
                for holdout_mode, manifest in manifests.items():
                    parts[holdout_mode].append(manifest)
                field_rows.extend(rows)

    manifests = {
        holdout_mode: pd.concat(objs=frames, ignore_index=True) if frames else pd.DataFrame(columns=MANIFEST_COLUMNS)
        for holdout_mode, frames in parts.items()
    }
    return manifests, field_rows


# =============================================================================
# Summaries
# =============================================================================

def distance_statistics(distances: np.ndarray) -> dict:
    """Percentiles and maximum of a set of distances (km), ignoring missing values."""
    distances = np.asarray(a=distances, dtype=float)
    distances = distances[np.isfinite(distances)]
    if distances.size == 0:
        return {**{f"p{percentile:02d}_distance_km": np.nan for percentile in DISTANCE_PERCENTILES}, "max_distance_km": np.nan}
    values = np.percentile(a=distances, q=DISTANCE_PERCENTILES)
    return {**{f"p{percentile:02d}_distance_km": float(value) for percentile, value in zip(DISTANCE_PERCENTILES, values)},
            "max_distance_km": float(distances.max())}


def make_design_summary(split_manifests: dict, tuning_manifests: dict, field_summary: pd.DataFrame, gap_distances: dict) -> pd.DataFrame:
    """Fields, targets, and distances per split, pass (am, pm, all), and design, plus the original gaps."""
    rows = []
    entries = [(split, mode, manifest) for (split, mode), manifest in split_manifests.items()]
    entries += [(cfg.GI_TUNING_SPLIT, mode, manifest) for mode, manifest in tuning_manifests.items()]

    for split, holdout_mode, manifest in entries:
        fields_all = field_summary[(field_summary["split"] == split) & (field_summary["holdout_mode"] == holdout_mode)]
        for pass_name in [*cfg.PASSES, "all"]:
            fields = fields_all if pass_name == "all" else fields_all[fields_all["pass"] == pass_name]
            targets = manifest if pass_name == "all" else manifest[manifest["pass"] == pass_name]
            created = fields[fields["status"] == "created"]
            rows.append(
                {
                    "split": split,
                    "pass": pass_name,
                    "holdout_mode": holdout_mode,
                    "n_fields": len(fields),
                    "n_fields_with_targets": len(created),
                    "n_targets": len(targets),
                    "median_targets_per_field": float(created["n_targets"].median()) if len(created) else np.nan,
                    "median_target_share": float(created["target_share"].median()) if len(created) else np.nan,
                    "share_flagged_not_recommended": float((targets[FLAG_COLUMN].dropna().astype(dtype=int) % 2 == 1).mean()) if targets[FLAG_COLUMN].notna().any() else np.nan,
                    **distance_statistics(distances=targets["distance_to_nearest_source_km"].to_numpy(dtype=float)),
                }
            )

    # Original gaps of the partially observed fields of each split, measured the same way.
    for split in cfg.HOLDOUT_SPLIT_YEARS:
        for pass_name in [*cfg.PASSES, "all"]:
            keys = [(split, name) for name in cfg.PASSES] if pass_name == "all" else [(split, pass_name)]
            parts = [gap_distances[key] for key in keys if key in gap_distances]
            distances = np.concatenate(parts) if parts else np.array(object=[])
            # whole_field has one summary row for every field of the split, so it
            # lists every field; partially observed ones have 0 < share < 1.
            fields = field_summary[(field_summary["split"] == split) & (field_summary["holdout_mode"] == "whole_field")]
            if pass_name != "all":
                fields = fields[fields["pass"] == pass_name]
            partial = fields[(fields["n_observed"] > 0) & (fields["observed_share"] < 1.0)]
            rows.append(
                {
                    "split": split,
                    "pass": pass_name,
                    "holdout_mode": ORIGINAL_GAPS,
                    "n_fields": len(partial),
                    "n_fields_with_targets": len(partial),
                    "n_targets": len(distances),
                    "median_targets_per_field": np.nan,
                    "median_target_share": np.nan,
                    "share_flagged_not_recommended": np.nan,
                    **distance_statistics(distances=distances),
                }
            )
    return pd.DataFrame(data=rows)


# =============================================================================
# Figures
# =============================================================================

def journal_style() -> dict:
    """matplotlib settings for figures at journal size (8 pt text)."""
    return {
        "font.size": FONT_SIZE_PT,
        "axes.labelsize": FONT_SIZE_PT,
        "axes.titlesize": FONT_SIZE_PT,
        "xtick.labelsize": FONT_SIZE_PT - 0.5,
        "ytick.labelsize": FONT_SIZE_PT - 0.5,
        "legend.fontsize": FONT_SIZE_PT - 0.5,
        "axes.linewidth": 0.6,
        "xtick.major.width": 0.6,
        "ytick.major.width": 0.6,
        "grid.linewidth": 0.4,
    }


def choose_example_field(field_summary: pd.DataFrame) -> str | None:
    """file_id of the 2024 field of EXAMPLE_PASS that holds every design, with an observed share near EXAMPLE_OBSERVED_SHARE."""
    validation = field_summary[(field_summary["split"] == "validation") & (field_summary["pass"] == EXAMPLE_PASS)]
    created = validation[validation["status"] == "created"].groupby(by="file_id")["holdout_mode"].nunique()
    complete_fields = created[created == len(cfg.HOLDOUT_MODES)].index
    if len(complete_fields) == 0:
        return None
    candidates = validation[(validation["holdout_mode"] == "whole_field") & validation["file_id"].isin(values=complete_fields)].copy()
    candidates["closeness"] = (candidates["observed_share"] - EXAMPLE_OBSERVED_SHARE).abs()
    # The closest share wins; the earliest file_id breaks a tie, so the choice is fixed.
    return str(candidates.sort_values(by=["closeness", "file_id"]).iloc[0]["file_id"])


def plot_examples(file_id: str, lattice: Lattice) -> list[Path]:
    """One field: what it observed, and what each design hides."""
    path = cfg.get_complete_file_path_from_file_id(file_id=file_id)
    field = read_field(path=path, lattice=lattice)
    context = field_context(split="validation", pass_name=EXAMPLE_PASS, path=path)
    manifests, _ = build_field_holdouts(field=field, lattice=lattice, context=context, holdout_modes=cfg.HOLDOUT_MODES)

    values = field["value_by_index"]
    finite_values = values[np.isfinite(values)]
    norm = Normalize(vmin=float(np.percentile(a=finite_values, q=2)), vmax=float(np.percentile(a=finite_values, q=98)))
    colormap = plt.get_cmap(name=SM_CMAP)
    missing_rgba = matplotlib.colors.to_rgba(c=MISSING_PIXEL_COLOR)
    target_rgba = matplotlib.colors.to_rgba(c=TARGET_PIXEL_COLOR)

    def field_image(hidden_keys: set[str]) -> np.ndarray:
        """RGBA image of the field: sources by soil moisture, targets dark gray, original gaps light gray."""
        image = np.empty(shape=(lattice.n_rows, lattice.n_cols, 4))
        image[:] = missing_rgba
        observed = field["observed_index"]
        colors = colormap(norm(values[observed]))
        hidden = np.array(object=[key in hidden_keys for key in lattice.keys[observed]], dtype=bool)
        colors[hidden] = target_rgba
        image[lattice.rows[observed], lattice.cols[observed]] = colors
        return image

    panels = [(f"Observed, {PASS_LABELS[EXAMPLE_PASS]} {context['date_text']}", set())] + [
        (HOLDOUT_MODE_LABELS[mode], set(manifests[mode][cfg.KEY]) if mode in manifests else set())
        for mode in ["random_cell", "spatial_block", "whole_field", *cfg.SWATH_CUT_MODES]
    ]
    n_cols = 4
    n_rows = int(np.ceil(len(panels) / n_cols))

    with plt.rc_context(rc=journal_style()):
        figure, axes = plt.subplots(nrows=n_rows, ncols=n_cols, figsize=(FIGURE_WIDTH_IN, 0.95 * n_rows + 0.9))
        axes = np.ravel(a=axes)
        for letter, axis, (label, hidden_keys) in zip("abcdefghijkl", axes, panels):
            # Row 0 of the lattice is its northern edge, so the image is drawn
            # with its first row at the top (origin="upper").
            axis.imshow(X=field_image(hidden_keys=hidden_keys), origin="upper", interpolation="nearest", aspect="equal")
            axis.set_title(label=f"({letter}) {label}", loc="left", pad=2)
            axis.set_xticks(ticks=[])
            axis.set_yticks(ticks=[])
            axis.grid(visible=False)
            for spine in axis.spines.values():
                spine.set_linewidth(w=0.4)
        for axis in axes[len(panels):]:
            axis.set_visible(b=False)

        figure.tight_layout(h_pad=0.4, w_pad=0.3)
        colorbar_axis = figure.add_axes(rect=(0.08, -0.02, 0.40, 0.035))
        colorbar = figure.colorbar(mappable=plt.cm.ScalarMappable(norm=norm, cmap=colormap), cax=colorbar_axis, orientation="horizontal")
        colorbar.set_label(label=f"Soil moisture ({SOIL_MOISTURE_UNIT})")
        colorbar.outline.set_linewidth(w=0.4)
        handles = [
            Patch(facecolor=TARGET_PIXEL_COLOR, edgecolor="none", label="Hidden (target)"),
            Patch(facecolor=MISSING_PIXEL_COLOR, edgecolor="none", label="Original gap"),
        ]
        figure.legend(handles=handles, loc="center left", bbox_to_anchor=(0.56, -0.005), ncol=2, frameon=False)
        return save_figure(figure=figure, output_stem=FIG_DIR / "holdout_examples")


def plot_distance_to_source(design_summary: pd.DataFrame) -> list[Path] | None:
    """How far the targets of each design are from the nearest source pixel, next to the original gaps (2024)."""
    rows = design_summary[(design_summary["split"] == "validation") & (design_summary["pass"] == "all")]
    order = [ORIGINAL_GAPS, *cfg.GI_HOLDOUT_MODES]
    rows = rows.set_index(keys="holdout_mode").reindex(index=order)
    rows = rows[rows["p50_distance_km"].notna()]
    if rows.empty:
        return None

    labels = {ORIGINAL_GAPS: ORIGINAL_GAPS_LABEL, **HOLDOUT_MODE_LABELS}
    design_color = VIRIDIS[0.25]
    with plt.rc_context(rc=journal_style()):
        figure, axis = plt.subplots(figsize=(DISTANCE_FIGURE_WIDTH_IN, 0.30 * len(rows) + 0.9))
        positions = np.arange(stop=len(rows))
        for position, (mode, row) in zip(positions, rows.iterrows()):
            color = POINT_SENSOR_COLOR if mode == ORIGINAL_GAPS else design_color
            # Thin line 5th to 95th percentile, thick line the middle half, dot the median.
            axis.plot([row["p05_distance_km"], row["p95_distance_km"]], [position, position], color=color, linewidth=0.8, solid_capstyle="butt")
            axis.plot([row["p25_distance_km"], row["p75_distance_km"]], [position, position], color=color, linewidth=3.0, solid_capstyle="butt")
            axis.plot([row["p50_distance_km"]], [position], color=color, marker="o", markersize=4.0, markerfacecolor="white", markeredgewidth=1.0, linestyle="none")
        axis.set_yticks(ticks=positions, labels=[labels[mode] for mode in rows.index])
        axis.invert_yaxis()
        axis.set_xlim(left=0)
        axis.set_xlabel(xlabel="Distance to the nearest source pixel (km)")
        axis.grid(visible=True, axis="x", alpha=0.25)
        axis.grid(visible=False, axis="y")
        # A second axis on top gives the same distance in lattice pixels.
        spacing_km = cfg.SMAP_CELL_SIZE_M / 1000.0
        top = axis.secondary_xaxis(location="top", functions=(lambda km: km / spacing_km, lambda pixels: pixels * spacing_km))
        top.set_xlabel(xlabel="Pixels")
        handles = [
            Line2D(xdata=[], ydata=[], color="0.3", marker="o", markersize=4.0, markerfacecolor="white", linestyle="none", label="Median"),
            Line2D(xdata=[], ydata=[], color="0.3", linewidth=3.0, label="25th to 75th percentile"),
            Line2D(xdata=[], ydata=[], color="0.3", linewidth=0.8, label="5th to 95th percentile"),
        ]
        figure.tight_layout()
        figure.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, 0.0), ncol=3, frameon=False, handlelength=1.6, columnspacing=1.0)
        return save_figure(figure=figure, output_stem=FIG_DIR / "distance_to_source")


# =============================================================================
# Report
# =============================================================================

def write_report(design_summary: pd.DataFrame, field_summary: pd.DataFrame, example_file_id: str | None, figures: list[Path]) -> None:
    """Write holdout_report.txt."""
    labels = {ORIGINAL_GAPS: ORIGINAL_GAPS_LABEL, **HOLDOUT_MODE_LABELS}
    lines = ["07 artificial gaps (holdouts)", "=" * 78, ""]
    lines += [
        "1. Settings",
        "-" * 78,
        f"    designs                      {', '.join(cfg.HOLDOUT_MODES)}",
        f"    random cell, spatial block   {cfg.HOLDOUT_FRACTION:.0%} of the observed pixels "
        f"(block from a {cfg.SPATIAL_BLOCK_GRID_SIZE} x {cfg.SPATIAL_BLOCK_GRID_SIZE} band grid)",
        f"    swath cut widths             {', '.join(str(width) for width in cfg.SWATH_CUT_WIDTHS_PX)} px, same fields for every width",
        f"    swath edge                   border run of at least {cfg.SWATH_MIN_GAP_RUN_PIXELS} missing pixels, "
        f"at least {cfg.SWATH_MIN_EDGE_ROWS} edge rows",
        f"    field limits                 at least {cfg.MIN_OBSERVED_PIXELS_FOR_HOLDOUT} observed, "
        f"{cfg.MIN_HOLDOUT_PIXELS} targets, {cfg.MIN_SOURCE_PIXELS} sources left",
        f"    GI tuning sample             {cfg.GI_TUNING_FIELDS_PER_YEAR_PASS} fields per year, pass, and design family, "
        f"{min(cfg.GI_TUNING_YEARS)}-{max(cfg.GI_TUNING_YEARS)}",
        "",
    ]

    columns = ["n_fields_with_targets", "n_targets", "median_target_share", "p50_distance_km", "p95_distance_km", "max_distance_km"]
    for number, split in enumerate([*cfg.HOLDOUT_SPLIT_YEARS, cfg.GI_TUNING_SPLIT], start=2):
        year_text = cfg.HOLDOUT_SPLIT_YEARS.get(split, f"{min(cfg.GI_TUNING_YEARS)}-{max(cfg.GI_TUNING_YEARS)}")
        lines += [f"{number}. {split.capitalize()} {year_text}, AM and PM together (distances in km)", "-" * 78]
        table = design_summary[(design_summary["split"] == split) & (design_summary["pass"] == "all")].copy()
        table["design"] = table["holdout_mode"].map(labels)
        table = table.set_index(keys="design")[columns].round(decimals={"median_target_share": 3, "p50_distance_km": 1, "p95_distance_km": 1, "max_distance_km": 1})
        lines += ["    " + line for line in table.to_string().splitlines()]
        lines.append("")

    lines += ["5. Why fields got no gaps (2024 and 2025, fields per design and status)", "-" * 78]
    statuses = field_summary[field_summary["split"].isin(values=list(cfg.HOLDOUT_SPLIT_YEARS))]
    counts = statuses.groupby(by=["holdout_mode", "status"]).size().unstack(fill_value=0).reindex(index=cfg.HOLDOUT_MODES)
    lines += ["    " + line for line in counts.to_string().splitlines()]
    lines += [
        "",
        "6. Figures",
        "-" * 78,
        *[f"    {path.relative_to(OUT_DIR)}" for path in figures if path.suffix == ".png"],
        f"    holdout_examples shows {example_file_id or 'no field (none held every design)'}.",
        "    The original gaps are the pixels missing in the real retrievals of the partially observed fields,",
        "    measured to their nearest observed pixel; they are what the stacks fill in production.",
        "",
    ]
    REPORT_PATH.write_text(data="\n".join(lines), encoding="utf-8")


# =============================================================================
# Main
# =============================================================================

def write_manifest(manifest: pd.DataFrame, path: Path) -> None:
    """Write one manifest; an empty design still gets a file with the header, so later steps find it."""
    manifest.reindex(columns=MANIFEST_COLUMNS).to_csv(path_or_buf=path, index=False)


def main() -> None:
    apply_figure_style()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    print("07 artificial gaps (holdouts)")
    print(f"Designs: {cfg.HOLDOUT_MODES}")
    print(f"Output folder: {OUT_DIR}")

    lattice = Lattice()
    print(f"Lattice: {lattice.n_rows} rows x {lattice.n_cols} columns, {lattice.spacing_km:.3f} km spacing")

    result = process_all_fields(lattice=lattice)
    print("\nGI tuning sample (2020-2023) ...")
    tuning_manifests, tuning_rows = build_tuning_holdouts(candidates=result["tuning_candidates"], lattice=lattice)

    field_summary = pd.DataFrame(data=result["field_rows"] + tuning_rows)

    print("\nWriting manifests")
    for (split, holdout_mode), manifest in result["manifests"].items():
        path = cfg.get_holdout_manifest_path(split=split, holdout_mode=holdout_mode)
        write_manifest(manifest=manifest, path=path)
        print(f"  {path.name:<48} {len(manifest):>10,} targets")
    for holdout_mode, manifest in tuning_manifests.items():
        path = cfg.get_tuning_manifest_path(holdout_mode=holdout_mode)
        write_manifest(manifest=manifest, path=path)
        print(f"  {path.name:<48} {len(manifest):>10,} targets")

    field_summary.to_csv(path_or_buf=FIELD_SUMMARY_PATH, index=False)
    design_summary = make_design_summary(
        split_manifests=result["manifests"],
        tuning_manifests=tuning_manifests,
        field_summary=field_summary,
        gap_distances=result["gap_distances"],
    )
    design_summary.to_csv(path_or_buf=DESIGN_SUMMARY_PATH, index=False, float_format="%.4g")

    print("\nFigures")
    figures: list[Path] = []
    example_file_id = choose_example_field(field_summary=field_summary)
    if example_file_id is None:
        print("  no 2024 field holds every design; no example figure")
    else:
        figures += plot_examples(file_id=example_file_id, lattice=lattice)
    distance_figure = plot_distance_to_source(design_summary=design_summary)
    if distance_figure is not None:
        figures += distance_figure

    write_report(design_summary=design_summary, field_summary=field_summary, example_file_id=example_file_id, figures=figures)
    print(f"\nReport: {REPORT_PATH}")
    print(REPORT_PATH.read_text(encoding="utf-8"))


if __name__ == "__main__":
    main()
