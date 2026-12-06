#!/usr/bin/env python3
"""
00_config.py

Central settings for the SMAP soil moisture gap-filling workflow.

Why this file exists
    Every script in this folder reads its shared settings from here, so model
    validation, the independent test, and production gap filling always use the
    same years, predictors, model settings, and file locations. Python scripts
    load this file through gapfill_workflow_common.py. R scripts cannot import
    Python, so this file also writes a small settings table for them
    (00_workflow_settings/workflow_settings_for_r.csv) every time it is loaded.

What belongs here
    1. Settings used by more than one script (years, predictors, holdout rules,
       model search spaces, the audit interval, and so on).
    2. Settings you may want to change between runs (row limits, tuning budget).
    3. The location of every file that one script writes and a later script
       reads. These are the "contract" files of the workflow.
    Settings used by only one script for its own table or figure stay at the top
    of that script.

Running this file by itself
    python src/code/smap_gap_filling/00_config.py
    This checks the settings for mistakes, refreshes the settings table for R,
    and prints a summary. Importing the file does the same things quietly,
    without the summary. Every script creates its own output folder when it runs.

Study design
    2020-2023   Observed SMAP pixels train the ML base models. ML
                hyperparameters are tuned inside these years with
                leave-one-year-out cross-validation.
    2024        Shared artificial gaps compare predictor groups and base
                models, and train and tune the stacking meta-models.
    2025        Shared artificial gaps give one independent test of the frozen
                workflow. Nothing is selected or tuned with 2025 data.
    2020-2025   Original missing pixels are filled after testing.

Run order of the workflow scripts (the number is the run order)
    Preprocessing (rerun only when raw inputs change)
        01_smap_lattice.py                          fixed Iowa SMAP pixel grid
        02_iem_pta_kriging.py                       IEM station data to SMAP pixels
        03_full_smap_iem.py                         daily complete SMAP + IEM tables
        04_validate_full_smap_iem.py                checks of the daily tables
    Exploratory analysis (optional; nothing later depends on it)
        05_station_smap_relationship.py             IEM station soil water versus SMAP at the station pixels
    Base-model development (2020-2023 training, 2024 validation)
        06_feature_screening.py                     predictor availability and correlation
        07_generate_holdout_manifests.py            shared 2024 and 2025 artificial gaps
                                                    (random cell, spatial block, swath cuts, whole field)
        08_tune_and_validate_ml_models.py           tune each ML model, predict 2024 gaps
        09_interpolation_validation.R               GI methods predict 2024 gaps
        10_compare_validation_results.py            choose predictor group and base learners
    Stacking development (2024 only)
        11_generate_stacking_meta_features.py       aligned 2024 base predictions
        12_train_stacking_meta_models.py            tune and select full and reduced stacks
    Independent test (2025, run once after everything above is frozen)
        13_selected_methods_test.py                 selected ML models predict 2025 gaps
        14_selected_interpolation_test.R            GI methods predict 2025 gaps
        15_evaluate_stacking_test.py                frozen stacks on 2025 gaps
        16_test_statistical_analysis.py             confidence intervals and paired tests
    Production gap filling (original gaps, 2020-2025)
        17_generate_ml_gapfill_predictions.py
        18_generate_interpolation_gapfill_predictions.R
        19_stack_and_finalize_gapfills.py
    Diagnostics (read only; nothing is changed)
        20_audit_prediction_ranges.py
        21_diagnose_operational_extremes.py
    Helper files (not numbered)
        gapfill_workflow_common.py                  shared Python helpers and the figure style
        gapfill_geostat_common.R                    shared R interpolation code
        check_workflow_outputs.py                   summary and checks of the outputs of 00 to 07
        hpc/                                        Slurm files for Nova

Output folders
    Every script writes into its own folder under processed/smap_gap_filling,
    and the folder starts with the number of the script that writes it:
        00_workflow_settings, 01_smap_lattice, 02_iem_point_to_area,
        03_full_smap_iem_data, 04_full_smap_iem_validation,
        05_station_smap_relationship, 06_feature_screening,
        07_holdout_manifests, 08_ml_tuning_and_validation, ...
    So the folder name always says which script made a file.

Environment variables you can set before running a script
    SMAP_PROJECT_ROOT        project folder that contains src/ (default: found
                             from the location of this file)
    SMAP_DATA_ROOT           data folder (default: <project root>/src/data)
    SMAP_RAW_NC_DIR          raw SMAP NetCDF folder for 01_smap_lattice.py
    SMAP_MAX_FILES           limit daily files read by 03 (for quick local tests)
    SMAP_MAX_DAYS            limit dates processed by 02 (for quick local tests)
    SMAP_LATTICE_SCAN_FILES  NetCDF files scanned by 01 (default 100)
    SMAP_MAX_ML_TRAIN_ROWS   cap on 2020-2023 rows used to tune and train ML
                             models (default 250000; "all" removes the cap)
    SMAP_ML_TUNING_ITERATIONS_CAP   cap on the combinations tried per model in 08
                             (for quick local tests; unset on Nova)
    SMAP_GI_TUNING_FIELDS    fields per year and pass in the GI tuning sample of 07
                             (default GI_TUNING_FIELDS_PER_YEAR_PASS)
    SLURM_CPUS_PER_TASK      set by Slurm on Nova; used as the number of CPU
                             cores available to a job
"""

from __future__ import annotations

import csv
import io
import os
from pathlib import Path


# =============================================================================
# Project folders and computing resources
# =============================================================================

def find_project_root() -> Path:
    """Return the project folder that contains src/.

    The environment variable SMAP_PROJECT_ROOT wins when it is set. Otherwise
    the root is three folders above this file, because this file always lives
    in <project root>/src/code/smap_gap_filling/. This works the same way on
    the laptop (/home/armaghan/projects/SM_forecasting) and on Nova, wherever
    the project folder sits there.
    """
    configured_root = os.getenv(key="SMAP_PROJECT_ROOT", default="")

    if configured_root:
        project_root = Path(configured_root).expanduser().resolve()
    else:
        project_root = Path(__file__).resolve().parents[3]

    if not (project_root / "src").is_dir():
        raise FileNotFoundError(
            f"The project root {project_root} has no src/ folder. "
            "Set SMAP_PROJECT_ROOT to the folder that contains src/."
        )

    return project_root


def find_data_root(project_root: Path) -> Path:
    """Return the data folder, which holds raw/ and processed/."""
    configured_data_root = os.getenv(key="SMAP_DATA_ROOT", default="")

    if configured_data_root:
        return Path(configured_data_root).expanduser().resolve()

    return project_root / "src" / "data"


def read_row_limit(variable_name: str, default_limit: int | None) -> int | None:
    """Read an optional positive row or file limit from an environment variable.

    An unset variable gives default_limit. The words "all" or "none" give no
    limit (None). Any other value must be a positive whole number.
    """
    text = os.getenv(key=variable_name, default="").strip().lower()

    if text == "":
        return default_limit

    if text in {"all", "none"}:
        return None

    if not text.isdigit() or int(text) <= 0:
        raise ValueError(
            f"{variable_name} must be a positive whole number, 'all', or 'none'. "
            f"Received {text!r}."
        )

    return int(text)


def count_available_cpus() -> int:
    """Number of CPU cores this job may use.

    On Nova, Slurm sets SLURM_CPUS_PER_TASK from the --cpus-per-task line of the
    sbatch file, and that number is used. On the laptop every core is used.
    """
    slurm_cpus = os.getenv(key="SLURM_CPUS_PER_TASK", default="")

    if slurm_cpus.isdigit() and int(slurm_cpus) > 0:
        return int(slurm_cpus)

    return os.cpu_count() or 1


PROJECT_ROOT = find_project_root()
DATA_ROOT = find_data_root(project_root=PROJECT_ROOT)
RAW_DIR = DATA_ROOT / "raw"
PROCESSED_DIR = DATA_ROOT / "processed"

N_CPUS = count_available_cpus()


# =============================================================================
# Study design and reproducibility
# =============================================================================

PASSES = ["am", "pm"]

TRAIN_YEARS = [2020, 2021, 2022, 2023]
VALIDATION_YEAR = 2024
TEST_YEAR = 2025
ALL_YEARS = TRAIN_YEARS + [VALIDATION_YEAR, TEST_YEAR]

# Years whose original missing pixels are filled by the production scripts.
GAPFILL_YEARS = ALL_YEARS

# One seed for every random step: holdout selection, row sampling, model
# fitting, hyperparameter sampling, and bootstrap resampling.
RANDOM_SEED = 1234

# Column names shared by every table in the workflow.
TARGET = "soil_moisture"       # SMAP soil moisture, m3/m3
KEY = "smap_pixel_key"         # fixed pixel identifier "<x>_<y>" in EASE-Grid 2.0 meters

# Coordinate reference systems (EPSG codes).
CRS_WGS84 = 4326               # longitude and latitude
CRS_EASE = 6933                # EASE-Grid 2.0 global, the SMAP grid, in meters

# Width of one SMAP 9-km cell on EASE-Grid 2.0, in meters: the 36-km cell
# (36032.220840584 m) divided by 4. It sets the lattice cell outlines (01), the
# IEM sample-point offsets (02), and the pixel-matching distance (03), and 01
# stops if the measured spacing of the pixel centers differs from it by more
# than 1%. The earlier workflow used 9024.31 m, the width of the older
# EASE-Grid 1.0 cell, which made neighboring cells overlap by 16 m.
SMAP_CELL_SIZE_M = 9008.055210146

# Period used for the cyclic day-of-year predictors
# sin_doy = sin(2 * pi * day_of_year / 366) and cos_doy = cos(2 * pi * day_of_year / 366).
# A fixed 366 keeps the transformation identical in every year.
DAY_OF_YEAR_PERIOD = 366.0


# =============================================================================
# Preprocessing settings (scripts 01 to 04)
# =============================================================================

# --- 01_smap_lattice.py ------------------------------------------------------

RAW_SMAP_NC_DIR = Path(
    os.getenv(key="SMAP_RAW_NC_DIR", default=str(RAW_DIR / "smap_observations"))
).expanduser().resolve()

# Number of raw NetCDF files scanned to find the retrieval with the most valid
# Iowa pixels. That retrieval defines the fixed lattice.
LATTICE_SCAN_FILES = read_row_limit(variable_name="SMAP_LATTICE_SCAN_FILES", default_limit=100)

# Bounding box used to keep SMAP pixels near Iowa, in degrees:
# (west longitude, south latitude, east longitude, north latitude).
# It is a rectangle around the state, not the state outline, so the lattice
# (42 rows by 86 columns of 9-km cells) also covers parts of Nebraska, South
# Dakota, Minnesota, Wisconsin, Illinois, and Missouri. The IEM stations are all
# in Iowa, so the IEM predictors are extrapolated in those parts (see 02).
IOWA_BBOX = (-97.0, 40.0, -89.0, 44.0)

# --- 02_iem_pta_kriging.py ---------------------------------------------------

# Daily records of the ISU Soil Moisture Network stations, downloaded from the
# Iowa Environmental Mesonet by src/code/iem_stations/isu_stations.py. One row
# per station and local calendar day (column "valid"), with the station's
# latitude and longitude. Values keep the IEM units: degrees F, percent,
# inches, and mph. Soil water is measured at 12, 24, and 50 inches; at 4 inches
# the stations measure temperature only.
IEM_STATIONS_FULL_PATH = PROCESSED_DIR / "isu_stations" / "stations_full.csv"

# Daily IEM variables translated from station points to SMAP pixel support.
# To add a variable, add its station-file column name here and its plausible
# range to IEM_VALID_RANGES below; 02 to 04 pick it up automatically, and it
# becomes available to the predictor groups as "<variable>_pta".
IEM_PTA_VARIABLES = [
    "precip",       # precipitation
    "rh",           # relative humidity
    "speed",        # wind speed
    "gust",         # wind gust
    "et",           # evapotranspiration
    "soil04tn",     # minimum soil temperature at 4 inches
    "soil04t",      # mean soil temperature at 4 inches
    "soil04tx",     # maximum soil temperature at 4 inches
    "soil12tn",
    "soil12t",
    "soil12tx",
    "soil12vwc",    # volumetric water content at 12 inches
    "soil24tn",
    "soil24t",
    "soil24tx",
    "soil24vwc",
    "soil50tn",
    "soil50t",
    "soil50tx",
    "soil50vwc",
]

IEM_MISSING_VALUE = -99.0                # IEM code for a missing measurement

# Plausible range of every raw station value, in the units of the station file
# (degrees F, percent, inches, mph), lowest and highest valid value. 02 (before
# kriging) and 05 treat a value outside its range as missing, like the -99 code.
# The station file holds, for example, relative humidity of 277%, 4-inch soil
# temperature of -164 F, 26 inches of rain in one day, negative soil water, and
# soil water of exactly 1.0%, which the soil water sensors write when they fail
# (all of FRUI4's 50-inch record and most of CSII4's 12-inch and 24-inch records
# in 2020-2025). Soil water must therefore be at least 1.5%.
SOIL_TEMPERATURE_RANGE_F = (-40.0, 140.0)
SOIL_WATER_RANGE_PERCENT = (1.5, 70.0)
IEM_VALID_RANGES = {
    "precip": (0.0, 15.0),          # inches per day
    "rh": (0.0, 100.0),             # percent
    "speed": (0.0, 100.0),          # mph
    "gust": (0.0, 150.0),           # mph
    "et": (0.0, 1.0),               # inches per day
    **{
        f"soil{depth}{kind}": SOIL_TEMPERATURE_RANGE_F
        for depth in ["04", "12", "24", "50"]
        for kind in ["tn", "t", "tx"]
    },
    "soil12vwc": SOIL_WATER_RANGE_PERCENT,
    "soil24vwc": SOIL_WATER_RANGE_PERCENT,
    "soil50vwc": SOIL_WATER_RANGE_PERCENT,
}
# Fewer stations with a valid value on a date leaves that variable missing for
# every pixel on that date. 8 is a practical floor: the quadratic trend in 02 has
# 6 coefficients, and the variogram is fitted in 6 distance bins.
MIN_STATIONS_FOR_IEM_KRIGING = 8
IEM_PTA_SAMPLE_MODE = "five_point"       # "five_point" (centroid + 4 offsets) or "centroid"
IEM_PTA_SAMPLE_OFFSET_FRACTION = 0.30    # offset of the 4 extra points, as a fraction of the cell width
IEM_PTA_VARIOGRAM_MODEL = "spherical"    # PyKrige variogram model for station residuals

# A quadratic coordinate trend is removed before kriging only when it is
# significant (F-test p-value below this) and explains more than this R-squared.
IEM_PTA_TREND_MAX_PVALUE = 0.05
IEM_PTA_TREND_MIN_R_SQUARED = 0.01

MAX_DAYS = read_row_limit(variable_name="SMAP_MAX_DAYS", default_limit=None)

# --- 03_full_smap_iem.py and 04_validate_full_smap_iem.py --------------------

# SMAP soil moisture of each retrieval: one file per raw file and pass in
# <SMAP_DETRENDED_DIR>/<pass>/rds/ (or csv/), written outside this folder by
# src/code/smap/01_smap_nc4_extract.r (NetCDF to CSV: soil moisture, quality
# flag, lon, lat) and 03_detrend_check.r (CSV to RDS: adds x, y and the trend
# columns). Each file holds only the pixels SMAP reported. Fill values and
# values outside 0 to 1 m3/m3 were set to NA and dropped there. Every reported
# pixel counts as observed in this workflow, whatever its quality flag; the flag
# and the trend columns are carried into the complete tables (see 03).
SMAP_DETRENDED_DIR = PROCESSED_DIR / "smap_detrended"

# An observed SMAP pixel is matched to the nearest lattice centroid only when it
# lies within 55% of a cell width; farther pixels are outside the Iowa lattice.
# Pixel centers on the same grid are about a meter apart at most after projection,
# so anything above half a cell width separates "same pixel" from "neighbor".
SMAP_MATCH_MAX_DISTANCE_M = 0.55 * SMAP_CELL_SIZE_M

MAX_FILES = read_row_limit(variable_name="SMAP_MAX_FILES", default_limit=None)


# =============================================================================
# Output folders
# =============================================================================

GAP_FILLING_DIR = PROCESSED_DIR / "smap_gap_filling"

# Each folder starts with the number of the script that writes it.
WORKFLOW_SETTINGS_DIR = GAP_FILLING_DIR / "00_workflow_settings"          # 00 (settings table for R)
SMAP_LATTICE_DIR = GAP_FILLING_DIR / "01_smap_lattice"                     # 01
IEM_PTA_DIR = GAP_FILLING_DIR / "02_iem_point_to_area"                     # 02
FULL_SMAP_IEM_DIR = GAP_FILLING_DIR / "03_full_smap_iem_data"              # 03
FULL_SMAP_IEM_VALIDATION_DIR = GAP_FILLING_DIR / "04_full_smap_iem_validation"   # 04
STATION_SMAP_ANALYSIS_DIR = GAP_FILLING_DIR / "05_station_smap_relationship"     # 05
FEATURE_SCREENING_DIR = GAP_FILLING_DIR / "06_feature_screening"           # 06
HOLDOUT_DIR = GAP_FILLING_DIR / "07_holdout_manifests"                     # 07

ML_VALIDATION_DIR = GAP_FILLING_DIR / "08_ml_tuning_and_validation"        # 08
ML_TUNING_DIR = ML_VALIDATION_DIR / "tuning"
INTERP_VALIDATION_DIR = GAP_FILLING_DIR / "09_interpolation_validation"    # 09
COMPARISON_DIR = GAP_FILLING_DIR / "10_validation_comparison"              # 10
META_FEATURE_DIR = GAP_FILLING_DIR / "11_stacking_meta_features"           # 11
STACKING_DIR = GAP_FILLING_DIR / "12_stacking_meta_models"                 # 12
META_MODEL_DIR = STACKING_DIR / "models"

ML_TEST_DIR = GAP_FILLING_DIR / "13_ml_test"                               # 13
FITTED_ML_MODEL_DIR = ML_TEST_DIR / "fitted_models"
INTERP_TEST_DIR = GAP_FILLING_DIR / "14_interpolation_test"                # 14
STACKING_TEST_DIR = GAP_FILLING_DIR / "15_stacking_test"                   # 15
STATISTICAL_ANALYSIS_DIR = GAP_FILLING_DIR / "16_test_statistical_analysis"   # 16

ML_GAPFILL_PREDICTION_DIR = GAP_FILLING_DIR / "17_ml_gapfill_predictions"          # 17
GI_GAPFILL_PREDICTION_DIR = GAP_FILLING_DIR / "18_interpolation_gapfill_predictions"   # 18
FINAL_DIR = GAP_FILLING_DIR / "19_gapfilled_final"                         # 19
RANGE_AUDIT_DIR = GAP_FILLING_DIR / "20_prediction_range_audit"            # 20
OPERATIONAL_DIAGNOSTICS_DIR = GAP_FILLING_DIR / "21_operational_extremes"  # 21

# Not numbered: the output check (check_workflow_outputs.py) and the figures of
# the separate Visualization scripts.
OUTPUT_CHECK_DIR = GAP_FILLING_DIR / "output_checks"
VISUALIZATION_DIR = GAP_FILLING_DIR / "visualization"

# Township polygons used only by the visualization scripts.
TOWNSHIP_SHP_PATH = RAW_DIR / "townships" / "civil_townships_a_ia.shp"


# =============================================================================
# Contract files (written by one script and read by a later one)
# =============================================================================

# 01 writes the lattice; 02, 03, 05, 07, and the visualizations read it.
SMAP_LATTICE_PATH = SMAP_LATTICE_DIR / "smap_lattice_iowa.parquet"

# 03 writes one summary row per retrieval (which SMAP file it used, how many
# pixels were observed); 04 reads it. When 03 runs one year per Slurm task it
# writes full_smap_iem_build_summary_<year>.csv instead, and 04 reads all of them.
FULL_SMAP_IEM_SUMMARY_PATH = FULL_SMAP_IEM_DIR / "full_smap_iem_build_summary.csv"

# 04 writes this report; it ends with PASSED when no problem was found.
FULL_SMAP_IEM_VALIDATION_REPORT_PATH = FULL_SMAP_IEM_VALIDATION_DIR / "validation_report.txt"

# 07 writes one manifest of artificial gaps per split and holdout design (see
# get_holdout_manifest_path), and one summary row per field and design. Every
# validation and test script reads the manifests.
HOLDOUT_FILE_TEMPLATE = "holdouts_{split}_{year}_{holdout_mode}.csv"
HOLDOUT_FIELD_SUMMARY_PATH = HOLDOUT_DIR / "holdout_field_summary.csv"

# 08 first writes the training sample (the same 2020-2023 rows for tuning,
# validation, test, and production) and the predictors of every 2024 target.
# Each (model, predictor group) task then writes its tuning history, its best
# hyperparameters, and its 2024 predictions (see the path functions near the end
# of this file). The summary step merges them; 10 and 11 read the merged files.
ML_TRAINING_SAMPLE_PATH = ML_VALIDATION_DIR / "data" / "ml_training_sample_2020_2023.parquet"
ML_VALIDATION_TARGETS_PATH = ML_VALIDATION_DIR / "data" / "validation_2024_targets.parquet"
ML_TUNING_SUMMARY_PATH = ML_TUNING_DIR / "ml_tuning_summary.csv"
ML_BEST_HYPERPARAMETERS_PATH = ML_VALIDATION_DIR / "ml_best_hyperparameters.csv"
ML_VALIDATION_PREDICTION_PATH = ML_VALIDATION_DIR / "ml_validation_predictions_2024.parquet"
ML_VALIDATION_METRICS_PATH = ML_VALIDATION_DIR / "ml_validation_metrics_2024.csv"

# 09 writes its tuning results, the chosen GI hyperparameters per learner and
# design, and the GI predictions of the 2024 gaps (one file per pass); 10 and 11
# read them.
GI_TUNING_RESULT_DIR = INTERP_VALIDATION_DIR / "tuning"
GI_TUNING_SUMMARY_PATH = INTERP_VALIDATION_DIR / "gi_tuning_summary.csv"
GI_SELECTED_HYPERPARAMETERS_PATH = INTERP_VALIDATION_DIR / "gi_selected_hyperparameters.csv"
GI_VALIDATION_PREDICTION_DIR = INTERP_VALIDATION_DIR / "predictions"
GI_VALIDATION_PREDICTION_TEMPLATE = "gi_validation_predictions_2024_{pass_name}.csv"
GI_VALIDATION_FIT_LOG_TEMPLATE = "gi_validation_fit_log_2024_{pass_name}.csv"

# 10 writes the comparison of all base learners on the 2024 gaps and the
# base-model selection (predictor group, selected ML models with their tuned
# settings, GI learners with their tuned settings), which every later script reads.
BASE_MODEL_SELECTION_PATH = COMPARISON_DIR / "selected_base_models.json"

# 11 writes the aligned 2024 table of base predictions (one row per target pixel
# of SELECTION_HOLDOUT_MODE); 12 reads it.
META_TRAINING_TABLE_PATH = META_FEATURE_DIR / "meta_training_table_2024.parquet"

# 12 writes the fitted meta-models (see get_meta_model_path) and the stacking
# selection (input columns of both stacks, the chosen meta-model, the audit
# interval, the fallback order); 15 and the production scripts read it.
STACKING_SELECTION_PATH = STACKING_DIR / "stacking_selection.json"

# 13 writes the predictors of every 2025 target pixel, the selected ML models
# fitted on 2020-2023 (FITTED_ML_MODEL_DIR, reused in production), and their 2025
# predictions; 14 writes the GI predictions of the 2025 gaps (one file per
# pass); 15 reads both.
ML_TEST_TARGETS_PATH = ML_TEST_DIR / "data" / "test_2025_targets.parquet"
ML_TEST_PREDICTION_PATH = ML_TEST_DIR / "ml_test_predictions_2025.parquet"
GI_TEST_PREDICTION_TEMPLATE = "gi_test_predictions_2025_{pass_name}.csv"
GI_TEST_FIT_LOG_TEMPLATE = "gi_test_fit_log_2025_{pass_name}.csv"

# 15 writes every 2025 target with every base and stack prediction and the
# route of the gated stack; 16 reads it.
STACKING_TEST_PREDICTION_PATH = STACKING_TEST_DIR / "stacking_test_predictions_2025.parquet"

# 17 and 18 write one prediction file per retrieval (see the path functions); 19 reads
# them and writes the final daily files plus these summaries.
GAPFILL_SUMMARY_BY_FILE_PATH = FINAL_DIR / "gapfill_summary_by_file.csv"
GAPFILL_OVERALL_SUMMARY_PATH = FINAL_DIR / "gapfill_overall_summary.csv"

# This module writes the settings table for the R scripts.
R_SETTINGS_PATH = WORKFLOW_SETTINGS_DIR / "workflow_settings_for_r.csv"


# =============================================================================
# Artificial holdouts (07_generate_holdout_manifests.py)
# =============================================================================
# A holdout hides some observed pixels of a date-pass field (one retrieval).
# The hidden pixels are the targets; the observed pixels left are the source
# pixels that same-day methods may use; the hidden observed values score the
# predictions. Every method predicts the same targets. The designs
#
#   random_cell     HOLDOUT_FRACTION of the observed pixels, drawn at random.
#                   Every target keeps observed neighbors, so this measures
#                   interpolation, the easiest case.
#   spatial_block   one contiguous rectangle of whole lattice rows and columns
#                   holding about HOLDOUT_FRACTION of the observed pixels.
#                   Targets in the middle are tens of km from any source.
#   swath_cut_<w>   the real swath edge of a partially observed field moved w
#                   pixels inward, row by row. In every lattice row that
#                   crosses the edge, the w columns of the row next to the real
#                   gap are hidden, so the artificial gap keeps the exact
#                   staircase shape of the real edge (no line is fitted) and
#                   the source pixels lie on one side only, as in a real swath
#                   gap. One design per width in SWATH_CUT_WIDTHS_PX, each
#                   scored on its own; all widths use the same fields, so the
#                   narrower cuts sit inside the wider ones and the widths can
#                   be compared on the same pixels.
#   whole_field     every observed pixel of the field. No same-day SMAP is
#                   left, so the GI methods and both stacks cannot run and only
#                   the ML fallback predicts. This is how completely missing
#                   fields are filled in production.

# Widths of the swath cuts in lattice pixels (one pixel is 9 km). The footprint
# of the SMAP radiometer is about 33 km (about 4 pixels), so 2 px stays inside
# one footprint of the source pixels and 10 and 20 px are well beyond it.
SWATH_CUT_WIDTHS_PX = [2, 5, 10, 20]
SWATH_CUT_MODES = [f"swath_cut_{width:02d}" for width in SWATH_CUT_WIDTHS_PX]

# Designs in which the same-day GI methods can run (they need source pixels).
GI_HOLDOUT_MODES = ["random_cell", "spatial_block", *SWATH_CUT_MODES]
HOLDOUT_MODES = GI_HOLDOUT_MODES + ["whole_field"]

# Splits that get artificial gaps, with their year.
HOLDOUT_SPLIT_YEARS = {"validation": VALIDATION_YEAR, "test": TEST_YEAR}

# Target share of the observed pixels in each field (random_cell, spatial_block).
HOLDOUT_FRACTION = 0.25

# Fields with fewer observed pixels than this get no random_cell, spatial_block,
# or swath_cut gaps. whole_field uses every field with at least one observed pixel.
MIN_OBSERVED_PIXELS_FOR_HOLDOUT = 30

# Smallest number of pixels hidden in a field.
MIN_HOLDOUT_PIXELS = 10

# Smallest number of observed source pixels that must remain after hiding the
# targets. The same number is the minimum needed by both kriging methods.
MIN_SOURCE_PIXELS = 20

# Spatial-block design: the observed pixels of a field are divided into a
# SPATIAL_BLOCK_GRID_SIZE x SPATIAL_BLOCK_GRID_SIZE grid by whole lattice rows
# and whole lattice columns, each band holding about the same number of
# observed pixels. One contiguous SPATIAL_BLOCK_WIDTH x SPATIAL_BLOCK_WIDTH
# group of grid cells is hidden; a 2 x 2 block of a 4 x 4 grid targets about 25%.
SPATIAL_BLOCK_GRID_SIZE = 4
SPATIAL_BLOCK_WIDTH = 2

# Swath-cut design. Each lattice row is read from the east border and from the
# west border. A row has an edge on that side when the border pixel is missing,
# the missing run that starts there is at least SWATH_MIN_GAP_RUN_PIXELS long,
# and an observed pixel ends it; that observed pixel is the real edge of the
# row. The side (east or west) with more edge rows is the gap side of the field,
# and it needs at least SWATH_MIN_EDGE_ROWS edge rows. A shorter missing run at
# the border is treated as a few missing pixels, not a swath gap, and that row
# is not cut.
SWATH_MIN_GAP_RUN_PIXELS = 3
SWATH_MIN_EDGE_ROWS = 10


# =============================================================================
# Predictors for the ML base models
# =============================================================================

ALL_IEM_PTA_FEATURES = [f"{variable}_pta" for variable in IEM_PTA_VARIABLES]

# Nine IEM variables chosen before any model comparison to represent subsurface
# soil moisture, near-surface soil temperature, atmospheric moisture, water
# input, and water loss. They were not chosen by correlation ranking.
SELECTED_IEM_PTA_FEATURES = [
    "soil12vwc_pta",
    "soil24vwc_pta",
    "soil50vwc_pta",
    "soil04tx_pta",
    "soil04t_pta",
    "soil04tn_pta",
    "rh_pta",
    "precip_pta",
    "et_pta",
]

# Projected pixel coordinates (m), cyclic day of year, and AM/PM indicator.
SPATIOTEMPORAL_FEATURES = ["x", "y", "sin_doy", "cos_doy", "pass_pm"]

# The four predictor groups compared on the 2024 gaps of SELECTION_HOLDOUT_MODE.
# The group whose best tuned model has the lowest RMSE there is selected by 10.
ML_FEATURE_GROUPS = {
    "selected_iem_pta": SELECTED_IEM_PTA_FEATURES,
    "selected_iem_spatiotemporal": SELECTED_IEM_PTA_FEATURES + SPATIOTEMPORAL_FEATURES,
    "all_iem_pta": ALL_IEM_PTA_FEATURES,
    "all_iem_spatiotemporal": ALL_IEM_PTA_FEATURES + SPATIOTEMPORAL_FEATURES,
}

# Most 2020-2023 observed rows used to tune and train each ML model. The same
# random sample (drawn with RANDOM_SEED) is used for tuning, the 2024 validation
# fit, the 2025 test fit, and production, so all stages see identical training data.
MAX_ML_TRAIN_ROWS = read_row_limit(variable_name="SMAP_MAX_ML_TRAIN_ROWS", default_limit=250_000)


# =============================================================================
# ML base models and hyperparameter tuning (08)
# =============================================================================

CANDIDATE_ML_MODELS = [
    "random_forest",   # scikit-learn RandomForestRegressor
    "extra_trees",     # scikit-learn ExtraTreesRegressor
    "hist_gbdt",       # scikit-learn HistGradientBoostingRegressor
    "xgboost",         # xgboost XGBRegressor
    "ffnn_mlp",        # scikit-learn MLPRegressor (feed-forward neural network)
]

# Number of ML models kept as stacking base learners. 10 keeps the models with
# the lowest 2024 RMSE (SELECTION_HOLDOUT_MODE gaps) on common support.
NUMBER_OF_SELECTED_ML_MODELS = 3

# Settings that are fixed for every candidate and never tuned.
ML_FIXED_SETTINGS = {
    "random_forest": {
        "bootstrap": True,                  # each tree sees a bootstrap sample of rows
    },
    "extra_trees": {
        "bootstrap": False,                 # Extra Trees uses all rows with random split points
    },
    "hist_gbdt": {
        "loss": "squared_error",
        "early_stopping": False,            # max_iter is tuned instead, so the number of trees is exact
    },
    "xgboost": {
        "objective": "reg:squarederror",
        "tree_method": "hist",
    },
    "ffnn_mlp": {
        "solver": "adam",
        "max_iter": 400,                    # maximum training epochs
        "early_stopping": True,             # stop when the internal validation score stops improving
        "validation_fraction": 0.15,        # share of training rows held out for early stopping
        "n_iter_no_change": 20,             # epochs without improvement before stopping
    },
}

# Settings used in the earlier version of the paper (Table 2), before tuning.
# 08 scores these with the same cross-validation as the tuned candidates, so
# the benefit of tuning can be reported. One difference from the earlier runs:
# HGBDT then used scikit-learn's automatic early stopping (switched on for more
# than 10,000 rows), while here early stopping is off for every HGBDT candidate.
ML_REFERENCE_SETTINGS = {
    "random_forest": {"n_estimators": 300, "max_features": "sqrt", "min_samples_leaf": 3},
    "extra_trees": {"n_estimators": 300, "max_features": "sqrt", "min_samples_leaf": 3},
    "hist_gbdt": {"max_iter": 350, "learning_rate": 0.05, "max_leaf_nodes": 31, "l2_regularization": 0.01},
    "xgboost": {
        "n_estimators": 500,
        "learning_rate": 0.03,
        "max_depth": 6,
        "subsample": 0.85,
        "colsample_bytree": 0.85,
    },
    "ffnn_mlp": {
        "hidden_layer_sizes": (128, 64),
        "activation": "relu",
        "alpha": 1e-4,
        "learning_rate_init": 1e-3,
    },
}

# Candidate values searched for each model. Every name is the scikit-learn or
# XGBoost argument name. A random search draws ML_TUNING_ITERATIONS[model]
# distinct combinations from these lists (without replacement).
ML_SEARCH_SPACE = {
    "random_forest": {
        "n_estimators": [200, 300, 500],              # number of trees
        "max_features": ["sqrt", 0.33, 0.5, 1.0],     # predictors tried at each split (name or share)
        "min_samples_leaf": [2, 3, 5, 10, 20],        # smallest number of rows in a leaf
        "max_depth": [None, 20, 30],                  # deepest tree level (None = grow until leaves are pure)
        "max_samples": [None, 0.5, 0.75],             # share of rows in each bootstrap sample (None = all)
    },
    "extra_trees": {
        "n_estimators": [200, 300, 500],
        "max_features": ["sqrt", 0.33, 0.5, 1.0],
        "min_samples_leaf": [2, 3, 5, 10, 20],
        "max_depth": [None, 20, 30],
    },
    "hist_gbdt": {
        "learning_rate": [0.02, 0.05, 0.1],           # shrinkage applied to each new tree
        "max_iter": [300, 600, 1000],                 # number of boosting iterations (trees)
        "max_leaf_nodes": [15, 31, 63, 127],          # leaves per tree
        "min_samples_leaf": [20, 50, 100, 200],       # smallest number of rows in a leaf
        "l2_regularization": [0.0, 0.01, 0.1, 1.0],   # L2 penalty on leaf values
    },
    "xgboost": {
        "n_estimators": [300, 600, 1000, 1500],       # number of boosting rounds (trees)
        "learning_rate": [0.01, 0.03, 0.05, 0.1],     # shrinkage applied to each new tree
        "max_depth": [4, 6, 8, 10],                   # deepest tree level
        "min_child_weight": [1, 5, 10, 20],           # smallest hessian sum (about the row count) in a child
        "subsample": [0.6, 0.8, 1.0],                 # share of rows sampled for each tree
        "colsample_bytree": [0.6, 0.8, 1.0],          # share of predictors sampled for each tree
        "reg_lambda": [0.1, 1.0, 10.0],               # L2 penalty on leaf weights
        "reg_alpha": [0.0, 0.001, 0.01],              # L1 penalty on leaf weights
    },
    "ffnn_mlp": {
        "hidden_layer_sizes": [(64,), (128,), (64, 32), (128, 64), (256, 128), (128, 64, 32)],
        "activation": ["relu", "tanh"],
        "alpha": [1e-5, 1e-4, 1e-3, 1e-2],            # L2 penalty on network weights
        "learning_rate_init": [3e-4, 1e-3, 3e-3],     # Adam step size
        "batch_size": [256, 1024],                    # rows per mini-batch
    },
}

# Number of combinations evaluated for each model and predictor group.
ML_TUNING_ITERATIONS = {
    "random_forest": 40,
    "extra_trees": 40,
    "hist_gbdt": 50,
    "xgboost": 60,
    "ffnn_mlp": 30,
}

# Optional cap on the iterations above, for quick local tests only
# (environment variable SMAP_ML_TUNING_ITERATIONS_CAP; unset on Nova).
ML_TUNING_ITERATIONS_CAP = read_row_limit(variable_name="SMAP_ML_TUNING_ITERATIONS_CAP", default_limit=None)

# Cross-validation inside 2020-2023. Grouping by year gives leave-one-year-out
# folds (4 folds): each candidate is trained on three years and scored on the
# fourth. This copies how the models are used later (trained on past years,
# applied to an unseen year) and keeps strongly correlated neighboring days of
# the same year out of the scoring fold.
ML_TUNING_CV_GROUP_COLUMN = "year"

# Score used to choose the best combination. scikit-learn maximizes scores, so
# RMSE is entered as its negative.
ML_TUNING_SCORING = "neg_root_mean_squared_error"

# Predictor groups tuned by 08. All four are tuned so that the predictor-group
# comparison in 10 compares tuned models. Remove groups here to save time.
ML_TUNING_FEATURE_GROUPS = list(ML_FEATURE_GROUPS)


# =============================================================================
# Geostatistical interpolation (GI) base learners (R scripts 09, 14, 18)
# =============================================================================

# The three GI base learners.
#   centroid_ordinary_kriging   ordinary kriging of the field's source pixels at
#                               the target pixel centroids, after removing a
#                               coordinate trend when it is significant
#   regression_kriging          a regression of soil moisture on the field's most
#                               correlated IEM covariates, plus kriging of its residuals
#   nearest_neighbor_same_day   the value of the nearest source pixel (k = 1)
GI_BASE_LEARNERS = [
    "centroid_ordinary_kriging",
    "nearest_neighbor_same_day",
    "regression_kriging",
]

# The two kriging learners. They are dropped from the reduced stack and checked
# against the audit interval by the gate.
KRIGING_BASE_LEARNERS = [
    "centroid_ordinary_kriging",
    "regression_kriging",
]

# Parameters versus hyperparameters of the GI learners
#   parameters        estimated again for every date-pass field from its own
#                     source pixels: the variogram nugget, partial sill, and
#                     range (weighted least squares on the sample variogram), and
#                     the trend or regression coefficients (least squares)
#   hyperparameters   the same for every field and chosen by tuning (09): the
#                     variogram family, the number of nearest source pixels used
#                     in each kriging prediction (nmax), the trend removed before
#                     ordinary kriging, and the number of covariates of
#                     regression kriging. Nearest neighbor stays k = 1, so it has
#                     nothing to tune.
# Tuning uses artificial gaps in a sample of 2020-2023 fields, made by 07 with the
# same code as the 2024 and 2025 gaps, so 2024 and 2025 are never used to choose
# them. Each holdout design is tuned separately, and the 2024 predictions of a
# design use the hyperparameters tuned on that design.
GI_TUNING_SPLIT = "tuning"
GI_TUNING_YEARS = TRAIN_YEARS
GI_TUNING_FIELDS_PER_YEAR_PASS = int(os.getenv(key="SMAP_GI_TUNING_FIELDS", default="25"))

# Candidate hyperparameters (09 tries every combination).
GI_TUNING_VARIOGRAM_MODELS = ["Sph", "Exp", "Mat"]   # gstat spherical, exponential, Matern
MATERN_KAPPA = 1.5                                  # smoothness of the Matern model (fixed)
GI_TUNING_NMAX = [10, 20, 30, 50, 100]              # nearest source pixels in each prediction
GI_TUNING_OK_TRENDS = ["none", "linear", "quadratic"]   # coordinate trend of ordinary kriging
GI_TUNING_RK_MAX_COVARIATES = [1, 2, 3, 5]          # most covariates in the regression kriging trend

# Settings of the earlier version of the paper, before tuning. 09 scores them in
# the tuning sample next to the tuned candidates, so the benefit of tuning can be
# reported. Each of them is one point of the grids above.
GI_REFERENCE_SETTINGS = {
    "centroid_ordinary_kriging": {"variogram_model": "Sph", "nmax": 30, "trend": "quadratic"},
    "regression_kriging": {"variogram_model": "Sph", "nmax": 30, "max_covariates": 3},
    "nearest_neighbor_same_day": {},
}

MIN_SOURCE_PIXELS_NEAREST_NEIGHBOR = 1   # nearest neighbor needs only one source pixel

# A coordinate trend is removed before ordinary kriging only when it is
# significant (F-test p-value below the maximum) and explains more than the
# minimum R-squared. Otherwise the field is kriged directly.
CENTROID_OK_TREND_MAX_PVALUE = 0.05
CENTROID_OK_TREND_MIN_R_SQUARED = 0.01

# Starting values of the variogram fit. If the fit fails or gives a negative
# sill, these starting values are used as the variogram of that field.
VARIOGRAM_INITIAL_RANGE_M = 50_000.0        # starting range in meters
VARIOGRAM_INITIAL_NUGGET_FRACTION = 0.20    # starting nugget as a share of the residual variance

# Regression kriging: the covariates of the trend are chosen per field among
# these, ranked by absolute Spearman correlation with soil moisture over the
# source pixels; the tuned number of the strongest ones is used.
RK_CANDIDATE_COVARIATES = [
    "soil04t_pta",
    "soil12vwc_pta",
    "soil24vwc_pta",
    "soil50vwc_pta",
    "precip_pta",
    "et_pta",
    "rh_pta",
]
RK_MIN_FINITE_VALUES_PER_COVARIATE = 10     # a covariate needs this many finite source values
RK_MIN_SOURCE_PIXELS_PER_PARAMETER = 5      # source pixels required per regression coefficient


# =============================================================================
# Base-model selection, stacking, and production routing (10 to 19)
# =============================================================================

# Holdout design used to choose the predictor group and the ML base learners
# (10), to train the meta-models (11, 12), and whose tuned GI settings are frozen
# for the 2025 test (14) and production. It must be one of GI_HOLDOUT_MODES,
# because the meta-models need the GI predictions. 10 reports the comparison and
# the selection for every design (random_cell, spatial_block, and every swath
# cut), so this can be set after looking at them; rerunning 10 alone (a few
# minutes) then writes the selection for the chosen design, and 11 onward must
# run again. spatial_block keeps the results comparable with the earlier version
# of the paper; the swath cuts have the shape of the real partial retrievals.
SELECTION_HOLDOUT_MODE = "spatial_block"

# Context predictors added to the base-model predictions in both stacks.
META_CONTEXT_FEATURES = SPATIOTEMPORAL_FEATURES

# The two stacks (12)
#   full      every GI prediction + the selected ML predictions + the context
#   reduced   the same without the two kriging predictions (KRIGING_BASE_LEARNERS)
# The base predictions enter as columns pred_<learner>, for example
# pred_nearest_neighbor_same_day or pred_xgboost. 12 writes the exact, ordered
# input columns of both stacks to STACKING_SELECTION_PATH and stores them in
# every fitted meta-model, and every later script checks them before predicting.

# Meta-model families compared for both stacks.
META_MODEL_CANDIDATES = ["ridge", "lasso", "elastic_net", "hist_gbdt", "random_forest"]

# Settings that are fixed for every meta-model candidate and never tuned.
META_FIXED_SETTINGS = {
    "ridge": {},
    "lasso": {"max_iter": 50_000},
    "elastic_net": {"max_iter": 50_000},
    "hist_gbdt": {"loss": "squared_error", "early_stopping": False},
    "random_forest": {"bootstrap": True},
}

# Candidate values searched for each meta-model. Ridge, LASSO, and Elastic Net
# see standardized inputs (the scaler is part of the fitted model), so their
# penalties are on a common scale.
META_SEARCH_SPACE = {
    "ridge": {
        "alpha": [1e-4, 1e-3, 1e-2, 0.1, 1.0, 10.0, 100.0, 1000.0],
    },
    "lasso": {
        "alpha": [1e-6, 3e-6, 1e-5, 3e-5, 1e-4, 3e-4, 1e-3, 3e-3, 1e-2],
    },
    "elastic_net": {
        "alpha": [1e-6, 1e-5, 1e-4, 1e-3, 1e-2],
        "l1_ratio": [0.1, 0.25, 0.5, 0.75, 0.9],      # 0 is ridge-like, 1 is LASSO
    },
    "hist_gbdt": {
        "learning_rate": [0.03, 0.05, 0.1],
        "max_iter": [200, 400, 800],
        "max_leaf_nodes": [15, 31, 63],
        "min_samples_leaf": [20, 50, 100],
        "l2_regularization": [0.0, 0.1, 1.0],
    },
    # Leaves of at least 5 rows: a forest grown to single-row leaves on a few
    # hundred thousand rows takes several GB in memory and on disk, and the
    # inputs of a meta-model are already smooth predictions.
    "random_forest": {
        "n_estimators": [100, 200, 300],
        "max_features": ["sqrt", 0.5, 1.0],
        "min_samples_leaf": [5, 10, 20, 50, 100],
        "max_depth": [None, 12, 20],
    },
}

# Number of combinations evaluated for each meta-model, drawn without
# replacement; the same combinations are tried for both stacks. When a search
# space has fewer combinations than this (ridge, LASSO, Elastic Net), every
# combination is evaluated, which is an exhaustive grid search.
META_TUNING_ITERATIONS = {
    "ridge": 30,
    "lasso": 30,
    "elastic_net": 30,
    "hist_gbdt": 30,
    "random_forest": 30,
}

# Optional cap on the iterations above, for quick local tests only
# (environment variable SMAP_META_TUNING_ITERATIONS_CAP; unset on Nova).
META_TUNING_ITERATIONS_CAP = read_row_limit(variable_name="SMAP_META_TUNING_ITERATIONS_CAP", default_limit=None)

# Meta-models are tuned with grouped K-fold cross-validation on the 2024 table:
# all pixels of one date-pass field stay in the same fold. The folds are made
# once and shared by both stacks and every family, so every candidate is scored
# on the same held-out fields.
META_CV_FOLDS = 5

# Audit interval for soil moisture, in m3/m3. It is used as a quality check and
# never to clip values:
#   - a kriging prediction outside it closes the gate (the full stack is not used),
#   - a stack or fallback prediction outside it is rejected and the next route is tried.
SOIL_MOISTURE_AUDIT_MIN = 0.0
SOIL_MOISTURE_AUDIT_MAX = 0.7

# Rows of the 2024 table used to fit each stack.
#   FIT_FULL_STACK_ONLY_WHERE_GATE_IS_OPEN
#       True   only rows where the gate is open (both kriging predictions finite
#              and inside the audit interval), the rows the gated stack sends
#              to the full stack, so the model is trained on the rows it is used on
#       False  every row whose full inputs are finite
#   FIT_REDUCED_STACK_ON_ALL_REDUCED_ROWS
#       True   every row whose reduced inputs are finite, including rows where
#              kriging failed (the rows the gated stack sends to the reduced stack)
#       False  only rows where the full inputs are finite too (the same rows as
#              the full stack, as in the earlier version of the paper)
FIT_FULL_STACK_ONLY_WHERE_GATE_IS_OPEN = True
FIT_REDUCED_STACK_ON_ALL_REDUCED_ROWS = True

# How a value is chosen for one target pixel (12 uses it to choose the
# meta-model family, 15 to test it on 2025, and production to fill the gaps)
#   "gated"     the full stack when the gate is open and its value is inside the
#               audit interval; otherwise the reduced stack when its value is
#               inside it; otherwise the fallback below
#   "full"      the full stack when its value is inside the interval, otherwise the fallback
#   "reduced"   the reduced stack when its value is inside the interval, otherwise the fallback
# A stack runs only on rows whose inputs are all finite; base predictions are
# never imputed.
PRODUCTION_STACKING_FRAMEWORK = "gated"

# When no stack gives an accepted value, the first finite value inside the
# audit interval from these GI learners is used, followed by the selected ML
# models in their 2024 order (best first). In fields with no observed pixels
# every GI learner is missing, so the best ML model fills the field.
FALLBACK_GI_ORDER = [
    "nearest_neighbor_same_day",
    "centroid_ordinary_kriging",
    "regression_kriging",
]

# Retrievals with very sparse observations used by 21 to stress-test routing.
OPERATIONAL_STRESS_RETRIEVALS = [
    ("2020-07-06", "am"),
    ("2024-03-09", "am"),
]


# =============================================================================
# File names and path functions
# =============================================================================
# A retrieval is one date-pass field. Its file_id is "<pass>/<complete file name>",
# for example "am/smap_iem_am_complete_20240101.csv". The functions below turn a
# pass and a date written as YYYYMMDD into the matching file paths.

COMPLETE_FILE_TEMPLATE = "smap_iem_{pass_name}_complete_{date_yyyymmdd}.csv"
GAPFILLED_FILE_TEMPLATE = "smap_iem_{pass_name}_gapfilled_{date_yyyymmdd}.csv"
IEM_PTA_FILE_TEMPLATE = "iem_pta_smap_lattice_{date_yyyymmdd}.csv"
ML_GAPFILL_FILE_TEMPLATE = "ml_gapfill_{pass_name}_{date_yyyymmdd}.csv"
GI_GAPFILL_FILE_TEMPLATE = "interpolation_gapfill_{pass_name}_{date_yyyymmdd}.csv"


def get_complete_file_path(pass_name: str, date_yyyymmdd: str) -> Path:
    """Daily complete SMAP + IEM table for one retrieval (written by 03)."""
    file_name = COMPLETE_FILE_TEMPLATE.format(pass_name=pass_name, date_yyyymmdd=date_yyyymmdd)
    return FULL_SMAP_IEM_DIR / pass_name / "complete" / file_name


def get_complete_file_path_from_file_id(file_id: str) -> Path:
    """Turn a file_id such as "am/smap_iem_am_complete_20240101.csv" into its path."""
    pass_name, file_name = file_id.split(sep="/", maxsplit=1)
    return FULL_SMAP_IEM_DIR / pass_name / "complete" / file_name


def get_iem_pta_daily_path(date_yyyymmdd: str) -> Path:
    """Daily IEM point-to-area table for one date (written by 02)."""
    return IEM_PTA_DIR / IEM_PTA_FILE_TEMPLATE.format(date_yyyymmdd=date_yyyymmdd)


def get_holdout_manifest_path(split: str, holdout_mode: str) -> Path:
    """Artificial gaps of one split ("validation" or "test") and one design (07).

    For example get_holdout_manifest_path(split="validation", holdout_mode="swath_cut_05")
    gives 07_holdout_manifests/holdouts_validation_2024_swath_cut_05.csv.
    """
    if split not in HOLDOUT_SPLIT_YEARS:
        raise ValueError(f"split must be one of {list(HOLDOUT_SPLIT_YEARS)}, not {split!r}.")
    if holdout_mode not in HOLDOUT_MODES:
        raise ValueError(f"holdout_mode must be one of {HOLDOUT_MODES}, not {holdout_mode!r}.")
    file_name = HOLDOUT_FILE_TEMPLATE.format(split=split, year=HOLDOUT_SPLIT_YEARS[split], holdout_mode=holdout_mode)
    return HOLDOUT_DIR / file_name


def get_tuning_manifest_path(holdout_mode: str) -> Path:
    """Artificial gaps of the 2020-2023 GI tuning sample for one design (07), read by 09."""
    if holdout_mode not in GI_HOLDOUT_MODES:
        raise ValueError(f"holdout_mode must be one of {GI_HOLDOUT_MODES}, not {holdout_mode!r}.")
    year_text = f"{min(GI_TUNING_YEARS)}-{max(GI_TUNING_YEARS)}"
    return HOLDOUT_DIR / HOLDOUT_FILE_TEMPLATE.format(split=GI_TUNING_SPLIT, year=year_text, holdout_mode=holdout_mode)


def ml_configuration_name(model_name: str, feature_group: str) -> str:
    """Name of one (model, predictor group) configuration, for example "xgboost-selected_iem_pta"."""
    return f"{model_name}-{feature_group}"


def get_tuning_cv_results_path(model_name: str, feature_group: str) -> Path:
    """Scores of every combination tried for one model and predictor group, one row per fold (08)."""
    return ML_TUNING_DIR / "cv_results" / f"{ml_configuration_name(model_name, feature_group)}.csv"


def get_tuning_result_path(model_name: str, feature_group: str) -> Path:
    """Best hyperparameters and cross-validation scores for one model and predictor group (08)."""
    return ML_TUNING_DIR / "best_parameters" / f"{ml_configuration_name(model_name, feature_group)}.json"


def get_ml_validation_prediction_path(model_name: str, feature_group: str) -> Path:
    """2024 predictions of one model and predictor group, tuned and reference settings (08)."""
    return ML_VALIDATION_DIR / "predictions_by_configuration" / f"{ml_configuration_name(model_name, feature_group)}.parquet"


def get_gi_validation_prediction_path(pass_name: str) -> Path:
    """GI predictions of the 2024 gaps of one pass (09)."""
    return GI_VALIDATION_PREDICTION_DIR / GI_VALIDATION_PREDICTION_TEMPLATE.format(pass_name=pass_name)


def get_gi_test_prediction_path(pass_name: str) -> Path:
    """GI predictions of the 2025 gaps of one pass (14)."""
    return INTERP_TEST_DIR / GI_TEST_PREDICTION_TEMPLATE.format(pass_name=pass_name)


def get_gi_test_fit_log_path(pass_name: str) -> Path:
    """Fit log of the GI predictions of the 2025 gaps of one pass (14)."""
    return INTERP_TEST_DIR / GI_TEST_FIT_LOG_TEMPLATE.format(pass_name=pass_name)


def get_fitted_ml_model_path(model_name: str) -> Path:
    """Selected ML model fitted on 2020-2023 (written by 13, reused in production)."""
    return FITTED_ML_MODEL_DIR / f"{model_name}.joblib"


def get_meta_model_path(framework: str, meta_model: str) -> Path:
    """Meta-model fitted on the 2024 table for one stack ("full" or "reduced") (12)."""
    if framework not in {"full", "reduced"}:
        raise ValueError(f"framework must be 'full' or 'reduced', not {framework!r}.")
    if meta_model not in META_MODEL_CANDIDATES:
        raise ValueError(f"meta_model must be one of {META_MODEL_CANDIDATES}, not {meta_model!r}.")
    return META_MODEL_DIR / f"{framework}_{meta_model}.joblib"


def get_ml_gapfill_prediction_path(pass_name: str, date_yyyymmdd: str) -> Path:
    """ML predictions for the original gaps of one retrieval (17)."""
    file_name = ML_GAPFILL_FILE_TEMPLATE.format(pass_name=pass_name, date_yyyymmdd=date_yyyymmdd)
    return ML_GAPFILL_PREDICTION_DIR / pass_name / file_name


def get_gi_gapfill_prediction_path(pass_name: str, date_yyyymmdd: str) -> Path:
    """GI predictions for the original gaps of one retrieval (18)."""
    file_name = GI_GAPFILL_FILE_TEMPLATE.format(pass_name=pass_name, date_yyyymmdd=date_yyyymmdd)
    return GI_GAPFILL_PREDICTION_DIR / pass_name / file_name


def get_gapfilled_file_path(pass_name: str, date_yyyymmdd: str) -> Path:
    """Final gap-filled daily table for one retrieval (19)."""
    file_name = GAPFILLED_FILE_TEMPLATE.format(pass_name=pass_name, date_yyyymmdd=date_yyyymmdd)
    return FINAL_DIR / pass_name / file_name


# =============================================================================
# Checks, output folders, R settings table, and summary
# =============================================================================

def validate_settings() -> None:
    """Stop early with a clear message when an edited setting is inconsistent."""
    problems: list[str] = []

    overlapping_years = set(TRAIN_YEARS) & {VALIDATION_YEAR, TEST_YEAR}
    if overlapping_years or VALIDATION_YEAR == TEST_YEAR:
        problems.append("Training, validation, and test years must not overlap.")

    if not 0.0 < HOLDOUT_FRACTION < 1.0:
        problems.append("HOLDOUT_FRACTION must be between 0 and 1.")

    if SPATIAL_BLOCK_WIDTH >= SPATIAL_BLOCK_GRID_SIZE:
        problems.append("SPATIAL_BLOCK_WIDTH must be smaller than SPATIAL_BLOCK_GRID_SIZE.")

    if MIN_OBSERVED_PIXELS_FOR_HOLDOUT < MIN_HOLDOUT_PIXELS + MIN_SOURCE_PIXELS:
        problems.append("MIN_OBSERVED_PIXELS_FOR_HOLDOUT must be at least MIN_HOLDOUT_PIXELS + MIN_SOURCE_PIXELS.")

    if not SWATH_CUT_WIDTHS_PX or SWATH_CUT_WIDTHS_PX != sorted(set(SWATH_CUT_WIDTHS_PX)) or min(SWATH_CUT_WIDTHS_PX) < 1:
        problems.append("SWATH_CUT_WIDTHS_PX must be whole numbers of at least 1, sorted, without repeats.")

    if SWATH_CUT_WIDTHS_PX and max(SWATH_CUT_WIDTHS_PX) > 99:
        problems.append("SWATH_CUT_WIDTHS_PX must stay below 100 (the design names use two digits).")

    if SWATH_MIN_GAP_RUN_PIXELS < 1 or SWATH_MIN_EDGE_ROWS < 1:
        problems.append("SWATH_MIN_GAP_RUN_PIXELS and SWATH_MIN_EDGE_ROWS must be at least 1.")

    if SELECTION_HOLDOUT_MODE not in GI_HOLDOUT_MODES:
        problems.append(f"SELECTION_HOLDOUT_MODE must be one of {GI_HOLDOUT_MODES}.")

    if not 1 <= NUMBER_OF_SELECTED_ML_MODELS <= len(CANDIDATE_ML_MODELS):
        problems.append("NUMBER_OF_SELECTED_ML_MODELS must be between 1 and the number of candidates.")

    for setting_name, settings_by_model in [
        ("ML_FIXED_SETTINGS", ML_FIXED_SETTINGS),
        ("ML_REFERENCE_SETTINGS", ML_REFERENCE_SETTINGS),
        ("ML_SEARCH_SPACE", ML_SEARCH_SPACE),
        ("ML_TUNING_ITERATIONS", ML_TUNING_ITERATIONS),
    ]:
        if set(settings_by_model) != set(CANDIDATE_ML_MODELS):
            problems.append(f"{setting_name} must have exactly one entry per model in CANDIDATE_ML_MODELS.")

    for setting_name, settings_by_model in [
        ("META_FIXED_SETTINGS", META_FIXED_SETTINGS),
        ("META_SEARCH_SPACE", META_SEARCH_SPACE),
        ("META_TUNING_ITERATIONS", META_TUNING_ITERATIONS),
    ]:
        if set(settings_by_model) != set(META_MODEL_CANDIDATES):
            problems.append(f"{setting_name} must have exactly one entry per model in META_MODEL_CANDIDATES.")

    if set(IEM_VALID_RANGES) != set(IEM_PTA_VARIABLES):
        problems.append("IEM_VALID_RANGES must have exactly one range per variable in IEM_PTA_VARIABLES.")

    unknown_groups = set(ML_TUNING_FEATURE_GROUPS) - set(ML_FEATURE_GROUPS)
    if unknown_groups:
        problems.append(f"ML_TUNING_FEATURE_GROUPS has unknown groups: {sorted(unknown_groups)}")

    if set(GI_REFERENCE_SETTINGS) != set(GI_BASE_LEARNERS):
        problems.append("GI_REFERENCE_SETTINGS must have exactly one entry per GI base learner.")
    reference_ok = GI_REFERENCE_SETTINGS.get("centroid_ordinary_kriging", {})
    reference_rk = GI_REFERENCE_SETTINGS.get("regression_kriging", {})
    if (reference_ok.get("variogram_model") not in GI_TUNING_VARIOGRAM_MODELS
            or reference_ok.get("nmax") not in GI_TUNING_NMAX
            or reference_ok.get("trend") not in GI_TUNING_OK_TRENDS
            or reference_rk.get("variogram_model") not in GI_TUNING_VARIOGRAM_MODELS
            or reference_rk.get("nmax") not in GI_TUNING_NMAX
            or reference_rk.get("max_covariates") not in GI_TUNING_RK_MAX_COVARIATES):
        problems.append("Each GI_REFERENCE_SETTINGS value must be one of the candidates in the GI_TUNING grids.")
    if not set(GI_TUNING_OK_TRENDS) <= {"none", "linear", "quadratic"}:
        problems.append("GI_TUNING_OK_TRENDS may only hold 'none', 'linear', and 'quadratic'.")
    if max(GI_TUNING_RK_MAX_COVARIATES) > len(RK_CANDIDATE_COVARIATES):
        problems.append("GI_TUNING_RK_MAX_COVARIATES cannot exceed the number of RK_CANDIDATE_COVARIATES.")
    if not set(GI_TUNING_YEARS) <= set(TRAIN_YEARS):
        problems.append("GI_TUNING_YEARS must be training years.")
    if GI_TUNING_FIELDS_PER_YEAR_PASS < 1:
        problems.append("GI_TUNING_FIELDS_PER_YEAR_PASS must be at least 1.")

    if not set(KRIGING_BASE_LEARNERS) <= set(GI_BASE_LEARNERS):
        problems.append("KRIGING_BASE_LEARNERS must be a subset of GI_BASE_LEARNERS.")

    if sorted(FALLBACK_GI_ORDER) != sorted(GI_BASE_LEARNERS):
        problems.append("FALLBACK_GI_ORDER must list each GI base learner exactly once.")

    if not SOIL_MOISTURE_AUDIT_MIN < SOIL_MOISTURE_AUDIT_MAX:
        problems.append("SOIL_MOISTURE_AUDIT_MIN must be smaller than SOIL_MOISTURE_AUDIT_MAX.")

    if PRODUCTION_STACKING_FRAMEWORK not in {"full", "reduced", "gated"}:
        problems.append("PRODUCTION_STACKING_FRAMEWORK must be 'full', 'reduced', or 'gated'.")

    if META_CV_FOLDS < 2:
        problems.append("META_CV_FOLDS must be at least 2.")

    if not set(META_CONTEXT_FEATURES) <= set(SPATIOTEMPORAL_FEATURES):
        problems.append("META_CONTEXT_FEATURES may only hold the space and time predictors (SPATIOTEMPORAL_FEATURES).")

    if problems:
        raise ValueError("Problems found in 00_config.py:\n  - " + "\n  - ".join(problems))


def ensure_output_dirs() -> None:
    """Create the folder this module writes into.

    Only 00_workflow_settings is created here. Every script creates its own
    numbered output folder when it runs, so no empty folders appear for steps
    that have not been run yet.
    """
    WORKFLOW_SETTINGS_DIR.mkdir(parents=True, exist_ok=True)


def build_r_settings() -> list[dict[str, str]]:
    """Rows of the settings table read by gapfill_geostat_common.R.

    Each row has a setting name, its value written as text, and a type that tells
    R how to convert it: integer, number, logical, text, path, or a list of one of
    these. List items are separated by semicolons.
    """

    def row(name: str, value: object, value_type: str) -> dict[str, str]:
        if isinstance(value, (list, tuple)):
            text = ";".join(str(item) for item in value)
        elif isinstance(value, bool):
            text = "TRUE" if value else "FALSE"
        else:
            text = str(value)
        return {"setting": name, "value": text, "type": value_type}

    return [
        # Locations
        row("PROJECT_ROOT", PROJECT_ROOT, "path"),
        row("FULL_SMAP_IEM_DIR", FULL_SMAP_IEM_DIR, "path"),
        row("HOLDOUT_DIR", HOLDOUT_DIR, "path"),
        row("HOLDOUT_FILE_TEMPLATE", HOLDOUT_FILE_TEMPLATE, "text"),
        row("INTERP_VALIDATION_DIR", INTERP_VALIDATION_DIR, "path"),
        row("INTERP_TEST_DIR", INTERP_TEST_DIR, "path"),
        row("GI_TUNING_RESULT_DIR", GI_TUNING_RESULT_DIR, "path"),
        row("GI_TUNING_SUMMARY_PATH", GI_TUNING_SUMMARY_PATH, "path"),
        row("GI_SELECTED_HYPERPARAMETERS_PATH", GI_SELECTED_HYPERPARAMETERS_PATH, "path"),
        row("GI_VALIDATION_PREDICTION_DIR", GI_VALIDATION_PREDICTION_DIR, "path"),
        row("GI_VALIDATION_PREDICTION_TEMPLATE", GI_VALIDATION_PREDICTION_TEMPLATE, "text"),
        row("GI_VALIDATION_FIT_LOG_TEMPLATE", GI_VALIDATION_FIT_LOG_TEMPLATE, "text"),
        row("GI_TEST_PREDICTION_TEMPLATE", GI_TEST_PREDICTION_TEMPLATE, "text"),
        row("GI_TEST_FIT_LOG_TEMPLATE", GI_TEST_FIT_LOG_TEMPLATE, "text"),
        row("GI_GAPFILL_PREDICTION_DIR", GI_GAPFILL_PREDICTION_DIR, "path"),
        row("COMPLETE_FILE_TEMPLATE", COMPLETE_FILE_TEMPLATE, "text"),
        row("GI_GAPFILL_FILE_TEMPLATE", GI_GAPFILL_FILE_TEMPLATE, "text"),
        # Study design
        row("PASSES", PASSES, "text_list"),
        row("VALIDATION_YEAR", VALIDATION_YEAR, "integer"),
        row("TEST_YEAR", TEST_YEAR, "integer"),
        row("GI_HOLDOUT_MODES", GI_HOLDOUT_MODES, "text_list"),
        row("SELECTION_HOLDOUT_MODE", SELECTION_HOLDOUT_MODE, "text"),
        row("TRAIN_YEARS", TRAIN_YEARS, "integer_list"),
        row("GI_TUNING_SPLIT", GI_TUNING_SPLIT, "text"),
        row("GI_TUNING_YEARS", GI_TUNING_YEARS, "integer_list"),
        row("GAPFILL_YEARS", GAPFILL_YEARS, "integer_list"),
        row("RANDOM_SEED", RANDOM_SEED, "integer"),
        row("TARGET", TARGET, "text"),
        row("KEY", KEY, "text"),
        row("DAY_OF_YEAR_PERIOD", DAY_OF_YEAR_PERIOD, "number"),
        # GI base learners
        row("GI_BASE_LEARNERS", GI_BASE_LEARNERS, "text_list"),
        row("MIN_SOURCE_PIXELS", MIN_SOURCE_PIXELS, "integer"),
        row("MIN_SOURCE_PIXELS_NEAREST_NEIGHBOR", MIN_SOURCE_PIXELS_NEAREST_NEIGHBOR, "integer"),
        row("KRIGING_BASE_LEARNERS", KRIGING_BASE_LEARNERS, "text_list"),
        row("GI_TUNING_VARIOGRAM_MODELS", GI_TUNING_VARIOGRAM_MODELS, "text_list"),
        row("MATERN_KAPPA", MATERN_KAPPA, "number"),
        row("GI_TUNING_NMAX", GI_TUNING_NMAX, "integer_list"),
        row("GI_TUNING_OK_TRENDS", GI_TUNING_OK_TRENDS, "text_list"),
        row("GI_TUNING_RK_MAX_COVARIATES", GI_TUNING_RK_MAX_COVARIATES, "integer_list"),
        row("GI_REFERENCE_OK_VARIOGRAM_MODEL", GI_REFERENCE_SETTINGS["centroid_ordinary_kriging"]["variogram_model"], "text"),
        row("GI_REFERENCE_OK_NMAX", GI_REFERENCE_SETTINGS["centroid_ordinary_kriging"]["nmax"], "integer"),
        row("GI_REFERENCE_OK_TREND", GI_REFERENCE_SETTINGS["centroid_ordinary_kriging"]["trend"], "text"),
        row("GI_REFERENCE_RK_VARIOGRAM_MODEL", GI_REFERENCE_SETTINGS["regression_kriging"]["variogram_model"], "text"),
        row("GI_REFERENCE_RK_NMAX", GI_REFERENCE_SETTINGS["regression_kriging"]["nmax"], "integer"),
        row("GI_REFERENCE_RK_MAX_COVARIATES", GI_REFERENCE_SETTINGS["regression_kriging"]["max_covariates"], "integer"),
        row("CENTROID_OK_TREND_MAX_PVALUE", CENTROID_OK_TREND_MAX_PVALUE, "number"),
        row("CENTROID_OK_TREND_MIN_R_SQUARED", CENTROID_OK_TREND_MIN_R_SQUARED, "number"),
        row("VARIOGRAM_INITIAL_RANGE_M", VARIOGRAM_INITIAL_RANGE_M, "number"),
        row("VARIOGRAM_INITIAL_NUGGET_FRACTION", VARIOGRAM_INITIAL_NUGGET_FRACTION, "number"),
        row("RK_CANDIDATE_COVARIATES", RK_CANDIDATE_COVARIATES, "text_list"),
        row("RK_MIN_FINITE_VALUES_PER_COVARIATE", RK_MIN_FINITE_VALUES_PER_COVARIATE, "integer"),
        row("RK_MIN_SOURCE_PIXELS_PER_PARAMETER", RK_MIN_SOURCE_PIXELS_PER_PARAMETER, "integer"),
    ]


def write_r_settings_file() -> None:
    """Write the settings table for R, only when its content has changed.

    The file is first written under a temporary name and then renamed, so R never
    reads a half-written file, even when several Slurm array tasks load this
    configuration at the same time.
    """
    buffer = io.StringIO()
    writer = csv.DictWriter(
        buffer,
        fieldnames=["setting", "value", "type"],
        quoting=csv.QUOTE_ALL,
        lineterminator="\n",
    )
    writer.writeheader()
    writer.writerows(build_r_settings())
    new_text = buffer.getvalue()

    if R_SETTINGS_PATH.exists():
        old_text = R_SETTINGS_PATH.read_text(encoding="utf-8")
        if old_text == new_text:
            return

    temporary_path = R_SETTINGS_PATH.with_name(f"{R_SETTINGS_PATH.name}.{os.getpid()}.tmp")
    temporary_path.write_text(new_text, encoding="utf-8")
    os.replace(src=temporary_path, dst=R_SETTINGS_PATH)


def count_search_combinations(search_space: dict[str, list]) -> int:
    """Number of distinct combinations in one search space."""
    combinations = 1
    for candidate_values in search_space.values():
        combinations *= len(candidate_values)
    return combinations


def print_config_summary() -> None:
    """Print the settings most often needed when checking a run."""
    line = "-" * 78
    print("\nSMAP gap-filling configuration")
    print(line)
    print(f"Project root:              {PROJECT_ROOT}")
    print(f"Data root:                 {DATA_ROOT}")
    print(f"CPU cores for this job:    {N_CPUS}")
    print(f"Training years:            {TRAIN_YEARS}")
    print(f"Validation year:           {VALIDATION_YEAR}")
    print(f"Test year:                 {TEST_YEAR}")
    print(f"Gap-fill years:            {GAPFILL_YEARS}")
    print(f"Random seed:               {RANDOM_SEED}")
    print(f"Max ML training rows:      {MAX_ML_TRAIN_ROWS}")
    print(f"Predictor groups tuned:    {ML_TUNING_FEATURE_GROUPS}")
    print(f"Tuning cross-validation:   leave-one-{ML_TUNING_CV_GROUP_COLUMN}-out")
    print(line)
    print("ML search spaces (combinations evaluated / combinations available)")
    for model_name in CANDIDATE_ML_MODELS:
        available = count_search_combinations(search_space=ML_SEARCH_SPACE[model_name])
        evaluated = min(ML_TUNING_ITERATIONS[model_name], available)
        print(f"  {model_name:<15} {evaluated:>4} / {available}")
    print("Meta-model search spaces (combinations evaluated / combinations available)")
    for model_name in META_MODEL_CANDIDATES:
        available = count_search_combinations(search_space=META_SEARCH_SPACE[model_name])
        evaluated = min(META_TUNING_ITERATIONS[model_name], available)
        print(f"  {model_name:<15} {evaluated:>4} / {available}")
    print(line)
    print(f"Holdout designs:           {HOLDOUT_MODES}")
    print(f"Selection holdout mode:    {SELECTION_HOLDOUT_MODE}")
    print(f"ML base learners kept:     {NUMBER_OF_SELECTED_ML_MODELS}")
    print(f"GI base learners:          {GI_BASE_LEARNERS}")
    n_ok = len(GI_TUNING_VARIOGRAM_MODELS) * len(GI_TUNING_NMAX) * len(GI_TUNING_OK_TRENDS)
    n_rk = len(GI_TUNING_VARIOGRAM_MODELS) * len(GI_TUNING_NMAX) * len(GI_TUNING_RK_MAX_COVARIATES)
    print(f"GI tuning sample:          {GI_TUNING_FIELDS_PER_YEAR_PASS} fields per year and pass, years {GI_TUNING_YEARS}")
    print(f"GI tuning combinations:    ordinary kriging {n_ok}, regression kriging {n_rk}, nearest neighbor fixed (k = 1)")
    print(f"Audit interval (m3/m3):    [{SOIL_MOISTURE_AUDIT_MIN}, {SOIL_MOISTURE_AUDIT_MAX}]")
    print(f"Production framework:      {PRODUCTION_STACKING_FRAMEWORK}")
    print(f"Settings table for R:      {R_SETTINGS_PATH}")
    print(line)


validate_settings()
ensure_output_dirs()
write_r_settings_file()


if __name__ == "__main__":
    print_config_summary()
