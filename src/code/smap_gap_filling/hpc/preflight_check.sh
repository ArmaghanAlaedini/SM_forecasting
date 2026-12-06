#!/usr/bin/env bash
# preflight_check.sh
#
# Quick check, on the login node, that the new code is in place and compiles
# before any job is submitted. It takes about a minute and changes nothing.
#
#     cd "$PROJECT"        (your project folder, the one that holds src/)
#     bash src/code/smap_gap_filling/hpc/preflight_check.sh
#
# What it checks
#   1. Every Python script compiles (python -m py_compile) and every R script
#      parses (Rscript of smap_r).
#   2. Every shell and sbatch file in hpc/ has valid bash syntax (bash -n).
#   3. The packages the scripts import are installed: Python in smap_pta, R (gstat,
#      data.table) in smap_r.
#   4. 00_config.py loads, passes its own setting checks, and prints its summary.
#   5. The inputs of 01 and 02 exist.
# The last line says PREFLIGHT OK or lists what failed.

source "$(dirname "$0")/env_nova.sh" python

CODE_DIR="src/code/smap_gap_filling"
PROBLEMS=()
mkdir -p logs

echo "1. Compiling the Python scripts"
for script in "$CODE_DIR"/[0-9][0-9]_*.py "$CODE_DIR"/gapfill_workflow_common.py "$CODE_DIR"/check_workflow_outputs.py; do
    if python -m py_compile "$script"; then
        echo "   ok      $(basename "$script")"
    else
        echo "   FAILED  $(basename "$script")"
        PROBLEMS+=("$(basename "$script") does not compile")
    fi
done
R_SCRIPT="$MAMBA_ROOT/envs/smap_r/bin/Rscript"
for script in "$CODE_DIR"/*.R; do
    [ -e "$script" ] || continue
    if "$R_SCRIPT" -e "invisible(parse(file = '$script'))" > /dev/null 2>&1; then
        echo "   ok      $(basename "$script")"
    else
        echo "   FAILED  $(basename "$script") (R syntax)"
        PROBLEMS+=("$(basename "$script") does not parse in R")
    fi
done

echo "2. Checking the bash syntax of hpc/"
for script in "$CODE_DIR"/hpc/*.sh "$CODE_DIR"/hpc/*.sbatch; do
    if bash -n "$script"; then
        echo "   ok      $(basename "$script")"
    else
        echo "   FAILED  $(basename "$script")"
        PROBLEMS+=("$(basename "$script") has a bash syntax error")
    fi
done

echo "3. Checking the Python packages"
for package in numpy pandas scipy statsmodels matplotlib geopandas shapely pyproj pykrige netCDF4 sklearn xgboost joblib; do
    if version=$(python -c "import $package; print(getattr($package, '__version__', 'installed'))" 2>/dev/null); then
        echo "   ok      $package $version"
    else
        echo "   MISSING $package"
        PROBLEMS+=("package $package is missing in smap_pta")
    fi
done

if python -c "import pandas; pandas.io.parquet.get_engine('auto')" 2>/dev/null; then
    echo "   ok      parquet engine (pyarrow or fastparquet)"
else
    echo "   MISSING parquet engine (pyarrow or fastparquet)"
    PROBLEMS+=("no parquet engine in smap_pta")
fi

for package in gstat data.table; do
    if version=$("$R_SCRIPT" -e "suppressPackageStartupMessages(library($package)); cat(as.character(packageVersion('$package')))" 2>/dev/null); then
        echo "   ok      R $package $version (smap_r)"
    else
        echo "   MISSING R package $package in smap_r"
        PROBLEMS+=("R package $package is missing in smap_r")
    fi
done

echo "4. Loading 00_config.py"
if python "$CODE_DIR/00_config.py" > logs/preflight_config_summary.txt 2>&1; then
    echo "   ok      settings summary in logs/preflight_config_summary.txt"
else
    echo "   FAILED  see logs/preflight_config_summary.txt"
    PROBLEMS+=("00_config.py failed to load")
fi

echo "5. Checking the inputs"
if python - "$R_SCRIPT" <<'PYTHON'
import sys
sys.path.insert(0, "src/code/smap_gap_filling")
from gapfill_workflow_common import cfg
missing = 0
for label, path in [("raw SMAP files (01)", cfg.RAW_SMAP_NC_DIR), ("IEM stations (02, 05)", cfg.IEM_STATIONS_FULL_PATH)]:
    found = path.exists() and (path.is_file() or any(path.glob("*.nc*")))
    print(f"   {'ok     ' if found else 'MISSING'} {label}: {path}")
    missing += not found
# 03 reads the detrended SMAP files of the R scripts; they must carry the quality flag.
import subprocess
r_script = sys.argv[1]
for pass_name in cfg.PASSES:
    files = sorted((cfg.SMAP_DETRENDED_DIR / pass_name / "rds").glob("*.rds"))
    if not files:
        print(f"   MISSING detrended SMAP files (03): {cfg.SMAP_DETRENDED_DIR / pass_name / 'rds'}")
        missing += 1
        continue
    names = subprocess.run(
        args=[r_script, "--vanilla", "-e", f"cat(names(readRDS('{files[-1]}')), sep = ' ')"],
        capture_output=True,
        text=True,
    ).stdout.split()
    has_flag = "retrieval_qual_flag" in names
    note = "" if has_flag else ", without retrieval_qual_flag (rerun 02_run_extract_parallel.r and 03_detrend_check.r)"
    print(f"   {'ok     ' if has_flag else 'OLD    '} detrended SMAP files (03, {pass_name.upper()}), {len(files)} files{note}")
    missing += not has_flag
sys.exit(1 if missing else 0)
PYTHON
then
    :
else
    PROBLEMS+=("an input of 01, 02, or 03 is missing or out of date")
fi

echo "------------------------------------------------------------------------"
if [ "${#PROBLEMS[@]}" -eq 0 ]; then
    echo "PREFLIGHT OK"
else
    echo "PREFLIGHT FOUND ${#PROBLEMS[@]} PROBLEM(S)"
    printf '   %s\n' "${PROBLEMS[@]}"
    exit 1
fi
