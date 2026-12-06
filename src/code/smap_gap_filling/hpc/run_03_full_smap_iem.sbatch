#!/bin/bash
# run_03_full_smap_iem.sbatch
#
# 03: daily complete SMAP + IEM tables, one year per array task.
# Reads the detrended SMAP RDS files (src/code/smap/03_detrend_check.r) through
# Rscript from the smap_r environment, and the IEM tables of 02.
#
# Submit from the project root (logs go to logs/ there; create it once with mkdir -p logs):
#     cd "$PROJECT"        (your project folder, the one that holds src/)
#     sbatch src/code/smap_gap_filling/hpc/run_03_full_smap_iem.sbatch
#
# One array task per year: 0=2020, 1=2021, 2=2022, 3=2023, 4=2024, 5=2025.
# To run only some years, choose the tasks when submitting, for example 2020 and 2022:
#     sbatch --array=0,2 src/code/smap_gap_filling/hpc/run_03_full_smap_iem.sbatch
#
#SBATCH --job-name=smap03_full
#SBATCH --output=logs/%x_%A_%a.out
#SBATCH --error=logs/%x_%A_%a.err
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=16G
#SBATCH --time=08:00:00
#SBATCH --array=0-5
# If your jobs on Nova need a partition or an account, remove one # from these lines and edit them.
##SBATCH --partition=nova
##SBATCH --account=YOUR_GROUP

set -eo pipefail
source "$SLURM_SUBMIT_DIR/src/code/smap_gap_filling/hpc/env_nova.sh" python

# The year of this array task.
YEARS=(2020 2021 2022 2023 2024 2025)
YEAR="${YEARS[$SLURM_ARRAY_TASK_ID]}"
echo "Year:       $YEAR"

python src/code/smap_gap_filling/03_full_smap_iem.py --years "$YEAR"

echo "Finished: $(date)"
