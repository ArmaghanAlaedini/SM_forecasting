#!/bin/bash
# run_09_gi_tuning.sbatch
#
# 09 stage 1: GI hyperparameter tuning, one array task per year and pass of the
# 2020-2023 tuning sample: 0 = 2020 AM, 1 = 2020 PM, ..., 7 = 2023 PM.
# Each task tunes every GI design and writes one file per design; designs that
# are already done (or whose results the earlier version wrote for the same
# fields) are skipped, so a task that ran out of time can simply be resubmitted.
#
# Submit from the project root (logs go to logs/ there; create it once with mkdir -p logs):
#     cd "$PROJECT"        (your project folder, the one that holds src/)
#     sbatch src/code/smap_gap_filling/hpc/run_09_gi_tuning.sbatch
#
#SBATCH --job-name=smap09_tune
#SBATCH --array=0-7
#SBATCH --output=logs/%x_%A_%a.out
#SBATCH --error=logs/%x_%A_%a.err
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=24:00:00
# If your jobs on Nova need a partition or an account, remove one # from these lines and edit them.
##SBATCH --partition=nova
##SBATCH --account=YOUR_GROUP

set -eo pipefail
source "$SLURM_SUBMIT_DIR/src/code/smap_gap_filling/hpc/env_nova.sh" r

# Refresh the settings table that R reads, with the Python of smap_pta.
"$MAMBA_ROOT/envs/smap_pta/bin/python" src/code/smap_gap_filling/00_config.py > /dev/null

Rscript src/code/smap_gap_filling/09_interpolation_validation.R --stage tune --task-index "$SLURM_ARRAY_TASK_ID"

echo "Finished: $(date)"
