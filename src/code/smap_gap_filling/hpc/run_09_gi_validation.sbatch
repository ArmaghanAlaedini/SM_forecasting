#!/bin/bash
# run_09_gi_validation.sbatch
#
# 09 stage 3: the GI learners predict the 2024 gaps with the tuned settings,
# one array task per pass: 0 = AM, 1 = PM.
#
# Submit from the project root (logs go to logs/ there; create it once with mkdir -p logs):
#     cd "$PROJECT"        (your project folder, the one that holds src/)
#     sbatch src/code/smap_gap_filling/hpc/run_09_gi_validation.sbatch
#
#SBATCH --job-name=smap09_validate
#SBATCH --array=0-1
#SBATCH --output=logs/%x_%A_%a.out
#SBATCH --error=logs/%x_%A_%a.err
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=12:00:00
# If your jobs on Nova need a partition or an account, remove one # from these lines and edit them.
##SBATCH --partition=nova
##SBATCH --account=YOUR_GROUP

set -eo pipefail
source "$SLURM_SUBMIT_DIR/src/code/smap_gap_filling/hpc/env_nova.sh" r

# Refresh the settings table that R reads, with the Python of smap_pta.
"$MAMBA_ROOT/envs/smap_pta/bin/python" src/code/smap_gap_filling/00_config.py > /dev/null

Rscript src/code/smap_gap_filling/09_interpolation_validation.R --stage validate --task-index "$SLURM_ARRAY_TASK_ID"

echo "Finished: $(date)"
