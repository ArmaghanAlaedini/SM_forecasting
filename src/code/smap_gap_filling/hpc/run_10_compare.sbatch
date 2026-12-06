#!/bin/bash
# run_10_compare.sbatch
#
# 10: compares every tuned base learner on the 2024 gaps (random cell, spatial
# block, swath cuts, whole field) and writes the base-model selection.
# After changing SELECTION_HOLDOUT_MODE in 00_config.py, run this job and 11 to 16 again
# (bash src/code/smap_gap_filling/hpc/submit_workflow.sh 10 16).
#
# Submit from the project root (logs go to logs/ there; create it once with mkdir -p logs):
#     cd "$PROJECT"        (your project folder, the one that holds src/)
#     sbatch src/code/smap_gap_filling/hpc/run_10_compare.sbatch
#
#SBATCH --job-name=smap10_compare
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=64G
#SBATCH --time=03:00:00
# If your jobs on Nova need a partition or an account, remove one # from these lines and edit them.
##SBATCH --partition=nova
##SBATCH --account=YOUR_GROUP

set -eo pipefail
source "$SLURM_SUBMIT_DIR/src/code/smap_gap_filling/hpc/env_nova.sh" python

python src/code/smap_gap_filling/10_compare_validation_results.py

echo "Finished: $(date)"
