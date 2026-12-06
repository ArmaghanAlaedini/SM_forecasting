#!/bin/bash
# run_11_meta_features.sbatch
#
# 11: builds the aligned 2024 table of base predictions (the targets of
# SELECTION_HOLDOUT_MODE with the GI and selected ML predictions and the context
# predictors) that the meta-models learn from.
#
# Submit from the project root (logs go to logs/ there; create it once with mkdir -p logs):
#     cd "$PROJECT"        (your project folder, the one that holds src/)
#     sbatch src/code/smap_gap_filling/hpc/run_11_meta_features.sbatch
#
#SBATCH --job-name=smap11_meta_features
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=01:00:00
# If your jobs on Nova need a partition or an account, remove one # from these lines and edit them.
##SBATCH --partition=nova
##SBATCH --account=YOUR_GROUP

set -eo pipefail
source "$SLURM_SUBMIT_DIR/src/code/smap_gap_filling/hpc/env_nova.sh" python

python src/code/smap_gap_filling/11_generate_stacking_meta_features.py

echo "Finished: $(date)"
