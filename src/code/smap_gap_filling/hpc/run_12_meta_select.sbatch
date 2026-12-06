#!/bin/bash
# run_12_meta_select.sbatch
#
# 12 stage 2: compares every family under the full, reduced, and gated
# frameworks on the 2024 out-of-fold predictions, chooses the family, and writes
# stacking_selection.json, the figure, and the report.
#
# Submit from the project root (logs go to logs/ there; create it once with mkdir -p logs):
#     cd "$PROJECT"        (your project folder, the one that holds src/)
#     sbatch src/code/smap_gap_filling/hpc/run_12_meta_select.sbatch
#
#SBATCH --job-name=smap12_select
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=02:00:00
# If your jobs on Nova need a partition or an account, remove one # from these lines and edit them.
##SBATCH --partition=nova
##SBATCH --account=YOUR_GROUP

set -eo pipefail
source "$SLURM_SUBMIT_DIR/src/code/smap_gap_filling/hpc/env_nova.sh" python

python src/code/smap_gap_filling/12_train_stacking_meta_models.py --stage select

echo "Finished: $(date)"
