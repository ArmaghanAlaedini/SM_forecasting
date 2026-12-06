#!/bin/bash
# run_07_generate_holdout_manifests.sbatch
#
# 07: shared artificial gaps of 2024 (validation) and 2025 (test): random cell,
# spatial block, swath cuts of 2, 5, 10, and 20 pixels, and whole field, plus the
# 2020-2023 GI tuning sample. Reads every complete table once (a few minutes).
#
# Submit from the project root (logs go to logs/ there; create it once with mkdir -p logs):
#     cd "$PROJECT"        (your project folder, the one that holds src/)
#     sbatch src/code/smap_gap_filling/hpc/run_07_generate_holdout_manifests.sbatch
#
#SBATCH --job-name=smap07_holdouts
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=24G
#SBATCH --time=04:00:00
# If your jobs on Nova need a partition or an account, remove one # from these lines and edit them.
##SBATCH --partition=nova
##SBATCH --account=YOUR_GROUP

set -eo pipefail
source "$SLURM_SUBMIT_DIR/src/code/smap_gap_filling/hpc/env_nova.sh" python

python src/code/smap_gap_filling/07_generate_holdout_manifests.py

echo "Finished: $(date)"
