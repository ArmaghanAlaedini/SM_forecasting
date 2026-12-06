#!/bin/bash
# run_08_ml_prepare.sbatch
#
# 08 stage 1: reads the 2020-2023 complete tables once and writes the training
# sample (MAX_ML_TRAIN_ROWS observed pixels), and the predictors of every 2024
# target pixel of 07. Every tuning task reads these two files.
#
# Submit from the project root (logs go to logs/ there; create it once with mkdir -p logs):
#     cd "$PROJECT"        (your project folder, the one that holds src/)
#     sbatch src/code/smap_gap_filling/hpc/run_08_ml_prepare.sbatch
#
#SBATCH --job-name=smap08_prepare
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=03:00:00
# If your jobs on Nova need a partition or an account, remove one # from these lines and edit them.
##SBATCH --partition=nova
##SBATCH --account=YOUR_GROUP

set -eo pipefail
source "$SLURM_SUBMIT_DIR/src/code/smap_gap_filling/hpc/env_nova.sh" python

python src/code/smap_gap_filling/08_tune_and_validate_ml_models.py --stage prepare

echo "Finished: $(date)"
