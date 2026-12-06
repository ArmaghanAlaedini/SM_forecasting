#!/bin/bash
# run_12_meta_tuning.sbatch
#
# 12 stage 1: one array task per meta-model family, 0 = ridge, 1 = lasso,
# 2 = elastic_net, 3 = hist_gbdt, 4 = random_forest. Each task tunes the full
# and the reduced stack of its family with grouped 5-fold cross-validation on the
# 2024 table, makes the out-of-fold predictions, and fits the final models.
# A task that runs out of time can simply be resubmitted: scored combinations are
# kept. One task again, for example the random forest:
#     sbatch --array=4 src/code/smap_gap_filling/hpc/run_12_meta_tuning.sbatch
#
# Submit from the project root (logs go to logs/ there; create it once with mkdir -p logs):
#     cd "$PROJECT"        (your project folder, the one that holds src/)
#     sbatch src/code/smap_gap_filling/hpc/run_12_meta_tuning.sbatch
#
#SBATCH --job-name=smap12_tune
#SBATCH --array=0-4
#SBATCH --output=logs/%x_%A_%a.out
#SBATCH --error=logs/%x_%A_%a.err
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=48G
#SBATCH --time=24:00:00
# If your jobs on Nova need a partition or an account, remove one # from these lines and edit them.
##SBATCH --partition=nova
##SBATCH --account=YOUR_GROUP

set -eo pipefail
source "$SLURM_SUBMIT_DIR/src/code/smap_gap_filling/hpc/env_nova.sh" python

python src/code/smap_gap_filling/12_train_stacking_meta_models.py --stage tune --task-index "$SLURM_ARRAY_TASK_ID"

echo "Finished: $(date)"
