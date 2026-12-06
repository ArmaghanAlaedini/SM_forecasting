#!/bin/bash
# run_08_ml_tuning.sbatch
#
# 08 stage 2: one array task per (model, predictor group), 20 in all:
# task = model position * 4 + group position, models random_forest, extra_trees,
# hist_gbdt, xgboost, ffnn_mlp and groups selected_iem_pta,
# selected_iem_spatiotemporal, all_iem_pta, all_iem_spatiotemporal.
# Each task cross-validates every combination (leave one year out), refits the
# best and the reference settings, and predicts the 2024 gaps.
# A task that runs out of time can simply be resubmitted: finished combinations
# are kept and skipped, and the refit is skipped when the stored 2024
# predictions already cover the current targets. One task again, for example task 13:
#     sbatch --array=13 src/code/smap_gap_filling/hpc/run_08_ml_tuning.sbatch
#
# Submit from the project root (logs go to logs/ there; create it once with mkdir -p logs):
#     cd "$PROJECT"        (your project folder, the one that holds src/)
#     sbatch src/code/smap_gap_filling/hpc/run_08_ml_tuning.sbatch
#
#SBATCH --job-name=smap08_tune
#SBATCH --array=0-19
#SBATCH --output=logs/%x_%A_%a.out
#SBATCH --error=logs/%x_%A_%a.err
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=48:00:00
# If your jobs on Nova need a partition or an account, remove one # from these lines and edit them.
##SBATCH --partition=nova
##SBATCH --account=YOUR_GROUP

set -eo pipefail
source "$SLURM_SUBMIT_DIR/src/code/smap_gap_filling/hpc/env_nova.sh" python

python src/code/smap_gap_filling/08_tune_and_validate_ml_models.py --stage tune --task-index "$SLURM_ARRAY_TASK_ID"

echo "Finished: $(date)"
