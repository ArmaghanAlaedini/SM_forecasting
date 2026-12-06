#!/bin/bash
# run_13_ml_test.sbatch
#
# 13: fits the selected ML models on 2020-2023 (stored for production) and
# predicts every 2025 artificial gap. It needs only 08 and 10, so it runs side by
# side with 11, 12, and 14.
#
# Submit from the project root (logs go to logs/ there; create it once with mkdir -p logs):
#     cd "$PROJECT"        (your project folder, the one that holds src/)
#     sbatch src/code/smap_gap_filling/hpc/run_13_ml_test.sbatch
#
#SBATCH --job-name=smap13_ml_test
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --time=12:00:00
# If your jobs on Nova need a partition or an account, remove one # from these lines and edit them.
##SBATCH --partition=nova
##SBATCH --account=YOUR_GROUP

set -eo pipefail
source "$SLURM_SUBMIT_DIR/src/code/smap_gap_filling/hpc/env_nova.sh" python

python src/code/smap_gap_filling/13_test_selected_ml_models.py

echo "Finished: $(date)"
