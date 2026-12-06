#!/bin/bash
# run_15_stacking_test.sbatch
#
# 15: applies the meta-models fitted on 2024 to the 2025 gaps of every design and
# compares the stacks with every base learner (the independent test).
#
# Submit from the project root (logs go to logs/ there; create it once with mkdir -p logs):
#     cd "$PROJECT"        (your project folder, the one that holds src/)
#     sbatch src/code/smap_gap_filling/hpc/run_15_stacking_test.sbatch
#
#SBATCH --job-name=smap15_stack_test
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=04:00:00
# If your jobs on Nova need a partition or an account, remove one # from these lines and edit them.
##SBATCH --partition=nova
##SBATCH --account=YOUR_GROUP

set -eo pipefail
source "$SLURM_SUBMIT_DIR/src/code/smap_gap_filling/hpc/env_nova.sh" python

python src/code/smap_gap_filling/15_evaluate_stacking_test.py

echo "Finished: $(date)"
