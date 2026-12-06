#!/bin/bash
# run_08_ml_summary.sbatch
#
# 08 stage 3: merges the 20 tuning tasks, computes the 2024 metrics, draws the
# figures, and writes the report.
#
# Submit from the project root (logs go to logs/ there; create it once with mkdir -p logs):
#     cd "$PROJECT"        (your project folder, the one that holds src/)
#     sbatch src/code/smap_gap_filling/hpc/run_08_ml_summary.sbatch
#
#SBATCH --job-name=smap08_summary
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

python src/code/smap_gap_filling/08_tune_and_validate_ml_models.py --stage summarize

echo "Finished: $(date)"
