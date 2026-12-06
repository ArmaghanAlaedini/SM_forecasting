#!/bin/bash
# run_check_workflow_outputs.sbatch
#
# Summary and checks of the outputs of 00 to 07, written to
# src/data/processed/smap_gap_filling/output_checks/workflow_output_check_report.txt
# and printed at the end of the log.
#
# Submit from the project root (logs go to logs/ there; create it once with mkdir -p logs):
#     cd "$PROJECT"        (your project folder, the one that holds src/)
#     sbatch src/code/smap_gap_filling/hpc/run_check_workflow_outputs.sbatch
# To also compare with the archived outputs of the earlier run, give that folder:
#     sbatch src/code/smap_gap_filling/hpc/run_check_workflow_outputs.sbatch src/data/processed/old_outputs/smap_gap_filling_until_2026-10-04
#
#SBATCH --job-name=smap_check_outputs
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=16G
#SBATCH --time=03:00:00
# If your jobs on Nova need a partition or an account, remove one # from these lines and edit them.
##SBATCH --partition=nova
##SBATCH --account=YOUR_GROUP

set -eo pipefail
PREVIOUS_DIR="${1:-}"
source "$SLURM_SUBMIT_DIR/src/code/smap_gap_filling/hpc/env_nova.sh" python

if [ -n "$PREVIOUS_DIR" ]; then
    python src/code/smap_gap_filling/check_workflow_outputs.py --previous-dir "$PREVIOUS_DIR"
else
    python src/code/smap_gap_filling/check_workflow_outputs.py
fi

echo "Finished: $(date)"
