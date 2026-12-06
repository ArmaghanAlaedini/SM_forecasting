#!/bin/bash
# run_09_gi_select.sbatch
#
# 09 stage 2: pools the tuning results and chooses the GI hyperparameters for
# every learner and design.
#
# Submit from the project root (logs go to logs/ there; create it once with mkdir -p logs):
#     cd "$PROJECT"        (your project folder, the one that holds src/)
#     sbatch src/code/smap_gap_filling/hpc/run_09_gi_select.sbatch
#
#SBATCH --job-name=smap09_select
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=8G
#SBATCH --time=01:00:00
# If your jobs on Nova need a partition or an account, remove one # from these lines and edit them.
##SBATCH --partition=nova
##SBATCH --account=YOUR_GROUP

set -eo pipefail
source "$SLURM_SUBMIT_DIR/src/code/smap_gap_filling/hpc/env_nova.sh" r

# Refresh the settings table that R reads, with the Python of smap_pta.
"$MAMBA_ROOT/envs/smap_pta/bin/python" src/code/smap_gap_filling/00_config.py > /dev/null

Rscript src/code/smap_gap_filling/09_interpolation_validation.R --stage select

echo "Finished: $(date)"
