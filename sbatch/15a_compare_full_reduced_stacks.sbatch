#!/bin/bash
#SBATCH --job-name=stack_compare
#SBATCH --output=logs/hpc_pipeline/15a_stack_compare_%j.out
#SBATCH --error=logs/hpc_pipeline/15a_stack_compare_%j.err
#SBATCH --time=12:00:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --partition=nova

set -euo pipefail

export SMAP_PROJECT_ROOT=/work/estherjo/alaedini/projects/gap-filling

# Limit simultaneous sklearn fits to control memory use.
export STACK_CV_JOBS=6

# Set to 0 to skip scanning the two very large operational prediction files.
export STACK_RUN_OPERATIONAL_STRESS=1

source "${SMAP_PROJECT_ROOT}/sbatch/common.sh"
activate_python

run_python "15a_compare_full_reduced_stacks.py"
