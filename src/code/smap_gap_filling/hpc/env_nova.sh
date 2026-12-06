#!/usr/bin/env bash
# env_nova.sh
#
# Shared setup for every Slurm job of the SMAP gap-filling workflow on Nova.
# Each sbatch file in this folder sources it as its first step:
#
#     source "$SLURM_SUBMIT_DIR/src/code/smap_gap_filling/hpc/env_nova.sh" python
#     source "$SLURM_SUBMIT_DIR/src/code/smap_gap_filling/hpc/env_nova.sh" r
#
# What it does
#   1. Finds the project root by itself: the folder that holds
#      src/code/smap_gap_filling/hpc/env_nova.sh. Nothing needs editing when the
#      project lives somewhere else.
#   2. Activates the micromamba environment: smap_pta for Python steps, smap_r
#      for R steps. The micromamba folder is the first of these that holds
#      envs/smap_pta: $MAMBA_ROOT (if you set it), ~/micromamba,
#      /work/estherjo/alaedini/micromamba.
#   3. For Python steps, also makes Rscript from smap_r available (placed after
#      smap_pta on the PATH, so python still comes from smap_pta). Scripts 03 and
#      04 need it to read the detrended RDS files. For every step, R is kept on
#      the packages of smap_r: the project folder also holds an renv setup from
#      earlier work (.Rprofile and renv.lock), and R started in that folder would
#      otherwise switch to the renv library, where gstat and data.table are not
#      installed.
#   4. Limits the numerical libraries to the CPU cores Slurm gave the job.
#   5. Moves to the project root, so every path inside the scripts works.

ENVIRONMENT_KIND="${1:-python}"

# 1. Project root: four folders above this file (hpc -> smap_gap_filling -> code -> src -> root).
HPC_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "$HPC_DIR/../../../.." && pwd)"
export SMAP_PROJECT_ROOT="$PROJECT_ROOT"

# 2. micromamba
if [ -z "${MAMBA_ROOT:-}" ]; then
    for candidate in "$HOME/micromamba" "/work/estherjo/alaedini/micromamba"; do
        if [ -d "$candidate/envs/smap_pta" ]; then
            MAMBA_ROOT="$candidate"
            break
        fi
    done
fi
if [ -z "${MAMBA_ROOT:-}" ]; then
    echo "No micromamba folder with envs/smap_pta was found. Set it before submitting, for example" >&2
    echo "    export MAMBA_ROOT=\$HOME/micromamba" >&2
    return 1 2>/dev/null || exit 1
fi

module purge 2>/dev/null || true
module load micromamba 2>/dev/null || true
if ! command -v micromamba >/dev/null 2>&1; then
    for binary in "$MAMBA_ROOT/bin/micromamba" "$HOME/.local/bin/micromamba" "$HOME/bin/micromamba"; do
        if [ -x "$binary" ]; then
            export PATH="$(dirname "$binary"):$PATH"
            break
        fi
    done
fi
export MAMBA_ROOT_PREFIX="$MAMBA_ROOT"
eval "$(micromamba shell hook --shell=bash)"

if [ "$ENVIRONMENT_KIND" = "r" ]; then
    micromamba activate smap_r
else
    micromamba activate smap_pta
    export PATH="$PATH:$MAMBA_ROOT/envs/smap_r/bin"
fi

# 3. R uses the packages of smap_r, not the renv library of the project folder.
export RENV_CONFIG_AUTOLOADER_ENABLED=FALSE
export RENV_ACTIVATE_PROJECT=FALSE

# 4. Numerical libraries use only the cores of this job.
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-1}"
export OPENBLAS_NUM_THREADS="${SLURM_CPUS_PER_TASK:-1}"
export MKL_NUM_THREADS="${SLURM_CPUS_PER_TASK:-1}"

# Print progress to the log immediately instead of in large blocks.
export PYTHONUNBUFFERED=1

# 5. Work from the project root.
cd "$PROJECT_ROOT"

echo "Job:        ${SLURM_JOB_NAME:-interactive} (${SLURM_JOB_ID:-no id}) array task ${SLURM_ARRAY_TASK_ID:-none}"
echo "Node:       $(hostname)"
echo "Cores:      ${SLURM_CPUS_PER_TASK:-1}"
echo "Folder:     $(pwd)"
echo "micromamba: $MAMBA_ROOT"
echo "Python:     $(command -v python || echo 'not found')"
echo "Rscript:    $(command -v Rscript || echo 'not found')"
echo "Started:    $(date)"
echo "------------------------------------------------------------------------"
