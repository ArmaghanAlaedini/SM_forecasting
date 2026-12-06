#!/usr/bin/env bash
# submit_workflow.sh
#
# Submit a range of workflow steps as Slurm jobs that wait for each other (a step
# starts only after the step it needs finished without an error), followed by
# the output check.
#
#     01 lattice -> 02 kriging (one task per year) -> 03 complete tables (one task per year)
#        -> 04 validation -> 05, 06, and 07 (side by side)
#        -> 08 ML: prepare -> tuning (20 tasks) -> summary
#        -> 09 GI: tuning (8 tasks) -> select -> validation (2 tasks)     (08 and 09 side by side)
#        -> 10 comparison and selection
#        -> 11 meta-features -> 12 meta-models: tuning (5 tasks) -> select
#           13 ML test and 14 GI test (2 tasks)      (side by side with 11 and 12)
#        -> 15 stacking test -> 16 statistics
#        -> output check
#
# Usage, from the project root on Nova:
#     bash src/code/smap_gap_filling/hpc/submit_workflow.sh FIRST [LAST] [YEARS...]
#
#     bash src/code/smap_gap_filling/hpc/submit_workflow.sh 01
#         01 to 07 (the preprocessing and the holdouts), then the check
#     bash src/code/smap_gap_filling/hpc/submit_workflow.sh 01 04
#         01 to 04 only (the preprocessing), then the check
#     bash src/code/smap_gap_filling/hpc/submit_workflow.sh 07 10
#         07, then the base models 08 and 09, then 10, then the check
#     bash src/code/smap_gap_filling/hpc/submit_workflow.sh 08
#         08, 09, and 10 (the holdouts of 07 already exist), then the check
#     bash src/code/smap_gap_filling/hpc/submit_workflow.sh 09 09
#         09 only
#     bash src/code/smap_gap_filling/hpc/submit_workflow.sh 10
#         10 only
#     bash src/code/smap_gap_filling/hpc/submit_workflow.sh 11
#         11 to 16: the stacks and the 2025 test (08 to 10 already ran)
#     bash src/code/smap_gap_filling/hpc/submit_workflow.sh 10 16
#         after changing SELECTION_HOLDOUT_MODE: the selection, the stacks, and the test
#     bash src/code/smap_gap_filling/hpc/submit_workflow.sh 15 16
#         15 and 16 only
#     bash src/code/smap_gap_filling/hpc/submit_workflow.sh 02 07 2024 2025
#         02 and 03 for 2024 and 2025 only, then 04 to 07
#
# FIRST and LAST are step numbers written with two digits. LAST defaults to 07
# when FIRST is 07 or earlier, to 10 when FIRST is 08 to 10, and to 16 otherwise.
# 05, 06, and 07 all start once 04 is done, and 11, 13, and 14 all start once 10
# is done, so each runs when its number is in the range. YEARS (four digits)
# limit 02 and 03; without them every year 2020-2025 is processed.
#
# The output check runs when the last jobs have ended, even if one failed, so its
# report shows what is missing. If the folder src/data/processed/old_outputs/smap_gap_filling_until_2026-10-04
# exists, the check also compares the new outputs of 01 to 07 with it.

set -eo pipefail

FIRST_STEP="${1:?Give the first step: 01 to 16}"
shift
LAST_STEP=""
if [ -n "${1:-}" ] && [ "${#1}" -le 2 ]; then
    LAST_STEP="$1"
    shift
fi
REQUESTED_YEARS=("$@")
HPC_DIR="src/code/smap_gap_filling/hpc"
PREVIOUS_DIR="src/data/processed/old_outputs/smap_gap_filling_until_2026-10-04"
FIRST_YEAR=2020

if [ ! -d "src/code/smap_gap_filling" ]; then
    echo "Run this from the project root (the folder that contains src/)." >&2
    exit 1
fi
mkdir -p logs

FIRST=$((10#$FIRST_STEP))
if [ -z "$LAST_STEP" ]; then
    if [ "$FIRST" -le 7 ]; then LAST=7; elif [ "$FIRST" -le 10 ]; then LAST=10; else LAST=16; fi
else
    LAST=$((10#$LAST_STEP))
fi
if [ "$FIRST" -lt 1 ] || [ "$FIRST" -gt 16 ] || [ "$LAST" -lt "$FIRST" ] || [ "$LAST" -gt 16 ]; then
    echo "Steps must satisfy 01 <= FIRST <= LAST <= 16." >&2
    exit 1
fi

# Array task numbers of the requested years (task 0 is 2020).
if [ "${#REQUESTED_YEARS[@]}" -eq 0 ]; then
    ARRAY_TASKS="0-5"
else
    ARRAY_TASKS=$(for year in "${REQUESTED_YEARS[@]}"; do echo $((year - FIRST_YEAR)); done | paste -sd, -)
fi

submit() {
    # $1: sbatch file; $2: dependency option (may be empty); $3: extra options (may be empty); $4: argument of the script (may be empty)
    local job_id
    job_id=$(sbatch --parsable $2 $3 "$HPC_DIR/$1" $4)
    job_id="${job_id%%;*}"
    echo "Submitted $1 as job $job_id ${2:+($2)}" >&2
    echo "$job_id"
}

in_range() { [ "$FIRST" -le "$1" ] && [ "$LAST" -ge "$1" ]; }

DEPENDENCY=""
JOB=""
LAST_JOBS=()

# --- 01 to 07 ---------------------------------------------------------------
if in_range 1; then
    JOB=$(submit run_01_smap_lattice.sbatch "" "" "")
    DEPENDENCY="--dependency=afterok:$JOB"
fi
if in_range 2; then
    JOB=$(submit run_02_iem_pta_kriging.sbatch "$DEPENDENCY" "--array=$ARRAY_TASKS" "")
    DEPENDENCY="--dependency=afterok:$JOB"
fi
if in_range 3; then
    JOB=$(submit run_03_full_smap_iem.sbatch "$DEPENDENCY" "--array=$ARRAY_TASKS" "")
    DEPENDENCY="--dependency=afterok:$JOB"
fi
if in_range 4; then
    JOB=$(submit run_04_validate_full_smap_iem.sbatch "$DEPENDENCY" "" "")
    DEPENDENCY="--dependency=afterok:$JOB"
fi
HOLDOUT_DEPENDENCY=""
if in_range 5; then
    LAST_JOBS+=("$(submit run_05_station_smap_relationship.sbatch "$DEPENDENCY" "" "")")
fi
if in_range 6; then
    LAST_JOBS+=("$(submit run_06_feature_screening.sbatch "$DEPENDENCY" "" "")")
fi
if in_range 7; then
    HOLDOUT_JOB=$(submit run_07_generate_holdout_manifests.sbatch "$DEPENDENCY" "" "")
    LAST_JOBS+=("$HOLDOUT_JOB")
    HOLDOUT_DEPENDENCY="--dependency=afterok:$HOLDOUT_JOB"
fi
# When the range ends before 05, the check waits for the last step of 01 to 04.
if [ "${#LAST_JOBS[@]}" -eq 0 ] && [ -n "$JOB" ] && [ "$LAST" -le 4 ]; then
    LAST_JOBS=("$JOB")
fi

# --- 08 and 09 side by side, then 10 ------------------------------------------
BASE_JOBS=()
if in_range 8; then
    JOB=$(submit run_08_ml_prepare.sbatch "$HOLDOUT_DEPENDENCY" "" "")
    JOB=$(submit run_08_ml_tuning.sbatch "--dependency=afterok:$JOB" "" "")
    JOB=$(submit run_08_ml_summary.sbatch "--dependency=afterok:$JOB" "" "")
    BASE_JOBS+=("$JOB")
fi
if in_range 9; then
    JOB=$(submit run_09_gi_tuning.sbatch "$HOLDOUT_DEPENDENCY" "" "")
    JOB=$(submit run_09_gi_select.sbatch "--dependency=afterok:$JOB" "" "")
    JOB=$(submit run_09_gi_validation.sbatch "--dependency=afterok:$JOB" "" "")
    BASE_JOBS+=("$JOB")
fi
if [ "${#BASE_JOBS[@]}" -gt 0 ]; then
    LAST_JOBS=("${BASE_JOBS[@]}")
fi
SELECTION_DEPENDENCY=""
if [ "${#BASE_JOBS[@]}" -gt 0 ]; then
    SELECTION_DEPENDENCY="--dependency=afterok:$(IFS=:; echo "${BASE_JOBS[*]}")"
fi
if in_range 10; then
    JOB=$(submit run_10_compare.sbatch "$SELECTION_DEPENDENCY" "" "")
    LAST_JOBS=("$JOB")
    SELECTION_DEPENDENCY="--dependency=afterok:$JOB"
fi

# --- 11 and 12 (stacks) side by side with 13 and 14 (2025 base learners), then 15 and 16
TEST_INPUT_JOBS=()
if in_range 11; then
    JOB=$(submit run_11_meta_features.sbatch "$SELECTION_DEPENDENCY" "" "")
    LAST_JOBS=("$JOB")
    META_DEPENDENCY="--dependency=afterok:$JOB"
else
    META_DEPENDENCY="$SELECTION_DEPENDENCY"
fi
if in_range 12; then
    JOB=$(submit run_12_meta_tuning.sbatch "$META_DEPENDENCY" "" "")
    JOB=$(submit run_12_meta_select.sbatch "--dependency=afterok:$JOB" "" "")
    TEST_INPUT_JOBS+=("$JOB")
fi
if in_range 13; then
    TEST_INPUT_JOBS+=("$(submit run_13_ml_test.sbatch "$SELECTION_DEPENDENCY" "" "")")
fi
if in_range 14; then
    TEST_INPUT_JOBS+=("$(submit run_14_gi_test.sbatch "$SELECTION_DEPENDENCY" "" "")")
fi
if [ "${#TEST_INPUT_JOBS[@]}" -gt 0 ]; then
    LAST_JOBS=("${TEST_INPUT_JOBS[@]}")
fi
if in_range 15; then
    STACK_TEST_DEPENDENCY=""
    if [ "${#TEST_INPUT_JOBS[@]}" -gt 0 ]; then
        STACK_TEST_DEPENDENCY="--dependency=afterok:$(IFS=:; echo "${TEST_INPUT_JOBS[*]}")"
    fi
    JOB=$(submit run_15_stacking_test.sbatch "$STACK_TEST_DEPENDENCY" "" "")
    LAST_JOBS=("$JOB")
fi
if in_range 16; then
    STATISTICS_DEPENDENCY=""
    if in_range 15; then
        STATISTICS_DEPENDENCY="--dependency=afterok:$JOB"
    fi
    LAST_JOBS=("$(submit run_16_statistics.sbatch "$STATISTICS_DEPENDENCY" "" "")")
fi

# --- output check ---------------------------------------------------------------
CHECK_ARGUMENT=""
if [ -d "$PREVIOUS_DIR" ] && [ "$FIRST" -le 7 ]; then
    CHECK_ARGUMENT="$PREVIOUS_DIR"
fi
CHECK_DEPENDENCY="--dependency=afterany:$(IFS=:; echo "${LAST_JOBS[*]}")"
submit run_check_workflow_outputs.sbatch "$CHECK_DEPENDENCY" "" "$CHECK_ARGUMENT" > /dev/null

echo "Follow the jobs with: squeue -u \$USER" >&2
