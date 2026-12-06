#!/usr/bin/env bash
# set_aside_old_files.sh
#
# Moves the old code and the old outputs of the SMAP gap-filling workflow out of
# the working folders, so only the new numbered code (00 to 07) and the new
# numbered outputs are left there. Nothing is deleted; mv inside one file system
# is instant and needs no extra space.
#
#   old code      every file in src/code/smap_gap_filling that is not part of the
#                 new package (old numbering, 09 to 15, Visualization, R helpers, notes)
#                 -> src/code/old_code/smap_gap_filling_until_2026-10-04/
#   old outputs   everything in src/data/processed/smap_gap_filling except
#                 00_workflow_settings (rewritten by the new 00_config.py)
#                 -> src/data/processed/old_outputs/smap_gap_filling_until_2026-10-04/
#
# Each old folder gets a README_OLD_TO_NEW.md that maps the old names to the new
# numbers. Inputs outside these two folders (raw SMAP, smap_processed,
# smap_detrended, isu_stations) are never touched.
#
# Usage, from the project root (the folder that holds src/):
#     bash src/code/smap_gap_filling/hpc/set_aside_old_files.sh                shows what would move
#     bash src/code/smap_gap_filling/hpc/set_aside_old_files.sh --move         moves old code and old outputs
#     bash src/code/smap_gap_filling/hpc/set_aside_old_files.sh --code-only    moves old code only (outputs stay)

set -eo pipefail

CODE_DIR="src/code/smap_gap_filling"
DATA_DIR="src/data/processed/smap_gap_filling"
OLD_CODE_DIR="src/code/old_code/smap_gap_filling_until_2026-10-04"
OLD_OUTPUT_DIR="src/data/processed/old_outputs/smap_gap_filling_until_2026-10-04"

# The new package: everything else in CODE_DIR is old.
NEW_FILES=(
    00_config.py 01_smap_lattice.py 02_iem_pta_kriging.py 03_full_smap_iem.py
    04_validate_full_smap_iem.py 05_station_smap_relationship.py 06_feature_screening.py
    07_generate_holdout_manifests.py 08_tune_and_validate_ml_models.py 09_interpolation_validation.R
    10_compare_validation_results.py check_workflow_outputs.py gapfill_workflow_common.py
    gapfill_geostat_common.R hpc
)

if [ ! -d "$CODE_DIR" ]; then
    echo "Run this from the project root (no $CODE_DIR here)." >&2
    exit 1
fi

is_new() {
    local name="$1"
    for keep in "${NEW_FILES[@]}"; do
        [ "$name" = "$keep" ] && return 0
    done
    return 1
}

CODE_ITEMS=()
for item in "$CODE_DIR"/* "$CODE_DIR"/.[!.]*; do
    [ -e "$item" ] || continue
    name="$(basename "$item")"
    [ "$name" = "__pycache__" ] && continue
    is_new "$name" || CODE_ITEMS+=("$item")
done

MODE="${1:-}"
DATA_ITEMS=()
if [ -d "$DATA_DIR" ] && [ "$MODE" != "--code-only" ]; then
    for item in "$DATA_DIR"/* "$DATA_DIR"/.[!.]*; do
        [ -e "$item" ] || continue
        # Written by the new 00_config.py each time it is loaded, so it stays.
        [ "$(basename "$item")" = "00_workflow_settings" ] && continue
        DATA_ITEMS+=("$item")
    done
fi

# Never overwrite something that was set aside earlier.
CLASHES=()
for item in "${CODE_ITEMS[@]}"; do
    [ -e "$OLD_CODE_DIR/$(basename "$item")" ] && CLASHES+=("$OLD_CODE_DIR/$(basename "$item")")
done
for item in "${DATA_ITEMS[@]}"; do
    [ -e "$OLD_OUTPUT_DIR/$(basename "$item")" ] && CLASHES+=("$OLD_OUTPUT_DIR/$(basename "$item")")
done
if [ "${#CLASHES[@]}" -gt 0 ]; then
    echo "These already exist in the old folders, so nothing was moved:" >&2
    printf '    %s\n' "${CLASHES[@]}" >&2
    echo "Rename or remove them first, so two sets of old files are never mixed." >&2
    exit 1
fi

echo "Old code: ${#CODE_ITEMS[@]} items move to $OLD_CODE_DIR"
for item in "${CODE_ITEMS[@]}"; do
    echo "    $(basename "$item")"
done
echo
echo "Old outputs: ${#DATA_ITEMS[@]} items move to $OLD_OUTPUT_DIR"
for item in "${DATA_ITEMS[@]}"; do
    echo "    $(du -sh "$item" 2>/dev/null | cut -f1)	$(basename "$item")"
done
echo
echo "Kept in $CODE_DIR:"
for name in "${NEW_FILES[@]}"; do
    [ -e "$CODE_DIR/$name" ] && echo "    $name" || echo "    $name   (MISSING: install the new package first)"
done

if [ "$MODE" != "--move" ] && [ "$MODE" != "--code-only" ]; then
    echo
    echo "Nothing was moved. Run again with --move (code and outputs) or --code-only to move them."
    exit 0
fi

mkdir -p "$OLD_CODE_DIR"
for item in "${CODE_ITEMS[@]}"; do
    mv "$item" "$OLD_CODE_DIR/"
done
if [ "$MODE" = "--move" ]; then
    mkdir -p "$OLD_OUTPUT_DIR"
    for item in "${DATA_ITEMS[@]}"; do
        mv "$item" "$OLD_OUTPUT_DIR/"
    done
fi
rm -rf "$CODE_DIR/__pycache__"

cat > "$OLD_CODE_DIR/README_OLD_TO_NEW.md" <<'TEXT'
# Old SMAP gap-filling code (until 2026-10-04)

These scripts were replaced by the renumbered workflow in src/code/smap_gap_filling.
They are kept for reference. They read the old output folders and old settings
names, so they are not meant to run against the new 00_config.py.

| Old script | New script |
|---|---|
| 00_config.py | 00_config.py (rewritten) |
| 01_smap_lattice.py | 01_smap_lattice.py |
| 03_iem_pta_kriging.py | 02_iem_pta_kriging.py |
| 05_full_smap_iem.py | 03_full_smap_iem.py |
| 07_validate_full_smap_iem.py | 04_validate_full_smap_iem.py |
| (none) | 05_station_smap_relationship.py (new) |
| 09_feature_selection.py | 06_feature_screening.py |
| 10_generate_holdout_manifests.py | 07_generate_holdout_manifests.py |
| 10a_ML_validation.py | 08_tune_and_validate_ml_models.py (rewritten, with tuning) |
| 10b_interpolation_validation.R | 09_interpolation_validation.R (rewritten, with tuning) |
| 10c_compare_validation_results.py | 10_compare_validation_results.py (rewritten) |
| 10f_generate_stacking_meta_features.py | 11_generate_stacking_meta_features.py (to be rewritten) |
| 10g_train_stacking_meta_model.py | 12_train_stacking_meta_models.py (to be rewritten) |
| 10d_selected_methods_test.py | 13_selected_methods_test.py (to be rewritten) |
| 10e_selected_interpolation_test.R | 14_selected_interpolation_test.R (to be rewritten) |
| 10h_evaluate_stacking_test.py | 15_evaluate_stacking_test.py (to be rewritten) |
| 10i_test_statistical_analysis.py | 16_test_statistical_analysis.py (to be rewritten) |
| 11a_generate_ml_gapfill_predictions.py | 17_generate_ml_gapfill_predictions.py (to be rewritten) |
| 11b_generate_interpolation_gapfill_predictions.R | 18_generate_interpolation_gapfill_predictions.R (to be rewritten) |
| 11c_stack_and_finalize_gapfills.py | 19_stack_and_finalize_gapfills.py (to be rewritten) |
| 13_audit_smap_iem_prediction_ranges.py | 20_audit_prediction_ranges.py (to be rewritten) |
| 14_diagnose_operational_extremes.py | 21_diagnose_operational_extremes.py (to be rewritten) |
| gapfill_geostat_common.R | gapfill_geostat_common.R (rewritten, with tunable settings) |
| 11_gapfilling_setting.py | settings moved into 00_config.py |
| 15a_compare_full_reduced_stacks.py | part of 12_train_stacking_meta_models.py (to be rewritten) |
| Visualization/ | figures move into the script they belong to, or are renumbered with it |
TEXT

if [ -d "$OLD_OUTPUT_DIR" ]; then
cat > "$OLD_OUTPUT_DIR/README_OLD_TO_NEW.md" <<'TEXT'
# Old SMAP gap-filling outputs (until 2026-10-04)

Outputs of the old code, set aside before the renumbered workflow was run. The
new outputs are in src/data/processed/smap_gap_filling, one folder per script,
named with the script number.

| Old folder | New folder |
|---|---|
| support/smap_lattice | 01_smap_lattice |
| iem_point_to_area | 02_iem_point_to_area |
| 03_full_smap_iem_data | 03_full_smap_iem_data |
| (validation report of the old 07) | 04_full_smap_iem_validation |
| (none) | 05_station_smap_relationship |
| 04_feature_screening | 06_feature_screening |
| 05_gapfill_model_validation/holdouts and 06_selected_methods_test/holdouts | 07_holdout_manifests |
| 05_gapfill_model_validation/ml | 08_ml_tuning_and_validation |
| 05_gapfill_model_validation/interpolation | 09_interpolation_validation |
| 05_gapfill_model_validation/comparison | 10_validation_comparison |
| 05_gapfill_model_validation/stacking | 11_stacking_meta_features and 12_stacking_meta_models |
| 06_selected_methods_test/ml | 13_ml_test |
| 06_selected_methods_test/interpolation | 14_interpolation_test |
| 06_selected_methods_test/stacking | 15_stacking_test and 16_test_statistical_analysis |
| 07_gapfill_predictions | 17_ml_gapfill_predictions and 18_interpolation_gapfill_predictions |
| 08_gapfilled_final | 19_gapfilled_final |

support, iem_point_to_area, 03_full_smap_iem_data, and 04_feature_screening are
remade by the new 01 to 06. Once the new run is checked, they can be removed with
    bash src/code/smap_gap_filling/hpc/remove_old_preprocessing_outputs.sh
The old gap-filling results (05_gapfill_model_validation onward) stay here.
TEXT
fi

echo
echo "Moved ${#CODE_ITEMS[@]} code items into $OLD_CODE_DIR"
[ "$MODE" = "--move" ] && echo "Moved ${#DATA_ITEMS[@]} output items into $OLD_OUTPUT_DIR"
echo "README_OLD_TO_NEW.md in the old folder(s) maps the old names to the new numbers."
