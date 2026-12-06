#!/usr/bin/env bash
# remove_old_preprocessing_outputs.sh
#
# After the new run of 01 to 07 has been checked, deletes the old preprocessing
# outputs that the new scripts remade, to free space. The old gap-filling results
# (05_gapfill_model_validation onward) are kept.
#
#   deleted from src/data/processed/old_outputs/smap_gap_filling_until_2026-10-04/
#       support                 old lattice          (new: 01_smap_lattice)
#       iem_point_to_area       old kriged IEM       (new: 02_iem_point_to_area)
#       03_full_smap_iem_data   old complete tables  (new: 03_full_smap_iem_data)
#       04_feature_screening    old screening        (new: 06_feature_screening)
#
# Usage, from the project root:
#     bash src/code/smap_gap_filling/hpc/remove_old_preprocessing_outputs.sh            shows what would be deleted
#     bash src/code/smap_gap_filling/hpc/remove_old_preprocessing_outputs.sh --delete   deletes it

set -eo pipefail

OLD_OUTPUT_DIR="src/data/processed/old_outputs/smap_gap_filling_until_2026-10-04"
NEW_DIR="src/data/processed/smap_gap_filling"
OLD_NAMES=(support iem_point_to_area 03_full_smap_iem_data 04_feature_screening)
NEW_NAMES=(01_smap_lattice 02_iem_point_to_area 03_full_smap_iem_data 06_feature_screening)

if [ ! -d "$OLD_OUTPUT_DIR" ]; then
    echo "No $OLD_OUTPUT_DIR here. Run this from the project root after set_aside_old_files.sh." >&2
    exit 1
fi

# Only delete an old folder when its replacement exists and is not empty.
TO_DELETE=()
for index in "${!OLD_NAMES[@]}"; do
    old="$OLD_OUTPUT_DIR/${OLD_NAMES[$index]}"
    new="$NEW_DIR/${NEW_NAMES[$index]}"
    [ -e "$old" ] || continue
    if [ -d "$new" ] && [ -n "$(ls -A "$new" 2>/dev/null)" ]; then
        TO_DELETE+=("$old")
        echo "    $(du -sh "$old" | cut -f1)	$old   (replaced by $new)"
    else
        echo "    kept	$old   ($new is missing or empty)"
    fi
done

if [ "${#TO_DELETE[@]}" -eq 0 ]; then
    echo "Nothing to delete."
    exit 0
fi
if [ "${1:-}" != "--delete" ]; then
    echo
    echo "Nothing was deleted. Run again with --delete to delete the folders above."
    exit 0
fi
for item in "${TO_DELETE[@]}"; do
    rm -rf "$item"
done
echo "Deleted ${#TO_DELETE[@]} old preprocessing folders. The old gap-filling results are still in $OLD_OUTPUT_DIR."
