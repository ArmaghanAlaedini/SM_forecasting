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
| 10a_ML_validation.py | 08_tune_and_validate_ml_models.py (to be rewritten) |
| 10b_interpolation_validation.R | 09_interpolation_validation.R (to be rewritten) |
| 10c_compare_validation_results.py | 10_compare_validation_results.py (to be rewritten) |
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
| 11_gapfilling_setting.py | settings moved into 00_config.py |
| 15a_compare_full_reduced_stacks.py | part of 12_train_stacking_meta_models.py (to be rewritten) |
| Visualization/ | figures move into the script they belong to, or are renumbered with it |
