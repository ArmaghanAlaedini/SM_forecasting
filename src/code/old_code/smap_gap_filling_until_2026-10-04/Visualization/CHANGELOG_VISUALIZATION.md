# Visualization audit and changes

## File-name corrections

- `06_visualize_full_smap_iem_one_day.py` → `06_visualize_full_smap_iem_daily.py`
- `12a_visualize_validation_results.py` → `12a_visualize_validation_and_test_results.py`
- `12b_visualize_gapfill_results.py` → `12b_visualize_final_gapfill_results.py`

## Path and schema corrections

- All scripts load `00_config.py` directly through `visualization_common.py`.
- All figures are placed under `09_final_visualization` instead of being spread
  across support/input folders.
- The model-evaluation script reads exact corrected files rather than broad
  `rglob('*metrics*.csv')` and `rglob('*prediction*.csv')` searches.
- The 2024 plots use `common_support` metrics from
  `combined_validation_metrics.csv`.
- The 2025 plots use `common_six_model_support` metrics from
  `stacking_selected_test_metrics.csv`, which includes the frozen ridge stack.
- The final-product visualizer uses the exact `*_gapfilled_YYYYMMDD.csv` name.
- Original and final files are aligned and verified using `smap_pixel_key`.
- Scatterplot sampling uses `cfg.RANDOM_SEED`, which is 1234 in the corrected
  project configuration.

## Added diagnostics

- Validation prediction coverage plots.
- 2024 meta-training coverage plot.
- 2025 stacking-test coverage plot.
- Standardized ridge coefficient plot.
- Final stacking-eligibility map.
- Daily original-gap, stacking-eligible, filled, and unfilled counts.

## Testing performed

- Every Python file passed `python -m py_compile`.
- `12a_visualize_validation_and_test_results.py` was run end-to-end against the
  synthetic corrected workflow outputs.
- `12b_visualize_final_gapfill_results.py` was run end-to-end against the
  synthetic corrected final files.
- `04_visualize_iem_pta.py`, `06_visualize_full_smap_iem_daily.py`, and
  `08_visualize_complete_on_iowa_boundaries.py` were run with synthetic spatial
  data and township boundaries.
- `02_visualize_lattice.py` passed syntax checks. Its runtime requires the same
  GeoParquet/pyarrow support already required by `01_smap_lattice.py`.
