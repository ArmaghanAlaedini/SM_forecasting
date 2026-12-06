# Corrected visualization scripts

Place this folder at:

```text
src/code/smap_gap_filling/Visualization/
```

The scripts load `../00_config.py` automatically by searching upward. All output
figures are written under:

```text
src/data/processed/smap_gap_filling/09_final_visualization/
```

## Recommended file names

| Script | Purpose |
|---|---|
| `02_visualize_lattice.py` | SMAP lattice and Iowa township support |
| `04_visualize_iem_pta.py` | Daily IEM point-to-area fields |
| `06_visualize_full_smap_iem_daily.py` | Completed SMAP + IEM fields for one or more days |
| `08_visualize_complete_on_iowa_boundaries.py` | Completed fields with township boundaries |
| `12a_visualize_validation_and_test_results.py` | Aligned 2024 validation and 2025 independent-test results |
| `12b_visualize_final_gapfill_results.py` | Final original-gap products and fill provenance |

## Remove or rename the old files

Delete these old names after copying the replacements:

```text
06_visualize_full_smap_iem_one_day.py
12a_visualize_validation_results.py
12b_visualize_gapfill_results.py
```

The first name was misleading because the script supports multiple days. The
second omitted the 2025 independent test from its name. The third is now named
explicitly as the final-product visualizer.

## Important corrections

### Exact result files

The model-evaluation visualizer no longer searches every `*metrics*.csv` or
`*prediction*.csv`. It reads only:

```text
05_gapfill_model_validation/comparison/combined_validation_metrics.csv
05_gapfill_model_validation/comparison/validation_prediction_coverage.csv
05_gapfill_model_validation/ml/ml_validation_predictions.csv
05_gapfill_model_validation/interpolation/interpolation_validation_predictions.csv
05_gapfill_model_validation/stacking/meta_training_coverage.csv
05_gapfill_model_validation/stacking/meta_model_coefficients.csv
06_selected_methods_test/stacking/stacking_selected_test_metrics.csv
06_selected_methods_test/stacking/stacking_selected_test_predictions.csv
06_selected_methods_test/stacking/stacking_selected_test_coverage.csv
```

This prevents duplicate rows and prevents retrieval-level GI metrics from being
mixed with pooled common-support metrics.

### Exact final filenames

The final-product visualizer reads:

```text
03_full_smap_iem_data/<pass>/complete/smap_iem_<pass>_complete_<date>.csv
08_gapfilled_final/<pass>/smap_iem_<pass>_gapfilled_<date>.csv
```

It verifies that the original and final files contain the same `smap_pixel_key`
values before plotting.

### Seed

The only visualization sampling operation is scatterplot downsampling. It uses
`RANDOM_SEED = 1234` from `00_config.py`.

## Examples

```bash
# Lattice and township figures
python src/code/smap_gap_filling/Visualization/02_visualize_lattice.py

# Selected IEM PTA dates/variables
python src/code/smap_gap_filling/Visualization/04_visualize_iem_pta.py \
  --dates 2020-01-01 2024-07-01 2025-07-01 \
  --variables precip_pta soil12vwc_pta soil24vwc_pta

# Three daily AM files, all SM and PTA variables
python src/code/smap_gap_filling/Visualization/06_visualize_full_smap_iem_daily.py \
  --start-date 2025-01-01 --days 3 --pass-name am

# Selected completed fields over Iowa
python src/code/smap_gap_filling/Visualization/08_visualize_complete_on_iowa_boundaries.py \
  --start-date 2025-01-01 --days 2 --pass-name am \
  --variables soil_moisture precip_pta soil12vwc_pta

# Aligned 2024/2025 model results
python src/code/smap_gap_filling/Visualization/12a_visualize_validation_and_test_results.py

# Automatically select the AM day with the most original gaps
python src/code/smap_gap_filling/Visualization/12b_visualize_final_gapfill_results.py \
  --pass-name am

# Select an exact final day
python src/code/smap_gap_filling/Visualization/12b_visualize_final_gapfill_results.py \
  --date 2025-09-15 --pass-name pm
```

The convenience script runs the model-evaluation and final AM/PM visualizers:

```bash
bash src/code/smap_gap_filling/Visualization/run_visualizations.sh
```
