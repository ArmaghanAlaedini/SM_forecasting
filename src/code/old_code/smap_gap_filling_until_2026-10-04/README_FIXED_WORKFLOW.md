# Fixed SMAP gap-filling workflow

This folder contains a revised, internally consistent version of the SMAP SM
gap-filling workflow. The central correction is that all selected ML and GI
methods now predict the **same artificial gaps** before ridge stacking is
trained or tested.

## Study design

| Period | Role |
|---|---|
| 2020–2023 | Train ML base models |
| 2024 | Feature/model validation and ridge meta-model development |
| 2025 | Independent test of frozen base models and ridge stack |
| Original missing pixels | Final application after testing |

All scripts that use randomness use the project seed **1234**.

## New project structure

Place all files in:

```text
src/code/smap_gap_filling/
```

New files added by this revision:

```text
gapfill_workflow_common.py
    Shared Python loading, feature, model, metric, and manifest utilities.

gapfill_geostat_common.R
    Shared GI implementations/settings used by validation, testing, and final
    prediction. This prevents the R scripts from silently drifting apart.

10_generate_holdout_manifests.py
    Creates one common 2024 validation manifest and one common 2025 test
    manifest. This is the only script that selects artificial gaps.

10h_evaluate_stacking_test.py
    Applies the frozen 2024 ridge stack to common 2025 artificial gaps and
    compares it with all six base learners on identical rows.

run_gapfill_modeling_pipeline.sh
    Runs the corrected modeling workflow from feature screening through final
    gap filling.
```

`11_gapfilling_setting.py` is retained only as a compatibility wrapper. The
actual settings now come from `00_config.py`.

## What every script does

### Preprocessing and data construction

**`00_config.py`**  
Central paths, years, seed, feature sets, model hyperparameters, holdout rules,
GI settings, stacking settings, and output folders.

**`01_smap_lattice.py`**  
Builds the fixed Iowa SMAP lattice and pixel identifiers from raw SMAP files.

**`03_iem_pta_kriging.py`**  
Translates daily IEM station variables to SMAP pixel support using point-to-area
sampling/kriging.

**`05_full_smap_iem.py`**  
Combines the SMAP lattice, observed/original-missing SMAP values, and daily IEM
PTA predictors into complete AM and PM files.

**`07_validate_full_smap_iem.py`**  
Checks a sample of complete/observed/missing products for key, count, and value
consistency.

### Feature and base-model development

**`09_feature_selection.py`**  
Audits predictor availability and calculates training-period correlation
screening statistics. It records the candidate feature sets but leaves formal
feature-set/model comparison to `10a`. It uses 2025 only for predictor-coverage
auditing, not performance-based selection. Its seed is 1234.

**`10_generate_holdout_manifests.py`**  
Creates shared random-cell and spatial-block artificial gaps for 2024 and 2025.
The spatial design uses a contiguous 2×2 block from a 4×4 quantile grid,
approximately 25% of observed pixels. Both Python and R read these exact keys.

**`10a_ML_validation.py`**  
Trains Random Forest, Extra Trees, Histogram GBDT, XGBoost, and FFNN candidates
on 2020–2023 and predicts all shared 2024 targets for all candidate feature
sets. It saves all prediction rows; it does not sample individual model rows.

**`10b_interpolation_validation.R`**  
Uses the remaining same-retrieval 2024 observed pixels as GI donors and predicts
the exact same 2024 targets used by `10a`. It saves all three method predictions
and computes pooled metrics.

**`10c_compare_validation_results.py`**  
Recomputes ML and GI metrics from aligned prediction-level files. It reports
method-specific and common-support metrics. It stops if the top three ML models
do not match `SELECTED_ML_MODELS` in `00_config.py`, forcing a deliberate model
selection decision.

### Stacking development

**`10f_generate_stacking_meta_features.py`**  
Filters to the selected 2024 spatial-block predictions, pivots the six base
learners, inner-joins on date/pass/pixel, and keeps only rows with six real
finite predictions. There is no XGBoost anchor and no base-prediction imputation.

**`10g_train_stacking_meta_model.py`**  
Uses grouped date-pass cross-validation to select ridge alpha. A grouped
retrieval-level diagnostic is used instead of a random pixel split. The saved
joblib bundle contains the pipeline and exact feature contract.

### Independent 2025 testing

**`10d_selected_methods_test.py`**  
Retrains the selected ML models on 2020–2023 with the exact validated feature
list/settings and predicts the common 2025 targets.

**`10e_selected_interpolation_test.R`**  
Predicts the same 2025 targets using the three GI methods and the same GI code
used in validation.

**`10h_evaluate_stacking_test.py`**  
Inner-joins all six 2025 base predictions, applies the frozen 2024 ridge model,
and compares all base learners and the stack using identical test rows. This is
the main independent test of the stacked model.

### Original-gap prediction and finalization

**`11a_generate_ml_gapfill_predictions.py`**  
Trains selected ML models on observed 2020–2023 rows and predicts original
missing pixels for 2020–2025 using the exact validation/test settings.

**`11b_generate_interpolation_gapfill_predictions.R`**  
Predicts original missing pixels from same-day observed donors using the same GI
implementation/settings as `10b` and `10e`. It does not silently substitute NN
for a failed kriging method.

**`11c_stack_and_finalize_gapfills.py`**  
Uses ridge stacking only when all six base predictions and context features are
finite. Otherwise it uses the explicit fallback waterfall. Original observed
SMAP values are preserved unchanged, and per-file/overall fill counts are
reported.

## Correct output structure

```text
src/data/processed/smap_gap_filling/
├── 03_full_smap_iem_data/
├── 04_feature_screening/
├── 05_gapfill_model_validation/
│   ├── holdouts/validation_holdouts_2024.csv
│   ├── ml/
│   ├── interpolation/
│   ├── comparison/
│   └── stacking/
├── 06_selected_methods_test/
│   ├── holdouts/test_holdouts_2025.csv
│   ├── ml/
│   ├── interpolation/
│   └── stacking/
├── 07_gapfill_predictions/
└── 08_gapfilled_final/
```

## Run order

Assuming `03_full_smap_iem_data` already exists and has passed validation:

```bash
python src/code/smap_gap_filling/09_feature_selection.py
python src/code/smap_gap_filling/10_generate_holdout_manifests.py
python src/code/smap_gap_filling/10a_ML_validation.py
Rscript src/code/smap_gap_filling/10b_interpolation_validation.R
python src/code/smap_gap_filling/10c_compare_validation_results.py
python src/code/smap_gap_filling/10f_generate_stacking_meta_features.py
python src/code/smap_gap_filling/10g_train_stacking_meta_model.py
python src/code/smap_gap_filling/10d_selected_methods_test.py
Rscript src/code/smap_gap_filling/10e_selected_interpolation_test.R
python src/code/smap_gap_filling/10h_evaluate_stacking_test.py
python src/code/smap_gap_filling/11a_generate_ml_gapfill_predictions.py
Rscript src/code/smap_gap_filling/11b_generate_interpolation_gapfill_predictions.R
python src/code/smap_gap_filling/11c_stack_and_finalize_gapfills.py
```

## Files/results that must be regenerated

Do not reuse these outputs from the old workflow:

```text
05_gapfill_model_validation/ml/ml_validation_predictions_sample.csv
05_gapfill_model_validation/interpolation/interpolation_validation_predictions_sample.csv
05_gapfill_model_validation/stacking/meta_training_table.csv
05_gapfill_model_validation/stacking/meta_model.joblib
06_selected_methods_test/*
07_gapfill_predictions/*
08_gapfilled_final/*
```

The source `03_full_smap_iem_data` does not need to be rebuilt unless its own
validation failed. The feature-screening results should be rerun because the
project seed changed to 1234.

## Important interpretation

* The ML models are globally trained on 2020–2023.
* GI methods are fitted retrieval by retrieval from the same-day observed donor
  pixels; they are not globally trained on 2020–2023.
* The ridge meta-model is trained from out-of-sample 2024 predictions.
* The ridge model is frozen before any 2025 evaluation.
* The final stack is considered successful only if `10h` shows that it performs
  well on the independent 2025 common-support test.
* Ridge coefficients are standardized regression coefficients, not constrained
  convex weights and not season/location-specific weights.
