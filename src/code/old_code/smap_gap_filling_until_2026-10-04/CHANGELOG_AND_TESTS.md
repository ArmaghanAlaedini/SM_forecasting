# Revision summary and checks

## Main corrections

1. Added a single deterministic 2024/2025 holdout-manifest generator.
2. Removed independent Python/R artificial-gap generation from model scripts.
3. Removed row-level sampling of validation prediction files.
4. Replaced XGBoost-anchored/outer-joined meta-table construction with an
   inner join requiring six finite base predictions.
5. Removed median imputation of missing base-model predictions.
6. Replaced random pixel-level ridge diagnostics with date-pass grouped
   validation and grouped alpha selection.
7. Added an independent 2025 ridge-stack evaluation script.
8. Harmonized ML feature names and model hyperparameters across validation,
   2025 testing, and production prediction.
9. Moved Python settings to `00_config.py` and shared ML utilities to
   `gapfill_workflow_common.py`.
10. Moved all GI implementations/settings to `gapfill_geostat_common.R`, which
    is sourced by validation, testing, and production R scripts.
11. Updated all random seeds to 1234.
12. Changed final stacking application so incomplete base-prediction rows use
    explicit fallbacks instead of imputed pseudo-predictions.

## Checks performed in the build environment

* All Python files passed `python -m py_compile`.
* The shell runner passed `bash -n`.
* All R files passed delimiter-balance checks for parentheses, braces, and
  brackets. An R interpreter was not installed in the build environment, so the
  R scripts could not be executed here.
* A synthetic six-year AM/PM project was created and used to smoke-test:
  - deterministic holdout generation;
  - 2024 ML validation;
  - aligned validation comparison;
  - complete stacking-table construction;
  - grouped ridge model training;
  - 2025 ML testing;
  - independent 2025 stack evaluation;
  - original-gap ML prediction; and
  - final stacking/fallback file generation.
* Re-running the holdout generator produced identical SHA-256 hashes.

## Required real-data rerun

The scripts were syntax- and smoke-tested, but the complete Iowa R/GI pipeline
must be run in the project environment with `data.table`, `sp`, and `gstat`.
All validation, stacking, test, and final outputs from the old workflow should
be regenerated.
