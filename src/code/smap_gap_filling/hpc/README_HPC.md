# Running the SMAP gap-filling workflow on Nova

Every heavy step runs as a Slurm job. Always work from the project root (the
folder that holds `src/`), so the logs land in `logs/` there:

```bash
cd /work/estherjo/alaedini/projects/gap-filling
mkdir -p logs
```

`env_nova.sh` finds the project root and the micromamba folder by itself, so no
script needs editing if the project ever moves.

## Where everything is

```
src/code/smap_gap_filling/                 the new workflow (only these files)
    00_config.py ... 07_generate_holdout_manifests.py
    08_tune_and_validate_ml_models.py, 09_interpolation_validation.R, 10_compare_validation_results.py
    11_generate_stacking_meta_features.py, 12_train_stacking_meta_models.py
    13_test_selected_ml_models.py, 14_test_selected_interpolation.R
    15_evaluate_stacking_test.py, 16_test_statistical_analysis.py
    gapfill_workflow_common.py, gapfill_geostat_common.R, check_workflow_outputs.py
    hpc/                                   Slurm files and helper scripts (this folder)
src/code/old_code/smap_gap_filling_until_2026-10-04/
                                           the old scripts, with README_OLD_TO_NEW.md

src/data/raw/smap_observations/            raw SMAP (input of 01, never moved)
src/data/processed/smap_detrended/         detrended SMAP with quality flag (input of 03, never moved)
src/data/processed/isu_stations/           IEM stations (input of 02 and 05, never moved)
src/data/processed/smap_gap_filling/       the new outputs, one folder per script number
    00_workflow_settings/         00 settings table for R
    01_smap_lattice/              01
    02_iem_point_to_area/         02
    03_full_smap_iem_data/        03
    04_full_smap_iem_validation/  04
    05_station_smap_relationship/ 05
    06_feature_screening/         06
    07_holdout_manifests/         07 (2024 and 2025 gaps, and the 2020-2023 GI tuning sample)
    08_ml_tuning_and_validation/  08
    09_interpolation_validation/  09
    10_validation_comparison/     10
    11_stacking_meta_features/    11
    12_stacking_meta_models/      12
    13_ml_test/                   13
    14_interpolation_test/        14
    15_stacking_test/             15
    16_test_statistical_analysis/ 16
    output_checks/                check_workflow_outputs.py
src/data/processed/old_outputs/smap_gap_filling_until_2026-10-04/
                                           the old outputs, with README_OLD_TO_NEW.md
```

Steps 17 to 21 (production gap filling and diagnostics) are listed in `00_config.py`
with their new numbers and folders. Their old versions are in the old code folder
until they are rewritten.

## Files in this folder

| File | What it does | Cores, memory, time |
|---|---|---|
| `env_nova.sh` | shared setup sourced by every job (project root, micromamba, threads) | |
| `preflight_check.sh` | compiles every script, checks packages, settings, and inputs (changes nothing) | login node, 1 min |
| `set_aside_old_files.sh` | moves the old code and old outputs into the two old folders (nothing is deleted) | login node |
| `remove_old_preprocessing_outputs.sh` | after the new run is checked, deletes the old preprocessing outputs that 01 to 06 remade | login node |
| `submit_workflow.sh` | submits a range of steps (01 to 16) and the check, each waiting for the step it needs | login node |
| `run_01_smap_lattice.sbatch` | 01 lattice | 2, 16G, 2 h |
| `run_02_iem_pta_kriging.sbatch` | 02 IEM point-to-area kriging, one array task per year | 4, 16G, 8 h each |
| `run_03_full_smap_iem.sbatch` | 03 complete tables, one array task per year | 2, 16G, 8 h each |
| `run_04_validate_full_smap_iem.sbatch` | 04 validation (FAILED when a problem is found) | 2, 16G, 4 h |
| `run_05_station_smap_relationship.sbatch` | 05 station soil water versus SMAP at the station pixels: monthly means and lag | 4, 16G, 2 h |
| `run_06_feature_screening.sbatch` | 06 predictor screening | 2, 16G, 4 h |
| `run_07_generate_holdout_manifests.sbatch` | 07 holdouts: random cell, spatial block, swath cuts (2, 5, 10, 20 px), whole field | 2, 24G, 4 h |
| `run_08_ml_prepare.sbatch` | 08 training sample and 2024 target predictors | 8, 48G, 3 h |
| `run_08_ml_tuning.sbatch` | 08 tuning, one array task per model and predictor group (20) | 8, 48G, 48 h each |
| `run_08_ml_summary.sbatch` | 08 merge, 2024 metrics, figures, report | 4, 64G, 3 h |
| `run_09_gi_tuning.sbatch` | 09 GI tuning, one array task per year and pass (8), every design | 4, 16G, 24 h each |
| `run_09_gi_select.sbatch` | 09 chooses the GI settings per learner and design | 1, 8G, 1 h |
| `run_09_gi_validation.sbatch` | 09 GI predictions of the 2024 gaps, one task per pass (2) | 8, 32G, 12 h each |
| `run_10_compare.sbatch` | 10 comparison of all base learners and the selection | 4, 64G, 3 h |
| `run_11_meta_features.sbatch` | 11 aligned 2024 table of base predictions for the meta-models | 4, 32G, 1 h |
| `run_12_meta_tuning.sbatch` | 12 tuning and fitting of both stacks, one array task per meta-model family (5) | 16, 48G, 24 h each |
| `run_12_meta_select.sbatch` | 12 chooses the family under the gated framework, figure, report | 4, 32G, 2 h |
| `run_13_ml_test.sbatch` | 13 selected ML models fitted on 2020-2023, stored, 2025 predictions | 16, 64G, 12 h |
| `run_14_gi_test.sbatch` | 14 GI predictions of the 2025 gaps, one task per pass (2) | 8, 32G, 12 h each |
| `run_15_stacking_test.sbatch` | 15 the stacks on the 2025 gaps, compared with every base learner | 8, 64G, 4 h |
| `run_16_statistics.sbatch` | 16 intervals, paired tests, breakdowns, the two test figures | 4, 32G, 2 h |
| `run_check_workflow_outputs.sbatch` | summary and checks of the outputs of 00 to 16 | 2, 16G, 3 h |

Array task numbers map to years: 0=2020, 1=2021, 2=2022, 3=2023, 4=2024, 5=2025.

## Putting new code on Nova

From your laptop, copy the zip to your Nova home folder:

```bash
cd ~/Downloads
scp smap_gap_filling_00_to_07.zip alaedini@nova.its.iastate.edu:~/
```

On Nova, unpack it over the code folder:

```bash
cd /work/estherjo/alaedini/projects/gap-filling
unzip -o ~/smap_gap_filling_00_to_07.zip -d _new_code
cp -r _new_code/smap_gap_filling/. src/code/smap_gap_filling/
rm -rf _new_code
bash src/code/smap_gap_filling/hpc/preflight_check.sh
```

The last line must say `PREFLIGHT OK`.

## Full rerun

1. Set the old code and old outputs aside. First look at what would move, then
   move it:

   ```bash
   bash src/code/smap_gap_filling/hpc/set_aside_old_files.sh
   bash src/code/smap_gap_filling/hpc/set_aside_old_files.sh --move
   ```

2. Submit the whole chain:

   ```bash
   bash src/code/smap_gap_filling/hpc/submit_workflow.sh 01
   ```

   This submits 01, then 02 and 03 (six array tasks each), then 04, then 05,
   06, and 07 side by side, and finally the output check. Each job waits for the
   one it needs (Slurm dependency `afterok`). The check also compares the new
   outputs with the old ones in `old_outputs/`.

3. When everything has finished, read the report:

   ```bash
   cat src/data/processed/smap_gap_filling/output_checks/workflow_output_check_report.txt
   ```

   Lines starting with `CHECK` need attention. Also useful:
   `05_station_smap_relationship/station_smap_relationship_report.txt` and the
   figures in `05_station_smap_relationship/figures/` and `07_holdout_manifests/figures/`.

4. Once the report looks right, free the space of the old preprocessing outputs
   (the old gap-filling results are kept):

   ```bash
   bash src/code/smap_gap_filling/hpc/remove_old_preprocessing_outputs.sh
   bash src/code/smap_gap_filling/hpc/remove_old_preprocessing_outputs.sh --delete
   ```

## Base models: 08, 09, and 10

08 tunes the ML models and 09 the GI learners, both only on 2020-2023, side by
side; both then predict the 2024 gaps with the tuned settings, and 10 compares
everything on the random cell, spatial block, swath cut, and whole field gaps
and writes the base-model selection. 07 must run first once, because it now
also makes the 2020-2023 GI tuning sample:

```bash
bash src/code/smap_gap_filling/hpc/submit_workflow.sh 07 10
```

This submits 07, then 08 (prepare, 20 tuning tasks, summary) and 09 (8 tuning
tasks, select, 2 validation tasks) side by side, then 10, then the check. The
slowest 08 tasks (neural network and XGBoost) can take most of a day.

When 07 has already run with the tuning sample, start at 08 instead:

```bash
bash src/code/smap_gap_filling/hpc/submit_workflow.sh 08
```

Finished work is reused, so this is also the way to update the base models
after 07 changed the designs (for example after the swath cuts replaced the
swath edge):

- 08 tuning keeps every finished combination (`tuning/cv_results/`), and skips
  the refit when the stored 2024 predictions already cover the current 2024
  targets. The whole-field design holds every observed 2024 pixel, so new
  designs need no new ML predictions; the tuning tasks then finish in minutes.
- 09 tuning writes one file per year, pass, and design and skips designs that
  are done. Results of the earlier version (one file per year and pass) are
  reused for a design when its fields, targets, and grid are unchanged, which
  is the case for random cell and spatial block, so only the swath cuts are
  tuned. The earlier files are only read; move them aside after the run if you
  like (`tuning/gi_tuning_<year>_<pass>.csv`, without a design in the name).

If one 08 tuning task runs out of time or memory, resubmit only that task (it
keeps the finished combinations), then the summary and 10:

```bash
sbatch --array=13 src/code/smap_gap_filling/hpc/run_08_ml_tuning.sbatch
sbatch --dependency=afterok:JOBID src/code/smap_gap_filling/hpc/run_08_ml_summary.sbatch
bash src/code/smap_gap_filling/hpc/submit_workflow.sh 10
```

(JOBID is the number the first sbatch printed; run the last line after the
summary has finished.) The task number of each model and group is in the header
of `run_08_ml_tuning.sbatch`.

To choose the design used for the selection: read
`10_validation_comparison/comparison_report.txt` and the figures, set
`SELECTION_HOLDOUT_MODE` in `00_config.py`, and run 10 again (and 11 to 16 if
they already ran, see below):

```bash
bash src/code/smap_gap_filling/hpc/submit_workflow.sh 10
```

Worth reading afterwards:
`08_ml_tuning_and_validation/ml_tuning_report.txt`, `09_interpolation_validation/gi_selected_hyperparameters.csv`,
`10_validation_comparison/comparison_report.txt`, and the `figures/` folders of 08 and 10.

## Stacking and the 2025 test: 11 to 16

Once 10 has written the base-model selection, one command submits everything:

```bash
bash src/code/smap_gap_filling/hpc/submit_workflow.sh 11
```

This submits 11 (2024 meta-feature table), then 12 (five tuning tasks, one per
meta-model family, then select); at the same time 13 (the selected ML models
fitted on 2020-2023 and their 2025 predictions) and 14 (2025 GI predictions,
one task per pass); then 15 (the stacks on 2025) and 16 (statistics); then the
check. 13 and 14 do not depend on 11 and 12, so they run side by side.

What uses SELECTION_HOLDOUT_MODE (00_config.py): the predictor group and ML
models (10), the rows the meta-models learn from (11, 12), and the GI settings
of the 2025 test (14), which are the settings production uses. After changing
it, rerun everything from 10:

```bash
bash src/code/smap_gap_filling/hpc/submit_workflow.sh 10 16
```

Finished work is reused:

- 12 keeps every scored combination with the fingerprint of the 2024 table; a
  resubmitted task skips what is done, and a changed table (for example after
  the design changed) is detected and tuned again. One family again:
  `sbatch --array=4 src/code/smap_gap_filling/hpc/run_12_meta_tuning.sbatch`
  (4 is random_forest), then `run_12_meta_select.sbatch`.
- 13 reuses a stored model when its predictors, settings, and training sample
  are unchanged, and the 2025 target predictors when the 2025 gaps are.

Every script after 10 stops with a message when its inputs belong to another
selection (another design, other tuned settings, another 2024 table), so mixed
results cannot be written by accident; the message says which step to rerun.

Worth reading afterwards: `11_stacking_meta_features/meta_feature_report.txt`,
`12_stacking_meta_models/stacking_report.txt` and its figure,
`15_stacking_test/stacking_test_report.txt`,
`16_test_statistical_analysis/test_statistics_report.txt` and its two figures.
The fitted ML models in `13_ml_test/fitted_models/` can be large (the extra trees
and random forest with small leaves take one to a few GB); production reuses them.

## Rerunning part of the chain

A rerun writes over the outputs of the steps it runs; nothing needs moving first.

```bash
bash src/code/smap_gap_filling/hpc/submit_workflow.sh 02 2024 2025   # 02 and 03 for two years, then 04 to 07
bash src/code/smap_gap_filling/hpc/submit_workflow.sh 05             # 05, 06, 07 only
bash src/code/smap_gap_filling/hpc/submit_workflow.sh 07             # 07 only
sbatch src/code/smap_gap_filling/hpc/run_05_station_smap_relationship.sbatch   # one step by itself
```

05 caches the SMAP columns of the complete tables in `05_station_smap_relationship/cache/`.
The cache is rebuilt automatically when any complete table was added, removed, or
rewritten by 03; `--rebuild-cache` forces it. To run 05 alone with the check
afterwards: `bash src/code/smap_gap_filling/hpc/submit_workflow.sh 05 05`.

## Watching the jobs

```bash
squeue -u $USER
ls -t logs | head
tail -f logs/smap07_holdouts_JOBID.out
sacct -j JOBID --format=JobID,JobName%28,State,Elapsed,MaxRSS,ExitCode
```

Replace JOBID with the number `squeue` shows. For an array job the log of task 2
(year 2022) is `logs/JOBNAME_JOBID_2.out`.

If 04 ends as FAILED, the jobs after it stay pending with the reason
`DependencyNeverSatisfied`. Read `04_full_smap_iem_validation/validation_report.txt`,
cancel the pending jobs with `scancel JOBID`, fix the cause, and submit again
from the step that needs it.

`MaxRSS` in `sacct` shows the memory a finished job really used. If a job ran
out of time or memory, raise `--time` or `--mem` in its sbatch file.
