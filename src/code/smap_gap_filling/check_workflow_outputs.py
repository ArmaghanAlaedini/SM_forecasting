#!/usr/bin/env python3
"""
check_workflow_outputs.py

Summarize and check the outputs of steps 00 to 16 in one short report, to read
after a run on Nova (and to paste back for discussion). Steps that have not
been run yet (no output folder) are skipped.

What it checks
    00  the settings table for R exists
    01  the lattice: number of pixels, grid size, unique keys
    02  kriged daily tables: one per day of every year, variable status counts,
        station-day rows that appeared twice
    03  complete tables: one per day and pass, build status, observed share,
        completely missing retrievals per pass
    04  the validation report ends with PASSED
    05  the report, tables, yearly figures, and lag figure exist; the lag of the station
        soil water behind SMAP over all years
    06  the screening tables exist; the strongest predictors
    07  the manifests: targets and distances per split and design (AM and PM together);
        why fields got no gap; the GI tuning sample
    08  every (model, predictor group) task finished; best tuned settings and the
        gain over the reference settings; 2024 metrics written
    09  every tuning task finished; the chosen GI settings per design; share of
        2024 targets predicted
    10  the selection of every design and the one used later
    11  the 2024 meta-feature table: targets, fields, and rows each stack can use
    12  every family's models fitted on the current table; the chosen family and the
        out-of-fold RMSE of every family
    13  a fitted model and 2025 predictions for every selected ML model
    14  2025 GI predictions per pass, share of targets predicted, settings used
    15  the stack's 2025 RMSE per design, targets left without a value, routes
    16  the stack against the best base learner per design, with 95% intervals
    Lines that need attention start with "CHECK". A report without CHECK
    lines means every output is where it should be and looks complete.

Comparison with a previous run (optional)
    With --previous-dir pointing to the folder that holds the outputs of the
    earlier run (for example the folder made by hpc/set_aside_old_files.sh),
    the new outputs are compared with the old ones:
        lattice           same pixel keys and coordinates
        kriged tables     every date in both runs, every <variable>_pta column
        complete tables   every retrieval in both runs: same observed pixels and values
        holdouts          share of the old random_cell and spatial_block targets
                          that are targets again
    The old folder names are recognized (support/smap_lattice, iem_point_to_area,
    05_gapfill_model_validation/holdouts, 06_selected_methods_test/holdouts).

Outputs (output_checks/)
    workflow_output_check_report.txt
    comparison_kriged_by_date.csv           with --previous-dir
    comparison_complete_by_retrieval.csv    with --previous-dir

Run
    python src/code/smap_gap_filling/check_workflow_outputs.py
    python src/code/smap_gap_filling/check_workflow_outputs.py --previous-dir src/data/processed/old_outputs/smap_gap_filling_until_2026-10-04
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from gapfill_workflow_common import STACK_NAMES, cfg, file_id_from_path, parse_date_from_filename


# =============================================================================
# Settings used only by this script
# =============================================================================

EXPECTED_LATTICE_PIXELS = 3612

# Differences between runs up to this size count as identical (CSV text keeps
# about 15 significant digits).
IDENTICAL_TOLERANCE = 1e-9

# Differences up to this size are numerical noise of the variogram fit, not a
# change of the method (soil water in percent or temperature in F).
SMALL_DIFFERENCE = 1e-3

# Retrievals listed by name in the report when they differ between runs.
MAX_LISTED = 10

REPORT_PATH = cfg.OUTPUT_CHECK_DIR / "workflow_output_check_report.txt"
KRIGED_COMPARISON_PATH = cfg.OUTPUT_CHECK_DIR / "comparison_kriged_by_date.csv"
COMPLETE_COMPARISON_PATH = cfg.OUTPUT_CHECK_DIR / "comparison_complete_by_retrieval.csv"


class Report:
    """Lines of the report; lines that need attention are also collected."""

    def __init__(self) -> None:
        self.lines: list[str] = []
        self.attention: list[str] = []

    def section(self, title: str) -> None:
        self.lines += ["", title, "-" * 78]

    def ok(self, text: str) -> None:
        self.lines.append(f"  ok     {text}")

    def check(self, text: str) -> None:
        self.lines.append(f"  CHECK  {text}")
        self.attention.append(text)

    def info(self, text: str) -> None:
        self.lines.append(f"         {text}")

    def table(self, frame: pd.DataFrame) -> None:
        for line in frame.to_string().splitlines():
            self.lines.append(f"         {line}")


def days_in_year(year: int) -> int:
    return 366 if pd.Timestamp(year=year, month=12, day=31).dayofyear == 366 else 365


def read_all(paths: list[Path]) -> pd.DataFrame:
    parts = [pd.read_csv(filepath_or_buffer=path, low_memory=False) for path in paths]
    return pd.concat(objs=parts, ignore_index=True) if parts else pd.DataFrame()


# =============================================================================
# Steps 00 to 07
# =============================================================================

def check_settings(report: Report) -> None:
    report.section("00 settings")
    if cfg.R_SETTINGS_PATH.is_file():
        rows = pd.read_csv(filepath_or_buffer=cfg.R_SETTINGS_PATH)
        report.ok(f"settings table for R: {len(rows)} settings ({cfg.R_SETTINGS_PATH.name})")
    else:
        report.check(f"settings table for R missing: {cfg.R_SETTINGS_PATH}")


def check_lattice(report: Report) -> pd.DataFrame | None:
    report.section("01 lattice")
    if not cfg.SMAP_LATTICE_PATH.is_file():
        report.check(f"lattice missing: {cfg.SMAP_LATTICE_PATH}")
        return None
    lattice = pd.read_parquet(path=cfg.SMAP_LATTICE_PATH, columns=[cfg.KEY, "x", "y"])
    spacing = float(np.median(a=np.diff(np.sort(lattice["x"].unique()))))
    n_cols = int(round((lattice["x"].max() - lattice["x"].min()) / spacing)) + 1
    n_rows = int(round((lattice["y"].max() - lattice["y"].min()) / spacing)) + 1
    text = f"{len(lattice)} pixels, {n_rows} rows x {n_cols} columns, spacing {spacing:.1f} m"
    if len(lattice) == EXPECTED_LATTICE_PIXELS and lattice[cfg.KEY].is_unique and n_rows * n_cols == len(lattice):
        report.ok(text)
    else:
        report.check(f"{text} (expected {EXPECTED_LATTICE_PIXELS} unique pixels on a full rectangle)")
    return lattice


def check_kriging(report: Report) -> None:
    report.section("02 IEM point-to-area kriging")
    files = sorted(cfg.IEM_PTA_DIR.glob(pattern="iem_pta_smap_lattice_*.csv"))
    dates = pd.DatetimeIndex([parse_date_from_filename(path=path) for path in files])
    for year in cfg.ALL_YEARS:
        n_files = int((dates.year == year).sum())
        expected = days_in_year(year=year)
        text = f"{year}: {n_files} of {expected} daily tables"
        report.ok(text) if n_files == expected else report.check(text)

    summaries = read_all(paths=sorted(cfg.IEM_PTA_DIR.glob(pattern="iem_pta_kriging_summary*.csv")))
    if summaries.empty:
        report.check("no kriging summary (iem_pta_kriging_summary*.csv)")
        return
    counts = summaries.groupby(by=["variable", "status"]).size().unstack(fill_value=0)
    report.info("variable status counts over all dates:")
    report.table(frame=counts)
    if "failed" in counts.columns and counts["failed"].sum() > 0:
        report.check(f"{int(counts['failed'].sum())} variable-dates failed (see the summary messages)")
    repeated = summaries.groupby(by="date")["n_repeated_station_rows_dropped"].max()
    if repeated.sum() > 0:
        report.info(f"dates with repeated station rows (dropped): {int((repeated > 0).sum())}, rows {int(repeated.sum())}")
    if "trend_used" in summaries.columns:
        share = pd.to_numeric(arg=summaries["trend_used"].astype(str).str.lower().map({"true": 1, "false": 0}), errors="coerce").mean()
        report.info(f"share of kriged variable-dates with a coordinate trend removed: {share:.3f}")
    if "n_out_of_range_removed" in summaries.columns:
        removed = summaries.groupby(by="variable")["n_out_of_range_removed"].agg(values_removed="sum", dates_affected=lambda values: int((values > 0).sum()))
        removed = removed[removed["values_removed"] > 0]
        if len(removed):
            report.info("station values removed by the plausible-range check (IEM_VALID_RANGES) before kriging:")
            report.table(frame=removed)


def check_complete_tables(report: Report) -> None:
    report.section("03 complete SMAP + IEM tables")
    for pass_name in cfg.PASSES:
        files = sorted((cfg.FULL_SMAP_IEM_DIR / pass_name / "complete").glob(pattern="*.csv"))
        dates = pd.DatetimeIndex([parse_date_from_filename(path=path) for path in files])
        for year in cfg.ALL_YEARS:
            n_files = int((dates.year == year).sum())
            report.info(f"{pass_name.upper()} {year}: {n_files} complete tables")

    summary = read_all(paths=sorted(cfg.FULL_SMAP_IEM_DIR.glob(pattern="full_smap_iem_build_summary*.csv")))
    if summary.empty:
        report.check("no build summary (full_smap_iem_build_summary*.csv)")
        return
    summary = summary.sort_values(by=["pass", "date"]).drop_duplicates(subset=["pass", "date"], keep="last")
    status = summary.groupby(by=["pass", "status"]).size().unstack(fill_value=0)
    report.info("build status per pass:")
    report.table(frame=status)
    if "failed" in status.columns and status["failed"].sum() > 0:
        report.check(f"{int(status['failed'].sum())} retrievals failed in 03")

    ok = summary[summary["status"] == "ok"].copy()
    if not ok.empty and "n_observed" in ok.columns:
        ok["observed_share"] = ok["n_observed"] / ok["n_lattice_pixels"]
        per_pass = ok.groupby(by="pass").agg(
            retrievals=("observed_share", "size"),
            completely_missing=("n_observed", lambda values: int((values == 0).sum())),
            median_observed_share=("observed_share", "median"),
        )
        per_pass["completely_missing_share"] = per_pass["completely_missing"] / per_pass["retrievals"]
        report.info("observed pixels per retrieval:")
        report.table(frame=per_pass.round(decimals=4))
        total = int(per_pass["completely_missing"].sum())
        report.info(f"completely missing retrievals: {total} of {int(per_pass['retrievals'].sum())} "
                    "(earlier paper: 1,059 of 4,288; AM 9.19%, PM 40.21%)")


def check_validation(report: Report) -> None:
    report.section("04 validation of the complete tables")
    path = cfg.FULL_SMAP_IEM_VALIDATION_REPORT_PATH
    if not path.is_file():
        report.check(f"validation report missing: {path}")
        return
    text = path.read_text(encoding="utf-8").strip().splitlines()
    last = text[-1] if text else ""
    report.ok("validation report: PASSED") if last.startswith("PASSED") else report.check(f"validation report: {last}")
    for line in text:
        if line.strip().startswith(("Complete tables checked", "Retrievals checked", "Retrievals with no observed")):
            report.info(line.strip())


STATION_ANALYSIS_TABLES = [
    "station_pixel_match.csv", "daily_station_pixel_series.csv", "monthly_by_station_pixel.csv",
    "monthly_summary.csv", "lag_curves.csv", "lag_best.csv",
]


def check_station_analysis(report: Report) -> None:
    report.section("05 station soil water versus SMAP at the station pixels")
    folder = cfg.STATION_SMAP_ANALYSIS_DIR
    path = folder / "station_smap_relationship_report.txt"
    if not path.is_file():
        report.check(f"report missing: {path}")
        return
    report.ok("report found")
    for name in STATION_ANALYSIS_TABLES:
        table_path = folder / name
        if not table_path.is_file():
            report.check(f"table missing: {name}")
        elif table_path.stat().st_size < 100:
            report.check(f"table empty: {name}")

    # One figure per year that has at least one month with enough station pixels.
    summary_path = folder / "monthly_summary.csv"
    if summary_path.is_file():
        summary = pd.read_csv(filepath_or_buffer=summary_path)
        years_with_data = sorted(summary.loc[summary["drawn"], "year"].unique().tolist())
        missing = [year for year in years_with_data if not (folder / "figures" / f"monthly_{year}.png").is_file()]
        report.ok(f"yearly figures for {len(years_with_data) - len(missing)} of {len(years_with_data)} years with data")
        if missing:
            report.check(f"yearly figures missing: {missing}")
        no_data = sorted(set(cfg.ALL_YEARS) - set(years_with_data))
        if no_data:
            report.check(f"years without any month drawn: {no_data}")
    if not (folder / "figures" / "lag_curves.png").is_file():
        report.check("figure missing: figures/lag_curves.png")

    # The headline answer: the lag over all years together.
    best_path = folder / "lag_best.csv"
    if best_path.is_file():
        best = pd.read_csv(filepath_or_buffer=best_path, dtype={"period": str})
        all_years = best.loc[~best["period"].str.fullmatch(pat=r"\d{4}")]
        report.info("lag of the station soil water behind SMAP, all years (days, median correlation, station pixels):")
        report.table(frame=all_years[["pass", "iem_column", "smap_series", "best_lag_days", "median_correlation_at_best_lag", "n_station_pixels"]]
                     .set_index(keys=["pass", "iem_column", "smap_series"]).round(decimals=2))


def check_screening(report: Report) -> None:
    report.section("06 feature screening")
    path = cfg.FEATURE_SCREENING_DIR / "feature_correlations_train.csv"
    if not path.is_file():
        report.check(f"correlation table missing: {path}")
        return
    correlations = pd.read_csv(filepath_or_buffer=path)
    report.ok(f"{len(correlations)} predictors screened")
    report.info("strongest month-anomaly correlations:")
    report.table(frame=correlations.head(n=6)[["feature", "raw_spearman", "month_anomaly_spearman"]].set_index(keys="feature").round(decimals=3))


def check_holdouts(report: Report) -> None:
    report.section("07 holdout manifests")
    for split in cfg.HOLDOUT_SPLIT_YEARS:
        for holdout_mode in cfg.HOLDOUT_MODES:
            path = cfg.get_holdout_manifest_path(split=split, holdout_mode=holdout_mode)
            if not path.is_file():
                report.check(f"manifest missing: {path.name}")
    design_path = cfg.HOLDOUT_DIR / "holdout_design_summary.csv"
    if not design_path.is_file():
        report.check(f"design summary missing: {design_path}")
        return
    design = pd.read_csv(filepath_or_buffer=design_path)
    both_passes = design[design["pass"] == "all"]
    report.table(frame=both_passes.set_index(keys=["split", "holdout_mode"])[
        ["n_fields_with_targets", "n_targets", "median_target_share", "p50_distance_km", "p95_distance_km"]
    ].round(decimals=3))
    designs = design[(design["holdout_mode"] != "original_gaps") & (design["pass"] != "all")]
    for split, pass_name, holdout_mode, n_targets in zip(designs["split"], designs["pass"], designs["holdout_mode"], designs["n_targets"]):
        if n_targets == 0:
            report.check(f"no targets for {split} {pass_name.upper()} {holdout_mode}")

    fields_path = cfg.HOLDOUT_FIELD_SUMMARY_PATH
    if fields_path.is_file():
        fields = pd.read_csv(filepath_or_buffer=fields_path)
        report.info("fields per design and status (2024 and 2025):")
        fields = fields[fields["split"].isin(values=list(cfg.HOLDOUT_SPLIT_YEARS))]
        report.table(frame=fields.groupby(by=["holdout_mode", "status"]).size().unstack(fill_value=0))


# =============================================================================
# Comparison with a previous run
# =============================================================================

def check_tuning_sample(report: Report) -> None:
    if not cfg.HOLDOUT_DIR.is_dir():
        return
    for holdout_mode in cfg.GI_HOLDOUT_MODES:
        if not cfg.get_tuning_manifest_path(holdout_mode=holdout_mode).is_file():
            report.check(f"GI tuning manifest missing: {cfg.get_tuning_manifest_path(holdout_mode=holdout_mode).name}")
    design_path = cfg.HOLDOUT_DIR / "holdout_design_summary.csv"
    if design_path.is_file():
        design = pd.read_csv(filepath_or_buffer=design_path)
        tuning = design[(design["split"] == cfg.GI_TUNING_SPLIT) & (design["pass"] != "all")]
        report.info("GI tuning sample (2020-2023): fields with gaps and targets per design and pass")
        report.table(frame=tuning.set_index(keys=["holdout_mode", "pass"])[["n_fields_with_targets", "n_targets"]])


def check_ml_tuning(report: Report) -> None:
    if not cfg.ML_VALIDATION_DIR.is_dir():
        return
    report.section("08 ML tuning (2020-2023) and 2024 predictions")
    for path in [cfg.ML_TRAINING_SAMPLE_PATH, cfg.ML_VALIDATION_TARGETS_PATH]:
        if not path.is_file():
            report.check(f"missing {path.name} (stage prepare)")
    missing = [cfg.ml_configuration_name(model, group) for model in cfg.CANDIDATE_ML_MODELS for group in cfg.ML_TUNING_FEATURE_GROUPS
               if not cfg.get_tuning_result_path(model_name=model, feature_group=group).is_file()]
    n_tasks = len(cfg.CANDIDATE_ML_MODELS) * len(cfg.ML_TUNING_FEATURE_GROUPS)
    if missing:
        report.check(f"{len(missing)} of {n_tasks} tuning tasks not finished: {', '.join(missing)}")
    else:
        report.ok(f"all {n_tasks} tuning tasks finished")
    if not cfg.ML_BEST_HYPERPARAMETERS_PATH.is_file():
        report.check("ml_best_hyperparameters.csv missing (stage summarize)")
        return
    best = pd.read_csv(filepath_or_buffer=cfg.ML_BEST_HYPERPARAMETERS_PATH)
    report.info("best mean CV RMSE per model and group (m3/m3), and gain over the reference settings (%):")
    report.table(frame=best.pivot(index="model", columns="feature_group", values="best_cv_rmse").round(decimals=5))
    report.table(frame=best.pivot(index="model", columns="feature_group", values="cv_rmse_gain_percent").round(decimals=1))
    for path in [cfg.ML_VALIDATION_PREDICTION_PATH, cfg.ML_VALIDATION_METRICS_PATH]:
        if not path.is_file():
            report.check(f"missing {path.name} (stage summarize)")


def check_gi_tuning(report: Report) -> None:
    if not cfg.INTERP_VALIDATION_DIR.is_dir():
        return
    report.section("09 GI tuning (2020-2023) and 2024 predictions")
    # 09 writes one tuning file per year, pass, and design.
    expected = [f"gi_tuning_{year}_{pass_name}_{mode}.csv" for year in cfg.GI_TUNING_YEARS for pass_name in cfg.PASSES for mode in cfg.GI_HOLDOUT_MODES]
    missing = [name for name in expected if not (cfg.GI_TUNING_RESULT_DIR / name).is_file()]
    if missing:
        report.check(f"{len(missing)} of {len(expected)} tuning results missing (a design may have no field in some year and pass): "
                     + ", ".join(missing[:8]) + (" ..." if len(missing) > 8 else ""))
    else:
        report.ok(f"all {len(expected)} tuning results (year x pass x design) present")
    if not cfg.GI_SELECTED_HYPERPARAMETERS_PATH.is_file():
        report.check("gi_selected_hyperparameters.csv missing (stage select)")
        return
    selected = pd.read_csv(filepath_or_buffer=cfg.GI_SELECTED_HYPERPARAMETERS_PATH)
    report.info("chosen GI settings per design (tuning RMSE, m3/m3; gain over the earlier settings, %):")
    report.table(frame=selected.set_index(keys=["learner", "holdout_mode"])[["config_id", "tuning_rmse", "reference_tuning_rmse", "rmse_gain_percent", "n_fields"]]
                 .round(decimals=5))
    for pass_name in cfg.PASSES:
        path = cfg.get_gi_validation_prediction_path(pass_name=pass_name)
        if not path.is_file():
            report.check(f"missing {path.name} (stage validate)")
            continue
        predictions = pd.read_csv(filepath_or_buffer=path)
        shares = {learner: float(predictions[learner].notna().mean()) for learner in cfg.GI_BASE_LEARNERS if learner in predictions.columns}
        report.info(f"{pass_name.upper()}: {len(predictions):,} targets; share predicted " + ", ".join(f"{key} {value:.3f}" for key, value in shares.items()))
        for learner, share in shares.items():
            if share < 0.95:
                report.check(f"{learner} predicted only {share:.1%} of the {pass_name.upper()} targets")


def check_comparison(report: Report) -> None:
    if not cfg.COMPARISON_DIR.is_dir():
        return
    report.section("10 comparison and base-model selection")
    if not cfg.BASE_MODEL_SELECTION_PATH.is_file():
        report.check("selected_base_models.json missing")
        return
    selection = json.loads(s=cfg.BASE_MODEL_SELECTION_PATH.read_text(encoding="utf-8"))
    report.ok(f"selection written for {selection['selection_holdout_mode']}: predictor group {selection['predictor_group']}, "
              f"ML models {', '.join(entry['model'] for entry in selection['ml_models'])}")
    table_path = cfg.COMPARISON_DIR / "selection_by_design.csv"
    if table_path.is_file():
        table = pd.read_csv(filepath_or_buffer=table_path)
        report.info("selection of every design (selected models first):")
        report.table(frame=table.set_index(keys=["holdout_mode", "rank"])[["predictor_group", "model", "rmse_2024", "selected"]].round(decimals=5))


# =============================================================================
# Steps 11 to 16
# =============================================================================

def check_meta_features(report: Report) -> None:
    if not cfg.META_FEATURE_DIR.is_dir():
        return
    report.section("11 meta-feature table (2024)")
    if not cfg.META_TRAINING_TABLE_PATH.is_file():
        report.check(f"missing {cfg.META_TRAINING_TABLE_PATH.name}")
        return
    table = pd.read_parquet(path=cfg.META_TRAINING_TABLE_PATH, columns=["file_id", "holdout_mode", "full_inputs_finite", "gate_open", "reduced_inputs_finite"])
    designs = sorted(set(table["holdout_mode"]))
    report.ok(f"{len(table):,} targets in {table['file_id'].nunique()} fields of {', '.join(designs)}; full inputs finite "
              f"{table['full_inputs_finite'].mean():.1%}, gate open {table['gate_open'].mean():.1%}, reduced inputs finite {table['reduced_inputs_finite'].mean():.1%}")
    if designs != [cfg.SELECTION_HOLDOUT_MODE]:
        report.check(f"the table was made for {designs}, but SELECTION_HOLDOUT_MODE is {cfg.SELECTION_HOLDOUT_MODE}; run 11 to 16 again")


def check_stacking(report: Report) -> None:
    if not cfg.STACKING_DIR.is_dir():
        return
    report.section("12 meta-models (2024 out of fold)")
    missing = [f"{stack}_{family}" for family in cfg.META_MODEL_CANDIDATES for stack in STACK_NAMES
               if not cfg.get_meta_model_path(framework=stack, meta_model=family).with_suffix(suffix=".json").is_file()]
    if missing:
        report.check(f"{len(missing)} of {2 * len(cfg.META_MODEL_CANDIDATES)} fitted stacks missing (tune tasks not finished): {', '.join(missing)}")
    else:
        report.ok(f"all {2 * len(cfg.META_MODEL_CANDIDATES)} stacks fitted (full and reduced of every family)")
    if not cfg.STACKING_SELECTION_PATH.is_file():
        report.check("stacking_selection.json missing (stage select)")
        return
    selection = json.loads(s=cfg.STACKING_SELECTION_PATH.read_text(encoding="utf-8"))
    report.ok(f"chosen: {selection['meta_model']} under the {selection['framework']} framework, out-of-fold RMSE {selection['oof_rmse_2024']:.5f}")
    report.info("out-of-fold RMSE of every family under that framework: "
                + ", ".join(f"{family} {value:.5f}" for family, value in selection["oof_rmse_2024_by_family"].items()))
    stale = [f"{stack}_{family}" for family in cfg.META_MODEL_CANDIDATES for stack in STACK_NAMES
             if cfg.get_meta_model_path(framework=stack, meta_model=family).with_suffix(suffix=".json").is_file()
             and json.loads(s=cfg.get_meta_model_path(framework=stack, meta_model=family).with_suffix(suffix=".json").read_text(encoding="utf-8"))
             .get("table_fingerprint") != selection["table_fingerprint"]]
    if stale:
        report.check(f"stacks fitted on another table than the selection: {', '.join(stale)}; run 12 again")
    if selection["selection_holdout_mode"] != cfg.SELECTION_HOLDOUT_MODE or selection["framework"] != cfg.PRODUCTION_STACKING_FRAMEWORK:
        report.check("stacking_selection.json does not match SELECTION_HOLDOUT_MODE or PRODUCTION_STACKING_FRAMEWORK; run 11 to 16 again")


def check_ml_test(report: Report) -> None:
    if not cfg.ML_TEST_DIR.is_dir():
        return
    report.section("13 selected ML models on 2025")
    if cfg.BASE_MODEL_SELECTION_PATH.is_file():
        models = [entry["model"] for entry in json.loads(s=cfg.BASE_MODEL_SELECTION_PATH.read_text(encoding="utf-8"))["ml_models"]]
        missing = [model for model in models if not cfg.get_fitted_ml_model_path(model_name=model).is_file()]
        if missing:
            report.check(f"fitted models missing: {', '.join(missing)}")
        else:
            sizes = ", ".join(f"{model} {cfg.get_fitted_ml_model_path(model_name=model).stat().st_size / 1e6:,.0f} MB" for model in models)
            report.ok(f"fitted models stored ({sizes})")
    metrics_path = cfg.ML_TEST_DIR / "ml_test_metrics_2025.csv"
    if not cfg.ML_TEST_PREDICTION_PATH.is_file() or not metrics_path.is_file():
        report.check("2025 ML predictions or metrics missing")
        return
    metrics = pd.read_csv(filepath_or_buffer=metrics_path)
    report.info("2025 RMSE per design (m3/m3):")
    report.table(frame=metrics[metrics["pass"] == "all"].pivot(index="model", columns="holdout_mode", values="rmse").round(decimals=5))


def check_gi_test(report: Report) -> None:
    if not cfg.INTERP_TEST_DIR.is_dir():
        return
    report.section("14 GI learners on 2025")
    for pass_name in cfg.PASSES:
        path, log_path = cfg.get_gi_test_prediction_path(pass_name=pass_name), cfg.get_gi_test_fit_log_path(pass_name=pass_name)
        if not path.is_file() or not log_path.is_file():
            report.check(f"missing {path.name} or its fit log (task {pass_name.upper()})")
            continue
        predictions = pd.read_csv(filepath_or_buffer=path)
        shares = {learner: float(predictions[learner].notna().mean()) for learner in cfg.GI_BASE_LEARNERS if learner in predictions.columns}
        settings = pd.read_csv(filepath_or_buffer=log_path, keep_default_na=False).query("learner != ''").groupby(by="learner")["config_id"].unique()
        report.info(f"{pass_name.upper()}: {len(predictions):,} targets; share predicted " + ", ".join(f"{key} {value:.3f}" for key, value in shares.items()))
        report.info("      settings " + ", ".join(f"{learner} {'/'.join(ids)}" for learner, ids in settings.items()))
        for learner, share in shares.items():
            if share < 0.95:
                report.check(f"{learner} predicted only {share:.1%} of the 2025 {pass_name.upper()} targets")


def check_stacking_test(report: Report) -> None:
    if not cfg.STACKING_TEST_DIR.is_dir():
        return
    report.section("15 stacking test (2025)")
    metrics_path = cfg.STACKING_TEST_DIR / "stacking_test_metrics_2025.csv"
    if not metrics_path.is_file() or not cfg.STACKING_SELECTION_PATH.is_file():
        report.check("stacking_test_metrics_2025.csv or stacking_selection.json missing")
        return
    selection = json.loads(s=cfg.STACKING_SELECTION_PATH.read_text(encoding="utf-8"))
    name = f"{selection['meta_model']}|{selection['framework']}"
    metrics = pd.read_csv(filepath_or_buffer=metrics_path)
    stack = metrics[(metrics["name"] == name) & (metrics["pass"] == "all") & (metrics["support"] == "all")].set_index(keys="holdout_mode")
    report.info(f"the stack ({name}) on all targets: RMSE, share filled, and routes")
    report.table(frame=stack[["rmse", "n_targets", "share_with_value", "share_full_stack", "share_reduced_stack", "share_fallback"]].round(decimals=5))
    unfilled = stack[stack["share_none"] > 0]
    if not unfilled.empty:
        report.check(f"targets without an accepted value in {', '.join(unfilled.index)} (every route rejected or missing)")


def check_statistics(report: Report) -> None:
    if not cfg.STATISTICAL_ANALYSIS_DIR.is_dir():
        return
    report.section("16 statistics of the 2025 test")
    path = cfg.STATISTICAL_ANALYSIS_DIR / "rmse_intervals_2025.csv"
    if not path.is_file():
        report.check("rmse_intervals_2025.csv missing")
        return
    intervals = pd.read_csv(filepath_or_buffer=path)
    rows = []
    for holdout_mode, part in intervals.groupby(by="holdout_mode", sort=False):
        stack = part[part["method"] == "stack"].iloc[0]
        best = part[part["method"] != "stack"].sort_values(by="rmse").iloc[0]
        rows.append({"design": holdout_mode, "stack": round(stack["rmse"], 5), "best_base": best["method"], "best_base_rmse": round(best["rmse"], 5),
                     "base_minus_stack": round(best["difference_to_stack"], 5),
                     "interval": f"[{best['difference_low']:+.5f}, {best['difference_high']:+.5f}]"})
    report.info("pooled RMSE of the stack and of the best base learner on common support (95% interval of the difference):")
    report.table(frame=pd.DataFrame(data=rows).set_index(keys="design"))


def first_existing(*paths: Path) -> Path | None:
    return next((path for path in paths if path.exists()), None)


def compare_lattice(report: Report, previous_dir: Path, lattice: pd.DataFrame | None) -> None:
    old_path = first_existing(previous_dir / "01_smap_lattice" / "smap_lattice_iowa.parquet",
                              previous_dir / "support" / "smap_lattice" / "smap_lattice_iowa.parquet")
    if old_path is None or lattice is None:
        report.info("lattice: nothing to compare")
        return
    old = pd.read_parquet(path=old_path, columns=[cfg.KEY, "x", "y"]).set_index(keys=cfg.KEY).sort_index()
    new = lattice.set_index(keys=cfg.KEY).sort_index()
    if old.index.equals(new.index) and np.allclose(old[["x", "y"]], new[["x", "y"]], atol=1e-6):
        report.ok("lattice identical to the previous run")
    else:
        report.check(f"lattice differs: {len(old.index.symmetric_difference(new.index))} keys in only one run")


def compare_kriging(report: Report, previous_dir: Path) -> None:
    old_dir = first_existing(previous_dir / "02_iem_point_to_area", previous_dir / "iem_point_to_area")
    if old_dir is None:
        report.info("kriged tables: no previous folder found")
        return
    old_files = {parse_date_from_filename(path=path): path for path in old_dir.glob(pattern="iem_pta_smap_lattice_*.csv")}
    new_files = {parse_date_from_filename(path=path): path for path in cfg.IEM_PTA_DIR.glob(pattern="iem_pta_smap_lattice_*.csv")}
    common = sorted(set(old_files) & set(new_files))
    print(f"  comparing {len(common)} kriged daily tables with the previous run ...")
    summaries = read_all(paths=sorted(cfg.IEM_PTA_DIR.glob(pattern="iem_pta_kriging_summary*.csv")))
    cleaned = set()
    if "n_out_of_range_removed" in summaries.columns:
        affected = summaries[summaries["n_out_of_range_removed"] > 0]
        cleaned = set(zip(pd.to_datetime(affected["date"]).dt.date, affected["variable"] + "_pta"))
    rows = []
    for date in common:
        old = pd.read_csv(filepath_or_buffer=old_files[date], dtype={cfg.KEY: str}).set_index(keys=cfg.KEY).sort_index()
        new = pd.read_csv(filepath_or_buffer=new_files[date], dtype={cfg.KEY: str}).set_index(keys=cfg.KEY).sort_index()
        columns = [column for column in new.columns if column.endswith("_pta") and column in old.columns]
        keys = new.index.intersection(old.index)
        old_values = old.loc[keys, columns].to_numpy(dtype=float)
        new_values = new.loc[keys, columns].to_numpy(dtype=float)
        # Variables whose station values were cleaned by the range check on this
        # date are expected to differ from the previous run; the others are not.
        is_cleaned = np.array([(date.date(), column) in cleaned for column in columns], dtype=bool)
        with np.errstate(invalid="ignore"):
            difference = np.abs(old_values - new_values)
        mismatch = np.isnan(old_values) != np.isnan(new_values)
        row = {"date": date.date(), "n_columns": len(columns), "n_columns_cleaned_by_range_check": int(is_cleaned.sum())}
        for label, selection in [("other", ~is_cleaned), ("cleaned", is_cleaned)]:
            part = difference[:, selection]
            row[f"missing_value_mismatches_{label}"] = int(mismatch[:, selection].sum())
            row[f"max_abs_difference_{label}"] = float(np.nanmax(part)) if part.size and np.isfinite(part).any() else 0.0
        row["max_abs_difference"] = row["max_abs_difference_other"]
        row["missing_value_mismatches"] = row["missing_value_mismatches_other"]
        other_columns = [column for column, flag in zip(columns, is_cleaned) if not flag]
        other_difference = difference[:, ~is_cleaned]
        row["variable_with_max_difference"] = (
            other_columns[int(np.nanargmax(np.nanmax(other_difference, axis=0)))] if other_difference.size and np.isfinite(other_difference).any() else ""
        )
        rows.append(row)
    comparison = pd.DataFrame(data=rows)
    comparison.to_csv(path_or_buf=KRIGED_COMPARISON_PATH, index=False)
    if comparison.empty:
        report.info("kriged tables: no common dates")
        return
    identical = (comparison["max_abs_difference"] <= IDENTICAL_TOLERANCE) & (comparison["missing_value_mismatches"] == 0)
    small = ~identical & (comparison["max_abs_difference"] <= SMALL_DIFFERENCE) & (comparison["missing_value_mismatches"] == 0)
    larger = ~identical & ~small
    text = (f"kriged tables: {len(comparison)} dates compared; variables not touched by the range check are identical on {int(identical.sum())}, "
            f"differ slightly on {int(small.sum())}, and differ more on {int(larger.sum())} dates")
    report.ok(text) if larger.sum() == 0 else report.check(text)
    changed = comparison[(comparison["n_columns_cleaned_by_range_check"] > 0)]
    if len(changed):
        report.info(f"{len(changed)} dates have variables whose station values were cleaned by the range check; those variables "
                    f"differ from the previous run by design (largest difference {changed['max_abs_difference_cleaned'].max():.4g}, raw units)")
    only_one = len(set(old_files) ^ set(new_files))
    if only_one:
        report.info(f"dates in only one run: {only_one}")
    for row in comparison[larger].sort_values(by="max_abs_difference", ascending=False).head(n=MAX_LISTED).itertuples():
        report.info(f"{row.date}: max difference {row.max_abs_difference:.4g} ({row.variable_with_max_difference}), missing-value mismatches {row.missing_value_mismatches}")


def compare_complete_tables(report: Report, previous_dir: Path) -> None:
    old_root = previous_dir / "03_full_smap_iem_data"
    if not old_root.is_dir():
        report.info("complete tables: no previous folder found")
        return
    rows = []
    for pass_name in cfg.PASSES:
        old_files = {path.name: path for path in (old_root / pass_name / "complete").glob(pattern="*.csv")}
        new_files = {path.name: path for path in (cfg.FULL_SMAP_IEM_DIR / pass_name / "complete").glob(pattern="*.csv")}
        common = sorted(set(old_files) & set(new_files))
        print(f"  comparing {len(common)} {pass_name.upper()} complete tables with the previous run ...")
        for name in common:
            old = pd.read_csv(filepath_or_buffer=old_files[name], usecols=[cfg.KEY, cfg.TARGET], dtype={cfg.KEY: str}).set_index(keys=cfg.KEY)
            new = pd.read_csv(filepath_or_buffer=new_files[name], usecols=[cfg.KEY, cfg.TARGET], dtype={cfg.KEY: str}).set_index(keys=cfg.KEY)
            keys = new.index.intersection(old.index)
            old_values = old.loc[keys, cfg.TARGET].to_numpy(dtype=float)
            new_values = new.loc[keys, cfg.TARGET].to_numpy(dtype=float)
            status_mismatch = int((np.isnan(old_values) != np.isnan(new_values)).sum())
            both = np.isfinite(old_values) & np.isfinite(new_values)
            largest = float(np.max(np.abs(old_values[both] - new_values[both]))) if both.any() else 0.0
            rows.append({"file_id": file_id_from_path(pass_name=pass_name, path=new_files[name]), "n_old_observed": int(np.isfinite(old_values).sum()),
                         "n_new_observed": int(np.isfinite(new_values).sum()), "observed_status_mismatches": status_mismatch,
                         "max_abs_difference": largest})
        for name in sorted(set(old_files) ^ set(new_files)):
            rows.append({"file_id": f"{pass_name}/{name}", "n_old_observed": np.nan, "n_new_observed": np.nan,
                         "observed_status_mismatches": np.nan, "max_abs_difference": np.nan,
                         "note": "only in the previous run" if name in old_files else "only in the new run"})
    comparison = pd.DataFrame(data=rows)
    comparison.to_csv(path_or_buf=COMPLETE_COMPARISON_PATH, index=False)
    if comparison.empty:
        report.info("complete tables: nothing compared")
        return
    compared = comparison.dropna(subset=["max_abs_difference"])
    differing = compared[(compared["observed_status_mismatches"] > 0) | (compared["max_abs_difference"] > IDENTICAL_TOLERANCE)]
    text = f"complete tables: {len(compared)} retrievals compared; {len(differing)} differ in observed pixels or values"
    report.ok(text) if differing.empty else report.check(text)
    only_one = comparison[comparison["max_abs_difference"].isna()]
    if len(only_one):
        report.check(f"retrievals in only one run: {len(only_one)} (see {COMPLETE_COMPARISON_PATH.name})")
    for row in differing.head(n=MAX_LISTED).itertuples():
        report.info(f"{row.file_id}: observed {row.n_old_observed} -> {row.n_new_observed}, max value difference {row.max_abs_difference:.3g}")


def compare_holdouts(report: Report, previous_dir: Path) -> None:
    old_paths = {
        "validation": first_existing(previous_dir / "05_gapfill_model_validation" / "holdouts" / f"validation_holdouts_{cfg.VALIDATION_YEAR}.csv"),
        "test": first_existing(previous_dir / "06_selected_methods_test" / "holdouts" / f"test_holdouts_{cfg.TEST_YEAR}.csv"),
    }
    for split, old_path in old_paths.items():
        if old_path is None:
            report.info(f"{split} holdouts: no previous manifest found")
            continue
        old = pd.read_csv(filepath_or_buffer=old_path, usecols=["holdout_mode", "date", "pass", cfg.KEY], dtype={cfg.KEY: str})
        for holdout_mode in ["random_cell", "spatial_block"]:
            new_path = cfg.get_holdout_manifest_path(split=split, holdout_mode=holdout_mode)
            if not new_path.is_file():
                continue
            new = pd.read_csv(filepath_or_buffer=new_path, usecols=["date", "pass", cfg.KEY], dtype={cfg.KEY: str})
            old_targets = set(map(tuple, old.loc[old["holdout_mode"] == holdout_mode, ["date", "pass", cfg.KEY]].to_numpy()))
            new_targets = set(map(tuple, new[["date", "pass", cfg.KEY]].to_numpy()))
            if not old_targets:
                continue
            shared = len(old_targets & new_targets) / len(old_targets)
            text = f"{split} {holdout_mode}: {100 * shared:.1f}% of the previous targets are targets again ({len(old_targets):,} before, {len(new_targets):,} now)"
            if holdout_mode == "random_cell" and shared < 0.999:
                report.check(text + "; random_cell should repeat the earlier draw when the complete tables are unchanged")
            else:
                report.info(text)


# =============================================================================
# Main
# =============================================================================

def main() -> None:
    parser = argparse.ArgumentParser(description="Summary and checks of the outputs of steps 00 to 16.")
    parser.add_argument("--previous-dir", type=Path, default=None,
                        help="folder with the outputs of an earlier run, compared with the new outputs")
    arguments = parser.parse_args()
    cfg.OUTPUT_CHECK_DIR.mkdir(parents=True, exist_ok=True)

    report = Report()
    report.lines += ["Outputs of the SMAP gap-filling workflow, steps 00 to 16", "=" * 78, f"Data folder: {cfg.GAP_FILLING_DIR}"]

    check_settings(report=report)
    lattice = check_lattice(report=report)
    check_kriging(report=report)
    check_complete_tables(report=report)
    check_validation(report=report)
    check_station_analysis(report=report)
    check_screening(report=report)
    check_holdouts(report=report)
    check_tuning_sample(report=report)
    check_ml_tuning(report=report)
    check_gi_tuning(report=report)
    check_comparison(report=report)
    check_meta_features(report=report)
    check_stacking(report=report)
    check_ml_test(report=report)
    check_gi_test(report=report)
    check_stacking_test(report=report)
    check_statistics(report=report)

    if arguments.previous_dir is not None:
        previous_dir = arguments.previous_dir.expanduser().resolve()
        report.section(f"Comparison with the previous run in {previous_dir}")
        if not previous_dir.is_dir():
            report.check(f"previous folder not found: {previous_dir}")
        else:
            compare_lattice(report=report, previous_dir=previous_dir, lattice=lattice)
            compare_kriging(report=report, previous_dir=previous_dir)
            compare_complete_tables(report=report, previous_dir=previous_dir)
            compare_holdouts(report=report, previous_dir=previous_dir)

    report.section("Summary")
    if report.attention:
        report.lines += [f"  {len(report.attention)} item(s) need attention:"] + [f"  - {text}" for text in report.attention]
    else:
        report.lines.append("  Every output that was produced is present and complete.")

    text = "\n".join(report.lines) + "\n"
    REPORT_PATH.write_text(text, encoding="utf-8")
    print(text)
    print(f"Report: {REPORT_PATH}")


if __name__ == "__main__":
    main()
