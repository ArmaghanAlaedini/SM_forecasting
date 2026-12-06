#!/usr/bin/env Rscript
# 09_interpolation_validation.R
#
# Tune the hyperparameters of the geostatistical interpolation (GI) base
# learners on 2020-2023 artificial gaps, then predict the 2024 artificial gaps
# of every GI design with the settings tuned on that design.
#
# The learners (code in gapfill_geostat_common.R)
#   centroid_ordinary_kriging   ordinary kriging of the source pixels at the
#                               target centroids, after removing a coordinate
#                               trend when it is significant
#   regression_kriging          a regression on the field's most correlated IEM
#                               covariates plus ordinary kriging of its residuals
#   nearest_neighbor_same_day   the value of the nearest source pixel (k = 1)
#
# Parameters and hyperparameters
#   Parameters are estimated again for every date-pass field from its own
#   source pixels: the variogram nugget, partial sill, and range, and the trend
#   or regression coefficients. Hyperparameters are the same for every field
#   and are tuned here: the variogram family, the number of nearest source
#   pixels in each prediction (nmax), the trend of ordinary kriging, and the
#   number of covariates of regression kriging. Nearest neighbor stays k = 1 and
#   has nothing to tune.
#
# Stages
#   tune      one year and one pass of the 2020-2023 tuning sample of 07. Every
#             combination of the grids in 00_config.py predicts the hidden pixels
#             of every sampled field, design by design; the error sums are
#             written per field, one file per design.
#   select    pools all years and passes ("pooled tuning"). For every learner
#             and design, the combination with the lowest RMSE over the fields
#             where every combination of that learner ran is chosen. The
#             settings of the earlier paper are scored on the same fields.
#   validate  one pass of 2024: every GI design's targets are predicted by each
#             learner with the settings tuned on that design (and, for the two
#             kriging learners, also with the earlier settings, so the gain from
#             tuning can be measured on 2024).
#
# Assumptions and constraints
#   - The source pixels of a holdout are every observed pixel of the field that
#     is not a target. Everything a learner estimates (trend, regression,
#     variogram) comes from the source pixels only, so a hidden value never
#     informs its own prediction. The detrended columns of the complete tables
#     (fitted by 03_detrend_check.r on every observed pixel) are therefore not
#     used here.
#   - Each design is tuned on its own: the best nmax or trend for pixels next to
#     a source (random cell) can differ from the best for pixels 20 pixels from
#     any source (swath cut 20 px).
#   - Pooled tuning: one setting per learner and design for all years and both
#     passes, chosen on the error sums of all tuning fields together.
#   - A combination is compared only on the fields where every combination of
#     its learner predicted every target, so a combination that fails on hard
#     fields is not rewarded for skipping them.
#   - The tuning sample comes from 2020-2023 only; 2024 and 2025 never choose a
#     setting.
#
# Reusing finished work
#   tune writes tuning/gi_tuning_<year>_<pass>_<design>.csv. A design whose file
#   exists and covers exactly the fields and targets of the current tuning
#   manifest with every combination of the current grids is skipped, so a task
#   that ran out of time is simply resubmitted. Results of the earlier version
#   (one file per year and pass, tuning/gi_tuning_<year>_<pass>.csv) are reused
#   for a design under the same check, so after 07 added the swath cuts only the
#   new designs are computed (the random cell and spatial block tuning fields of
#   07 did not change). The earlier files are only read, never changed.
#
# Inputs
#   07_holdout_manifests/holdouts_tuning_2020-2023_<design>.csv   (from 07)
#   07_holdout_manifests/holdouts_validation_2024_<design>.csv    (from 07)
#   03_full_smap_iem_data/<pass>/complete/*.csv                   (from 03)
#
# Outputs (09_interpolation_validation/)
#   tuning/gi_tuning_<year>_<pass>_<design>.csv   one row per field and combination: error sums,
#                                                 variogram fit status, trend used, covariates
#   gi_tuning_summary.csv                         every combination per learner and design: pooled
#                                                 RMSE, MAE, bias, fields, failures
#   gi_selected_hyperparameters.csv               the chosen combination per learner and design,
#                                                 with the earlier settings' RMSE and the gain
#   predictions/gi_validation_predictions_2024_<pass>.csv   one row per 2024 target and design:
#       observed and the prediction of every learner (tuned) and of the two
#       kriging learners with the earlier settings (<learner>_reference)
#   predictions/gi_validation_fit_log_2024_<pass>.csv       per field, design, and learner:
#       sources, status, variogram (nugget, partial sill, range; fitted, fitted with a
#       warning, fitted but rising over the whole field (unbounded), or starting values),
#       trend used, covariates
#
# Run (from the project root)
#   Rscript src/code/smap_gap_filling/09_interpolation_validation.R --stage tune --year 2021 --pass am
#   Rscript src/code/smap_gap_filling/09_interpolation_validation.R --stage tune --task-index 3
#   Rscript src/code/smap_gap_filling/09_interpolation_validation.R --stage select
#   Rscript src/code/smap_gap_filling/09_interpolation_validation.R --stage validate --pass pm
#   The tune task index runs over years (outer) and passes (inner): 0 = 2020 AM,
#   1 = 2020 PM, ..., 7 = 2023 PM. The validate task index is 0 = AM, 1 = PM.

file_argument <- grep("^--file=", commandArgs(trailingOnly = FALSE), value = TRUE)
script_dir <- if (length(file_argument)) dirname(normalizePath(sub("^--file=", "", file_argument[1]))) else getwd()
source(file.path(script_dir, "gapfill_geostat_common.R"))


# =============================================================================
# Arguments and paths
# =============================================================================

parse_arguments <- function() {
  arguments <- commandArgs(trailingOnly = TRUE)
  value_of <- function(flag) {
    position <- match(flag, arguments)
    if (is.na(position) || position == length(arguments)) return(NA_character_)
    arguments[position + 1L]
  }
  list(
    stage = value_of("--stage"),
    year = suppressWarnings(as.integer(value_of("--year"))),
    pass = value_of("--pass"),
    task_index = suppressWarnings(as.integer(value_of("--task-index")))
  )
}


tuning_result_path <- function(year_value, pass_name, holdout_mode) {
  file.path(S$GI_TUNING_RESULT_DIR, sprintf("gi_tuning_%d_%s_%s.csv", year_value, pass_name, holdout_mode))
}

# One file per year and pass, written by the earlier version of this script.
earlier_tuning_result_path <- function(year_value, pass_name) {
  file.path(S$GI_TUNING_RESULT_DIR, sprintf("gi_tuning_%d_%s.csv", year_value, pass_name))
}


# Every combination id the current grids produce, per learner.
expected_config_ids <- function() {
  ok <- expand.grid(model = S$GI_TUNING_VARIOGRAM_MODELS, nmax = as.integer(S$GI_TUNING_NMAX), trend = S$GI_TUNING_OK_TRENDS, stringsAsFactors = FALSE)
  rk <- expand.grid(model = S$GI_TUNING_VARIOGRAM_MODELS, nmax = as.integer(S$GI_TUNING_NMAX), covariates = as.integer(S$GI_TUNING_RK_MAX_COVARIATES),
                    stringsAsFactors = FALSE)
  list(
    centroid_ordinary_kriging = sprintf("ok_%s_nmax%d_%s", ok$model, ok$nmax, ok$trend),
    regression_kriging = sprintf("rk_%s_nmax%d_cov%d", rk$model, rk$nmax, rk$covariates),
    nearest_neighbor_same_day = "nn_k1"
  )
}


error_sums <- function(observed, prediction) {
  valid <- is.finite(observed) & is.finite(prediction)
  error <- prediction[valid] - observed[valid]
  list(n_predicted = sum(valid), sse = sum(error^2), sum_error = sum(error), sum_abs_error = sum(abs(error)))
}


# =============================================================================
# Stage: tune
# =============================================================================

# Every combination of every learner on one field and one design.
tune_one_field <- function(file_id, manifest_rows) {
  table <- tryCatch(read_field_table(file_id), error = function(e) e)
  base <- list(year = manifest_rows$year[1], pass = manifest_rows$pass[1], date = as.character(manifest_rows$date[1]),
               file_id = file_id, holdout_mode = manifest_rows$holdout_mode[1], n_targets = nrow(manifest_rows))
  if (inherits(table, "error")) {
    return(as.data.table(c(base, list(learner = "", config_id = "", status = paste("failed:", conditionMessage(table))))))
  }
  parts <- split_field(table, manifest_rows)
  results <- c(
    predict_nearest_neighbor(parts$source, parts$target),
    predict_ordinary_kriging_grid(parts$source, parts$target, S$GI_TUNING_VARIOGRAM_MODELS, S$GI_TUNING_NMAX, S$GI_TUNING_OK_TRENDS),
    predict_regression_kriging_grid(parts$source, parts$target, S$GI_TUNING_VARIOGRAM_MODELS, S$GI_TUNING_NMAX, S$GI_TUNING_RK_MAX_COVARIATES)
  )
  rows <- lapply(results, function(result) {
    info <- result$info
    c(
      base,
      list(n_sources = nrow(parts$source), learner = result$config$learner, config_id = config_id(result$config),
           variogram_model = result$config$variogram_model, nmax = result$config$nmax, trend = result$config$trend,
           max_covariates = result$config$max_covariates, status = result$status),
      error_sums(parts$target$observed, result$prediction),
      list(variogram_fitted = if (is.null(info$variogram_fitted)) NA else info$variogram_fitted,
           variogram_status = if (is.null(info$variogram_status)) "" else info$variogram_status,
           range_m = if (is.null(info$range_m)) NA_real_ else info$range_m,
           trend_used = if (is.null(info$trend_used)) NA else info$trend_used,
           covariates = if (is.null(info$covariates)) "" else info$covariates)
    )
  })
  rbindlist(rows, fill = TRUE)
}


# TRUE when a results table holds every field and target count of the manifest,
# each with every combination of the current grids (failed combinations count:
# they were tried).
results_cover_manifest <- function(results, manifest_rows) {
  if (is.null(results) || nrow(results) == 0L) return(FALSE)
  wanted <- manifest_rows[, .(n_targets = as.integer(.N)), by = file_id]
  found <- unique(results[, .(file_id = as.character(file_id), n_targets = as.integer(n_targets))])
  # fsetequal compares the two tables as sets of rows: the same fields with the same target counts.
  if (!fsetequal(wanted, found)) return(FALSE)
  expected <- unlist(expected_config_ids(), use.names = FALSE)
  per_field <- results[nzchar(config_id), .(complete = setequal(unique(config_id), expected)), by = file_id]
  nrow(per_field) == nrow(wanted) && all(per_field$complete)
}


stage_tune <- function(year_value, pass_name) {
  dir.create(S$GI_TUNING_RESULT_DIR, recursive = TRUE, showWarnings = FALSE)
  cores <- available_cores()
  earlier_path <- earlier_tuning_result_path(year_value, pass_name)
  earlier <- if (file.exists(earlier_path)) fread(earlier_path, colClasses = list(character = "file_id")) else NULL
  cat(sprintf("09 tune: %d %s, %d cores, designs %s\n", year_value, toupper(pass_name), cores, paste(S$GI_HOLDOUT_MODES, collapse = ", ")))

  for (holdout_mode_name in S$GI_HOLDOUT_MODES) {
    manifest <- read_manifest(tuning_manifest_path(holdout_mode_name))[year == year_value & pass == pass_name]
    path <- tuning_result_path(year_value, pass_name, holdout_mode_name)
    if (nrow(manifest) == 0L) {
      cat(sprintf("  %-14s no tuning field in this year and pass\n", holdout_mode_name))
      next
    }
    if (file.exists(path) && results_cover_manifest(fread(path, colClasses = list(character = "file_id")), manifest)) {
      cat(sprintf("  %-14s already done (%s)\n", holdout_mode_name, basename(path)))
      next
    }
    if (!is.null(earlier) && results_cover_manifest(earlier[holdout_mode == holdout_mode_name], manifest)) {
      fwrite(earlier[holdout_mode == holdout_mode_name], path)
      cat(sprintf("  %-14s reused from %s (same fields, targets, and grid)\n", holdout_mode_name, basename(earlier_path)))
      next
    }

    file_ids <- sort(unique(manifest$file_id))
    started <- Sys.time()
    # One field per worker; mc.preschedule = FALSE hands out the next field as
    # soon as a worker is free, because fields differ a lot in size.
    results <- parallel::mclapply(file_ids, function(fid) tune_one_field(fid, manifest[file_id == fid]),
                                  mc.cores = cores, mc.preschedule = FALSE)
    failed <- vapply(results, function(result) inherits(result, "try-error"), logical(1))
    if (any(failed)) stop("Tuning failed for ", sum(failed), " field(s) of ", holdout_mode_name, ", for example: ", as.character(results[[which(failed)[1]]]))
    table <- rbindlist(results, fill = TRUE)
    # Written to a temporary name first, so a stopped job never leaves a partial file that looks finished.
    temporary <- paste0(path, ".partial")
    fwrite(table, temporary)
    file.rename(temporary, path)
    minutes <- as.numeric(difftime(Sys.time(), started, units = "mins"))
    cat(sprintf("  %-14s %d fields, %d rows (%.1f min)\n", holdout_mode_name, length(file_ids), nrow(table), minutes))
  }
}


# =============================================================================
# Stage: select
# =============================================================================

read_tuning_results <- function() {
  expected <- CJ(year = as.integer(S$GI_TUNING_YEARS), pass = S$PASSES, holdout_mode = S$GI_HOLDOUT_MODES, sorted = FALSE)
  expected[, path := tuning_result_path(year, pass, holdout_mode), by = seq_len(nrow(expected))]
  # A design may have no tuning field in some year and pass (for example no
  # field with a usable swath edge); its file is then legitimately missing.
  # Any other missing file means a tune task did not finish.
  really_missing <- character()
  for (index in which(!file.exists(expected$path))) {
    case <- expected[index]
    tuning_fields <- read_manifest(tuning_manifest_path(case$holdout_mode))
    if (nrow(tuning_fields[year == case$year & pass == case$pass]) > 0L) {
      really_missing <- c(really_missing, sprintf("%d %s %s", case$year, case$pass, case$holdout_mode))
    }
  }
  if (length(really_missing)) {
    stop("Tuning results missing for ", length(really_missing), " year-pass-design case(s): ",
         paste(really_missing, collapse = ", "), ". Run --stage tune for them first.")
  }
  paths <- expected[file.exists(path), path]
  rbindlist(lapply(paths, fread, colClasses = list(character = "file_id")), fill = TRUE)
}


stage_select <- function() {
  results <- read_tuning_results()
  results <- results[nzchar(learner)]
  results[, complete := status == "ok" & n_predicted == n_targets]
  cat(sprintf("09 select: %d result rows over %d fields\n", nrow(results), uniqueN(results$file_id)))

  summaries <- list()
  selected <- list()
  for (learner_name in S$GI_BASE_LEARNERS) {
    for (holdout_mode_name in S$GI_HOLDOUT_MODES) {
      subset <- results[learner == learner_name & holdout_mode == holdout_mode_name]
      if (nrow(subset) == 0L) next
      n_configs <- uniqueN(subset$config_id)
      # Fields where every combination of this learner predicted every target.
      by_case <- subset[, .(all_complete = all(complete) && .N == n_configs), by = .(file_id, holdout_mode)]
      common <- by_case[all_complete == TRUE, .(file_id)]
      # Error sums are added over the fields, so every target counts once (RMSE
      # over all pooled targets, not a mean of field RMSEs).
      pooled <- subset[common, on = "file_id", nomatch = NULL][
        , .(n_fields = .N, n_targets = sum(n_predicted), rmse = sqrt(sum(sse) / sum(n_predicted)),
            mae = sum(sum_abs_error) / sum(n_predicted), bias = sum(sum_error) / sum(n_predicted),
            share_variogram_fitted = mean(as.logical(variogram_fitted), na.rm = TRUE)),
        by = .(learner, holdout_mode, config_id, variogram_model, nmax, trend, max_covariates)]
      coverage <- subset[, .(n_fields_tried = .N, n_fields_failed = sum(!complete)), by = .(config_id)]
      pooled <- coverage[pooled, on = "config_id"]
      pooled[, n_fields_with_every_combination := nrow(common)]
      pooled[, is_reference := config_id == reference_config_id(learner_name)]
      # Ties go to the smaller nmax (the simpler, faster setting).
      setorder(pooled, rmse, nmax, config_id)
      pooled[, rank := seq_len(.N)]
      summaries[[length(summaries) + 1L]] <- pooled
      if (nrow(pooled) == 0L) next
      best <- pooled[1]
      reference <- pooled[is_reference == TRUE]
      reference_rmse <- if (nrow(reference)) reference$rmse[1] else NA_real_
      # A chosen value at the end of its grid means a value beyond the grid might fit better.
      at_edge <- character()
      if (learner_name %in% S$KRIGING_BASE_LEARNERS) {
        if (best$nmax == max(S$GI_TUNING_NMAX)) at_edge <- c(at_edge, "nmax")
        if (learner_name == "regression_kriging" && best$max_covariates == max(S$GI_TUNING_RK_MAX_COVARIATES)) at_edge <- c(at_edge, "max_covariates")
      }
      selected[[length(selected) + 1L]] <- data.table(
        learner = learner_name, holdout_mode = holdout_mode_name, config_id = best$config_id,
        at_grid_edge = paste(at_edge, collapse = ";"),
        variogram_model = best$variogram_model, nmax = best$nmax, trend = best$trend, max_covariates = best$max_covariates,
        tuning_rmse = best$rmse, tuning_mae = best$mae, tuning_bias = best$bias,
        reference_config_id = reference_config_id(learner_name), reference_tuning_rmse = reference_rmse,
        rmse_gain_percent = 100 * (reference_rmse - best$rmse) / reference_rmse,
        n_fields = best$n_fields, n_targets = best$n_targets
      )
    }
  }
  summary_table <- rbindlist(summaries, fill = TRUE)
  selected_table <- rbindlist(selected, fill = TRUE)
  fwrite(summary_table, S$GI_TUNING_SUMMARY_PATH)
  fwrite(selected_table, S$GI_SELECTED_HYPERPARAMETERS_PATH)
  cat("  ", S$GI_TUNING_SUMMARY_PATH, "\n  ", S$GI_SELECTED_HYPERPARAMETERS_PATH, "\n\n", sep = "")
  print(selected_table[, .(learner, holdout_mode, config_id, tuning_rmse = round(tuning_rmse, 5),
                           reference = round(reference_tuning_rmse, 5), gain_pct = round(rmse_gain_percent, 1), n_fields)])
  edges <- selected_table[nzchar(at_grid_edge)]
  if (nrow(edges)) {
    cat("\nNote: these choices sit at the largest value tried; a larger value in the 00_config.py grid might fit better:\n")
    for (index in seq_len(nrow(edges))) cat(sprintf("  %s on %s: %s\n", edges$learner[index], edges$holdout_mode[index], edges$at_grid_edge[index]))
  }
}


# =============================================================================
# Stage: validate
# =============================================================================

stage_validate <- function(pass_name) {
  dir.create(S$GI_VALIDATION_PREDICTION_DIR, recursive = TRUE, showWarnings = FALSE)
  selection <- read_gi_selection()
  manifest <- rbindlist(lapply(S$GI_HOLDOUT_MODES, function(mode) read_manifest(validation_manifest_path(mode))), fill = TRUE)
  manifest <- manifest[pass == pass_name]
  cat(sprintf("09 validate: %d %s, %d fields, %d targets over %s, %d cores\n", S$VALIDATION_YEAR, toupper(pass_name),
              uniqueN(manifest$file_id), nrow(manifest), paste(S$GI_HOLDOUT_MODES, collapse = ", "), available_cores()))
  # Each learner with the settings tuned on the design; the kriging learners
  # also with the earlier settings (columns <learner>_reference).
  runs_of_design <- function(holdout_mode_name) {
    runs <- list()
    for (learner_name in S$GI_BASE_LEARNERS) {
      runs[[length(runs) + 1L]] <- list(learner = learner_name, setting = tuned_setting(selection, learner_name, holdout_mode_name),
                                        column = learner_name, label = "tuned")
      if (learner_name %in% S$KRIGING_BASE_LEARNERS) {
        runs[[length(runs) + 1L]] <- list(learner = learner_name, setting = reference_setting(learner_name),
                                          column = paste0(learner_name, "_reference"), label = "reference")
      }
    }
    runs
  }
  started <- Sys.time()
  result <- predict_manifest(manifest, runs_of_design)
  prediction_path <- file.path(S$GI_VALIDATION_PREDICTION_DIR, sub("\\{pass_name\\}", pass_name, S$GI_VALIDATION_PREDICTION_TEMPLATE))
  log_path <- file.path(S$GI_VALIDATION_PREDICTION_DIR, sub("\\{pass_name\\}", pass_name, S$GI_VALIDATION_FIT_LOG_TEMPLATE))
  fwrite(result$predictions, prediction_path)
  fwrite(result$log, log_path)
  minutes <- as.numeric(difftime(Sys.time(), started, units = "mins"))
  cat(sprintf("  %d target rows -> %s\n  fit log -> %s (%.1f min)\n", nrow(result$predictions), prediction_path, log_path, minutes))
  print_prediction_summary(result$predictions, c(S$GI_BASE_LEARNERS, paste0(S$KRIGING_BASE_LEARNERS, "_reference")))
}


# =============================================================================
# Main
# =============================================================================

arguments <- parse_arguments()
if (is.na(arguments$stage)) stop("Give --stage tune, select, or validate.")
if (arguments$stage == "tune") {
  if (!is.na(arguments$task_index)) {
    combinations <- expand.grid(pass = S$PASSES, year = S$GI_TUNING_YEARS, stringsAsFactors = FALSE)
    if (arguments$task_index < 0L || arguments$task_index >= nrow(combinations)) stop("--task-index must be 0 to ", nrow(combinations) - 1L, ".")
    arguments$year <- as.integer(combinations$year[arguments$task_index + 1L])
    arguments$pass <- combinations$pass[arguments$task_index + 1L]
  }
  if (is.na(arguments$year) || is.na(arguments$pass)) stop("--stage tune needs --year and --pass, or --task-index.")
  stage_tune(arguments$year, arguments$pass)
} else if (arguments$stage == "select") {
  stage_select()
} else if (arguments$stage == "validate") {
  if (!is.na(arguments$task_index)) arguments$pass <- S$PASSES[arguments$task_index + 1L]
  if (is.na(arguments$pass)) stop("--stage validate needs --pass or --task-index.")
  stage_validate(arguments$pass)
} else {
  stop("Unknown stage: ", arguments$stage)
}
