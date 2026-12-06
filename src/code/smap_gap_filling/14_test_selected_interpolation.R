#!/usr/bin/env Rscript
# 14_test_selected_interpolation.R
#
# Predict the 2025 artificial gaps of every GI design with the three GI base
# learners (ordinary kriging, regression kriging, nearest neighbor), for the
# independent test of the stacks (15, 16).
#
# Which settings are used
#   The settings 09 tuned on SELECTION_HOLDOUT_MODE (in 00_config.py), for every
#   design. These are the settings of the GI predictions the meta-models were
#   trained on (11, 12), and the settings production uses, where the kind of gap
#   is not known in advance. So every 2025 design tests the method exactly as it
#   will be applied; 10 already showed, on 2024, how much tuning on each design
#   separately would change.
#
# Assumptions and constraints
#   - The source pixels of a holdout are every observed pixel of the field that
#     is not a target. Everything a learner estimates (trend, regression,
#     variogram) comes from the source pixels of that field only.
#   - Nothing is tuned here and 2025 never chooses a setting.
#   - whole_field has no source pixels, so it has no GI predictions; the stacks
#     fall back to the ML models there (15).
#   - A learner that fails on a field (too few sources, singular fit) leaves its
#     predictions missing and the fit log says why; nothing is filled in.
#
# Inputs
#   07_holdout_manifests/holdouts_test_2025_<design>.csv            (from 07)
#   09_interpolation_validation/gi_selected_hyperparameters.csv     (from 09 select)
#   03_full_smap_iem_data/<pass>/complete/*.csv                     (from 03)
#
# Outputs (14_interpolation_test/)
#   gi_test_predictions_2025_<pass>.csv   one row per 2025 target and GI design: observed,
#                                         distance to the nearest source, and the prediction
#                                         of every GI learner (read by 15)
#   gi_test_fit_log_2025_<pass>.csv       per field, design, and learner: setting, sources,
#                                         status, variogram, trend used, covariates
#
# Run (from the project root)
#   Rscript src/code/smap_gap_filling/14_test_selected_interpolation.R --pass am
#   Rscript src/code/smap_gap_filling/14_test_selected_interpolation.R --task-index 1
#   The task index is 0 = AM, 1 = PM.

file_argument <- grep("^--file=", commandArgs(trailingOnly = FALSE), value = TRUE)
script_dir <- if (length(file_argument)) dirname(normalizePath(sub("^--file=", "", file_argument[1]))) else getwd()
source(file.path(script_dir, "gapfill_geostat_common.R"))


parse_arguments <- function() {
  arguments <- commandArgs(trailingOnly = TRUE)
  value_of <- function(flag) {
    position <- match(flag, arguments)
    if (is.na(position) || position == length(arguments)) return(NA_character_)
    arguments[position + 1L]
  }
  list(pass = value_of("--pass"), task_index = suppressWarnings(as.integer(value_of("--task-index"))))
}


# Output file of one pass, from a template of 00_config.py.
test_output_path <- function(template, pass_name) {
  file.path(S$INTERP_TEST_DIR, sub("\\{pass_name\\}", pass_name, template))
}


# Write under a temporary name and rename, so a stopped job never leaves a file that looks finished.
write_atomically <- function(table, path) {
  temporary <- paste0(path, ".partial")
  fwrite(table, temporary)
  file.rename(temporary, path)
}


main <- function() {
  arguments <- parse_arguments()
  if (!is.na(arguments$task_index)) {
    if (arguments$task_index < 0L || arguments$task_index >= length(S$PASSES)) stop("--task-index must be 0 to ", length(S$PASSES) - 1L, ".")
    arguments$pass <- S$PASSES[arguments$task_index + 1L]
  }
  if (is.na(arguments$pass) || !(arguments$pass %in% S$PASSES)) stop("Give --pass am, --pass pm, or --task-index.")
  pass_name <- arguments$pass
  dir.create(S$INTERP_TEST_DIR, recursive = TRUE, showWarnings = FALSE)

  # One frozen setting per learner: the one tuned on SELECTION_HOLDOUT_MODE.
  selection <- read_gi_selection()
  frozen <- lapply(S$GI_BASE_LEARNERS, function(learner_name) tuned_setting(selection, learner_name, S$SELECTION_HOLDOUT_MODE))
  names(frozen) <- S$GI_BASE_LEARNERS
  label <- paste0("tuned_on_", S$SELECTION_HOLDOUT_MODE)
  runs_of_design <- function(holdout_mode_name) {
    lapply(S$GI_BASE_LEARNERS, function(learner_name) list(learner = learner_name, setting = frozen[[learner_name]],
                                                           column = learner_name, label = label))
  }

  manifest <- rbindlist(lapply(S$GI_HOLDOUT_MODES, function(mode) read_manifest(test_manifest_path(mode))), fill = TRUE)
  manifest <- manifest[pass == pass_name]
  if (nrow(manifest) == 0L) stop("No 2025 ", toupper(pass_name), " targets in the test manifests of 07.")
  cat(sprintf("14 test: %d %s, %d fields, %d targets over %s, %d cores\n", S$TEST_YEAR, toupper(pass_name), uniqueN(manifest$file_id),
              nrow(manifest), paste(S$GI_HOLDOUT_MODES, collapse = ", "), available_cores()))
  for (learner_name in S$GI_BASE_LEARNERS) {
    setting <- frozen[[learner_name]]
    # Only the hyperparameters this learner has (ordinary kriging has no covariates, regression kriging no trend).
    used <- vapply(setting, function(value) length(value) == 1L && !is.na(value) && nzchar(as.character(value)), logical(1))
    shown <- if (any(used)) paste(names(setting)[used], unlist(setting[used]), sep = " = ", collapse = ", ") else "k = 1"
    cat(sprintf("  %-28s %s (tuned on %s)\n", learner_name, shown, S$SELECTION_HOLDOUT_MODE))
  }

  started <- Sys.time()
  result <- predict_manifest(manifest, runs_of_design)
  prediction_path <- test_output_path(S$GI_TEST_PREDICTION_TEMPLATE, pass_name)
  log_path <- test_output_path(S$GI_TEST_FIT_LOG_TEMPLATE, pass_name)
  write_atomically(result$predictions, prediction_path)
  write_atomically(result$log, log_path)
  minutes <- as.numeric(difftime(Sys.time(), started, units = "mins"))
  cat(sprintf("  %d target rows -> %s\n  fit log -> %s (%.1f min)\n", nrow(result$predictions), prediction_path, log_path, minutes))
  print_prediction_summary(result$predictions, S$GI_BASE_LEARNERS)
}


main()
