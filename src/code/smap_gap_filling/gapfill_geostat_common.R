#!/usr/bin/env Rscript
# gapfill_geostat_common.R
#
# Shared code of the geostatistical interpolation (GI) base learners, used by
# 09 (tuning and 2024 validation), 14 (2025 test), and later production, so
# every stage predicts the same way.
#
# The three learners
#   centroid_ordinary_kriging   ordinary kriging of the field's source pixels at
#                               the target centroids, after removing a coordinate
#                               trend (linear or quadratic) when it is significant
#   regression_kriging          least-squares regression of soil moisture on the
#                               field's most correlated IEM covariates, plus
#                               ordinary kriging of the regression residuals
#   nearest_neighbor_same_day   the value of the nearest source pixel (k = 1)
#
# Parameters (estimated for every field from its own source pixels)
#   variogram nugget, partial sill, and range: weighted least squares fit of the
#   sample variogram (gstat::fit.variogram); trend and regression coefficients:
#   least squares. If the variogram fit fails or gives an implausible model
#   (negative or zero sill, non-finite range, singular fit), the starting
#   variogram is used and the fit log says so.
# Hyperparameters (the same for every field; tuned by 09)
#   variogram_model   "Sph", "Exp", or "Mat" (Matern with kappa MATERN_KAPPA)
#   nmax              number of nearest source pixels used in each prediction
#   trend             ordinary kriging: "none", "linear", or "quadratic"
#   max_covariates    regression kriging: number of covariates in the trend
#
# All settings come from the table written by 00_config.py
# (00_workflow_settings/workflow_settings_for_r.csv).

suppressPackageStartupMessages({
  library(data.table)
  library(gstat)
})


# =============================================================================
# Settings
# =============================================================================

find_script_dir <- function() {
  file_argument <- grep("^--file=", commandArgs(trailingOnly = FALSE), value = TRUE)
  if (length(file_argument) > 0L) {
    return(dirname(normalizePath(sub("^--file=", "", file_argument[1]), mustWork = TRUE)))
  }
  normalizePath(getwd(), mustWork = TRUE)
}


find_settings_file <- function() {
  project_root <- Sys.getenv("SMAP_PROJECT_ROOT", unset = "")
  if (!nzchar(project_root)) {
    # This file lives in <project root>/src/code/smap_gap_filling.
    project_root <- normalizePath(file.path(find_script_dir(), "..", "..", ".."), mustWork = TRUE)
  }
  data_root <- Sys.getenv("SMAP_DATA_ROOT", unset = file.path(project_root, "src", "data"))
  path <- file.path(data_root, "processed", "smap_gap_filling", "00_workflow_settings", "workflow_settings_for_r.csv")
  if (!file.exists(path)) {
    stop("Missing ", path, ". Run any Python step (or python 00_config.py) once to write it.")
  }
  path
}


read_settings <- function() {
  table <- fread(find_settings_file(), colClasses = "character")
  settings <- list()
  for (index in seq_len(nrow(table))) {
    name <- table$setting[index]
    value <- table$value[index]
    type <- table$type[index]
    items <- if (grepl("_list$", type)) strsplit(value, ";", fixed = TRUE)[[1]] else value
    settings[[name]] <- switch(
      sub("_list$", "", type),
      integer = as.integer(items),
      number = as.numeric(items),
      logical = as.logical(items),
      items
    )
  }
  settings
}

S <- read_settings()
TARGET <- S$TARGET
KEY <- S$KEY


available_cores <- function() {
  slurm <- suppressWarnings(as.integer(Sys.getenv("SLURM_CPUS_PER_TASK", unset = "")))
  if (is.finite(slurm) && slurm > 0L) return(slurm)
  max(1L, parallel::detectCores(logical = TRUE), na.rm = TRUE)
}


# =============================================================================
# Reading
# =============================================================================

complete_file_path <- function(file_id) {
  parts <- strsplit(file_id, "/", fixed = TRUE)[[1]]
  file.path(S$FULL_SMAP_IEM_DIR, parts[1], "complete", parts[2])
}


read_field_table <- function(file_id) {
  path <- complete_file_path(file_id)
  header <- names(fread(path, nrows = 0L))
  wanted <- intersect(c(KEY, TARGET, "x", "y", S$RK_CANDIDATE_COVARIATES), header)
  table <- fread(path, select = wanted, colClasses = list(character = KEY))
  for (column in setdiff(wanted, KEY)) set(table, j = column, value = suppressWarnings(as.numeric(table[[column]])))
  table[is.finite(get(TARGET)) & is.finite(x) & is.finite(y)]
}


read_manifest <- function(path) {
  if (!file.exists(path)) stop("Missing ", path, ". Run 07 first.")
  manifest <- fread(path, colClasses = list(character = KEY))
  manifest[, observed := as.numeric(observed)]
  manifest
}


# Manifest file of one design, from the same template 00_config.py uses.
manifest_path <- function(split, year_text, holdout_mode) {
  file_name <- sub("\\{split\\}", split, S$HOLDOUT_FILE_TEMPLATE)
  file_name <- sub("\\{year\\}", year_text, file_name)
  file_name <- sub("\\{holdout_mode\\}", holdout_mode, file_name)
  file.path(S$HOLDOUT_DIR, file_name)
}

tuning_manifest_path <- function(holdout_mode) {
  manifest_path(S$GI_TUNING_SPLIT, paste0(min(S$GI_TUNING_YEARS), "-", max(S$GI_TUNING_YEARS)), holdout_mode)
}

validation_manifest_path <- function(holdout_mode) {
  manifest_path("validation", as.character(S$VALIDATION_YEAR), holdout_mode)
}

test_manifest_path <- function(holdout_mode) {
  manifest_path("test", as.character(S$TEST_YEAR), holdout_mode)
}


# =============================================================================
# Pieces of the learners
# =============================================================================

coordinate_features <- function(x, y, center_km, trend) {
  x0 <- x / 1000.0 - center_km[1]
  y0 <- y / 1000.0 - center_km[2]
  if (trend == "linear") return(data.frame(x0 = x0, y0 = y0))
  data.frame(x0 = x0, y0 = y0, x2 = x0^2, y2 = y0^2, xy = x0 * y0)
}


# Fit a linear or quadratic coordinate trend and keep it only when significant.
fit_coordinate_trend <- function(source, trend) {
  if (trend == "none") return(list(used = FALSE, trend = "none"))
  center_km <- c(mean(source$x) / 1000.0, mean(source$y) / 1000.0)
  features <- coordinate_features(source$x, source$y, center_km, trend)
  data <- cbind(data.frame(z = source[[TARGET]]), features)
  model <- tryCatch(lm(z ~ ., data = data), error = function(e) NULL)
  if (is.null(model)) return(list(used = FALSE, trend = trend))
  summary_model <- summary(model)
  f <- summary_model$fstatistic
  p_value <- if (!is.null(f)) stats::pf(f[1], f[2], f[3], lower.tail = FALSE) else NA_real_
  r_squared <- summary_model$r.squared
  used <- is.finite(p_value) && is.finite(r_squared) &&
    p_value < S$CENTROID_OK_TREND_MAX_PVALUE && r_squared > S$CENTROID_OK_TREND_MIN_R_SQUARED
  list(used = used, trend = trend, model = model, center_km = center_km, p_value = p_value, r_squared = r_squared)
}


predict_coordinate_trend <- function(fit, x, y) {
  if (!isTRUE(fit$used)) return(rep(0.0, length(x)))
  as.numeric(predict(fit$model, newdata = coordinate_features(x, y, fit$center_km, fit$trend)))
}


# Fit one variogram family to residuals by weighted least squares.
# For a well-conditioned fit, the residuals are divided by their standard
# deviation and the coordinates are in km; kriging uses the same scaling and the
# predictions are scaled back, so the result is the same kriging, only fitted
# more reliably. The fit is kept when its sills are finite and not negative, its
# structural sill and range are positive and finite, and gstat did not call it
# singular; otherwise the starting values are used. A warning (for example slow
# convergence) alone does not discard a fit that passes these checks. A range
# beyond twice the extent of the source pixels means the variogram keeps rising
# over the whole field (a drift); such a fit is kept, because inside the field it
# describes the data, and the log calls it "fitted_unbounded".
fit_variogram <- function(residual, x, y, variogram_model) {
  scale <- stats::sd(residual)
  if (!is.finite(scale) || scale <= 0) stop("residual variance is not positive")
  nugget_fraction <- S$VARIOGRAM_INITIAL_NUGGET_FRACTION
  kappa <- if (variogram_model == "Mat") S$MATERN_KAPPA else 0.5
  initial <- gstat::vgm(
    psill = 1.0 - nugget_fraction,
    model = variogram_model,
    range = S$VARIOGRAM_INITIAL_RANGE_M / 1000.0,
    nugget = nugget_fraction,
    kappa = kappa
  )
  data <- data.frame(z = residual / scale, x = x / 1000.0, y = y / 1000.0)
  sample_variogram <- suppressWarnings(gstat::variogram(z ~ 1, locations = ~ x + y, data = data))
  extent_km <- sqrt(diff(range(data$x))^2 + diff(range(data$y))^2)
  fitted <- NULL
  warned <- FALSE
  if (!is.null(sample_variogram) && nrow(sample_variogram) >= 3L) {
    invisible(utils::capture.output(
      fitted <- withCallingHandlers(
        tryCatch(gstat::fit.variogram(sample_variogram, initial, fit.kappa = FALSE), error = function(e) NULL),
        warning = function(w) {
          warned <<- TRUE
          invokeRestart("muffleWarning")
        }
      )
    ))
  }
  structural <- if (is.null(fitted)) logical() else fitted$model != "Nug"
  ok <- !is.null(fitted) && !isTRUE(attr(fitted, "singular")) &&
    all(is.finite(fitted$psill)) && all(fitted$psill >= 0) && sum(fitted$psill[structural]) > 0 &&
    all(is.finite(fitted$range[structural])) && all(fitted$range[structural] > 0)
  model <- if (ok) fitted else initial
  unbounded <- ok && any(fitted$range[structural] > 2 * extent_km)
  list(
    model = model,
    scale = scale,
    fitted = ok,
    status = if (!ok) "starting_values" else if (unbounded) "fitted_unbounded" else if (warned) "fitted_with_warning" else "fitted",
    nugget = scale^2 * sum(model$psill[model$model == "Nug"]),
    partial_sill = scale^2 * sum(model$psill[model$model != "Nug"]),
    range_m = 1000.0 * max(model$range[model$model != "Nug"])
  )
}


krige_residuals <- function(residual, source, target, variogram, nmax) {
  data <- data.frame(z = residual / variogram$scale, x = source$x / 1000.0, y = source$y / 1000.0)
  new_data <- data.frame(x = target$x / 1000.0, y = target$y / 1000.0)
  kriged <- suppressWarnings(gstat::krige(
    z ~ 1, locations = ~ x + y, data = data, newdata = new_data,
    model = variogram$model, nmax = nmax, debug.level = 0
  ))
  variogram$scale * as.numeric(kriged$var1.pred)
}


# Covariates of regression kriging, ranked by absolute Spearman correlation.
rank_rk_covariates <- function(source) {
  scores <- list()
  for (column in intersect(S$RK_CANDIDATE_COVARIATES, names(source))) {
    values <- source[[column]]
    valid <- is.finite(values)
    if (sum(valid) < S$RK_MIN_FINITE_VALUES_PER_COVARIATE || length(unique(values[valid])) <= 1L) next
    correlation <- suppressWarnings(stats::cor(values[valid], source[[TARGET]][valid], method = "spearman"))
    scores[[column]] <- if (is.finite(correlation)) abs(correlation) else 0
  }
  if (length(scores) == 0L) return(character())
  ranking <- data.table(covariate = names(scores), score = unlist(scores))
  ranking[order(-score, covariate)]$covariate
}


fill_with_source_median <- function(source, target, covariates) {
  for (column in covariates) {
    fill <- stats::median(source[[column]], na.rm = TRUE)
    if (!is.finite(fill)) fill <- 0
    source[[column]][!is.finite(source[[column]])] <- fill
    target[[column]][!is.finite(target[[column]])] <- fill
  }
  list(source = source, target = target)
}


# Regression trend of regression kriging: the strongest covariates, as many as
# the hyperparameter allows and the source pixels support; coordinates when no
# covariate qualifies.
fit_rk_trend <- function(source, target, ranking, max_covariates) {
  n_sources <- nrow(source)
  k <- min(max_covariates, length(ranking))
  while (k > 0L && n_sources < max(S$MIN_SOURCE_PIXELS, S$RK_MIN_SOURCE_PIXELS_PER_PARAMETER * (k + 1L))) k <- k - 1L
  if (k == 0L) {
    covariates <- character()
    formula <- stats::as.formula(paste(TARGET, "~ x + y"))
    data_source <- as.data.frame(source)
    data_target <- as.data.frame(target)
  } else {
    covariates <- ranking[seq_len(k)]
    filled <- fill_with_source_median(as.data.frame(source), as.data.frame(target), covariates)
    data_source <- filled$source
    data_target <- filled$target
    formula <- stats::as.formula(paste(TARGET, "~", paste(covariates, collapse = " + ")))
  }
  model <- lm(formula, data = data_source)
  list(
    covariates = if (length(covariates)) paste(covariates, collapse = ";") else "coordinates",
    source_trend = as.numeric(predict(model, newdata = data_source)),
    target_trend = as.numeric(predict(model, newdata = data_target))
  )
}


# =============================================================================
# The learners, for a grid of hyperparameters
# =============================================================================
# Each function returns a list of results, one per hyperparameter combination:
#   list(config = list(...), prediction = numeric vector (one per target),
#        status = "ok" or the error, info = list(...) for the fit log)
# Variograms are fitted once per (trend or covariates, family) and reused for
# every nmax, which keeps tuning fast.

failed_result <- function(config, n_targets, message) {
  list(config = config, prediction = rep(NA_real_, n_targets), status = paste0("failed: ", message), info = list())
}


predict_nearest_neighbor <- function(source, target) {
  config <- list(learner = "nearest_neighbor_same_day", variogram_model = "", nmax = 1L, trend = "", max_covariates = NA_integer_)
  if (nrow(source) < S$MIN_SOURCE_PIXELS_NEAREST_NEIGHBOR) return(list(failed_result(config, nrow(target), "no source pixel")))
  result <- tryCatch({
    data <- data.frame(z = source[[TARGET]], x = source$x, y = source$y)
    new_data <- data.frame(x = target$x, y = target$y)
    as.numeric(suppressWarnings(gstat::idw(z ~ 1, locations = ~ x + y, data = data, newdata = new_data, nmax = 1, debug.level = 0))$var1.pred)
  }, error = function(e) e)
  if (inherits(result, "error")) return(list(failed_result(config, nrow(target), conditionMessage(result))))
  list(list(config = config, prediction = result, status = "ok", info = list()))
}


predict_ordinary_kriging_grid <- function(source, target, variogram_models, nmaxes, trends) {
  results <- list()
  for (trend in trends) {
    for (variogram_model in variogram_models) {
      configs <- lapply(nmaxes, function(nmax) list(learner = "centroid_ordinary_kriging", variogram_model = variogram_model,
                                                   nmax = as.integer(nmax), trend = trend, max_covariates = NA_integer_))
      if (nrow(source) < S$MIN_SOURCE_PIXELS) {
        results <- c(results, lapply(configs, failed_result, n_targets = nrow(target), message = "too few source pixels"))
        next
      }
      fit <- tryCatch({
        trend_fit <- fit_coordinate_trend(source, trend)
        source_trend <- predict_coordinate_trend(trend_fit, source$x, source$y)
        target_trend <- predict_coordinate_trend(trend_fit, target$x, target$y)
        residual <- source[[TARGET]] - source_trend
        variogram <- fit_variogram(residual, source$x, source$y, variogram_model)
        list(trend_fit = trend_fit, target_trend = target_trend, residual = residual, variogram = variogram)
      }, error = function(e) e)
      if (inherits(fit, "error")) {
        results <- c(results, lapply(configs, failed_result, n_targets = nrow(target), message = conditionMessage(fit)))
        next
      }
      for (config in configs) {
        prediction <- tryCatch(fit$target_trend + krige_residuals(fit$residual, source, target, fit$variogram, config$nmax),
                               error = function(e) e)
        if (inherits(prediction, "error")) {
          results[[length(results) + 1L]] <- failed_result(config, nrow(target), conditionMessage(prediction))
          next
        }
        results[[length(results) + 1L]] <- list(
          config = config, prediction = prediction, status = "ok",
          info = list(variogram_fitted = fit$variogram$fitted, variogram_status = fit$variogram$status, nugget = fit$variogram$nugget,
                      partial_sill = fit$variogram$partial_sill, range_m = fit$variogram$range_m,
                      trend_used = isTRUE(fit$trend_fit$used), covariates = "")
        )
      }
    }
  }
  results
}


predict_regression_kriging_grid <- function(source, target, variogram_models, nmaxes, max_covariates_list) {
  results <- list()
  ranking <- rank_rk_covariates(source)
  for (max_covariates in max_covariates_list) {
    trend <- tryCatch(fit_rk_trend(source, target, ranking, max_covariates), error = function(e) e)
    for (variogram_model in variogram_models) {
      configs <- lapply(nmaxes, function(nmax) list(learner = "regression_kriging", variogram_model = variogram_model,
                                                   nmax = as.integer(nmax), trend = "", max_covariates = as.integer(max_covariates)))
      if (nrow(source) < S$MIN_SOURCE_PIXELS) {
        results <- c(results, lapply(configs, failed_result, n_targets = nrow(target), message = "too few source pixels"))
        next
      }
      if (inherits(trend, "error")) {
        results <- c(results, lapply(configs, failed_result, n_targets = nrow(target), message = conditionMessage(trend)))
        next
      }
      residual <- source[[TARGET]] - trend$source_trend
      variogram <- tryCatch(fit_variogram(residual, source$x, source$y, variogram_model), error = function(e) e)
      if (inherits(variogram, "error")) {
        results <- c(results, lapply(configs, failed_result, n_targets = nrow(target), message = conditionMessage(variogram)))
        next
      }
      for (config in configs) {
        prediction <- tryCatch(trend$target_trend + krige_residuals(residual, source, target, variogram, config$nmax),
                               error = function(e) e)
        if (inherits(prediction, "error")) {
          results[[length(results) + 1L]] <- failed_result(config, nrow(target), conditionMessage(prediction))
          next
        }
        results[[length(results) + 1L]] <- list(
          config = config, prediction = prediction, status = "ok",
          info = list(variogram_fitted = variogram$fitted, variogram_status = variogram$status, nugget = variogram$nugget,
                      partial_sill = variogram$partial_sill,
                      range_m = variogram$range_m, trend_used = TRUE, covariates = trend$covariates)
        )
      }
    }
  }
  results
}


config_id <- function(config) {
  if (config$learner == "nearest_neighbor_same_day") return("nn_k1")
  if (config$learner == "centroid_ordinary_kriging") {
    return(sprintf("ok_%s_nmax%d_%s", config$variogram_model, config$nmax, config$trend))
  }
  sprintf("rk_%s_nmax%d_cov%d", config$variogram_model, config$nmax, config$max_covariates)
}


reference_config_id <- function(learner) {
  if (learner == "centroid_ordinary_kriging") {
    return(sprintf("ok_%s_nmax%d_%s", S$GI_REFERENCE_OK_VARIOGRAM_MODEL, S$GI_REFERENCE_OK_NMAX, S$GI_REFERENCE_OK_TREND))
  }
  if (learner == "regression_kriging") {
    return(sprintf("rk_%s_nmax%d_cov%d", S$GI_REFERENCE_RK_VARIOGRAM_MODEL, S$GI_REFERENCE_RK_NMAX, S$GI_REFERENCE_RK_MAX_COVARIATES))
  }
  "nn_k1"
}


# Sources and targets of one field and one design: the targets are hidden, every
# other observed pixel is a source.
split_field <- function(table, manifest_rows) {
  target_keys <- manifest_rows[[KEY]]
  source <- table[!(get(KEY) %in% target_keys)]
  target <- data.table(pixel = target_keys, x = as.numeric(manifest_rows$x), y = as.numeric(manifest_rows$y),
                       observed = as.numeric(manifest_rows$observed))
  setnames(target, "pixel", KEY)
  matched <- match(target_keys, table[[KEY]])
  for (column in intersect(S$RK_CANDIDATE_COVARIATES, names(table))) set(target, j = column, value = table[[column]][matched])
  list(source = source, target = target)
}


# =============================================================================
# Predicting the targets of many fields with chosen settings (09 validate, 14)
# =============================================================================

# The settings chosen by 09 select, one row per learner and design.
read_gi_selection <- function() {
  if (!file.exists(S$GI_SELECTED_HYPERPARAMETERS_PATH)) stop("Missing ", S$GI_SELECTED_HYPERPARAMETERS_PATH, ". Run 09 --stage select first.")
  selection <- fread(S$GI_SELECTED_HYPERPARAMETERS_PATH)
  missing <- setdiff(S$GI_HOLDOUT_MODES, unique(selection$holdout_mode))
  if (length(missing)) stop("No tuned settings for ", paste(missing, collapse = ", "), ". Run 09 --stage tune and --stage select first.")
  selection
}


# Hyperparameters of one learner tuned on one design.
tuned_setting <- function(selection, learner_name, holdout_mode_name) {
  if (learner_name == "nearest_neighbor_same_day") return(list())
  row <- selection[learner == learner_name & holdout_mode == holdout_mode_name]
  if (nrow(row) == 0L) stop("No tuned setting for ", learner_name, " on ", holdout_mode_name, ".")
  list(variogram_model = row$variogram_model[1], nmax = as.integer(row$nmax[1]), trend = row$trend[1],
       max_covariates = as.integer(row$max_covariates[1]))
}


# Hyperparameters of the earlier version of the paper (kriging learners only).
reference_setting <- function(learner_name) {
  if (learner_name == "centroid_ordinary_kriging") {
    return(list(variogram_model = S$GI_REFERENCE_OK_VARIOGRAM_MODEL, nmax = S$GI_REFERENCE_OK_NMAX, trend = S$GI_REFERENCE_OK_TREND))
  }
  list(variogram_model = S$GI_REFERENCE_RK_VARIOGRAM_MODEL, nmax = S$GI_REFERENCE_RK_NMAX, max_covariates = S$GI_REFERENCE_RK_MAX_COVARIATES)
}


# One learner with one setting on one field's sources and targets.
run_learner <- function(learner_name, setting, source, target) {
  if (learner_name == "nearest_neighbor_same_day") return(predict_nearest_neighbor(source, target)[[1]])
  if (learner_name == "centroid_ordinary_kriging") {
    return(predict_ordinary_kriging_grid(source, target, setting$variogram_model, setting$nmax, setting$trend)[[1]])
  }
  predict_regression_kriging_grid(source, target, setting$variogram_model, setting$nmax, setting$max_covariates)[[1]]
}


# Every design of one field. runs_of_design(holdout_mode) returns the runs of a
# design, each list(learner, setting, column, label): the prediction is stored
# in column, and label ("tuned", "reference", ...) is written to the fit log.
# A field whose table cannot be read keeps missing predictions, and the log says why.
predict_field <- function(file_id, manifest, runs_of_design) {
  table <- tryCatch(read_field_table(file_id), error = function(e) e)
  predictions <- list()
  log_rows <- list()
  for (holdout_mode_name in unique(manifest$holdout_mode)) {
    manifest_rows <- manifest[holdout_mode == holdout_mode_name]
    out <- manifest_rows[, c("holdout_mode", "date", "pass", "file_id", KEY, "observed", "distance_to_nearest_source_km"), with = FALSE]
    if (inherits(table, "error")) {
      log_rows[[length(log_rows) + 1L]] <- list(file_id = file_id, holdout_mode = holdout_mode_name, learner = "",
                                                setting = "", status = paste("failed:", conditionMessage(table)))
      predictions[[length(predictions) + 1L]] <- out
      next
    }
    parts <- split_field(table, manifest_rows)
    for (run in runs_of_design(holdout_mode_name)) {
      result <- run_learner(run$learner, run$setting, parts$source, parts$target)
      set(out, j = run$column, value = result$prediction)
      info <- result$info
      log_rows[[length(log_rows) + 1L]] <- list(
        file_id = file_id, holdout_mode = holdout_mode_name, learner = run$learner, setting = run$label,
        config_id = config_id(result$config), n_sources = nrow(parts$source), n_targets = nrow(parts$target),
        n_predicted = sum(is.finite(result$prediction)), status = result$status,
        variogram_fitted = if (is.null(info$variogram_fitted)) NA else info$variogram_fitted,
        variogram_status = if (is.null(info$variogram_status)) "" else info$variogram_status,
        nugget = if (is.null(info$nugget)) NA_real_ else info$nugget,
        partial_sill = if (is.null(info$partial_sill)) NA_real_ else info$partial_sill,
        range_m = if (is.null(info$range_m)) NA_real_ else info$range_m,
        trend_used = if (is.null(info$trend_used)) NA else info$trend_used,
        covariates = if (is.null(info$covariates)) "" else info$covariates
      )
    }
    predictions[[length(predictions) + 1L]] <- out
  }
  list(predictions = rbindlist(predictions, fill = TRUE), log = rbindlist(log_rows, fill = TRUE))
}


# Every field of a manifest, one field per worker. Returns the predictions (one
# row per target and design) and the fit log.
predict_manifest <- function(manifest, runs_of_design) {
  file_ids <- sort(unique(manifest$file_id))
  # mc.preschedule = FALSE hands out the next field as soon as a worker is free,
  # because fields differ a lot in size.
  results <- parallel::mclapply(file_ids, function(fid) predict_field(fid, manifest[file_id == fid], runs_of_design),
                                mc.cores = available_cores(), mc.preschedule = FALSE)
  failed <- vapply(results, function(result) inherits(result, "try-error"), logical(1))
  if (any(failed)) stop("Prediction failed for ", sum(failed), " field(s), for example: ", as.character(results[[which(failed)[1]]]))
  list(predictions = rbindlist(lapply(results, `[[`, "predictions"), fill = TRUE),
       log = rbindlist(lapply(results, `[[`, "log"), fill = TRUE))
}


# RMSE and share predicted of each prediction column, per design (printed to the log).
print_prediction_summary <- function(predictions, columns) {
  for (column in intersect(columns, names(predictions))) {
    by_mode <- predictions[, .(rmse = sqrt(mean((get(column) - observed)^2, na.rm = TRUE)), coverage = mean(is.finite(get(column)))),
                           by = holdout_mode]
    cat(sprintf("  %-38s %s\n", column, paste(sprintf("%s RMSE %.4f (%.0f%% predicted)", by_mode$holdout_mode, by_mode$rmse,
                                                         100 * by_mode$coverage), collapse = "; ")))
  }
}
