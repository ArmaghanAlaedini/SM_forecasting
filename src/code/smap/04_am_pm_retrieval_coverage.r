# ============================================================
# 04_am_pm_retrieval_coverage.r
#
# Diagnose AM vs PM SMAP retrieval coverage through time.
#
# IMPORTANT:
# The extracted CSV files contain only non-missing soil-moisture
# retrievals because drop_na = TRUE in 00_config.r.
#
# Therefore, missingness is calculated relative to a reference
# SMAP lattice reconstructed from all observed coordinates.
# ============================================================


# ------------------------------------------------------------
# 1. PROJECT CONFIGURATION
# ------------------------------------------------------------

source("src/code/smap/00_config.r")

am_dir <- cfg$PROC_SMAP_AM_CSV
pm_dir <- cfg$PROC_SMAP_PM_CSV

out_dir <- file.path(
  PROJECT_ROOT_BOOTSTRAP,
  "src",
  "data",
  "processed",
  "smap_retrieval_diagnostics"
)

dir.create(out_dir, recursive = TRUE, showWarnings = FALSE)


# ------------------------------------------------------------
# 2. OPTIONAL FIXED GRID SIZE
# ------------------------------------------------------------

# If you KNOW the exact number of SMAP cells in your study lattice,
# put it here.
#
# Example:
# EXPECTED_PIXELS <- 3612L
#
# Otherwise leave as NA and the script will infer the reference
# lattice from the union of AM and PM coordinates across all dates.

EXPECTED_PIXELS <- NA_integer_


# ------------------------------------------------------------
# 3. HELPER FUNCTIONS
# ------------------------------------------------------------

extract_date_from_file <- function(df, file) {

  # Prefer date_tag stored in the CSV
  if ("date_tag" %in% names(df) && nrow(df) > 0L) {

    values <- unique(as.character(df$date_tag))

    values <- values[
      !is.na(values) &
      nzchar(values)
    ]

    if (length(values) > 0L) {
      return(values[1])
    }
  }

  # Fall back to YYYYMMDD in filename
  hit <- regexpr(
    "(19|20)\\d{6}",
    basename(file),
    perl = TRUE
  )

  if (hit[1] == -1L) {
    return(NA_character_)
  }

  regmatches(basename(file), hit)
}


make_cell_key <- function(lon, lat) {

  # Round coordinates so tiny floating-point differences do not
  # cause the same SMAP pixel to look like a different pixel.
  paste0(
    sprintf("%.5f", lon),
    "_",
    sprintf("%.5f", lat)
  )
}


safe_min <- function(x) {
  x <- x[is.finite(x)]
  if (length(x) == 0L) NA_real_ else min(x)
}


safe_max <- function(x) {
  x <- x[is.finite(x)]
  if (length(x) == 0L) NA_real_ else max(x)
}


# ------------------------------------------------------------
# 4. SCAN ONE PASS
# ------------------------------------------------------------

scan_pass <- function(directory, pass_label) {

  files <- sort(
    list.files(
      directory,
      pattern = "\\.csv$",
      full.names = TRUE
    )
  )

  if (length(files) == 0L) {
    stop(
      "No CSV files found for ",
      toupper(pass_label),
      " in:\n",
      directory
    )
  }

  message(
    "Scanning ",
    length(files),
    " ",
    toupper(pass_label),
    " files..."
  )

  file_summary <- vector("list", length(files))
  all_keys <- vector("list", length(files))

  for (i in seq_along(files)) {

    file <- files[i]

    df <- read.csv(
      file,
      stringsAsFactors = FALSE
    )

    date_tag <- extract_date_from_file(df, file)

    required <- c(
      "lon",
      "lat",
      "soil_moisture"
    )

    missing_cols <- setdiff(required, names(df))

    if (length(missing_cols) > 0L) {
      stop(
        "Missing columns in ",
        basename(file),
        ": ",
        paste(missing_cols, collapse = ", ")
      )
    }

    # Keep only valid numeric retrieval rows
    good <- (
      is.finite(df$lon) &
      is.finite(df$lat) &
      is.finite(df$soil_moisture)
    )

    observed <- df[good, , drop = FALSE]

    if (nrow(observed) > 0L) {

      keys <- unique(
        make_cell_key(
          observed$lon,
          observed$lat
        )
      )

    } else {

      keys <- character(0)

    }

    all_keys[[i]] <- keys

    file_summary[[i]] <- data.frame(
      pass = pass_label,
      file = basename(file),
      date_tag = date_tag,
      n_csv_rows = nrow(df),
      n_observed_cells = length(keys),
      lon_min = safe_min(observed$lon),
      lon_max = safe_max(observed$lon),
      lat_min = safe_min(observed$lat),
      lat_max = safe_max(observed$lat),
      stringsAsFactors = FALSE
    )

    if (i %% 100L == 0L) {
      message(
        "  ",
        toupper(pass_label),
        ": ",
        i,
        " / ",
        length(files)
      )
    }
  }

  file_summary <- do.call(
    rbind,
    file_summary
  )

  all_keys <- unique(
    unlist(
      all_keys,
      use.names = FALSE
    )
  )

  list(
    file_summary = file_summary,
    all_keys = all_keys
  )
}


# ------------------------------------------------------------
# 5. READ AM AND PM
# ------------------------------------------------------------

am <- scan_pass(
  am_dir,
  "am"
)

pm <- scan_pass(
  pm_dir,
  "pm"
)


# ------------------------------------------------------------
# 6. RECONSTRUCT REFERENCE SMAP LATTICE
# ------------------------------------------------------------

am_grid <- am$all_keys
pm_grid <- pm$all_keys

common_grid <- intersect(
  am_grid,
  pm_grid
)

union_grid <- union(
  am_grid,
  pm_grid
)


cat("\n")
cat("============================================\n")
cat("REFERENCE GRID DIAGNOSTICS\n")
cat("============================================\n")

cat(
  "Unique cells ever observed in AM:",
  length(am_grid),
  "\n"
)

cat(
  "Unique cells ever observed in PM:",
  length(pm_grid),
  "\n"
)

cat(
  "Cells observed in both AM and PM:",
  length(common_grid),
  "\n"
)

cat(
  "Union of AM + PM cells:",
  length(union_grid),
  "\n"
)


if (is.na(EXPECTED_PIXELS)) {

  denominator <- length(union_grid)

  cat(
    "\nUsing inferred union grid as denominator:",
    denominator,
    "cells\n"
  )

} else {

  denominator <- EXPECTED_PIXELS

  cat(
    "\nUsing manually specified denominator:",
    denominator,
    "cells\n"
  )

}


max_daily <- max(
  c(
    am$file_summary$n_observed_cells,
    pm$file_summary$n_observed_cells
  ),
  na.rm = TRUE
)

if (denominator < max_daily) {

  stop(
    "Expected grid size (",
    denominator,
    ") is smaller than the maximum number of observed cells on one date (",
    max_daily,
    "). Check the denominator."
  )
}


# ------------------------------------------------------------
# 7. COMBINE DAILY COVERAGE
# ------------------------------------------------------------

coverage <- rbind(
  am$file_summary,
  pm$file_summary
)

coverage$date <- as.Date(
  coverage$date_tag,
  format = "%Y%m%d"
)

coverage$observed_pct <- (
  100 *
  coverage$n_observed_cells /
  denominator
)

coverage$gap_pct <- (
  100 -
  coverage$observed_pct
)

coverage$year <- format(
  coverage$date,
  "%Y"
)

coverage$month <- as.integer(
  format(
    coverage$date,
    "%m"
  )
)


# ------------------------------------------------------------
# 8. CHECK FOR DUPLICATE DATE/PASS FILES
# ------------------------------------------------------------

date_pass_id <- paste(
  coverage$date,
  coverage$pass
)

if (anyDuplicated(date_pass_id)) {

  warning(
    "Some dates have more than one file for the same pass. ",
    "Inspect coverage_by_file.csv before interpreting daily results."
  )

}


# ------------------------------------------------------------
# 9. OVERALL SUMMARY
# ------------------------------------------------------------

summarize_pass <- function(df) {

  data.frame(
    pass = df$pass[1],

    n_files = nrow(df),

    n_empty_files = sum(
      df$n_observed_cells == 0,
      na.rm = TRUE
    ),

    mean_observed_pct = mean(
      df$observed_pct,
      na.rm = TRUE
    ),

    median_observed_pct = median(
      df$observed_pct,
      na.rm = TRUE
    ),

    p10_observed_pct = as.numeric(
      quantile(
        df$observed_pct,
        0.10,
        na.rm = TRUE
      )
    ),

    p90_observed_pct = as.numeric(
      quantile(
        df$observed_pct,
        0.90,
        na.rm = TRUE
      )
    ),

    min_observed_pct = min(
      df$observed_pct,
      na.rm = TRUE
    ),

    max_observed_pct = max(
      df$observed_pct,
      na.rm = TRUE
    ),

    stringsAsFactors = FALSE
  )
}


overall_summary <- do.call(
  rbind,
  lapply(
    split(
      coverage,
      coverage$pass
    ),
    summarize_pass
  )
)


cat("\n")
cat("============================================\n")
cat("OVERALL AM / PM COVERAGE\n")
cat("============================================\n")

print(
  overall_summary,
  row.names = FALSE
)


# ------------------------------------------------------------
# 10. YEARLY SUMMARY
# ------------------------------------------------------------

summarize_year <- function(df) {

  data.frame(
    year = df$year[1],
    pass = df$pass[1],

    n_files = nrow(df),

    n_empty_files = sum(
      df$n_observed_cells == 0,
      na.rm = TRUE
    ),

    mean_observed_pct = mean(
      df$observed_pct,
      na.rm = TRUE
    ),

    median_observed_pct = median(
      df$observed_pct,
      na.rm = TRUE
    ),

    mean_gap_pct = mean(
      df$gap_pct,
      na.rm = TRUE
    ),

    stringsAsFactors = FALSE
  )
}


year_groups <- split(
  coverage,
  interaction(
    coverage$year,
    coverage$pass,
    drop = TRUE
  )
)

year_summary <- do.call(
  rbind,
  lapply(
    year_groups,
    summarize_year
  )
)

year_summary <- year_summary[
  order(
    year_summary$year,
    year_summary$pass
  ),
]


cat("\n")
cat("============================================\n")
cat("YEARLY COVERAGE\n")
cat("============================================\n")

print(
  year_summary,
  row.names = FALSE
)


# ------------------------------------------------------------
# 11. MONTHLY SUMMARY
# ------------------------------------------------------------

summarize_month <- function(df) {

  data.frame(
    month = df$month[1],
    pass = df$pass[1],

    n_files = nrow(df),

    mean_observed_pct = mean(
      df$observed_pct,
      na.rm = TRUE
    ),

    median_observed_pct = median(
      df$observed_pct,
      na.rm = TRUE
    ),

    stringsAsFactors = FALSE
  )
}


month_groups <- split(
  coverage,
  interaction(
    coverage$month,
    coverage$pass,
    drop = TRUE
  )
)

month_summary <- do.call(
  rbind,
  lapply(
    month_groups,
    summarize_month
  )
)

month_summary <- month_summary[
  order(
    month_summary$month,
    month_summary$pass
  ),
]


# ------------------------------------------------------------
# 12. PAIR AM AND PM BY DATE
# ------------------------------------------------------------

am_daily <- coverage[
  coverage$pass == "am",
  c(
    "date",
    "n_observed_cells",
    "observed_pct",
    "gap_pct"
  )
]

names(am_daily)[-1] <- paste0(
  names(am_daily)[-1],
  "_am"
)


pm_daily <- coverage[
  coverage$pass == "pm",
  c(
    "date",
    "n_observed_cells",
    "observed_pct",
    "gap_pct"
  )
]

names(pm_daily)[-1] <- paste0(
  names(pm_daily)[-1],
  "_pm"
)


daily_comparison <- merge(
  am_daily,
  pm_daily,
  by = "date",
  all = TRUE
)

daily_comparison <- daily_comparison[
  order(daily_comparison$date),
]


# NA here means that no CSV existed for that pass/date.
# Zero means a CSV existed but contained no valid retrievals.

daily_comparison$file_present_am <- !is.na(
  daily_comparison$n_observed_cells_am
)

daily_comparison$file_present_pm <- !is.na(
  daily_comparison$n_observed_cells_pm
)


daily_comparison$pm_minus_am_pct <- (
  daily_comparison$observed_pct_pm -
  daily_comparison$observed_pct_am
)


daily_comparison$pm_fraction_of_am <- ifelse(
  daily_comparison$observed_pct_am > 0,
  daily_comparison$observed_pct_pm /
    daily_comparison$observed_pct_am,
  NA_real_
)


# ------------------------------------------------------------
# 13. PAIRED-DATE SUMMARY
# ------------------------------------------------------------

paired <- daily_comparison[
  !is.na(daily_comparison$observed_pct_am) &
  !is.na(daily_comparison$observed_pct_pm),
]


cat("\n")
cat("============================================\n")
cat("PAIRED-DATE AM VS PM COMPARISON\n")
cat("============================================\n")

cat(
  "Dates with both AM and PM files:",
  nrow(paired),
  "\n"
)

cat(
  "Mean AM observed percentage:",
  round(
    mean(
      paired$observed_pct_am,
      na.rm = TRUE
    ),
    2
  ),
  "%\n"
)

cat(
  "Mean PM observed percentage:",
  round(
    mean(
      paired$observed_pct_pm,
      na.rm = TRUE
    ),
    2
  ),
  "%\n"
)

cat(
  "Mean PM - AM difference:",
  round(
    mean(
      paired$pm_minus_am_pct,
      na.rm = TRUE
    ),
    2
  ),
  "percentage points\n"
)

cat(
  "Percent of paired dates where PM < AM:",
  round(
    100 *
    mean(
      paired$observed_pct_pm <
        paired$observed_pct_am,
      na.rm = TRUE
    ),
    1
  ),
  "%\n"
)


# ------------------------------------------------------------
# 14. LOWEST PM COVERAGE DATES
# ------------------------------------------------------------

pm_coverage <- coverage[
  coverage$pass == "pm",
]

pm_coverage <- pm_coverage[
  order(
    pm_coverage$observed_pct
  ),
]


lowest_pm_dates <- head(
  pm_coverage,
  30
)


cat("\n")
cat("============================================\n")
cat("30 LOWEST PM COVERAGE DATES\n")
cat("============================================\n")

print(
  lowest_pm_dates[
    ,
    c(
      "date",
      "n_observed_cells",
      "observed_pct",
      "gap_pct"
    )
  ],
  row.names = FALSE
)


# ------------------------------------------------------------
# 15. DATES WHERE PM IS MUCH LOWER THAN AM
# ------------------------------------------------------------

pm_vs_am <- paired[
  order(
    paired$pm_minus_am_pct
  ),
]


cat("\n")
cat("============================================\n")
cat("DATES WITH LARGEST PM DEFICIT VS AM\n")
cat("============================================\n")

print(
  head(
    pm_vs_am[
      ,
      c(
        "date",
        "observed_pct_am",
        "observed_pct_pm",
        "pm_minus_am_pct"
      )
    ],
    30
  ),
  row.names = FALSE
)


# ------------------------------------------------------------
# 16. GEOGRAPHIC EXTENT CHECK
# ------------------------------------------------------------

cat("\n")
cat("============================================\n")
cat("GEOGRAPHIC EXTENT OF EXTRACTED DATA\n")
cat("============================================\n")

cat(
  "Longitude:",
  safe_min(coverage$lon_min),
  "to",
  safe_max(coverage$lon_max),
  "\n"
)

cat(
  "Latitude:",
  safe_min(coverage$lat_min),
  "to",
  safe_max(coverage$lat_max),
  "\n"
)


# ------------------------------------------------------------
# 17. SAVE TABLES
# ------------------------------------------------------------

write.csv(
  coverage,
  file.path(
    out_dir,
    "coverage_by_file.csv"
  ),
  row.names = FALSE
)


write.csv(
  overall_summary,
  file.path(
    out_dir,
    "coverage_summary_overall.csv"
  ),
  row.names = FALSE
)


write.csv(
  year_summary,
  file.path(
    out_dir,
    "coverage_summary_by_year.csv"
  ),
  row.names = FALSE
)


write.csv(
  month_summary,
  file.path(
    out_dir,
    "coverage_summary_by_month.csv"
  ),
  row.names = FALSE
)


write.csv(
  daily_comparison,
  file.path(
    out_dir,
    "daily_am_pm_comparison.csv"
  ),
  row.names = FALSE
)


write.csv(
  lowest_pm_dates,
  file.path(
    out_dir,
    "lowest_pm_coverage_dates.csv"
  ),
  row.names = FALSE
)


# ------------------------------------------------------------
# 18. DAILY COVERAGE PLOT
# ------------------------------------------------------------

am_plot <- coverage[
  coverage$pass == "am" &
  !is.na(coverage$date),
]

pm_plot <- coverage[
  coverage$pass == "pm" &
  !is.na(coverage$date),
]

am_plot <- am_plot[
  order(am_plot$date),
]

pm_plot <- pm_plot[
  order(pm_plot$date),
]


png(
  file.path(
    out_dir,
    "daily_am_pm_observed_percentage.png"
  ),
  width = 1800,
  height = 900,
  res = 150
)

plot(
  am_plot$date,
  am_plot$observed_pct,
  type = "l",
  lwd = 1,
  ylim = c(0, 100),
  xlab = "Date",
  ylab = "Observed SMAP grid (%)",
  main = "Daily SMAP Retrieval Coverage: AM vs PM"
)

lines(
  pm_plot$date,
  pm_plot$observed_pct,
  lwd = 1,
  lty = 2
)

legend(
  "topright",
  legend = c("AM", "PM"),
  lty = c(1, 2),
  lwd = 2,
  bty = "n"
)

grid()

dev.off()


# ------------------------------------------------------------
# 19. AM VS PM PAIRED SCATTERPLOT
# ------------------------------------------------------------

png(
  file.path(
    out_dir,
    "am_vs_pm_daily_coverage.png"
  ),
  width = 1000,
  height = 1000,
  res = 150
)

plot(
  paired$observed_pct_am,
  paired$observed_pct_pm,
  pch = 16,
  cex = 0.6,
  xlim = c(0, 100),
  ylim = c(0, 100),
  xlab = "AM observed grid (%)",
  ylab = "PM observed grid (%)",
  main = "AM vs PM Daily SMAP Coverage"
)

abline(
  a = 0,
  b = 1,
  lty = 2
)

grid()

dev.off()


# ------------------------------------------------------------
# 20. FINISHED
# ------------------------------------------------------------

cat("\n")
cat("============================================\n")
cat("DIAGNOSTICS COMPLETE\n")
cat("============================================\n")

cat(
  "Outputs written to:\n",
  out_dir,
  "\n"
)