# ============================================================
# check_smap_scenarios.R
#
# Reads several SMAP L3 files (SPL3SMP_E v6) and finds every combination
# ("scenario") of values a pixel can have:
#   soil moisture value or fill value, retrieval_qual_flag, surface_flag,
#   and whether the pixel has an observation time.
#
# Prints:
#   1. one row per scenario: how many pixels, what the flags say
#   2. real example pixels for each scenario, values exactly as stored
#   3. the Iowa date of the pixels with soil moisture, per file
#
# Set the dates below and Source the script.
# ============================================================

library(ncdf4)
options(width = 250, scipen = 10)   # wide output, and no scientific notation (e.g. -9.999e+03)

# ---- settings ----
smap_dir   <- "/home/armaghan/projects/SM_forecasting/src/data/raw/smap_observations"
start_date <- "2025-07-15"   # first file to read
n_days     <- 10             # number of daily files to read from start_date
n_examples <- 2              # example pixels to show for each scenario
set.seed(1)                  # change the number to get different example pixels

# To read specific dates instead (for example a few winter days for snow and
# frozen ground), replace the next line with e.g.
# file_dates <- c("20250115", "20250116", "20250301", "20250715")
file_dates <- format(as.Date(start_date) + 0:(n_days - 1), "%Y%m%d")

# Full name of a field inside the file; PM names end in "_pm"
field_path <- function(pass, field) {
  suffix <- if (pass == "PM") "_pm" else ""
  paste0("Soil_Moisture_Retrieval_Data_", pass, "/", field, suffix)
}

# ---- read one file into a table, one row per pixel, values exactly as stored ----
read_smap_file <- function(nc_file) {
  nc <- nc_open(nc_file)
  file_date <- regmatches(basename(nc_file), regexpr("20[0-9]{6}", basename(nc_file)))
  out <- list()
  for (pass in c("AM", "PM")) {
    get_field <- function(field) {
      path <- field_path(pass, field)
      if (path %in% names(nc$var)) as.vector(ncvar_get(nc, path, raw_datavals = TRUE)) else NA
    }
    sm <- ncvar_get(nc, field_path(pass, "soil_moisture"), raw_datavals = TRUE)
    n_col <- dim(sm)[1]
    n_row <- dim(sm)[2]
    out[[pass]] <- data.frame(
      file_date = file_date,
      pass      = pass,
      col       = rep(1:n_col, times = n_row),   # position of the pixel in the grid
      row       = rep(1:n_row, each = n_col),
      latitude  = get_field("latitude"),
      longitude = get_field("longitude"),
      soil_moisture            = as.vector(sm),
      soil_moisture_as_R_reads = as.vector(ncvar_get(nc, field_path(pass, "soil_moisture"))),
      retrieval_qual_flag      = get_field("retrieval_qual_flag"),
      surface_flag             = get_field("surface_flag"),
      tb_time_seconds          = get_field("tb_time_seconds")
    )
  }
  nc_close(nc)
  do.call(rbind, out)
}

# ---- read all files ----
px <- list()
for (d in file_dates) {
  f <- list.files(smap_dir, pattern = d, full.names = TRUE)[1]
  if (is.na(f)) { cat("No file for", d, "\n"); next }
  cat("Reading", basename(f), "\n")
  px[[d]] <- read_smap_file(f)
}
px <- do.call(rbind, px)

# Names of the surface_flag bits, as written in the file's flag_meanings attribute
nc <- nc_open(list.files(smap_dir, pattern = file_dates[1], full.names = TRUE)[1])
surface_names <- strsplit(ncatt_get(nc, field_path("AM", "surface_flag"), "flag_meanings")$value, " ")[[1]]
sm_fill <- ncatt_get(nc, field_path("AM", "soil_moisture"), "_FillValue")$value
nc_close(nc)
surface_names <- sub("^9_km_", "", surface_names)

# ---- simple yes/no columns ----
px$has_soil_moisture <- px$soil_moisture != sm_fill
px$has_time <- !is.na(px$tb_time_seconds) & px$tb_time_seconds > 0   # -9999 = no time
t <- as.POSIXct("2000-01-01 11:58:55.816", tz = "UTC") + ifelse(px$has_time, px$tb_time_seconds, NA)
px$time_iowa <- format(t, "%Y-%m-%d %H:%M %Z", tz = "America/Chicago")

# ---- status, from these rules ----
#   value reported + qual bit 0 off   -> normal retrieval
#   value reported + qual bit 0 on    -> flagged (not recommended), value still reported
#   fill value + no observation time  -> swath gap
#   fill value + time + qual bit 1 on -> retrieval skipped
#   fill value + time + qual bit 1 off -> retrieval attempted but failed
q <- as.integer(px$retrieval_qual_flag)
px$status <- ifelse(px$has_soil_moisture & bitwAnd(q, 1L) == 0, "1 normal retrieval, value reported",
             ifelse(px$has_soil_moisture,                       "2 flagged, value still reported",
             ifelse(!px$has_time,                               "5 swath gap, fill value",
             ifelse(bitwAnd(q, 2L) > 0,                         "3 retrieval skipped, fill value",
                                                                "4 retrieval failed, fill value"))))

# Meaning of the bits that are on (bit 0 = 1, bit 1 = 2, bit 2 = 4, ...)
qual_says <- function(x) {   # wording from the user guide, Table A-2 (a bit that is on means ...)
  if (is.na(x)) return(NA)
  if (x == 0) return("recommended quality")
  words <- c("not recommended", "skipped", "not successful", "freeze/thaw failed")
  on <- which(bitwAnd(as.integer(x), c(1L, 2L, 4L, 8L)) > 0)
  paste(words[on], collapse = ", ")
}
surface_says <- function(x) {  # names from the file's flag_meanings attribute
  if (is.na(x)) return(NA)
  on <- which(bitwAnd(as.integer(x), as.integer(2^(seq_along(surface_names) - 1))) > 0)
  if (length(on) == 0) return("none")
  if (length(on) > 4) return(paste(length(on), "bits on: bits", paste(on - 1, collapse = ",")))
  paste(surface_names[on], collapse = ", ")
}

# ---- 1. one row per scenario ----
px$scenario_key <- paste(px$has_soil_moisture, px$retrieval_qual_flag, px$surface_flag, px$has_time)
keys <- unique(px[, c("scenario_key", "status", "has_soil_moisture",
                      "retrieval_qual_flag", "surface_flag", "has_time")])
keys <- keys[order(keys$status, keys$retrieval_qual_flag, keys$surface_flag), ]

scenarios <- data.frame(
  scenario            = seq_len(nrow(keys)),
  status              = keys$status,
  AM_pixels           = sapply(keys$scenario_key, function(k) sum(px$scenario_key == k & px$pass == "AM")),
  PM_pixels           = sapply(keys$scenario_key, function(k) sum(px$scenario_key == k & px$pass == "PM")),
  in_files            = sapply(keys$scenario_key, function(k) length(unique(px$file_date[px$scenario_key == k]))),
  soil_moisture       = ifelse(keys$has_soil_moisture, "value", as.character(sm_fill)),
  retrieval_qual_flag = keys$retrieval_qual_flag,
  qual_flag_says      = sapply(keys$retrieval_qual_flag, qual_says),
  surface_flag        = keys$surface_flag,
  surface_bits_on     = sapply(keys$surface_flag, surface_says),
  has_time            = keys$has_time,
  row.names = NULL
)
cat("\n==== 1. EVERY SCENARIO FOUND IN", length(unique(px$file_date)), "FILES ====\n")
print(scenarios, row.names = FALSE, right = FALSE)

# ---- 2. real example pixels for each scenario ----
cat("\n==== 2. EXAMPLE PIXELS FOR EACH SCENARIO (values exactly as stored) ====\n")
examples <- list()
for (i in seq_len(nrow(keys))) {
  rows <- which(px$scenario_key == keys$scenario_key[i])
  pick <- rows[sample(length(rows), min(n_examples, length(rows)))]
  examples[[i]] <- cbind(scenario = i, px[pick, c("file_date", "pass", "col", "row", "latitude", "longitude",
                                                 "soil_moisture", "soil_moisture_as_R_reads",
                                                 "retrieval_qual_flag", "surface_flag",
                                                 "tb_time_seconds", "time_iowa")])
}
print(do.call(rbind, examples), row.names = FALSE)

# ---- 3. Iowa date of the pixels with soil moisture ----
cat("\n==== 3. IOWA DATE OF THE PIXELS WITH SOIL MOISTURE, PER FILE ====\n")
with_sm <- px[px$has_soil_moisture & px$has_time, ]
with_sm$date_iowa <- substr(with_sm$time_iowa, 1, 10)
if (nrow(with_sm) > 0) {
  dates <- aggregate(col ~ file_date + pass + date_iowa, data = with_sm, FUN = length)
  names(dates)[names(dates) == "col"] <- "pixels_with_soil_moisture"
  dates <- dates[order(dates$file_date, dates$pass, dates$date_iowa), ]
  print(dates, row.names = FALSE)
}