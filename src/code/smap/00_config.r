find_project_root_bootstrap <- function(start = NULL) {
  if (is.null(start)) {
    args <- commandArgs(trailingOnly = FALSE)
    file_arg <- grep("^--file=", args, value = TRUE)

    if (length(file_arg) > 0) {
      script_path <- sub("^--file=", "", file_arg[1])
      start <- normalizePath(script_path, winslash = "/", mustWork = TRUE)
    } else {
      start <- normalizePath(getwd(), winslash = "/", mustWork = TRUE)
    }
  } else {
    start <- normalizePath(start, winslash = "/", mustWork = TRUE)
  }

  path <- if (dir.exists(start)) start else dirname(start)

  repeat {
    if (dir.exists(file.path(path, ".git"))) {
      return(path)
    }

    if (file.exists(file.path(path, "environment.yml")) &&
        dir.exists(file.path(path, "src"))) {
      return(path)
    }

    parent <- dirname(path)
    if (identical(parent, path)) {
      stop("Could not find project root while bootstrapping 00_config.r")
    }

    path <- parent
  }
}

PROJECT_ROOT_BOOTSTRAP <- find_project_root_bootstrap()

source(file.path(PROJECT_ROOT_BOOTSTRAP, "src", "config", "paths.r"), local = FALSE)
ensure_dirs()

smap_cfg <- list(
  # File scanning
  file_pattern = "\\.(nc4|nc)$",
  recursive = FALSE,

  # Write behavior
  overwrite = TRUE,
  drop_na = TRUE,

  # Soil moisture validity range, m3/m3. Values outside it are set to NA (and
  # dropped). SMAP's own valid range is 0.02 m3/m3 up to the soil porosity
  # (SPL3SMP_E user guide, Table A-1), so 0 to 1 only removes impossible values.
  value_min = 0,
  value_max = 1,

  # Local parallel defaults for Linux
  parallel_cores = max(1L, parallel::detectCores(logical = FALSE) - 1L),

  # Pull first YYYYMMDD-like date from filename
  date_regex = "(19|20)\\d{6}",

  # AM variable candidates
  am_sm_candidates = c(
    "Soil_Moisture_Retrieval_Data_AM/soil_moisture",
    "Soil_Moisture_Retrieval_Data_AM/soil_moisture_dca",
    "Soil_Moisture_Retrieval_Data_AM/soil_moisture_scah",
    "Soil_Moisture_Retrieval_Data_AM/soil_moisture_scav",
    "Geophysical_Data_AM/soil_moisture",
    "soil_moisture_am",
    "sm_am"
  ),

  am_lon_candidates = c(
    "Soil_Moisture_Retrieval_Data_AM/longitude",
    "Soil_Moisture_Retrieval_Data_AM/longitude_centroid",
    "Geolocation_Data_AM/longitude",
    "longitude",
    "lon"
  ),

  am_lat_candidates = c(
    "Soil_Moisture_Retrieval_Data_AM/latitude",
    "Soil_Moisture_Retrieval_Data_AM/latitude_centroid",
    "Geolocation_Data_AM/latitude",
    "latitude",
    "lat"
  ),

  # PM variable candidates
  pm_sm_candidates = c(
    "Soil_Moisture_Retrieval_Data_PM/soil_moisture_pm",
    "Soil_Moisture_Retrieval_Data_PM/soil_moisture_dca_pm",
    "Soil_Moisture_Retrieval_Data_PM/soil_moisture_scah_pm",
    "Soil_Moisture_Retrieval_Data_PM/soil_moisture_scav_pm",
    "Geophysical_Data_PM/soil_moisture_pm",
    "soil_moisture_pm",
    "sm_pm"
  ),

  pm_lon_candidates = c(
    "Soil_Moisture_Retrieval_Data_PM/longitude_pm",
    "Soil_Moisture_Retrieval_Data_PM/longitude_centroid_pm",
    "Geolocation_Data_PM/longitude_pm",
    "longitude_pm",
    "lon_pm"
  ),

  pm_lat_candidates = c(
    "Soil_Moisture_Retrieval_Data_PM/latitude_pm",
    "Soil_Moisture_Retrieval_Data_PM/latitude_centroid_pm",
    "Geolocation_Data_PM/latitude_pm",
    "latitude_pm",
    "lat_pm"
  ),

  # SMAP quality flag of each soil moisture variable. Every retrieval algorithm
  # has its own flag, so the flag that belongs to the soil moisture variable
  # found above is read (soil_moisture -> retrieval_qual_flag,
  # soil_moisture_dca -> retrieval_qual_flag_dca, and so on). It is written as
  # the column retrieval_qual_flag of every extracted CSV.
  #
  # The flag is a set of bits (SPL3SMP_E user guide, Table A-2). A bit set to 1
  # means the condition did NOT hold:
  #   bit 0 (value 1)  the retrieval does not have recommended quality. It was
  #                    made, but a surface condition was in the range where the
  #                    accuracy is uncertain (for example dense vegetation, with
  #                    vegetation water content between 5 and 30 kg/m2, which can
  #                    happen over Iowa corn at its peak in July and August; open
  #                    water; or radio interference)
  #   bit 1 (value 2)  the retrieval was skipped
  #   bit 2 (value 4)  the retrieval was not successful
  #   bit 3 (value 8)  the freeze/thaw retrieval was not successful
  # So for a pixel with a soil moisture value the flag is usually
  #   0  recommended quality
  #   1  not recommended
  #   8  recommended quality, freeze/thaw retrieval not successful
  #   9  not recommended, freeze/thaw retrieval not successful
  # and recommended quality means an even value (bit 0 is 0). The fill value
  # 65534 becomes NA, as for soil moisture.
  #
  # The gap-filling workflow treats every pixel with a soil moisture value as
  # observed, whatever its flag (decision of 2026-10-08). The flag is only
  # carried along, so results can also be reported for recommended-quality
  # pixels.
  am_flag_by_sm_variable = c(
    "Soil_Moisture_Retrieval_Data_AM/soil_moisture" = "Soil_Moisture_Retrieval_Data_AM/retrieval_qual_flag",
    "Soil_Moisture_Retrieval_Data_AM/soil_moisture_dca" = "Soil_Moisture_Retrieval_Data_AM/retrieval_qual_flag_dca",
    "Soil_Moisture_Retrieval_Data_AM/soil_moisture_scah" = "Soil_Moisture_Retrieval_Data_AM/retrieval_qual_flag_scah",
    "Soil_Moisture_Retrieval_Data_AM/soil_moisture_scav" = "Soil_Moisture_Retrieval_Data_AM/retrieval_qual_flag_scav"
  ),

  pm_flag_by_sm_variable = c(
    "Soil_Moisture_Retrieval_Data_PM/soil_moisture_pm" = "Soil_Moisture_Retrieval_Data_PM/retrieval_qual_flag_pm",
    "Soil_Moisture_Retrieval_Data_PM/soil_moisture_dca_pm" = "Soil_Moisture_Retrieval_Data_PM/retrieval_qual_flag_dca_pm",
    "Soil_Moisture_Retrieval_Data_PM/soil_moisture_scah_pm" = "Soil_Moisture_Retrieval_Data_PM/retrieval_qual_flag_scah_pm",
    "Soil_Moisture_Retrieval_Data_PM/soil_moisture_scav_pm" = "Soil_Moisture_Retrieval_Data_PM/retrieval_qual_flag_scav_pm"
  ),

  # CRS + GRID SIZE
  crs_wgs84 = 4326,
  crs_ease  = 6933,
  # Width of one SMAP 9-km cell on EASE-Grid 2.0, in meters (the 36-km cell,
  # 36032.220840584 m, divided by 4). It draws the square cell of each pixel in
  # 03_detrend_check.r. The earlier value 9024.31 m belongs to the older
  # EASE-Grid 1.0 and made neighboring cells overlap by 16 m.
  smap_cellsize = 9008.055210146,
  
  # DISCRETIZATION
  disc_obs = 3000,
  disc_twn = 3000,
  
  # PLOT LIMITS
  lims_sm_global = c(0.01, 0.51),
  
  # VARIOGRAM / DECONV CONFIG
  vgm_model = "Exp",
  ngroup = 12,
  rd = 0.4,
  maxIter = 1000,
  maxSampleNum = 1000
  
  )