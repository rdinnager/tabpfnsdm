## Configuration shared by every project: paths, the compute/load switch per project, run settings.
## Values come from config.yaml (or the file named by TABPFNSDM_CONFIG); any path can be overridden by an
## environment variable, so machine-specific locations never need to be written into the repository.

PATH_ENV <- c(benchmark = "TABPFNSDM_BENCHMARK", disdat_bundle = "TABPFNSDM_DISDAT_BUNDLE",
              disdat_coords = "TABPFNSDM_DISDAT_COORDS",
              reference = "TABPFNSDM_REFERENCE", released = "TABPFNSDM_RELEASED",
              weights = "TABPFNSDM_WEIGHTS", output = "TABPFNSDM_OUTPUT")

analysis_config <- function(file = Sys.getenv("TABPFNSDM_CONFIG", "config.yaml")) {
  cfg <- yaml::read_yaml(file)
  for (k in names(PATH_ENV)) {
    v <- Sys.getenv(PATH_ENV[[k]])
    if (nzchar(v)) cfg$paths[[k]] <- v
  }
  for (p in names(cfg$modes)) {
    v <- Sys.getenv(paste0("TABPFNSDM_MODE_", toupper(p)))
    if (nzchar(v)) cfg$modes[[p]] <- v
  }
  sim_env <- c(chelsa_dir = "TABPFNSDM_CHELSA_DIR", chelsa_dem = "TABPFNSDM_CHELSA_DEM",
               worldclim_5m = "TABPFNSDM_WORLDCLIM_5M", effort_points = "TABPFNSDM_EFFORT_POINTS",
               land_mask = "TABPFNSDM_LAND_MASK")
  for (k in names(sim_env)) {
    v <- Sys.getenv(sim_env[[k]])
    if (nzchar(v)) cfg$simulation[[k]] <- v
  }
  if (nzchar(Sys.getenv("TABPFNSDM_TABPFN_DEVICE"))) cfg$run$tabpfn_device <- Sys.getenv("TABPFNSDM_TABPFN_DEVICE")
  if (nzchar(Sys.getenv("TABPFNSDM_RUN_TABPFN"))) cfg$run$tabpfn <- as.logical(Sys.getenv("TABPFNSDM_RUN_TABPFN"))
  cfg
}

#' "compute" or "load" for a project (or a part of one, e.g. "elith_classical")
project_mode <- function(cfg, project) {
  m <- cfg$modes[[project]] %||% "compute"
  if (!m %in% c("compute", "load")) stop("mode for ", project, " must be compute or load, not ", m)
  m
}

`%||%` <- function(a, b) if (is.null(a)) b else a

out_path <- function(cfg, project, file) {
  d <- file.path(cfg$paths$output, project)
  dir.create(d, recursive = TRUE, showWarnings = FALSE)
  file.path(d, file)
}

released_path <- function(cfg, project, file) file.path(cfg$paths$released, project, file)

write_csv_atomic <- function(x, path) {
  tmp <- paste0(path, ".tmp")
  utils::write.csv(x, tmp, row.names = FALSE, na = "")
  if (!file.exists(tmp) || file.size(tmp) == 0) stop("empty write: ", tmp)
  file.rename(tmp, path)
  path
}

read_csv_plain <- function(path) utils::read.csv(path, stringsAsFactors = FALSE)
