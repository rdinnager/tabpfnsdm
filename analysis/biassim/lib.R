## Regional-bias simulation (Supplement S25, main-text Figure 6): shared definitions.
## Ported 2026-11-28 into the public repo from the private hpc/jobs/biassim-*.R (written 2026-11-17); only the paths
## changed: everything is relative to this repository, and outputs go to analysis/output/biassim unless BIASSIM_ROOT
## says otherwise. Run the steps through the `biassim` targets project (analysis/biassim.R).
## Design: TabPFN-SDM/notes/2026-11-17_regional_bias_sim_design.md. Sourced by prep.R, gen.R,
## ft.R and score.R. Uses the installed tabpfnsdm package unchanged (a few internal helpers are read
## through its namespace, as hpc/jobs/diag_sim_bias0.R does). Every output goes under tabpfnsdm_runs/biassim/.
suppressPackageStartupMessages(library(tabpfnsdm))
ns <- asNamespace("tabpfnsdm")
`%||%` <- function(a, b) if (is.null(a)) b else a

## REPO: the root of this repository (the folder holding DESCRIPTION), from BIASSIM_REPO or this file's location
REPO <- Sys.getenv("BIASSIM_REPO", normalizePath(file.path(src, "..", ".."), winslash = "/", mustWork = FALSE))
ROOT <- Sys.getenv("BIASSIM_ROOT", file.path(REPO, "analysis/output/biassim"))
TOY <- nzchar(Sys.getenv("BIASSIM_TOY"))            # synthetic landscape, tiny sizes: a local CPU check of the code
envint <- function(name, default) { v <- Sys.getenv(name); if (nzchar(v)) as.integer(v) else as.integer(default) }

D <- list(
  n_datasets = envint("BIASSIM_NDATASETS", if (TOY) 2 else 6),   # the toy check uses two datasets
  n_ft = envint("BIASSIM_NFT", if (TOY) 6 else 200),        # finetuning species per dataset
  n_eval = envint("BIASSIM_NEVAL", if (TOY) 3 else 60),     # set-aside species per dataset
  strength = 3,                                             # bias strength of the biased arms
  dose = c(F075 = 0.75, F150 = 1.5, F600 = 6),              # arm F: arm A's surfaces at other strengths
  dose_datasets = 1:3,
  epochs = if (TOY) 1L else 20L, tasks = if (TOY) 8L else 1200L,   # tasks per epoch (per-dataset; shared equally otherwise)
  seed = 32639L)
D$dose_datasets <- intersect(D$dose_datasets, seq_len(D$n_datasets))
## BIASSIM_ARMS (comma-separated) limits the run to some arms; the toy check runs A, C and D only
RUN_ARMS <- strsplit(Sys.getenv("BIASSIM_ARMS", if (TOY) "A,C,D" else ""), ",", fixed = TRUE)[[1]]

path <- function(...) { f <- file.path(ROOT, ...); dir.create(dirname(f), recursive = TRUE, showWarnings = FALSE); f }
save_rds_atomic <- function(x, f) {
  tmp <- paste0(f, ".tmp"); saveRDS(x, tmp)
  if (!file.exists(tmp) || file.size(tmp) == 0) stop("empty write: ", tmp)
  file.rename(tmp, f); invisible(f)
}
write_csv_atomic <- function(x, f) {
  tmp <- paste0(f, ".tmp"); utils::write.csv(x, tmp, row.names = FALSE, na = "")
  if (!file.exists(tmp) || file.size(tmp) == 0) stop("empty write: ", tmp)
  file.rename(tmp, f); invisible(f)
}
stamp <- function(...) cat(format(Sys.time(), "%H:%M:%S"), ..., "\n")
dname <- function(k) sprintf("d%02d", as.integer(k))

## ---- arms ---------------------------------------------------------------------------------------------------
## group "one": every dataset on the same window; "sep": one window per dataset.
## surface: "own" = the dataset's own surface, "s1" = surface 1 for every dataset, "none" = no bias.
ARMS <- data.frame(
  arm = c("A", "B", "C", names(D$dose), "D", "E"),
  group = c(rep("one", 3 + length(D$dose)), "sep", "sep"),
  surface = c("own", "s1", "none", rep("own", length(D$dose)), "own", "none"),
  strength = c(D$strength, D$strength, 0, unname(D$dose), D$strength, 0),
  stringsAsFactors = FALSE)
if (length(RUN_ARMS)) ARMS <- ARMS[ARMS$arm %in% RUN_ARMS, ]
arm_datasets <- function(arm) if (arm %in% names(D$dose)) D$dose_datasets else seq_len(D$n_datasets)
arms_of <- function(group, k) {
  a <- ARMS[ARMS$group == group, ]
  a[vapply(a$arm, function(x) k %in% arm_datasets(x), TRUE), ]
}

## ---- windows --------------------------------------------------------------------------------------------------
.cache <- new.env()
toy_stack <- function() { if (is.null(.cache$toy)) .cache$toy <- tabpfnsdm::sim_toy_stack(size = 400L); .cache$toy }
chelsa <- function() {
  if (is.null(.cache$r)) {
    dir <- Sys.getenv("TABPFNSDM_CHELSA_DIR"); mask <- Sys.getenv("TABPFNSDM_LAND_MASK")
    f <- file.path(dir, sprintf("CHELSA_bio%02d_1981-2010_V.2.1.tif", 1:19))
    if (!all(file.exists(f)) || !file.exists(mask)) stop("CHELSA layers or land mask missing (TABPFNSDM_CHELSA_DIR, TABPFNSDM_LAND_MASK)")
    .cache$r <- terra::rast(f); .cache$mk <- terra::rast(mask)
  }
  .cache
}

#' The simulator's window at a pool entry (r0, c0, n_cell on the global CHELSA grid), read from the window's own
#' rows and columns instead of loading the 49 GB global stack. The block is put in the form of
#' tabpfnsdm::sim_land_stack() (land cells in cell order, the same land rule), so tabpfnsdm::sim_window_at() gives
#' the window it gives on the global stack; r0 and c0 are restored afterwards because the simulator keys the
#' window's shared draws (region, survey footprint, sampling intensity) on them. Cells are addressed by row and
#' column index, never by an extent: a first version cropped by extent and one of three test windows came out
#' different from the paper simulation's (2026-11-17, prep job 2412496). prep.R checks the parity.
get_window <- function(pw) {
  if (TOY) return(tabpfnsdm::sim_window_at(toy_stack(), pw$r0, pw$c0, pw$n_cell))
  ch <- chelsa(); n <- pw$n_cell
  if (pw$r0 + n - 1L > terra::nrow(ch$r) || pw$c0 + n - 1L > terra::ncol(ch$r)) return(NULL)
  v <- terra::values(ch$r, row = pw$r0, nrows = n, col = pw$c0, ncols = n, mat = TRUE)       # n*n x 19, row-major
  m <- as.logical(terra::values(ch$mk, row = pw$r0, nrows = n, col = pw$c0, ncols = n, mat = FALSE)); m[is.na(m)] <- FALSE
  ok <- m & rowSums(!is.finite(v)) == 0
  if (!any(ok)) return(NULL)
  rows <- pw$r0 + seq_len(n) - 1L; cols <- pw$c0 + seq_len(n) - 1L
  cells <- as.vector(t(outer((rows - 1) * terra::ncol(ch$r), cols, "+")))                    # row-major, as `v`
  Ml <- v[ok, , drop = FALSE]; colnames(Ml) <- names(ch$r)
  map <- integer(n * n); map[ok] <- seq_len(sum(ok))
  st <- list(Ml = Ml, map = map, xy = terra::xyFromCell(ch$r, cells[ok]), res_deg = terra::res(ch$r)[1], nr = n, nc = n,
             layers = names(ch$r))
  win <- tabpfnsdm::sim_window_at(st, 1L, 1L, n)
  if (is.null(win)) return(NULL)
  win$r0 <- pw$r0; win$c0 <- pw$c0
  win
}

window_pool <- function() {
  if (TOY) {
    set.seed(D$seed); k <- 40
    cx <- stats::runif(k, 10, 13.3); cy <- stats::runif(k, 46.7, 50)
    pts <- list(lon = rep(cx, each = 200) + stats::rnorm(200 * k, 0, 0.05), lat = rep(cy, each = 200) + stats::rnorm(200 * k, 0, 0.05))
    return(tabpfnsdm::sim_window_pool(toy_stack(), n_windows = 60, seed = 42639L, pts = pts, n_cell_range = c(120L, 160L)))
  }
  ## the effort pool of the paper simulation (job 2325103), read-only
  readRDS(Sys.getenv("BIASSIM_POOL", file.path(REPO, "analysis/_targets/simulation/objects/pool_effort")))
}

std <- function(x) (x - mean(x)) / max(1e-8, stats::sd(x))

#' Surface k of the one-region arms: a Gaussian random field with a range of 20-60 cells at 30 arc-seconds (several
#' well-recorded areas per window, and surfaces nearly uncorrelated with each other; with 40-120 cells the six surfaces
#' of the toy check correlated at up to 0.85), as an effort layer (the simulator takes its log as the bias covariate).
grf_surface <- function(win, k) {
  gs <- ns$.grf_scale(win)
  ns$.sim_seed(D$seed + 7000L + k, {
    rg <- gs * stats::runif(1, 2, 6)
    list(range_cells = rg, effort = exp(std(tabpfnsdm::sim_grf(win$n_cell, range = rg)[win$pos])))
  })
}

#' The window and effort layers of one dataset: `effort` per arm (NULL = flat), and `z`, the standardised bias
#' covariate of every surface that matters for the dataset, per window cell.
dataset_setup <- function(group, k, W = readRDS(path("windows.rds"))) {
  pw <- if (group == "one") W$base else W$sep[[k]]
  win <- get_window(pw)
  if (is.null(win)) stop("window unreadable: ", group, " ", k)
  n <- nrow(win$env)
  if (group == "one") {
    S <- lapply(seq_len(D$n_datasets), function(j) grf_surface(win, j))
    z <- vapply(S, function(s) std(log(s$effort)), numeric(n)); colnames(z) <- sprintf("s%d", seq_len(D$n_datasets))
    eff <- list(own = S[[k]]$effort, s1 = S[[1]]$effort, none = rep(1, n))
    info <- data.frame(surface = colnames(z), range_cells = vapply(S, `[[`, 0, "range_cells"))
  } else {
    e <- ns$.effort_weights(win, pw$kde)
    if (is.null(e)) stop("no effort surface for window ", k)
    z <- cbind(kde = std(log(e)))
    eff <- list(own = e, none = e)        # "none" keeps the layer and sets the strength to 0: the same random draws
    info <- data.frame(surface = "kde", range_cells = NA_real_)
  }
  ## how visible each surface is in predictor space: R2 of the bias covariate on the 19 predictors, over window cells
  info$r2_env <- vapply(seq_len(ncol(z)), function(j) summary(stats::lm(z[, j] ~ win$env))$r.squared, 0)
  fp <- ns$.window_draws(win)
  list(win = win, pw = pw, z = z, effort = eff, info = info, fp = fp, sites = ns$.survey_sites(win, fp))
}

## ---- species files -------------------------------------------------------------------------------------------
species_file <- function(arm, k, role) path("species", arm, sprintf("%s_%s.rds", dname(k), role))
done_file <- function(arm, k) path("species", arm, sprintf("%s.done", dname(k)))
read_species <- function(arm, ks, role) {
  out <- list()
  for (k in ks) out <- c(out, readRDS(species_file(arm, k, role)))
  out
}

## ---- finetune manifest ------------------------------------------------------------------------------------------
manifest <- function() {
  rows <- list()
  add <- function(arm, model, kind, src, epochs = D$epochs)
    rows[[length(rows) + 1L]] <<- data.frame(arm = arm, model = model, kind = kind, sources = paste(src, collapse = ","),
                                             epochs = epochs, weights = path("weights", arm, paste0(model, ".pt")))
  for (arm in c("A", "B", "C", "D", "E")) {
    ks <- arm_datasets(arm)
    for (k in ks) add(arm, paste0("pd_", dname(k)), "per_dataset", k)
    add(arm, "all", "all_datasets", ks)
    for (k in ks) add(arm, paste0("loo_", dname(k)), "leave_one_out", setdiff(ks, k))
  }
  for (arm in names(D$dose)) for (k in arm_datasets(arm)) add(arm, paste0("pd_", dname(k)), "per_dataset", k)
  ## the pilot's shorter runs (the 20-epoch pilot runs are the real rows A/pd_d01 and C/pd_d01)
  for (arm in c("A", "C")) add(arm, "pilot10_pd_d01", "per_dataset", 1L, epochs = 10L)
  m <- do.call(rbind, rows)
  if (length(RUN_ARMS)) m <- m[m$arm %in% RUN_ARMS, ]
  m$row <- seq_len(nrow(m)); m
}
