## xai bias analysis: recording-effort grids for one corpus. CPU only.
## (1) Target-group effort, as analysis/R/paper_inputs.R site_effort_from_chunks(): the GBIF presence cells of ALL the
##     corpus's species, counted per 0.05-degree cell -> xai/effort/<corpus>.csv (ix, iy, n).
## (2) If the reptile occurrence parquet is readable (TABPFNSDM_REPTILE_OCC or tabpfnsdm_runs/data/reptiles/...),
##     reptile GBIF records per 0.05-degree cell inside the corpus's training extent -> <corpus>_reptile.csv.
## Window sums around a point are taken later (bias.py), so any window can be used. Temp-then-rename; skipped if done.
## Usage: Rscript export_effort.R <corpus>                                                    2026-11-17 xai
cp <- commandArgs(TRUE)[1]
CELL <- 0.05
## Paths (ported 2026-11-28 from the private xai/ folder, where they were fixed to the Vulcan project folder): RUNS
## is the run folder (TABPFNSDM_RUNS; on Vulcan the original tabpfnsdm_runs/); TABPFNSDM_CORPUS_OUT (the corpus
## project's output), TABPFNSDM_XAI_OUT (this analysis's outputs) and BIASSIM_ROOT can point each input elsewhere.
RUNS <- Sys.getenv("TABPFNSDM_RUNS", file.path(Sys.getenv("TABPFNSDM_REPO", "."), "analysis/output/runs"))
CORPUS_OUT <- Sys.getenv("TABPFNSDM_CORPUS_OUT", file.path(RUNS, "output/corpus"))
XAI <- Sys.getenv("TABPFNSDM_XAI_OUT", file.path(RUNS, "xai"))
P <- RUNS
O <- CORPUS_OUT
od <- file.path(XAI, Sys.getenv("XAI_EFFORT_DIR", "effort")); dir.create(od, recursive = TRUE, showWarnings = FALSE)
put <- function(d, f) { tmp <- paste0(f, ".tmp"); utils::write.csv(d, tmp, row.names = FALSE); stopifnot(file.size(tmp) > 0); file.rename(tmp, f) }
cells <- function(lon, lat, w = rep(1, length(lon))) {
  ok <- is.finite(lon) & is.finite(lat)
  a <- stats::aggregate(list(n = w[ok]), list(ix = floor(lon[ok] / CELL), iy = floor(lat[ok] / CELL)), sum)
  a[, c("ix", "iy", "n")]
}
f1 <- file.path(od, paste0(cp, ".csv")); fe <- file.path(od, paste0(cp, "_extent.csv"))
if (!file.exists(f1) || !file.exists(fe)) {
  pres <- list(); ext <- c(Inf, -Inf, Inf, -Inf); nsp <- 0L
  for (f in list.files(file.path(O, "chunks"), paste0("^", cp, "_chunk[0-9]+\\.rds$"), full.names = TRUE)) {
    x <- readRDS(f)
    for (s in names(x)) {
      if (is.null(x[[s]]$train_xy)) next
      xy <- as.data.frame(x[[s]]$train_xy)[, c("lon", "lat")]; if (!nrow(xy)) next       # by name, never by position
      p <- as.character(x[[s]]$train$occ) %in% c("1", "yes")
      pres[[length(pres) + 1L]] <- xy[p, , drop = FALSE]; nsp <- nsp + 1L
      ext <- c(min(ext[1], xy$lon, na.rm = TRUE), max(ext[2], xy$lon, na.rm = TRUE),
               min(ext[3], xy$lat, na.rm = TRUE), max(ext[4], xy$lat, na.rm = TRUE))
    }
    rm(x); gc()
  }
  pres <- do.call(rbind, pres)
  a <- cells(pres$lon, pres$lat)
  put(a, f1); put(data.frame(lon_min = ext[1], lon_max = ext[2], lat_min = ext[3], lat_max = ext[4], n_species = nsp,
                             n_presence_cells = nrow(pres)), fe)
  cat(cp, ": ", nsp, " species, ", nrow(pres), " presence cells, ", nrow(a), " effort cells\n", sep = "")
}
f2 <- file.path(od, paste0(cp, "_reptile.csv"))
rp <- Sys.getenv("TABPFNSDM_REPTILE_OCC", file.path(RUNS, "data/reptiles/reptile_benchmark_occurrences.parquet"))
if (!file.exists(f2)) {
  if (file.exists(rp) && requireNamespace("arrow", quietly = TRUE)) {
    e <- utils::read.csv(fe)
    d <- tabpfnsdm::reptile_occurrences(rp)
    k <- d$lon >= e$lon_min - 1 & d$lon <= e$lon_max + 1 & d$lat >= e$lat_min - 1 & d$lat <= e$lat_max + 1
    if (sum(k) > 0) { a <- cells(d$lon[k], d$lat[k]); put(a, f2); cat("reptile records in extent:", sum(k), "in", nrow(a), "cells\n") }
    else cat("no reptile records in the extent\n")
  } else cat("reptile parquet not readable at", rp, "\n")
}
cat("done\n")
