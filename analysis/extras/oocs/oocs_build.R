## Out-of-corpus species (OOCS) check, step 1: training tables for presence-only species that are NOT in a survey
## dataset but live near its survey sites, built the way the v16 benchmark builds its species.
## Russell, 2026-11-25: "try and get some PO data not in our corpora, sampled from somewhere near where the corpora
## covers, predict their distribution with our finetuned model and see if their predictions also are less skewed
## towards known spatial bias".
##
## Per survey dataset (the 15 paired surveys):
##   candidates  = GBIF species (2026-11-01 snapshot cells) of the dataset's main taxonomic classes, not among the
##                 dataset's species, with >= MIN_NEAR (100) 30" cells within 0.5 degrees of a survey site;
##                 N_SPECIES drawn at random (seed 1) from them.
##   presences   = the species' 30" cells inside the dataset's background extent, survey-site cells removed.
##   background  = the dataset's own background cells (pooled over its species) inside the concave hull (ratio 0.3)
##                 of the presences and survey sites, buffered 250 km; max(10,000, min(40,000, 4 x presences)) drawn;
##                 presences then subsampled so prevalence <= 0.2 (the benchmark's rules).
##   predictors  = the benchmark's 24 (04d_predictors.R), read from the dataset's env_cells where cached, else
##                 extracted with the same functions.
##   sites       = the dataset's survey sites with their predictors, and recording effort there computed as in the
##                 paper (presence cells of the dataset's species, 0.05 degree cells, 3 x 3 window).
## Output: <OUT>/<corpus>.rds = list(species = named list of data frames (occ + 24 predictors), sites = data frame
##   (site, lon, lat, effort, 24 predictors), meta = data frame of the chosen species). Resumable: a corpus whose file
##   exists is skipped.  2026-11-25, tabpfn-rev-orch.
##   Rscript scripts/oocs_build.R [corpus,...]
suppressPackageStartupMessages({ library(data.table); library(arrow); library(sf); library(terra) })
sf_use_s2(FALSE)
BENCH <- Sys.getenv("OOCS_BENCHMARK")      # the sdm-survey-benchmark release root (corpus/, ref/)
CELLS <- Sys.getenv("OOCS_GBIF_CELLS")     # GBIF species x 30" cell snapshot (2026-11-01), the release's source
OUT <- Sys.getenv("OOCS_OUT", "oocs_out"); dir.create(OUT, showWarnings = FALSE)
N_SPECIES <- 30L; MIN_NEAR <- 100L;   # 100 near cells: excludes vagrants and escapes seen in the Swiss smoke test
 MIN_TOTAL <- 50L; MAX_PRES <- 10000L
CORPORA <- c("abmi", "ausplots", "czech", "fithian", "glc2023", "naamp", "neon", "nwca", "sebms", "snapshot_usa",
             "swiss", "taiwan", "uk", "wcbs", "wet_tropics")
a <- commandArgs(TRUE); if (length(a)) CORPORA <- strsplit(a[1], ",")[[1]]
L <- jsonlite::fromJSON(file.path(BENCH, "ref", "land30.json"))
say <- function(...) cat(format(Sys.time(), "%H:%M:%S"), ..., "\n")

## predictor extraction: the functions of sdm-survey-benchmark R/04d_predictors.R, same sources and rules
## predictor extraction helpers of the benchmark build (sdm-survey-benchmark; not in this repository)
source(Sys.getenv("OOCS_EXTRACTION_HELPERS"))
terraOptions(progress = 0)
CORR <- load_cell_corrections(Sys.getenv("OOCS_PRECIP_CORRECTIONS"))
SEAS <- c(dtp = file.path(Sys.getenv("OOCS_SEASONAL_DIR"), "dtp_1981-2010_V.2.1.tif"),
          fhalf_logit = file.path(Sys.getenv("OOCS_SEASONAL_DIR"), "fhalf_logit_1981-2010_V.2.1.tif"))
CLIM <- c("bio01", "bio02", "bio04", "bio05", "bio06", sprintf("bio%02d", 10:17), "fcf", "gsl", "gsp", "scd", "swe",
          "dtp", "fhalf_logit")
TOPO <- c(elevation = "elevation", slope = "slope", roughness = "roughness", tpi = "tpi")
TOPO_DIR <- Sys.getenv("OOCS_TOPO_DIR")   # EarthEnv topography layers
PRED <- c(CLIM, names(TOPO))
clim_at <- function(v, cells) {
  r <- rast(if (v %in% names(SEAS)) SEAS[[v]] else chelsa_file(v))
  cc <- remap_pole_cells(cells)
  x <- terra::extract(r, cc)[, 1]
  if (v %in% names(SEAS)) return(x)
  x <- apply_cell_corrections(v, cc, x, CORR)
  p <- if (v == "gsp") terra::extract(rast(chelsa_file("gsl")), cc)[, 1] else if (v == "swe") terra::extract(rast(chelsa_file("scd")), cc)[, 1] else NULL
  apply_rule(v, x, p)
}
env_for <- function(row, col) {
  cells <- row * L$ncol + col + 1
  lon <- L$xmin + (col + .5) * L$res; lat <- L$ymax - (row + .5) * L$res
  out <- data.table(row = row, col = col)
  for (v in CLIM) set(out, j = v, value = clim_at(v, cells))
  for (v in names(TOPO)) set(out, j = v, value = terra::extract(rast(file.path(TOPO_DIR, sprintf("%s_1KMmd_GMTEDmd.tif", TOPO[[v]]))), cbind(lon, lat))[, 1])
  out
}
lonlat <- function(row, col) data.table(lon = L$xmin + (col + .5) * L$res, lat = L$ymax - (row + .5) * L$res)

taxa <- as.data.table(read_parquet(file.path(CELLS, "taxa.parquet"), col_select = c("specieskey", "species", "class", "order", "n")))
cells_ds <- open_dataset(file.path(CELLS, "cells"))

for (cp in CORPORA) {
  f_out <- file.path(OUT, paste0(cp, ".rds"))
  if (file.exists(f_out)) { say(cp, "done already"); next }
  say(cp, "start")
  D <- file.path(BENCH, "corpus", cp)
  sp <- fread(file.path(D, "species.csv"))
  tr <- as.data.table(read_parquet(file.path(D, "train.parquet"), col_select = c("species_key", "pa", "row", "col")))
  env <- as.data.table(read_parquet(file.path(D, "env_cells.parquet")))[, c("row", "col", PRED), with = FALSE]
  sites <- fread(file.path(D, "env_sites.csv"))
  ## the dataset's classes: those holding >= 10% of its species
  cl <- taxa[specieskey %in% sp$species_key, .N, by = class][, share := N / sum(N)][share >= 0.10, class]
  ## survey neighbourhood: 0.5-degree blocks holding a site, and their 8 neighbours
  blk <- sites[, .(bx = floor(lon / .5), by = floor(lat / .5))]
  blk <- unique(rbindlist(lapply(-1:1, \(dx) rbindlist(lapply(-1:1, \(dy) blk[, .(bx = bx + dx, by = by + dy)])))))
  blk_key <- paste(blk$bx, blk$by)
  ## the dataset's extent (its background cells) and the cells of its survey sites
  bg <- unique(tr[pa == 0, .(row, col)])
  xr <- range(bg$col); yr <- range(bg$row)
  site_cells <- unique(sites[, .(row = as.integer(floor((L$ymax - lat) / L$res)), col = as.integer(floor((lon - L$xmin) / L$res)))])
  ## candidate species: right classes, not in the dataset; their cells inside the dataset's extent
  cand_keys <- taxa[class %in% cl & !(specieskey %in% sp$species_key), specieskey]
  cy_r <- 20879L - yr
  cc <- as.data.table(cells_ds |> dplyr::filter(cx >= !!xr[1], cx <= !!xr[2], cy >= !!min(cy_r), cy <= !!max(cy_r)) |>
                        dplyr::filter(specieskey %in% !!cand_keys) |> dplyr::select(specieskey, cx, cy) |> dplyr::collect())
  cc[, `:=`(row = 20879L - cy, col = cx)]
  cc <- cc[!site_cells, on = c("row", "col")]
  ll <- lonlat(cc$row, cc$col)
  cc[, near := paste(floor(ll$lon / .5), floor(ll$lat / .5)) %in% blk_key]
  st <- cc[, .(total = .N, near = sum(near)), by = specieskey][total >= MIN_TOTAL & near >= MIN_NEAR]
  set.seed(1)
  pick <- st[sample(.N, min(.N, N_SPECIES))]
  say(cp, ": classes", paste(cl, collapse = "/"), "|", nrow(st), "candidates,", nrow(pick), "chosen")
  ## background pool: unique background cells with predictors
  pool <- merge(bg, env, by = c("row", "col"))
  pool_ll <- lonlat(pool$row, pool$col)
  pool_sf <- st_as_sf(pool_ll, coords = c("lon", "lat"), crs = 4326)
  out <- list()
  for (k in pick$specieskey) {
    p <- cc[specieskey == k, .(row, col)]
    pll <- lonlat(p$row, p$col)
    set.seed(2)
    hp <- rbind(pll[sample(.N, min(.N, 5000L))], sites[, .(lon, lat)])
    hull <- st_buffer(st_transform(st_concave_hull(st_union(st_as_sf(hp, coords = c("lon", "lat"), crs = 4326)), ratio = 0.3), 3857), 250000)
    inside <- lengths(st_intersects(st_transform(pool_sf, 3857), hull)) > 0
    n_bg <- min(sum(inside), max(10000L, min(40000L, 4L * nrow(p))))
    set.seed(3)
    b <- pool[which(inside)[sample.int(sum(inside), n_bg)]]
    n_p <- min(nrow(p), floor(0.25 * nrow(b)), MAX_PRES)
    p <- p[sample(.N, n_p)]
    pe <- merge(p, env, by = c("row", "col"))
    miss <- p[!pe, on = c("row", "col")]
    if (nrow(miss)) pe <- rbind(pe, env_for(miss$row, miss$col))
    d <- rbind(cbind(occ = 1L, pe[, ..PRED]), cbind(occ = 0L, b[, ..PRED]))
    d <- d[complete.cases(d)]
    out[[k]] <- as.data.frame(d)
  }
  ## effort at the survey sites, as in the paper: the dataset's presence cells, 0.05 degree cells, 3 x 3 window
  pr <- lonlat(tr[pa == 1]$row, tr[pa == 1]$col)
  ex <- floor(pr$lon / .05); ey <- floor(pr$lat / .05)
  cnt <- table(paste(ex, ey))
  sx <- floor(sites$lon / .05); sy <- floor(sites$lat / .05)
  eff <- numeric(nrow(sites))
  for (dx in -1:1) for (dy in -1:1) { v <- as.numeric(cnt[paste(sx + dx, sy + dy)]); eff <- eff + ifelse(is.na(v), 0, v) }
  sites[, effort := eff]
  meta <- merge(pick, taxa[, .(specieskey, species, class, order)], by = "specieskey")
  meta[, `:=`(corpus = cp, n_presences = vapply(out[specieskey], \(x) sum(x$occ == 1), 1L),
              n_background = vapply(out[specieskey], \(x) sum(x$occ == 0), 1L))]
  res <- list(species = out, sites = as.data.frame(sites[, c("site", "lon", "lat", "effort", PRED), with = FALSE]),
              meta = as.data.frame(meta))
  tmp <- paste0(f_out, ".tmp"); saveRDS(res, tmp); stopifnot(file.size(tmp) > 0, file.rename(tmp, f_out))
  say(cp, "written:", length(out), "species,", nrow(sites), "sites")
}
