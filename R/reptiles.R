## The reptile range-map corpus: GBIF reptile records x expert range polygons, built from the user's own downloads.
##
## Used for validation only (Russell, 2026-11-12): the labels are expert range polygons, not surveys. Each species
## trains on its GBIF presence cells plus one half of its target-group background, and is tested on the other half,
## labelled by whether each point falls inside the species' range polygon (the disjoint-halves construction of
## 2026-08-20; the earlier version reused the training background as the test set). 800 species are drawn, stratified
## by presence-count decile; 600 of them are drawn (again by decile) for the reptile-only finetune and the rest are
## the held-out species the paper scores.
##
## A port of TabPFN-SDM/R/reptile_benchmark.R, scripts/run_m7b_reptile.R (stages thin, extract, datasets) and
## scripts/run_e2_reptile_finetune.R (stage corpus), with the same random draws.
##
## 🔴 The range polygons (IUCN / GARD) are licensed. The code reads the user's own copy; nothing derived from them (the
## corpus, its test labels) belongs in the repository or the public release.

utils::globalVariables(c("species", "n_pres", "dec"))

#' Read and clean the reptile occurrence records
#'
#' GBIF records filtered as in the revision: species rank, present, finite coordinates that are not (0, 0), and
#' coordinate uncertainty at most `max_uncertainty` metres when recorded (missing is kept: most records omit it).
#' @param path The occurrence parquet (`reptile_benchmark_occurrences.parquet`).
#' @param max_uncertainty Largest coordinate uncertainty kept, in metres.
#' @param min_year Optional earliest year.
#' @return A data frame: `species`, `lon`, `lat`, in file order.
#' @export
reptile_occurrences <- function(path, max_uncertainty = 10000, min_year = NULL) {
  if (!requireNamespace("arrow", quietly = TRUE)) stop("reading the occurrences needs the 'arrow' package", call. = FALSE)
  d <- as.data.frame(arrow::read_parquet(path, col_select = c("species", "taxonRank", "decimalLatitude",
                                                               "decimalLongitude", "coordinateUncertaintyInMeters",
                                                               "year", "occurrenceStatus")))
  d <- d[d$taxonRank %in% "SPECIES" & d$occurrenceStatus %in% "PRESENT", , drop = FALSE]
  x <- d$decimalLongitude; y <- d$decimalLatitude; u <- d$coordinateUncertaintyInMeters
  keep <- is.finite(x) & is.finite(y) & abs(x) <= 180 & abs(y) <= 90 & !(x == 0 & y == 0) &
    (is.na(u) | u <= max_uncertainty)
  if (!is.null(min_year)) keep <- keep & (is.na(d$year) | d$year >= min_year)
  d <- d[keep, , drop = FALSE]
  data.frame(species = d$species, lon = d$decimalLongitude, lat = d$decimalLatitude)
}

#' Thin records to the predictor grid
#'
#' One record per species per 30-arc-second cell (CHELSA's grid), kept at the cell centre: duplicate records in a cell
#' add sampling effort, not environment.
#' @param occ From [reptile_occurrences()].
#' @param res Cell size in degrees.
#' @return A data frame `species`, `ix`, `iy`, `lon`, `lat` (first occurrence order).
#' @export
reptile_thin <- function(occ, res = 1 / 120) {
  ix <- floor(occ$lon / res); iy <- floor(occ$lat / res)
  keep <- !duplicated(data.frame(occ$species, ix, iy))
  data.frame(species = occ$species[keep], ix = ix[keep], iy = iy[keep],
             lon = (ix[keep] + 0.5) * res, lat = (iy[keep] + 0.5) * res)
}

#' The 19 CHELSA bioclim layers
#' @param dir Folder holding `CHELSA_bio01_1981-2010_V.2.1.tif` ... `bio19`. Read seek-heavy rasters from local disk,
#'   not a synced drive.
#' @return File paths.
#' @export
chelsa_bioclim_files <- function(dir) {
  p <- file.path(dir, sprintf("CHELSA_bio%02d_1981-2010_V.2.1.tif", 1:19))
  miss <- p[!file.exists(p)]
  if (length(miss)) stop("missing CHELSA layers: ", paste(basename(miss), collapse = ", "), call. = FALSE)
  p
}

#' Extract CHELSA at the unique cells
#'
#' Once over the union of cells of all species (many species share cells); chunked. Cells with any missing layer are
#' dropped.
#' @param cells Unique cells: `ix`, `iy`, `lon`, `lat`.
#' @param files From [chelsa_bioclim_files()].
#' @param chunk Cells per extraction call.
#' @return `cells` with `bio01` ... `bio19`, complete rows only.
#' @export
reptile_extract <- function(cells, files, chunk = 50000L) {
  stk <- terra::rast(files); names(stk) <- sprintf("bio%02d", 1:19)
  idx <- split(seq_len(nrow(cells)), ceiling(seq_len(nrow(cells)) / chunk))
  env <- do.call(rbind, lapply(idx, \(i) terra::extract(stk, as.matrix(cells[i, c("lon", "lat")]))))
  res <- cbind(cells, env)
  res[stats::complete.cases(res[, sprintf("bio%02d", 1:19)]), , drop = FALSE]
}

#' Draw the reptile species
#'
#' Species with at least `min_pres` presence cells (with environment); when there are more than `n_species`, a draw
#' stratified by presence-count decile (`set.seed(seed)`, then `ceiling(n_species / 10)` per decile and the first
#' `n_species`), as the revision drew its 800 so that the small-sample end stays represented.
#' @param cells Thinned presence cells with a `cell` key, restricted to cells with environment.
#' @param n_species,min_pres,seed Settings.
#' @return A data frame `species`, `n_pres`, in draw order.
#' @export
reptile_select_species <- function(cells, n_species = 800L, min_pres = 20L, seed = 32639L) {
  if (!requireNamespace("dplyr", quietly = TRUE)) stop("the species draw needs 'dplyr' (its slice_sample)", call. = FALSE)
  per <- dplyr::count(dplyr::tibble(species = cells$species), species, name = "n_pres")
  per <- dplyr::arrange(per[per$n_pres >= min_pres, ], dplyr::desc(n_pres))
  if (nrow(per) > n_species) {
    set.seed(seed)
    per <- dplyr::mutate(per, dec = dplyr::ntile(n_pres, 10))
    per <- dplyr::slice_sample(dplyr::group_by(per, dec), n = ceiling(n_species / 10))
    per <- dplyr::slice_head(dplyr::ungroup(per), n = n_species)
    per$dec <- NULL
  }
  as.data.frame(per)
}

#' Split the reptile species into finetuning and held-out species
#'
#' `n_finetune / n` of each presence-count decile go to finetuning (`set.seed(seed)`), the rest are held out; as the
#' revision's E2 split (600 / 200 of 800).
#' @param per From [reptile_select_species()].
#' @param n_finetune Finetuning species.
#' @param seed Seed.
#' @return `list(finetune, holdout)`, species names (the held-out ones in `per` order).
#' @export
reptile_split_species <- function(per, n_finetune = 600L, seed = 32639L) {
  set.seed(seed)
  p <- dplyr::mutate(dplyr::as_tibble(per), dec = dplyr::ntile(n_pres, 10))
  ft <- dplyr::pull(dplyr::ungroup(dplyr::slice_sample(dplyr::group_by(p, dec), prop = n_finetune / nrow(p))), "species")
  list(finetune = ft, holdout = setdiff(per$species, ft))
}

#' One reptile species in the corpus form
#'
#' Target-group background inside the species' presence bounding box widened by `buffer` degrees (at least 200
#' candidates), `n_bg` drawn (`set.seed(seed)`); the background is halved (`set.seed(seed + 7)`), one half trains (as
#' absences) and the other is the test set, labelled by the range polygon. NULL when the species has fewer than 20
#' presence cells, too small a pool, no polygon, or a test half with fewer than 5 points inside or 10 outside the
#' range. The draws are the revision's (`make_reptile_species_data()`, regime "range").
#'
#' @param pres Presence cells of the species: `lon`, `lat`, `bio01`-`bio19`.
#' @param tgb The target-group pool: `lon`, `lat`, `bio01`-`bio19`.
#' @param range_poly The species' range polygon(s), an `sf` geometry (EPSG:4326).
#' @param n_bg,buffer,seed Settings.
#' @return `list(train, test, train_xy, test_xy, source = "reptile")` or NULL.
#' @export
reptile_species <- function(pres, tgb, range_poly, n_bg = 10000L, buffer = 5, seed = 32639L) {
  if (nrow(pres) < 20 || is.null(range_poly)) return(NULL)
  bio <- sprintf("bio%02d", 1:19)
  set.seed(seed)
  sel <- tgb$lon >= min(pres$lon) - buffer & tgb$lon <= max(pres$lon) + buffer &
    tgb$lat >= min(pres$lat) - buffer & tgb$lat <= max(pres$lat) + buffer
  pool <- tgb[sel, , drop = FALSE]
  if (nrow(pool) < 200) return(NULL)
  bg <- pool[sample.int(nrow(pool), min(n_bg, nrow(pool))), , drop = FALSE]
  pts <- sf::st_as_sf(bg[, c("lon", "lat")], coords = c("lon", "lat"), crs = 4326)
  inside <- lengths(sf::st_intersects(pts, range_poly)) > 0
  set.seed(seed + 7L)
  half <- sample(c(TRUE, FALSE), nrow(bg), replace = TRUE, prob = c(0.5, 0.5))
  ins_te <- inside[!half]
  if (sum(ins_te) < 5 || sum(!ins_te) < 10 || sum(half) < 10) return(NULL)
  yn <- function(x) factor(x, levels = c("no", "yes"))
  P <- data.frame(occ = yn(rep("yes", nrow(pres))), pres[, bio])
  Btr <- data.frame(occ = yn(rep("no", sum(half))), bg[half, bio])
  Bte <- data.frame(occ = yn(ifelse(ins_te, "yes", "no")), bg[!half, bio])
  tr <- rbind(P, Btr); rownames(tr) <- rownames(Bte) <- NULL
  list(train = tr, test = Bte,
       train_xy = data.frame(lon = c(pres$lon, bg$lon[half]), lat = c(pres$lat, bg$lat[half])),
       test_xy = data.frame(site = seq_len(nrow(Bte)), lon = bg$lon[!half], lat = bg$lat[!half]),
       source = "reptile")
}

#' Build the reptile corpus from raw downloads
#'
#' The whole build, in the revision's order: clean and thin the GBIF records ([reptile_occurrences()],
#' [reptile_thin()]), extract CHELSA at the unique cells ([reptile_extract()], or reuse `env`), draw 800 species
#' ([reptile_select_species()]), split them 600 / 200 ([reptile_split_species()]) and build each species
#' ([reptile_species()]) against the polygons. The target-group pool is every reptile-recorded cell with environment.
#'
#' @param occurrences Path to the occurrence parquet.
#' @param ranges Path to the range polygons (GeoPackage with a `species` column).
#' @param chelsa_dir Folder of the 19 CHELSA layers (ignored when `env` is given).
#' @param env Optional: the unique cells with environment, from an earlier [reptile_extract()] (the slow step).
#' @param n_species,n_finetune,min_pres,seed Settings.
#' @param species Optional subset of species names to build (after the draw), for tests.
#' @return `list(finetune, holdout)`: named lists of species in the corpus form, with attributes `per` (the drawn
#'   species and their presence counts) and `thinned` (the thinned cells), the latter for the effort points.
#' @export
build_reptile_corpus <- function(occurrences, ranges, chelsa_dir = NULL, env = NULL, n_species = 800L,
                                 n_finetune = 600L, min_pres = 20L, seed = 32639L, species = NULL) {
  th <- reptile_thin(reptile_occurrences(occurrences))
  if (is.null(env)) {
    uniq <- th[!duplicated(th[, c("ix", "iy")]), c("ix", "iy", "lon", "lat")]
    env <- reptile_extract(uniq, chelsa_bioclim_files(chelsa_dir))
  }
  key <- function(d) paste(d$ix, d$iy, sep = "_")
  env$cell <- key(env)
  cells <- th[key(th) %in% env$cell, , drop = FALSE]
  cells$cell <- key(cells)
  per <- reptile_select_species(cells, n_species, min_pres, seed)
  spl <- reptile_split_species(per, n_finetune, seed)
  tgb <- env[!duplicated(env$cell), c("lon", "lat", sprintf("bio%02d", 1:19))]
  ## presences: the species' cells joined to the cell environment (cell lon/lat from the environment table)
  envk <- env[!duplicated(env$cell), ]
  rng <- sf::st_read(ranges, quiet = TRUE)
  nmcol <- intersect(c("species", "sci_name", "binomial", "SCINAME"), names(rng))[1]
  build <- function(ids) {
    if (!is.null(species)) ids <- intersect(ids, species)
    out <- lapply(ids, function(sp) {
      cc <- cells[cells$species == sp, , drop = FALSE]
      pe <- envk[match(cc$cell, envk$cell), c("lon", "lat", sprintf("bio%02d", 1:19))]
      poly <- sf::st_geometry(rng[which(rng[[nmcol]] == sp), ])
      reptile_species(pe, tgb, if (length(poly)) poly else NULL, seed = seed)
    })
    names(out) <- ids
    Filter(Negate(is.null), out)
  }
  res <- list(finetune = build(spl$finetune), holdout = build(spl$holdout))
  attr(res, "per") <- per
  res
}

#' Write the reptile records as effort points for the simulation
#'
#' Every GBIF reptile record's coordinates (one row per record, unfiltered: the revision's simulator read the raw
#' download, `load_effort_points()`, and [sim_effort_points()] keeps the finite ones), with GBIF's column names.
#' These are plain GBIF coordinates, nothing from the licensed polygons.
#' @param occurrences Path to the occurrence parquet.
#' @param path Output `.parquet` or `.csv`; written to a temporary file, then renamed.
#' @return `path`, invisibly.
#' @export
write_reptile_effort_points <- function(occurrences, path) {
  d <- as.data.frame(arrow::read_parquet(occurrences, col_select = c("species", "decimalLongitude", "decimalLatitude")))
  dir.create(dirname(path), recursive = TRUE, showWarnings = FALSE)
  tmp <- paste0(path, ".tmp")
  if (grepl("[.]parquet$", path)) arrow::write_parquet(d, tmp) else utils::write.csv(d, tmp, row.names = FALSE)
  if (!file.exists(tmp) || file.size(tmp) == 0) stop("empty write: ", tmp)
  file.rename(tmp, path)
  invisible(path)
}

#' Write a small synthetic reptile download
#'
#' Occurrences (parquet), range polygons (GeoPackage) and a tiny 19-layer CHELSA-like raster set over one region,
#' with the column names of the real downloads, so the build and the reptiles pipeline can be tested.
#' @param dir Folder to write.
#' @param n_species Species.
#' @param seed Seed.
#' @return A list of the paths: `occurrences`, `ranges`, `chelsa_dir`.
#' @export
write_toy_reptiles <- function(dir, n_species = 24L, seed = 1L) {
  set.seed(seed)
  dir.create(file.path(dir, "chelsa"), recursive = TRUE, showWarnings = FALSE)
  ext <- terra::ext(10, 12, 45, 47)
  base <- terra::rast(ext, resolution = 1 / 120, crs = "EPSG:4326")
  xy <- terra::crds(base)
  for (k in 1:19) {
    r <- base
    terra::values(r) <- 10 * k + (xy[, 2] - 46) * (k %% 3 + 1) + (xy[, 1] - 11) * (k %% 2) + stats::rnorm(nrow(xy), 0, 0.1)
    terra::writeRaster(r, file.path(dir, "chelsa", sprintf("CHELSA_bio%02d_1981-2010_V.2.1.tif", k)), overwrite = TRUE)
  }
  ctr <- cbind(stats::runif(n_species, 10.3, 11.7), stats::runif(n_species, 45.3, 46.7))
  occ <- do.call(rbind, lapply(seq_len(n_species), function(s) {
    n <- 30 + 8 * s
    data.frame(species = sprintf("Toyia reptilis%02d", s), taxonRank = "SPECIES", occurrenceStatus = "PRESENT",
               decimalLongitude = ctr[s, 1] + stats::rnorm(n, 0, 0.25), decimalLatitude = ctr[s, 2] + stats::rnorm(n, 0, 0.25),
               coordinateUncertaintyInMeters = ifelse(stats::runif(n) < 0.1, 20000, NA), year = 2010L)
  }))
  occ$decimalLongitude <- pmin(pmax(occ$decimalLongitude, 10.01), 11.99)
  occ$decimalLatitude <- pmin(pmax(occ$decimalLatitude, 45.01), 46.99)
  f_occ <- file.path(dir, "occurrences.parquet"); arrow::write_parquet(occ, f_occ)
  polys <- lapply(seq_len(n_species), function(s) sf::st_buffer(sf::st_point(ctr[s, ]), 0.35))
  rng <- sf::st_sf(species = sprintf("Toyia reptilis%02d", seq_len(n_species)), geom = sf::st_sfc(polys, crs = 4326))
  f_rng <- file.path(dir, "ranges.gpkg"); if (file.exists(f_rng)) unlink(f_rng)
  sf::st_write(rng, f_rng, quiet = TRUE)
  list(occurrences = f_occ, ranges = f_rng, chelsa_dir = file.path(dir, "chelsa"))
}
