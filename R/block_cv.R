#' Spatial block cross-validation folds over survey sites
#'
#' The paper's spatial evaluation. Survey sites are grouped into square blocks of
#' `block_km` on a local equirectangular grid (centred on the median latitude of all
#' training and survey points), and the blocks that hold survey sites are assigned at random
#' (seed `seed`) to `k` folds. Fold *f* tests on its sites; its training rows are the
#' presence and background rows that lie outside fold *f*'s blocks **and** more than
#' `gap_km` from every one of its sites. Training rows in blocks without survey sites are
#' always available.
#'
#' The paper scores each species on **one** fold, the same for every model: the first fold,
#' in an order seeded on the species name, that has both classes among its training rows
#' and among its test sites. Give `occ_train`, `occ_test` and `species` to get it as
#' `$chosen`.
#'
#' Distances are chord distances on a sphere of radius 6,371 km, which equal great-circle
#' distances to within metres at these scales. They use the nabor package when installed,
#' and an exact brute-force search otherwise.
#'
#' @param train_xy,test_xy Coordinates of the training rows (presences and background) and
#'   of the survey sites: data frames or matrices with columns `lon` and `lat` (or `x` and
#'   `y`, or the first two columns), in decimal degrees.
#' @param occ_train,occ_test Optional occurrence of each training row and survey site
#'   (1/0, logical or `"yes"`/`"no"`), needed to choose the scored fold.
#' @param species Optional species name; seeds the order in which folds are tried.
#' @param block_km Block side length (km).
#' @param gap_km Training rows closer than this to a test site of the fold are excluded (km).
#' @param k Number of folds.
#' @param seed Seed for assigning blocks to folds.
#' @return A list of class `sdm_block_cv` with
#'   * `folds`: one entry per non-empty fold, each `list(fold, test, train, kept)` with
#'     1-based row indices into `test_xy` and `train_xy`, and `kept` the share of training
#'     rows retained;
#'   * `chosen`: the fold the paper scores, or `NULL` (no species or labels given, or no fold
#'     has both classes in training and test);
#'   * `train_block`, `test_block`, `test_fold`: each row's block id and each site's fold.
#' @export
#' @examples
#' sp <- simulate_sdm_corpus()$species[[1]]
#' cv <- block_cv_folds(sp$train_xy, sp$test_xy, sp$train$occ, sp$test$occ, species = "sp1")
#' cv$chosen$fold
#' length(cv$chosen$train)
block_cv_folds <- function(train_xy, test_xy, occ_train = NULL, occ_test = NULL, species = NULL,
                           block_km = 50, gap_km = 10, k = 5L, seed = 32639L) {
  tr <- .lonlat(train_xy)
  te <- .lonlat(test_xy)
  lat0 <- stats::median(c(tr$lat, te$lat))
  tb <- .block_id(tr$lon, tr$lat, lat0, block_km)
  sb <- .block_id(te$lon, te$lat, lat0, block_km)
  ub <- unique(sb)
  fold_of <- .with_seed(seed, stats::setNames(sample(rep_len(seq_len(k), length(ub))), ub), default_kind = TRUE)
  fold <- unname(fold_of[sb])
  ptr <- .xyz_km(tr$lon, tr$lat)
  pte <- .xyz_km(te$lon, te$lat)
  folds <- lapply(seq_len(k), function(f) {
    ti <- which(fold == f)
    if (!length(ti)) return(NULL)
    d <- .nearest_dist(pte[ti, , drop = FALSE], ptr)
    keep <- !(tb %in% names(fold_of)[fold_of == f]) & d > gap_km
    list(fold = f, test = ti, train = which(keep), kept = mean(keep))
  })
  folds <- Filter(Negate(is.null), folds)

  chosen <- NULL
  if (!is.null(occ_train) && !is.null(occ_test) && !is.null(species) && length(folds)) {
    yo <- .as_occ01(occ_train)
    yt <- .as_occ01(occ_test)
    if (length(yo) != nrow(tr) || length(yt) != nrow(te)) {
      stop("`occ_train` / `occ_test` must have one value per row of `train_xy` / `test_xy`.", call. = FALSE)
    }
    ord <- .with_seed(.species_seed(species), sample.int(length(folds)), default_kind = TRUE)
    for (j in ord) {
      f <- folds[[j]]
      if (length(unique(yo[f$train])) == 2 && length(unique(yt[f$test])) == 2) {
        chosen <- f
        break
      }
    }
  }
  structure(list(folds = folds, chosen = chosen, train_block = tb, test_block = sb, test_fold = fold),
            class = "sdm_block_cv")
}

#' @export
print.sdm_block_cv <- function(x, ...) {
  cat(sprintf("Survey block CV: %d folds over %d site blocks\n", length(x$folds), length(unique(x$test_block))))
  for (f in x$folds) cat(sprintf("  fold %d: %d sites, %d training rows (%.0f%% kept)\n",
                                 f$fold, length(f$test), length(f$train), 100 * f$kept))
  cat(if (is.null(x$chosen)) "  no fold chosen\n" else sprintf("  scored fold: %d\n", x$chosen$fold))
  invisible(x)
}

.lonlat <- function(xy) {
  xy <- as.data.frame(xy)
  nm <- names(xy)
  ## columns by name only (Russell 2026-11-18: never by position; test_xy often carries a leading site column)
  cols <- if (all(c("lon", "lat") %in% nm)) c("lon", "lat") else
    if (all(c("x", "y") %in% nm)) c("x", "y") else
      stop("Coordinates need columns named `lon` and `lat` (or `x` and `y`); got: ",
           paste(nm, collapse = ", "), ".", call. = FALSE)
  data.frame(lon = as.numeric(xy[[cols[1]]]), lat = as.numeric(xy[[cols[2]]]))
}

## survey_block_id(): square block id on a local equirectangular grid
.block_id <- function(lon, lat, lat0, block_km = 50) {
  paste(floor(lon * 111.32 * cos(lat0 * pi / 180) / block_km), floor(lat * 110.57 / block_km))
}

## xyz_km(): points on a sphere of radius 6371 km
.xyz_km <- function(lon, lat) {
  a <- lon * pi / 180
  b <- lat * pi / 180
  6371 * cbind(x = cos(b) * cos(a), y = cos(b) * sin(a), z = sin(b))
}

## For each row of `pts` (training rows), the distance to the nearest row of `sites`.
.nearest_dist <- function(sites, pts, use_nabor = requireNamespace("nabor", quietly = TRUE)) {
  if (use_nabor) {
    return(as.numeric(nabor::knn(sites, pts, k = 1)$nn.dists))   # k = 1: a single column of distances
  }
  out <- numeric(nrow(pts))
  for (st in seq(1L, nrow(pts), by = 2000L)) {
    ii <- st:min(st + 1999L, nrow(pts))
    d2 <- outer(pts[ii, "x"], sites[, "x"], "-")^2 + outer(pts[ii, "y"], sites[, "y"], "-")^2 +
      outer(pts[ii, "z"], sites[, "z"], "-")^2
    out[ii] <- sqrt(apply(d2, 1, min))
  }
  out
}

## species_seed(): a stable integer seed from a species name
.species_seed <- function(key) {
  u <- utf8ToInt(enc2utf8(as.character(key)))
  32639L + as.integer(sum(as.numeric(u) * seq_along(u)) %% 1000003)
}
