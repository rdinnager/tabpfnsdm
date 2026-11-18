## The landscape simulator: species simulated on real CHELSA climate windows, with a prescribed niche, imperfect
## detection, presence-only records drawn under a sampling bias of controlled strength, background points, a
## biased hold-out and an independent presence-absence survey. Used to check that finetuning tracks the truth
## rather than the bias, and how the strength and form of the bias change what finetuning learns.
##
## Ported from the private analysis (R/simulate_landscape_sdm.R) with the fixes of the 2026-11-13 review
## (notes/2026-11-13_simulator_review.md, B1-B9) and one change approved the same day: background is four
## times the presences, 10,000-40,000, as in the survey corpora.

## ---- calibration constants (fitted to the real corpora; see the private log, sections BU, CF and CH) ----------

## Training presences, drawn jointly with prevalence: log n_pres = a_window + b log(prev) + N(0, s).
.SIM <- list(
  n_pres_b = 0.4079, n_pres_s = 1.0647,
  ## 8.107, not the fitted 8.619: the fit used test-set prevalence, the simulator conditions on window occupancy,
  ## and realised test prevalence is 0.603 of the window target.
  n_pres_a_mean = 8.107, n_pres_a_sd = 1.477, n_pres_range = c(6L, 10000L),
  ## Window occupancy target. The real test prevalence has log10 mean -1.704 and sd 1.068; realised test
  ## prevalence is 0.603 of the window target, so the target's mean is shifted up by log10(1/0.603) (B6).
  prev_log10_mean = -1.674 + log10(1 / 0.603), prev_log10_sd = 1.139, prev_range = c(0.001, 0.90),
  spat_w_range = c(1.0, 1.6),                 # weight of the non-environmental (dispersal) component
  p_region_truncated = 0.5,                   # half the windows are a "country" that clips the records
  region_side_frac = c(0.30, 0.85),           # region side, fraction of the window side
  survey_side_frac = c(0.40, 1.00),           # survey side, fraction of the region side
  survey_n_sites = c(250, 7500), survey_max_sites = 8000L,
  test_det_indep = 0.6,                       # chance the survey has its own detection field
  niche_width_rel_range = c(0, 0.7),
  p_det_range = c(0.40, 0.85),
  dup_cap = 10,                               # a presence cell is drawn at most this many times on average
  ho_reserve = 0.30,                          # share of detected cells reserved for the biased hold-out
  micro_sd_range = c(0.60, 1.10),             # microclimate gap on the causal variables (standardised units)
  grf_range = c(2, 8),                        # dispersal residual range, in 5-arcmin cells (~19-74 km)
  grf_ref_res_deg = 5 / 60,
  p_zero_causal = 0.10,
  bg_per_presence = 4L, bg_range = c(10000L, 40000L),
  seed_offset = 7777777L
)

.NICHE_FORMS <- c(gaussian = 0.34, skewed = 0.18, sigmoid_up = 0.12, sigmoid_dn = 0.12, plateau = 0.12,
                  bimodal = 0.06, linear = 0.06)

## ---- inputs ------------------------------------------------------------------------------------------------

#' Load the CHELSA environment stack for the simulator, land cells only
#'
#' Reads the 19 CHELSA V2.1 bioclimatic layers for 1981-2010 and keeps only land cells (CHELSA has no ocean
#' mask, so a land mask is required). The global stack holds about 49 GB in memory; pass `crop` for a region.
#'
#' @param chelsa_dir Folder holding `CHELSA_bio01_1981-2010_V.2.1.tif` ... `bio19`.
#' @param mask Land mask raster (1 = land), on the CHELSA grid.
#' @param crop Optional `terra` extent to load only part of the grid.
#' @return A list: `Ml` (land cells x layers), `map` (0 off land, else the row of that cell in `Ml`), `xy`
#'   (lon/lat of the land cells), `res_deg`, `nr`, `nc`, `layers`.
#' @export
sim_env_stack <- function(chelsa_dir, mask, crop = NULL) {
  f <- file.path(chelsa_dir, sprintf("CHELSA_bio%02d_1981-2010_V.2.1.tif", 1:19))
  if (!all(file.exists(f))) stop("missing CHELSA layers in ", chelsa_dir)
  if (!file.exists(mask)) stop("CHELSA land mask missing: ", mask)
  r <- terra::rast(f); mk <- terra::rast(mask)
  if (!is.null(crop)) { r <- terra::crop(r, crop); mk <- terra::crop(mk, crop) }
  sim_land_stack(r, mk)
}

#' Land-only stack from a raster (two passes, so the full array is never held)
#' @param r A `SpatRaster` of predictors.
#' @param mk Optional land mask; cells with non-finite predictors are dropped either way.
#' @return As [sim_env_stack()].
#' @export
sim_land_stack <- function(r, mk = NULL) {
  nl <- terra::nlyr(r)
  ok <- if (is.null(mk)) rep(TRUE, terra::ncell(r)) else {
    v <- as.logical(terra::values(mk, mat = FALSE)); v[is.na(v)] <- FALSE; v
  }
  for (j in seq_len(nl)) ok <- ok & is.finite(terra::values(r[[j]], mat = FALSE))
  n_land <- sum(ok)
  if (n_land == 0) stop("no land cells")
  Ml <- matrix(0, nrow = n_land, ncol = nl)
  for (j in seq_len(nl)) Ml[, j] <- terra::values(r[[j]], mat = FALSE)[ok]
  colnames(Ml) <- names(r)
  map <- integer(length(ok)); map[ok] <- seq_len(n_land)
  list(Ml = Ml, map = map, xy = terra::xyFromCell(r, which(ok)), res_deg = terra::res(r)[1],
       nr = terra::nrow(r), nc = terra::ncol(r), layers = names(r))
}

#' The window at a given corner, standardised within the window
#'
#' @param stack From [sim_env_stack()].
#' @param r0,c0 Top-left row and column.
#' @param n_cell Side of the square window, in cells.
#' @return NULL if fewer than 500 land cells, else a list: `env` (standardised land cells x layers), `xy`,
#'   `pos` (positions of the land cells in the n_cell x n_cell block, column-major), `r0`, `c0`, `n_cell`,
#'   `res_deg`, `frac_na`.
#' @export
sim_window_at <- function(stack, r0, c0, n_cell = 150) {
  rows <- r0 + seq_len(n_cell) - 1L; cols <- c0 + seq_len(n_cell) - 1L
  idx <- as.vector(outer((rows - 1L) * stack$nc, cols, "+"))
  rid <- stack$map[idx]; okw <- rid > 0L
  if (sum(okw) < 500) return(NULL)
  E <- stack$Ml[rid[okw], , drop = FALSE]
  ctr <- colMeans(E)
  for (j in seq_len(ncol(E))) E[, j] <- E[, j] - ctr[j]
  scl <- sqrt(colSums(E * E) / max(1L, nrow(E) - 1L))
  scl[scl == 0 | !is.finite(scl)] <- 1
  for (j in seq_len(ncol(E))) E[, j] <- E[, j] / scl[j]
  list(env = E, res_deg = stack$res_deg, xy = stack$xy[rid[okw], , drop = FALSE], pos = which(okw),
       r0 = r0, c0 = c0, n_cell = n_cell, frac_na = mean(!okw))
}

.sample_window <- function(stack, seed, n_cell, max_na = 0.4, tries = 60) {
  .sim_seed(seed, {
    for (t in seq_len(tries)) {
      ## every corner that leaves a full window is allowed, including the last row and column
      r0 <- sample.int(stack$nr - n_cell + 1L, 1); c0 <- sample.int(stack$nc - n_cell + 1L, 1)
      w <- sim_window_at(stack, r0, c0, n_cell)
      if (!is.null(w) && w$frac_na <= max_na) return(w)
    }
    NULL
  })
}

#' Read occurrence coordinates for the empirical effort surface
#'
#' @param path A parquet or csv file with `decimalLongitude` and `decimalLatitude` columns (the paper uses the
#'   GBIF reptile records of the reptile corpus).
#' @return list(lon, lat).
#' @export
sim_effort_points <- function(path) {
  a <- if (grepl("[.]parquet$", path)) {
    if (!requireNamespace("arrow", quietly = TRUE)) stop("reading parquet needs the 'arrow' package")
    arrow::read_parquet(path, col_select = c("decimalLongitude", "decimalLatitude"))
  } else utils::read.csv(path)[, c("decimalLongitude", "decimalLatitude")]
  ok <- is.finite(a$decimalLongitude) & is.finite(a$decimalLatitude)
  list(lon = a$decimalLongitude[ok], lat = a$decimalLatitude[ok])
}

.fit_effort_kde <- function(win, pts, n_grid = 100, min_pts = 50) {
  bb <- apply(win$xy, 2, range)
  sel <- pts$lon >= bb[1, "x"] & pts$lon <= bb[2, "x"] & pts$lat >= bb[1, "y"] & pts$lat <= bb[2, "y"]
  if (sum(sel) < min_pts) return(NULL)
  if (!requireNamespace("MASS", quietly = TRUE)) stop("the effort surface needs the 'MASS' package")
  k <- MASS::kde2d(pts$lon[sel], pts$lat[sel], n = n_grid, lims = c(bb[1, "x"], bb[2, "x"], bb[1, "y"], bb[2, "y"]))
  list(x = k$x, y = k$y, z = k$z, n_pts = sum(sel))
}

## Effort per window cell, scaled to max 1 and floored at 1% of the maximum (B7: a KDE underflows to exactly 0
## away from record clusters, and log(0 + 1e-12) let the empty cells dominate the standardisation).
.effort_weights <- function(win, kde, floor = 0.01) {
  ng <- length(kde$x)
  ix <- pmax(1L, pmin(ng, findInterval(win$xy[, "x"], kde$x)))
  iy <- pmax(1L, pmin(ng, findInterval(win$xy[, "y"], kde$y)))
  z <- kde$z[cbind(ix, iy)]
  z[!is.finite(z) | z < 0] <- 0
  if (max(z) <= 0) return(NULL)
  pmax(z / max(z), floor)
}

#' Build a pool of simulation windows
#'
#' Window corners (and, for the effort arm, the effort surface of each window) are drawn once and reused by
#' every species, so the surface is fitted once per window rather than once per species.
#'
#' @param stack From [sim_env_stack()].
#' @param n_windows Windows to try for.
#' @param seed Random seed.
#' @param pts Effort points from [sim_effort_points()]; NULL builds a pool for the hub arm only.
#' @param n_cell_range Window side, in cells, drawn uniformly.
#' @return A list of windows: `r0`, `c0`, `n_cell`, `kde`.
#' @export
sim_window_pool <- function(stack, n_windows = 300, seed = 32639L, pts = NULL, n_cell_range = c(250L, 350L)) {
  out <- vector("list", n_windows); k <- 0L
  for (i in seq_len(n_windows)) {
    nc <- .sim_seed(seed + i, sample(seq(n_cell_range[1], n_cell_range[2]), 1))
    ## a different seed for the corner, so the window size and its position are independent (B8)
    w <- .sample_window(stack, seed + i + 100000L, n_cell = nc)
    if (is.null(w)) next
    kde <- if (!is.null(pts)) .fit_effort_kde(w, pts) else NULL
    if (!is.null(pts) && is.null(kde)) next        # skip windows without enough records; never substitute
    k <- k + 1L
    out[[k]] <- list(r0 = w$r0, c0 = w$c0, n_cell = w$n_cell, kde = kde)
  }
  out[seq_len(k)]
}

## ---- spatial fields ----------------------------------------------------------------------------------------

.pfac <- function(n) { f <- integer(0); d <- 2L
  while (d * d <= n) { while (n %% d == 0L) { f <- c(f, d); n <- n %/% d }; d <- d + 1L }
  if (n > 1L) f <- c(f, n); f }
.smooth5 <- function(n) { m <- as.integer(n); while (max(.pfac(m)) > 5L) m <- m + 1L; m }

#' A spatially autocorrelated Gaussian field on an n x n block
#'
#' White noise smoothed with a Gaussian kernel by FFT. The block is padded by three kernel ranges before the
#' (circular) convolution and cropped afterwards, so opposite edges are not joined (B1), and the field is
#' standardised on the padded block, so a range wider than the block leaves the block with less than unit
#' variance, as a physical range should (B1).
#'
#' @param n Block side, in cells.
#' @param range Kernel standard deviation, in cells.
#' @return A numeric vector of length n * n (column-major).
#' @export
sim_grf <- function(n, range = 15) {
  m <- .smooth5(n + ceiling(3 * range))
  gx <- c(0:(m %/% 2), -((m - 1) %/% 2):-1)
  a <- exp(-gx^2 / (2 * range^2)); a <- a / sqrt(sum(a^2))
  A <- stats::fft(a)
  z <- matrix(stats::rnorm(m * m), m, m)
  sm <- Re(stats::fft(stats::fft(z) * A * rep(A, each = m), inverse = TRUE)) / (m * m)
  sm <- (sm - mean(sm)) / stats::sd(as.vector(sm))
  as.numeric(sm[seq_len(n), seq_len(n)])
}

.grf_scale <- function(win) {
  r <- win$res_deg
  if (is.null(r) || !is.finite(r) || r <= 0) 1 else .SIM$grf_ref_res_deg / r
}

## ---- niche -------------------------------------------------------------------------------------------------

.niche_response <- function(x, form, opt, w, extra) {
  switch(form,
    gaussian   = exp(-((x - opt)^2) / (2 * w^2)),
    skewed     = { s <- ifelse(x < opt, w, w * extra); exp(-((x - opt)^2) / (2 * s^2)) },
    sigmoid_up = stats::plogis((x - opt) / w),
    sigmoid_dn = stats::plogis(-(x - opt) / w),
    plateau    = pmin(stats::plogis((x - (opt - extra)) / w), stats::plogis(((opt + extra) - x) / w)),
    bimodal    = pmax(exp(-((x - opt)^2) / (2 * w^2)), exp(-((x - (opt + extra))^2) / (2 * w^2))),
    ## a monotone ramp across the window's range of the variable; it has no optimum or width
    linear     = { r <- range(x); if (diff(r) <= 0) rep(0.5, length(x)) else (x - r[1]) / diff(r) },
    stop("unknown niche form: ", form))
}

.combine <- function(R, rule) {
  switch(rule,
    prod = Reduce(`*`, lapply(seq_len(ncol(R)), function(j) R[, j])),
    min  = do.call(pmin, lapply(seq_len(ncol(R)), function(j) R[, j])),
    mean = rowMeans(R),
    stop("unknown combine rule: ", rule))
}

.softplus <- function(x) ifelse(x > 33, x, log1p(exp(x)))
## Closed-form prevalence pin: the ranks of n cells are exactly {1/n..n/n}, so the mean of plogis((u - u0)/tau)
## is a Riemann sum with a closed-form integral; solve it by bisection and add the 1/(2n) offset.
.solve_u0 <- function(n, tau, prev, iter = 60L) {
  f <- function(u0) tau * (.softplus((1 - u0) / tau) - .softplus(-u0 / tau)) - prev
  lo <- -0.5; hi <- 1.5
  for (i in seq_len(iter)) { mid <- 0.5 * (lo + hi); if (f(mid) > 0) lo <- mid else hi <- mid }
  0.5 * (lo + hi) + 1 / (2 * n)
}

## ---- window-level draws ------------------------------------------------------------------------------------

## 32-bit integer helpers in double arithmetic (exact below 2^53).
.xor32 <- function(a, b) {
  hi <- bitwXor(as.integer(a %/% 65536), as.integer(b %/% 65536))
  lo <- bitwXor(as.integer(a %% 65536), as.integer(b %% 65536))
  hi * 65536 + lo
}
.mul32 <- function(a, k) {
  kh <- k %/% 65536; kl <- k %% 65536
  ((a * kl) %% 4294967296 + ((a * kh) %% 65536) * 65536) %% 4294967296
}
## The murmur3 32-bit finaliser: a well-mixed hash of the key, so that nearby keys give unrelated streams (B2).
.fmix32 <- function(h) {
  h <- h %% 4294967296
  h <- .xor32(h, h %/% 65536); h <- .mul32(h, 2246822507)
  h <- .xor32(h, h %/% 8192);  h <- .mul32(h, 3266489909)
  .xor32(h, h %/% 65536)
}

#' Deterministic uniforms from an integer key, without touching the global random-number generator
#'
#' The key is hashed before seeding a linear congruential generator, and every draw a window needs is taken
#' from one stream, so draws for one window are not locked to each other and nearby windows are unrelated
#' (B2: the earlier version seeded two streams with keys a constant apart, which made the sampling intensity
#' a function of the truncation draw).
#' @noRd
.key_unif <- function(key, n) {
  s <- .fmix32(as.numeric(key))
  out <- numeric(n)
  for (i in seq_len(n + 3L)) {
    s <- (1664525 * s + 1013904223) %% 4294967296
    if (i > 3L) out[i - 3L] <- (floor(s / 65536) + 0.5) / 65536
  }
  out
}

.window_key <- function(win) (win$r0 * 100003 + win$c0 * 17) %% 2147483647

## Everything a window shares across its species: the dataset region, the survey footprint and the sampling
## intensity, all from one keyed stream.
.window_draws <- function(win) {
  u <- .key_unif(.window_key(win), 9)
  truncated <- u[1] < .SIM$p_region_truncated
  rs <- .SIM$region_side_frac
  reg_side <- if (truncated) rs[1] + u[2] * (rs[2] - rs[1]) else 1
  rh <- reg_side / 2
  reg_cx <- if (truncated) rh + u[3] * (1 - reg_side) else 0.5
  reg_cy <- if (truncated) rh + u[4] * (1 - reg_side) else 0.5
  ss <- .SIM$survey_side_frac
  srv_side <- reg_side * (ss[1] + u[5] * (ss[2] - ss[1]))
  sh <- srv_side / 2; slack <- max(0, reg_side - srv_side)
  sn <- .SIM$survey_n_sites
  list(truncated = truncated, reg_side = reg_side, reg_cx = reg_cx, reg_cy = reg_cy,
       side = srv_side, cx = (reg_cx - rh + sh) + u[6] * slack, cy = (reg_cy - rh + sh) + u[7] * slack,
       n_sites = as.integer(round(exp(log(sn[1]) + u[8] * (log(sn[2]) - log(sn[1]))))),
       a_window = stats::qnorm(u[9], .SIM$n_pres_a_mean, .SIM$n_pres_a_sd))
}

.cells_in_rect <- function(win, side, cx, cy) {
  nc <- win$n_cell
  rows <- ((win$pos - 1L) %% nc) + 1L; cols <- ((win$pos - 1L) %/% nc) + 1L
  which(rows >= (cy - side / 2) * nc & rows <= (cy + side / 2) * nc &
        cols >= (cx - side / 2) * nc & cols <= (cx + side / 2) * nc)
}

.region_cells <- function(win, fp) {
  if (!fp$truncated) seq_along(win$pos) else .cells_in_rect(win, fp$reg_side, fp$reg_cx, fp$reg_cy)
}

## A regular grid of survey sites inside the footprint, the same for every species on the window. The step is
## rounded to the nearest cell (B5: floor() gave 1.2x the sites asked for) and coarsened until the grid fits
## under the cap, so the cap never needs a random subset (B5: that subset differed between species).
.survey_sites <- function(win, fp) {
  nc <- win$n_cell
  inside <- .cells_in_rect(win, fp$side, fp$cx, fp$cy)
  if (!length(inside)) return(integer(0))
  rows <- ((win$pos - 1L) %% nc) + 1L; cols <- ((win$pos - 1L) %/% nc) + 1L
  step <- max(1L, as.integer(round((fp$side * nc) / max(1, sqrt(fp$n_sites)))))
  repeat {
    keep <- inside[rows[inside] %% step == 0L & cols[inside] %% step == 0L]
    if (length(keep) <= .SIM$survey_max_sites) return(keep)
    step <- step + 1L
  }
}

.frac_outside_hull <- function(sites_xy, pres_xy) {
  pres_xy <- unique(pres_xy)
  if (nrow(pres_xy) < 3 || !nrow(sites_xy)) return(NA_real_)
  h <- grDevices::chull(pres_xy)
  if (length(h) < 3) return(NA_real_)
  hx <- pres_xy[h, "x"]; hy <- pres_xy[h, "y"]; k <- length(h)
  inside <- rep(TRUE, nrow(sites_xy))
  for (e in seq_len(k)) {
    b <- if (e == k) 1L else e + 1L
    cross <- (hx[b] - hx[e]) * (sites_xy[, "y"] - hy[e]) - (hy[b] - hy[e]) * (sites_xy[, "x"] - hx[e])
    inside <- inside & (cross <= 1e-12)
  }
  1 - mean(inside)
}

## The accessible area: the bounding box of a set of presences plus a buffer, inside the dataset region (B3:
## background used to extend past the region while records could not).
.accessible <- function(win, pres, buffer_deg, in_region) {
  pb <- win$xy[pres, , drop = FALSE]
  bb <- c(range(pb[, "x"]), range(pb[, "y"]))
  which(win$xy[, "x"] >= bb[1] - buffer_deg & win$xy[, "x"] <= bb[2] + buffer_deg &
        win$xy[, "y"] >= bb[3] - buffer_deg & win$xy[, "y"] <= bb[4] + buffer_deg & in_region)
}

## ---- one species -------------------------------------------------------------------------------------------

#' Simulate one species on a landscape window
#'
#' Draws a niche on a random subset of the window's climate variables (or none, for 10% of species, whose
#' range is then set by dispersal alone), turns it into occupied cells at a target prevalence, applies
#' imperfect detection, and draws presence-only records under a sampling bias: a radial accessibility gradient
#' around a random hub (`effort = NULL`) or an empirical effort surface. Background points are four times the
#' presences (10,000-40,000) from the accessible area around the records, inside the dataset region. A biased
#' hold-out is a second weighted draw from a reserved, disjoint pool; the independent test is a regular grid of
#' survey sites shared by every species on the window.
#'
#' @param win A window from [sim_window_at()].
#' @param seed Random seed for the species.
#' @param bias_strength Strength of the sampling bias (an exponential tilt on the bias covariate).
#' @param effort Optional effort weights per window cell (the effort arm); NULL for the hub arm.
#' @param n_causal_range,n_obs_range Range of causal variables and of variables shown to the model.
#' @param p_drop_causal Chance that one or two causal variables are hidden from the model.
#' @param bg_range Range of the background size (four per presence within it); smaller only for quick tests.
#' @return NULL if the species is rejected, else a list: `train` (biased presences and background), `train_unbiased`
#'   (the same draw without bias, with its own background), `test_holdout` (biased hold-out), `test_independent`
#'   (the survey), each a data frame with `occ` (factor no/yes) and the observed predictors and a `coords`
#'   attribute (lon/lat), plus `meta`.
#' @export
simulate_landscape_species <- function(win, seed, bias_strength = 0, effort = NULL,
                                       n_causal_range = c(2L, 6L), n_obs_range = c(5L, 19L),
                                       p_drop_causal = 0.25, bg_range = c(10000L, 40000L)) {
  .sim_seed(seed, .simulate_species(win, bias_strength, effort, n_causal_range, n_obs_range, p_drop_causal,
                                    bg_range))
}

.simulate_species <- function(win, bias_strength, effort, n_causal_range, n_obs_range, p_drop_causal, bg_range) {
  S <- .SIM
  E <- win$env; n <- nrow(E); P <- ncol(E)
  fp <- .window_draws(win)
  in_region <- logical(n); in_region[.region_cells(win, fp)] <- TRUE

  n_causal <- if (stats::runif(1) < S$p_zero_causal) 0L else
    sample(seq(n_causal_range[1], min(n_causal_range[2], P)), 1)
  causal <- sample.int(P, n_causal)
  opt <- stats::runif(n_causal, -1, 1)
  wrel <- stats::runif(1, S$niche_width_rel_range[1], S$niche_width_rel_range[2])
  width <- stats::runif(n_causal, 0.4, 1.4)
  if (wrel > 0 && n_causal > 0L) {
    spread <- apply(E[, causal, drop = FALSE], 2, function(v) diff(stats::quantile(v, c(.05, .95))))
    spread[!is.finite(spread) | spread <= 0] <- 1
    width <- (1 - wrel) * width + wrel * width * spread
  }
  forms <- sample(names(.NICHE_FORMS), n_causal, replace = TRUE, prob = .NICHE_FORMS)
  extra <- stats::runif(n_causal, 0.5, 2.0)

  gs <- .grf_scale(win)
  micro_sd <- stats::runif(1, S$micro_sd_range[1], S$micro_sd_range[2])
  E_true <- E
  for (j in causal) {
    g <- sim_grf(win$n_cell, range = gs * stats::runif(1, 2, 6))[win$pos]
    E_true[, j] <- E[, j] + micro_sd * ((g - mean(g)) / max(1e-8, stats::sd(g)))
  }
  if (n_causal > 0L)
    R <- vapply(seq_len(n_causal), function(j)
      .niche_response(E_true[, causal[j]], forms[j], opt[j], width[j], extra[j]), numeric(n))
  rule <- sample(c("prod", "min", "mean"), 1, prob = c(0.45, 0.35, 0.20))
  suit <- if (n_causal > 0L) .combine(R, rule) else NULL

  ## Prevalence from a truncated log-normal: redrawn, not clamped, outside the range (B6).
  prev <- NA_real_
  for (k in 1:200) {
    prev <- 10^stats::rnorm(1, S$prev_log10_mean, S$prev_log10_sd)
    if (prev >= S$prev_range[1] && prev <= S$prev_range[2]) break
  }
  prev <- min(max(prev, S$prev_range[1]), S$prev_range[2])

  n_pres <- as.integer(min(max(round(exp(fp$a_window + S$n_pres_b * log(prev) + stats::rnorm(1, 0, S$n_pres_s))),
                               S$n_pres_range[1]), S$n_pres_range[2]))
  n_pres_req <- n_pres

  spat_w <- stats::runif(1, S$spat_w_range[1], S$spat_w_range[2])
  z_spat <- sim_grf(win$n_cell, range = gs * stats::runif(1, S$grf_range[1], S$grf_range[2]))[win$pos]
  z_spat <- (z_spat - mean(z_spat)) / max(1e-8, stats::sd(z_spat))
  tau <- min(stats::runif(1, 0.02, 0.12), max(0.004, prev / 2))
  u_env <- if (n_causal > 0L) rank(suit, ties.method = "average") / (n + 1) else NULL
  prop <- if (n_causal > 0L) stats::qnorm(u_env) + spat_w * z_spat else spat_w * z_spat
  u <- rank(prop, ties.method = "average") / n
  p_occ <- stats::plogis((u - .solve_u0(n, tau, prev)) / tau)
  truth <- stats::rbinom(n, 1, p_occ)
  pres_cells <- which(truth == 1)
  if (length(pres_cells) < 60) return(NULL)

  if (is.null(effort)) {
    hub <- win$xy[sample.int(n, 1), ]
    d <- sqrt((win$xy[, "x"] - hub[["x"]])^2 + (win$xy[, "y"] - hub[["y"]])^2)
    bias_cov <- 1 - d / max(d)
    bias_kind <- "hub"
  } else {
    bias_cov <- log(effort)
    bias_kind <- "effort"
  }
  bias_cov <- (bias_cov - mean(bias_cov)) / max(1e-8, stats::sd(bias_cov))
  w <- exp(max(0, bias_strength) * bias_cov)

  p_det <- stats::runif(1, S$p_det_range[1], S$p_det_range[2])
  d_field <- sim_grf(win$n_cell, range = gs * stats::runif(1, 10, 40))[win$pos]
  d_field <- (d_field - mean(d_field)) / max(1e-8, stats::sd(d_field))
  q_det <- stats::qlogis(p_det)
  p_det_cell <- function(i) stats::plogis(q_det + 0.8 * d_field[i])
  detected <- pres_cells[stats::rbinom(length(pres_cells), 1, p_det_cell(pres_cells)) == 1L]
  ## the dataset region clips the records, not the species
  if (fp$truncated) detected <- detected[in_region[detected]]
  if (length(detected) < 40) return(NULL)

  n_pres <- min(n_pres, as.integer(S$dup_cap * length(detected)))
  if (n_pres < 20) return(NULL)
  nd <- length(detected)
  n_ho_pool <- min(max(10L, as.integer(floor(nd * S$ho_reserve))), nd - 20L)
  perm <- sample.int(nd)
  ho_pool <- detected[perm[seq_len(n_ho_pool)]]
  tr_pool <- detected[perm[(n_ho_pool + 1L):nd]]
  tr_pres <- tr_pool[sample.int(length(tr_pool), n_pres, replace = TRUE, prob = w[tr_pool])]

  win_width_deg <- win$n_cell * (if (!is.null(win$res_deg)) win$res_deg else 5 / 60)
  buffer_deg <- stats::runif(1, 0.08, 0.32) * win_width_deg
  in_area <- .accessible(win, tr_pres, buffer_deg, in_region)
  if (length(in_area) < 200) return(NULL)
  in_mask <- logical(n); in_mask[in_area] <- TRUE
  tr_mask <- logical(n); tr_mask[tr_pres] <- TRUE
  rest <- ho_pool[in_mask[ho_pool]]
  if (length(rest) < 10) rest <- unique(c(rest, detected[!tr_mask[detected] & in_mask[detected]]))
  if (length(rest) < 10) return(NULL)

  ## Background: four per presence, 10,000-40,000 (as in the survey corpora), plus half as many again for the
  ## hold-out. Where the accessible area is too small for that, presences are trimmed so that the training
  ## prevalence stays at one in five.
  n_bg <- as.integer(min(max(S$bg_per_presence * n_pres, bg_range[1]), bg_range[2]))
  if (length(in_area) < 1.5 * n_bg) {
    n_bg <- as.integer(floor(length(in_area) / 1.5))
    n_pres <- min(n_pres, as.integer(floor(n_bg / S$bg_per_presence)))
    if (n_pres < 20) return(NULL)
    tr_pres <- tr_pres[seq_len(n_pres)]
  }
  ## the hold-out is a second biased draw, from the reserved pool, the same size as training and duplicated no
  ## more than training is
  n_ho <- min(n_pres, as.integer(S$dup_cap * length(rest)))
  ho_pres <- rest[sample.int(length(rest), n_ho, replace = TRUE, prob = w[rest])]
  bg_all <- in_area[sample.int(length(in_area), as.integer(1.5 * n_bg))]
  tr_bg <- bg_all[seq_len(n_bg)]
  ho_bg <- bg_all[-seq_len(n_bg)]
  if (length(ho_bg) < 10) return(NULL)

  ## The unbiased counterfactual: the same number of presences drawn without weights from the training pool,
  ## with its own accessible area and background (B4: it used to reuse the biased draw's background extent).
  tr_pres_unb <- tr_pool[sample.int(length(tr_pool), n_pres, replace = TRUE)]
  in_area_unb <- .accessible(win, tr_pres_unb, buffer_deg, in_region)
  tr_bg_unb <- in_area_unb[sample.int(length(in_area_unb), min(n_bg, length(in_area_unb)))]

  n_drop <- if (stats::runif(1) < p_drop_causal && n_causal > 0L) {
    max_drop <- min(2L, n_causal - 1L)
    if (max_drop < 1L) 0L else sample.int(max_drop, 1)
  } else 0L
  keep_causal <- if (n_drop > 0L) causal[sample.int(n_causal, n_causal - n_drop)] else causal
  noncausal <- setdiff(seq_len(P), causal)
  lo <- max(length(keep_causal), n_obs_range[1]); hi <- min(n_obs_range[2], P)
  n_obs <- if (lo >= hi) hi else sample(seq(lo, hi), 1)
  n_extra <- min(n_obs - length(keep_causal), length(noncausal))
  extra_v <- if (n_extra > 0L) noncausal[sample.int(length(noncausal), n_extra)] else integer(0)
  observed <- sort(c(keep_causal, extra_v))
  Eobs <- E[, observed, drop = FALSE]
  colnames(Eobs) <- sprintf("env%02d", observed)

  mk <- function(rows, y) {
    d <- data.frame(occ = factor(ifelse(y == 1L, "yes", "no"), levels = c("no", "yes")),
                    Eobs[rows, , drop = FALSE], check.names = FALSE)
    rownames(d) <- NULL
    attr(d, "coords") <- data.frame(lon = win$xy[rows, 1], lat = win$xy[rows, 2])
    d
  }
  det_indep <- stats::runif(1) < S$test_det_indep
  p_det_test <- if (!det_indep) p_det_cell else {
    d2 <- sim_grf(win$n_cell, range = gs * stats::runif(1, 10, 40))[win$pos]
    d2 <- (d2 - mean(d2)) / max(1e-8, stats::sd(d2))
    q2 <- stats::qlogis(stats::runif(1, S$p_det_range[1], S$p_det_range[2]))
    function(i) stats::plogis(q2 + 0.8 * d2[i])
  }
  ind <- .survey_sites(win, fp)
  if (length(ind) < 30) return(NULL)
  ind_obs <- truth[ind] * stats::rbinom(length(ind), 1, p_det_test(ind))
  if (sum(ind_obs) < 1L) return(NULL)        # a species the survey never records is not in a real corpus

  pres_in_region <- pres_cells[in_region[pres_cells]]
  list(
    train = mk(c(tr_pres, tr_bg), c(rep(1L, length(tr_pres)), rep(0L, length(tr_bg)))),
    train_unbiased = mk(c(tr_pres_unb, tr_bg_unb), c(rep(1L, length(tr_pres_unb)), rep(0L, length(tr_bg_unb)))),
    test_holdout = mk(c(ho_pres, ho_bg), c(rep(1L, length(ho_pres)), rep(0L, length(ho_bg)))),
    test_independent = mk(ind, ind_obs),
    meta = list(n_causal = n_causal, zero_causal = n_causal == 0L, causal = causal, observed = observed,
                causal_seen = length(keep_causal), n_obs = length(observed), n_causal_dropped = n_drop,
                bias_kind = bias_kind, bias_strength = bias_strength, forms = forms, combine_rule = rule,
                tau = tau, spat_w = spat_w, p_detect = p_det, micro_sd = micro_sd, niche_width_rel = wrel,
                sampling_intensity = fp$a_window, prevalence_target = prev, prevalence = mean(truth),
                prevalence_survey = mean(ind_obs), n_pres_req = n_pres_req, n_pres = n_pres,
                n_pres_distinct = length(unique(tr_pres)), n_bg = n_bg, n_detected = length(detected),
                ho_pool_n = length(rest), ho_distinct = length(unique(ho_pres)),
                ## realised bias, against the occupied cells the records could have come from (B9)
                bias_realised = mean(bias_cov[tr_pres]) - mean(bias_cov[pres_in_region]),
                bias_realised_holdout = mean(bias_cov[ho_pres]) - mean(bias_cov[pres_in_region]),
                buffer_deg = buffer_deg, n_accessible = length(in_area), frac_window_accessible = length(in_area) / n,
                test_frac_outside = .frac_outside_hull(win$xy[ind, , drop = FALSE], win$xy[tr_pres, , drop = FALSE]),
                survey_n_sites = length(ind), region_truncated = fp$truncated, region_side = fp$reg_side,
                test_det_independent = det_indep))
}

## ---- many species -----------------------------------------------------------------------------------------

#' Simulate one candidate species from its index
#'
#' Pure in the index: candidate `i` of a set always gives the same species (or NULL, if rejected), whatever
#' order or process it is generated in, so a set can be generated in parallel and resumed.
#'
#' @param i Candidate index.
#' @param stack,pool From [sim_env_stack()] and [sim_window_pool()].
#' @param set Integer id of the species set (e.g. an epoch, or a negative number for evaluation sets), so
#'   different sets never share a species.
#' @param arm `"hub"` (radial bias) or `"effort"` (empirical effort surface).
#' @param bias Either `"continuous"` (strength uniform over the range of `levels`) or `"levels"` (cycling through
#'   `levels`, balanced, for evaluation).
#' @param levels Bias strengths.
#' @param base_seed Base seed.
#' @param bg_range Passed to [simulate_landscape_species()].
#' @return The species, with `id` and `window`, or NULL.
#' @export
sim_candidate <- function(i, stack, pool, set, arm = c("hub", "effort"), bias = c("continuous", "levels"),
                          levels = if (arm[1] == "hub") c(0, 0.5, 1, 2, 4) else c(0, 0.5, 1.5, 3, 6),
                          base_seed = 32639L, bg_range = c(10000L, 40000L)) {
  arm <- match.arg(arm); bias <- match.arg(bias)
  s <- base_seed + set * 1e6 + (if (arm == "hub") 0 else 500000) + i
  pick <- .sim_seed(s, list(w = sample.int(length(pool), 1), u = stats::runif(1)))
  pw <- pool[[pick$w]]
  win <- sim_window_at(stack, pw$r0, pw$c0, pw$n_cell)
  if (is.null(win)) return(NULL)
  eff <- if (arm == "effort") .effort_weights(win, pw$kde) else NULL
  if (arm == "effort" && is.null(eff)) return(NULL)
  bs <- if (bias == "levels") levels[(i %% length(levels)) + 1L] else min(levels) + pick$u * diff(range(levels))
  sp <- simulate_landscape_species(win, s + .SIM$seed_offset, bias_strength = bs, effort = eff, bg_range = bg_range)
  if (is.null(sp)) return(NULL)
  sp$id <- sprintf("sim_%s_s%d_%.0f", arm, set, s)   # the seed: unique across sets, arms and levels
  sp$window <- c(r0 = pw$r0, c0 = pw$c0, n_cell = pw$n_cell)
  sp
}

#' Simulate a set of species
#'
#' Generates candidates by index until `n` species are accepted, sequentially or with `parallel::mclapply`
#' (on Linux and macOS; workers share the stack by forking).
#'
#' @inheritParams sim_candidate
#' @param n Species wanted.
#' @param workers Worker processes (1 = sequential).
#' @return A list of species.
#' @export
simulate_species_set <- function(stack, pool, n, set, arm = c("hub", "effort"), bias = c("continuous", "levels"),
                                 levels = if (arm[1] == "hub") c(0, 0.5, 1, 2, 4) else c(0, 0.5, 1.5, 3, 6),
                                 base_seed = 32639L, workers = 1L, bg_range = c(10000L, 40000L)) {
  arm <- match.arg(arm); bias <- match.arg(bias)
  if (bias == "levels" && length(levels) > 1L) {
    ## balanced: n / length(levels) accepted species at each level, each level from its own candidate stream
    ## (rejections differ between levels, so cycling one stream through the levels left them unequal)
    per <- ceiling(n / length(levels))
    out <- unlist(lapply(seq_along(levels), function(k)
      simulate_species_set(stack, pool, per, set, arm, "levels", levels[k], base_seed + k * 20011L, workers,
                           bg_range)), recursive = FALSE)
    return(out)
  }
  run <- function(idx) {
    f <- function(i) sim_candidate(i, stack, pool, set, arm, bias, levels, base_seed, bg_range)
    if (workers > 1L && .Platform$OS.type != "windows") parallel::mclapply(idx, f, mc.cores = workers)
    else lapply(idx, f)
  }
  out <- list(); i0 <- 0L
  for (wave in 1:8) {
    if (length(out) >= n) break
    want <- ceiling((n - length(out)) * 1.3)
    idx <- seq.int(i0 + 1L, i0 + want); i0 <- i0 + want
    out <- c(out, Filter(Negate(is.null), run(idx)))
  }
  if (length(out) < n) warning("only ", length(out), " of ", n, " species accepted after ", i0, " candidates")
  out[seq_len(min(n, length(out)))]
}

#' A small synthetic landscape for tests and examples
#'
#' Nineteen smooth random layers on a `size` x `size` grid (lon/lat in a 2.5-degree box), in the form of
#' [sim_env_stack()], so the simulator can run without CHELSA.
#'
#' @param size Grid side, in cells.
#' @param seed Random seed.
#' @param res_deg Cell size in degrees (30 arc-seconds by default).
#' @return A stack, as [sim_env_stack()].
#' @export
sim_toy_stack <- function(size = 320L, seed = 32639L, res_deg = 1 / 120) {
  .sim_seed(seed, {
    L <- vapply(1:19, function(j) sim_grf(size, range = stats::runif(1, 8, 40)), numeric(size * size))
    ## column-major blocks -> row-major global grid, as terra stores cells
    rm <- as.vector(t(matrix(seq_len(size * size), size, size)))
    Ml <- L[rm, , drop = FALSE]
    colnames(Ml) <- sprintf("bio%02d", 1:19)
    cells <- seq_len(size * size)
    rr <- (cells - 1L) %/% size + 1L; cc <- (cells - 1L) %% size + 1L
    list(Ml = Ml, map = cells, xy = cbind(x = 10 + (cc - 0.5) * res_deg, y = 50 - (rr - 0.5) * res_deg),
         res_deg = res_deg, nr = size, nc = size, layers = colnames(Ml))
  })
}

## Seeded draws with R's default generator whatever the caller has set, so a species is the same in every process.
.sim_seed <- function(seed, code) .with_seed(seed, code, default_kind = TRUE)
