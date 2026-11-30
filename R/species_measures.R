## Per-species measures from a species' coordinates, and the analyses built on them: sample size and
## extent (M4), how closely the survey sites sit to the species' own records ("blanketing"), and the
## dependence of predictions on GBIF recording effort. Ported from TabPFN-SDM/manuscript/R/m4_spatial_n.R,
## claude_notes_and_utils/2026-11-11_ft_specificity_build.R and _blanket_check.R, and
## scripts/build_e7_bias_inputs.R + analyse_e7_prediction_bias*.R.

## Square cells of `km` on a local equirectangular grid at latitude lat0 (as the block CV's grid).
.km_cell <- function(lon, lat, lat0, km) {
  cbind(cx = floor(lon * 111.32 * cos(lat0 * pi / 180) / km), cy = floor(lat * 110.57 / km))
}
.cell_key <- function(m) paste(m[, "cx"], m[, "cy"])
.nb9 <- function(m) {
  o <- expand.grid(dx = -1:1, dy = -1:1)
  unique(unlist(lapply(seq_len(nrow(o)), \(i) paste(m[, "cx"] + o$dx[i], m[, "cy"] + o$dy[i]))))
}

#' Spatial measures of a species' training data and survey
#'
#' Measures of sample size, range extent and how the survey sites sit relative to the species'
#' own records, all from coordinates, on square cells of a local equirectangular grid at the
#' species' median presence latitude (the grid of the block cross-validation):
#'
#' * `n_pres`: presence rows; `occ10`, `occ50`: occupied 10 km and 50 km cells (an effective
#'   number of spatially distinct presences, and the block size of the block CV);
#' * `extent_km2`: `occ50 * 2500`, the area the presences cover at 50 km; `density`:
#'   `n_pres / extent_km2`;
#' * `pres50`, `bg50`: occupied 50 km cells of presences and of all training rows;
#'   `fill = pres50 / bg50`, the share of the background region's cells that hold a presence;
#' * `near10`: the share of survey sites in a 10 km cell, or one of its 8 neighbours, that holds
#'   a presence of the species (the "blanketing" measure);
#' * `n_sites`, `survey_prev`: survey sites and the survey prevalence (if `test_occ` is given).
#'
#' @param train_occ Presence (1) / background (0) label of each training row.
#' @param train_xy,test_xy Longitude and latitude of the training rows and of the survey sites.
#' @param test_occ Optional survey labels.
#' @return A one-row data frame.
#' @export
#' @examples
#' sp <- simulate_sdm_corpus()$species$sp1
#' species_spatial_measures(sp$train$occ, sp$train_xy, sp$test_xy, sp$test$occ)
species_spatial_measures <- function(train_occ, train_xy, test_xy = NULL, test_occ = NULL) {
  y <- .as_occ01(train_occ)
  ll <- .lonlat(train_xy)
  if (nrow(ll) != length(y)) stop("`train_xy` must have one row per training row.", call. = FALSE)
  p <- which(y == 1L)
  na <- data.frame(n_pres = length(p), occ10 = NA_real_, occ50 = NA_real_, extent_km2 = NA_real_,
                   density = NA_real_, pres50 = NA_real_, bg50 = NA_real_, fill = NA_real_, near10 = NA_real_,
                   n_sites = if (is.null(test_xy)) NA_integer_ else nrow(as.data.frame(test_xy)),
                   survey_prev = if (is.null(test_occ)) NA_real_ else mean(.as_occ01(test_occ), na.rm = TRUE))
  if (!length(p)) return(na)
  lat0 <- stats::median(ll$lat[p])
  p10 <- .km_cell(ll$lon[p], ll$lat[p], lat0, 10)
  p50 <- .km_cell(ll$lon[p], ll$lat[p], lat0, 50)
  a50 <- .km_cell(ll$lon, ll$lat, lat0, 50)
  na$occ10 <- length(unique(.cell_key(p10)))
  na$occ50 <- na$pres50 <- length(unique(.cell_key(p50)))
  na$extent_km2 <- na$occ50 * 2500
  na$density <- length(p) / na$extent_km2
  na$bg50 <- length(unique(.cell_key(a50)))
  na$fill <- na$pres50 / na$bg50
  if (!is.null(test_xy)) {
    st <- .lonlat(test_xy)
    s10 <- .km_cell(st$lon, st$lat, lat0, 10)
    na$near10 <- mean(.cell_key(s10) %in% .nb9(unique(p10)))
  }
  na
}

#' Within- and between-dataset association of the finetuning gain with blanketing
#'
#' The paper's blanketing check (R2.3): does finetuning gain more where a species' survey sites
#' sit close to its own records (`near10`)? Within datasets, covariates are centred on their
#' dataset mean and scaled by their pooled within-dataset SD, and three mixed models with a
#' random dataset intercept are fitted: the gain on `near10`; the gain on `near10` with `fill`,
#' log presences and survey prevalence; and default TabPFN's score on `near10`. Between datasets,
#' the Spearman correlation of dataset means; dataset by dataset, the slope of the gain on
#' scaled `near10` where a dataset has at least `min_species` species.
#'
#' @param d One row per species: `corpus`, `gain`, `default`, `near10`, `fill`, `n_pres`,
#'   `survey_prev`.
#' @param min_species Minimum species for a dataset's own slope.
#' @return A list: `within` (coefficient rows), `between` (one row), `by_dataset`.
#' @export
blanketing_check <- function(d, min_species = 15L) {
  .need("lme4", "blanketing check")
  d <- as.data.frame(d)
  d <- d[is.finite(d$gain) & is.finite(d$near10), , drop = FALSE]
  d$lpres <- log10(d$n_pres)
  for (v in c("near10", "fill", "lpres", "survey_prev")) {
    w <- d[[v]] - stats::ave(d[[v]], d$corpus, FUN = \(z) mean(z, na.rm = TRUE))
    d[[paste0(v, "_w")]] <- w / stats::sd(w, na.rm = TRUE)
  }
  co <- function(f, v, what) {
    m <- suppressMessages(lme4::lmer(f, data = d))
    s <- summary(m)$coefficients[v, ]
    data.frame(model = what, term = v, estimate = s[[1]], se = s[[2]], t = s[[3]])
  }
  within <- rbind(co(gain ~ near10_w + (1 | corpus), "near10_w", "gain ~ near10"),
                  if (all(is.finite(d$fill_w)) && all(is.finite(d$survey_prev_w)))
                    co(gain ~ near10_w + fill_w + lpres_w + survey_prev_w + (1 | corpus), "near10_w",
                       "gain ~ near10 + fill + presences + prevalence"),
                  co(default ~ near10_w + (1 | corpus), "near10_w", "default ~ near10"))
  cb <- do.call(rbind, lapply(split(d, d$corpus), \(g) data.frame(corpus = g$corpus[1], n = nrow(g),
    near10 = mean(g$near10), share_blanketed = mean(g$near10 >= 0.5), gain = mean(g$gain))))
  st <- suppressWarnings(stats::cor.test(cb$near10, cb$gain, method = "spearman", exact = FALSE))
  per <- do.call(rbind, lapply(split(d, d$corpus), function(g) {
    if (nrow(g) < min_species || stats::sd(g$near10) == 0) return(NULL)
    s <- summary(stats::lm(gain ~ scale(near10), data = g))$coefficients[2, ]
    data.frame(corpus = g$corpus[1], n = nrow(g), mean_near10 = mean(g$near10), mean_gain = mean(g$gain),
               slope = s[[1]], se = s[[2]], p = s[[4]])
  }))
  rownames(within) <- rownames(cb) <- NULL
  if (!is.null(per)) rownames(per) <- NULL
  list(within = within,
       between = data.frame(rho = unname(st$estimate), p = st$p.value, n_datasets = nrow(cb)),
       by_dataset = if (is.null(per)) cb else merge(cb, per[, c("corpus", "slope", "se", "p")], by = "corpus",
                                                    all.x = TRUE))
}

#' GBIF recording effort around survey sites
#'
#' Records summed over a window of grid cells around each site: cells of `cell_deg` degrees, and
#' the `(2 * half_width + 1)^2` cells centred on the site's cell (the paper: 0.05-degree cells,
#' `half_width = 1`, about 15 km).
#'
#' @param record_xy Longitude and latitude of records or record cells.
#' @param site_xy Longitude and latitude of the survey sites.
#' @param counts Optional record count of each row of `record_xy` (1 each if `NULL`).
#' @param cell_deg Cell size in degrees.
#' @param half_width Window half-width in cells.
#' @return The effort at each site.
#' @export
#' @examples
#' site_effort(data.frame(lon = c(0.01, 0.02, 0.3), lat = c(0.01, 0.06, 0.3)),
#'             data.frame(lon = c(0.01, 1), lat = c(0.01, 1)))
site_effort <- function(record_xy, site_xy, counts = NULL, cell_deg = 0.05, half_width = 1L) {
  r <- .lonlat(record_xy)
  s <- .lonlat(site_xy)
  w <- counts %||% rep(1, nrow(r))
  ok <- is.finite(r$lon) & is.finite(r$lat) & is.finite(w)
  key <- paste(floor(r$lon[ok] / cell_deg), floor(r$lat[ok] / cell_deg))
  cnt <- tapply(w[ok], key, sum)
  sx <- floor(s$lon / cell_deg); sy <- floor(s$lat / cell_deg)
  out <- numeric(nrow(s))
  for (dx in -half_width:half_width) for (dy in -half_width:half_width) {
    v <- cnt[paste(sx + dx, sy + dy)]
    out <- out + ifelse(is.na(v), 0, v)
  }
  as.numeric(out)
}

#' How much a model's predictions follow recording effort, holding the truth fixed
#'
#' Per species and model, the logit of the prediction at each survey site is regressed on the
#' site's survey label and on `log1p(effort)`:
#' `logit(p) ~ y + log1p(effort)`. `b_effort` is how much a model raises suitability at
#' well-recorded sites over what the survey warrants; `rel = b_effort / b_truth` puts it relative
#' to the model's response to the true outcome; `b_effort_sd` scales it by the SD of the logits.
#' Predictions are clamped to `[1e-4, 1 - 1e-4]`.
#'
#' **Without survey labels** (no `y` column, or `y` all missing) the regression is label-free,
#' `logit(p) ~ log1p(effort)`, at any set of locations: `b_effort` is then how steeply predictions
#' rise with recording effort, and `b_truth` and `rel` are `NA`. Comparing two models' label-free
#' slopes at the same locations shows which one follows recording effort less (a flatter slope),
#' but on its own the slope also carries any real association between suitability and effort.
#'
#' @param sites One row per site, species and model: `species`, `model`, `p` (prediction),
#'   `effort`, optionally `y` (0/1 survey label) and `corpus` (default `"all"`).
#' @return One row per species and model.
#' @export
#' @examples
#' set.seed(1)
#' s <- data.frame(species = "a", model = rep(c("m1", "m2"), each = 50),
#'                 effort = rep(rpois(50, 20), 2))
#' s$p <- plogis(c(0.05, 0.01)[match(s$model, c("m1", "m2"))] * s$effort + rnorm(100, sd = 0.3))
#' effort_slopes(s)   # label-free: m2 follows effort less
effort_slopes <- function(sites) {
  d <- as.data.frame(sites)
  if (is.null(d$corpus)) d$corpus <- "all"
  if (is.null(d$y) || all(is.na(d$y))) return(.effort_slopes_labelfree(d))
  d <- d[is.finite(d$p) & is.finite(d$effort) & !is.na(d$y), , drop = FALSE]
  d$lp <- stats::qlogis(pmin(pmax(d$p, 1e-4), 1 - 1e-4))
  d$le <- log1p(d$effort)
  g <- split(seq_len(nrow(d)), list(d$model, d$corpus, d$species), drop = TRUE)
  out <- do.call(rbind, lapply(g, function(i) {
    x <- d[i, ]
    r <- data.frame(model = x$model[1], corpus = x$corpus[1], species = x$species[1], n = nrow(x),
                    b_truth = NA_real_, b_effort = NA_real_, sd_logit = stats::sd(x$lp))
    if (length(unique(x$y)) < 2 || stats::sd(x$le) == 0) return(r)
    co <- stats::coef(stats::lm(lp ~ y + le, data = x))
    r$b_truth <- unname(co["y"]); r$b_effort <- unname(co["le"])
    r
  }))
  out <- out[is.finite(out$b_effort), , drop = FALSE]
  out$rel <- out$b_effort / out$b_truth
  out$b_effort_sd <- out$b_effort / out$sd_logit
  rownames(out) <- NULL
  out
}

#' effort_slopes() without labels: logit(p) ~ log1p(effort)
#' @noRd
.effort_slopes_labelfree <- function(d) {
  d <- d[is.finite(d$p) & is.finite(d$effort), , drop = FALSE]
  d$lp <- stats::qlogis(pmin(pmax(d$p, 1e-4), 1 - 1e-4))
  d$le <- log1p(d$effort)
  g <- split(seq_len(nrow(d)), list(d$model, d$corpus, d$species), drop = TRUE)
  out <- do.call(rbind, lapply(g, function(i) {
    x <- d[i, ]
    b <- if (nrow(x) > 2 && stats::sd(x$le) > 0) unname(stats::coef(stats::lm(lp ~ le, data = x))["le"]) else NA_real_
    data.frame(model = x$model[1], corpus = x$corpus[1], species = x$species[1], n = nrow(x),
               b_truth = NA_real_, b_effort = b, sd_logit = stats::sd(x$lp))
  }))
  out <- out[is.finite(out$b_effort), , drop = FALSE]
  out$rel <- NA_real_
  out$b_effort_sd <- out$b_effort / out$sd_logit
  rownames(out) <- NULL
  out
}

#' Compare models' dependence on recording effort with a reference model's
#'
#' From [effort_slopes()]: on the species where both models respond positively to the truth,
#' the median of `rel` for each model and for `reference`, the relative reduction
#' `1 - median(model) / median(reference)`, a paired Wilcoxon test and the share of species where
#' the model's `rel` is lower. Per dataset, the mean of `|b_effort_sd|` over all species both models
#' were fitted on (the dataset-balanced measure): the number of datasets where it is lower for the
#' model, and a sign test of that count (TabPFN-SDM `scripts/analyse_e7_prediction_bias(_norm).R`).
#'
#' @param slopes Output of [effort_slopes()].
#' @param reference Model to compare with.
#' @return One row per other model.
#' @export
effort_comparison <- function(slopes, reference = "default") {
  s <- as.data.frame(slopes)
  r <- s[s$model == reference, c("corpus", "species", "rel", "b_truth", "b_effort_sd")]
  names(r)[3:5] <- c("rel_ref", "b_truth_ref", "b_effort_sd_ref")
  out <- lapply(setdiff(unique(s$model), reference), function(m) {
    a <- merge(s[s$model == m, c("corpus", "species", "rel", "b_truth", "b_effort_sd")], r, by = c("corpus", "species"))
    a <- a[is.finite(a$b_effort_sd) & is.finite(a$b_effort_sd_ref), , drop = FALSE]
    j <- a[a$b_truth > 0 & a$b_truth_ref > 0, , drop = FALSE]
    if (!nrow(j)) return(NULL)
    dm <- do.call(rbind, lapply(split(a, a$corpus), \(g) data.frame(m = mean(abs(g$b_effort_sd)),
                                                                   r = mean(abs(g$b_effort_sd_ref)))))
    k <- sum(dm$m < dm$r)
    data.frame(model = m, reference = reference, n_species = nrow(j), n_datasets = nrow(dm),
               median_rel = stats::median(j$rel), median_rel_reference = stats::median(j$rel_ref),
               reduction = 1 - stats::median(j$rel) / stats::median(j$rel_ref),
               share_species_lower = mean(j$rel < j$rel_ref),
               abs_sd_balanced = mean(dm$m), abs_sd_balanced_reference = mean(dm$r),
               datasets_lower = k, sign_p = stats::binom.test(k, nrow(dm))$p.value,
               wilcox_p = if (nrow(j) >= 6) suppressWarnings(stats::wilcox.test(j$rel, j$rel_ref, paired = TRUE)$p.value)
                          else NA_real_)
  })
  out <- do.call(rbind, out)
  if (!is.null(out)) rownames(out) <- NULL
  out
}
