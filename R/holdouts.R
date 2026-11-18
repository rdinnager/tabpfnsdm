#' Presence-background hold-out splits
#'
#' The ordinary hold-outs the paper compares with the survey test: a split of a species'
#' own presence and background records into training and test rows, as built for the survey
#' corpora (`build_survey_corpora.R`).
#'
#' * **`random`**: each presence and each background row is a test row with probability 0.2,
#'   drawn independently (presences first, then background). Kept only if at least 5
#'   presences are in the test rows and at least 10 in the training rows.
#' * **`spatial`**: square blocks of longitude and latitude, ONE grid over presences and
#'   background together; the blocks are shuffled and taken in turn until at least `test_frac`
#'   (20%) of all points are held out, so a held-out block is held out for both point types.
#'   **The block size is chosen per species**: the sizes in `block_deg` are tried from largest
#'   to smallest, and the first whose draw holds out at most `test_frac + tol` of the points
#'   (about 20%) and meets the minimum counts is kept. So a species spread over a continent
#'   gets large blocks, and one in a small region (where a single large block can hold most
#'   of its records) gets small ones. Minimum counts: at least 5 presences and 10 background
#'   points in the test rows, and 10 of each in the training rows.
#'   The corpora were first built with fixed 2-degree blocks (`build_survey_corpora.R`);
#'   `block_deg = 2` reproduces that rule.
#'
#' A high hold-out score means the model reproduces where records were collected, not where
#' the species occurs; the survey test is the one that measures the second.
#'
#' @param data A data frame of presence and background rows with an `occ` column (any
#'   predictors are ignored), or just the `occ` vector.
#' @param xy Longitude and latitude of every row (data frame or matrix), required for `spatial`.
#' @param regime `"random"` or `"spatial"`.
#' @param test_frac Target share held out.
#' @param block_deg Candidate block sizes in degrees for `spatial`, tried from largest to
#'   smallest (default 8 down to 1/16, halving).
#' @param tol How far above `test_frac` the realised share of a spatial hold-out may go.
#' @param seed Seed for the draw.
#' @param species Optional species name. When given, the seed is derived from it (the same
#'   stable name-based seed [block_cv_folds()] uses), so each species' split can be regenerated
#'   on its own and does not depend on which other species were drawn before it. `seed` is then
#'   ignored.
#' @return `list(train, test)` of 1-based row indices, with the realised test share as
#'   attribute `test_share` (and, for `spatial`, the chosen block size as `block_deg`); or
#'   `NULL` when no split meets the minimum counts (and, for `spatial`, the share limit).
#' @export
#' @examples
#' sp <- simulate_sdm_corpus()$species$sp1
#' h <- holdout_splits(sp$train, sp$train_xy, "spatial")
#' table(sp$train$occ[h$test])
holdout_splits <- function(data, xy = NULL, regime = c("random", "spatial"), test_frac = 0.2,
                           block_deg = 2^(3:-4), tol = 0.05, seed = 32639L, species = NULL) {
  regime <- match.arg(regime)
  if (!is.null(species)) seed <- .species_seed(species)
  occ <- .as_occ01(if (is.data.frame(data)) data$occ else data)
  if (anyNA(occ)) stop("`occ` has missing values.", call. = FALSE)
  ip <- which(occ == 1L)
  ib <- which(occ == 0L)
  if (regime == "random") {
    test <- .with_seed(seed, {
      tp <- sample(c(TRUE, FALSE), length(ip), TRUE, c(test_frac, 1 - test_frac))
      tb <- sample(c(TRUE, FALSE), length(ib), TRUE, c(test_frac, 1 - test_frac))
      c(ip[tp], ib[tb])
    }, default_kind = TRUE)
    if (sum(occ[test] == 1L) < 5 || sum(occ[-test] == 1L) < 10) return(NULL)
  } else {
    if (is.null(xy)) stop("The spatial hold-out needs `xy`.", call. = FALSE)
    ll <- as.matrix(.lonlat(xy))
    if (nrow(ll) != length(occ)) stop("`xy` must have one row per row of `data`.", call. = FALSE)
    test <- NULL
    for (size in sort(unique(block_deg), decreasing = TRUE)) {
      test <- .block_holdout(ll, ip, ib, size, test_frac, test_frac + tol, seed)
      if (!is.null(test)) break
    }
    if (is.null(test)) return(NULL)
  }
  out <- list(train = setdiff(seq_along(occ), test), test = sort(test))
  attr(out, "test_share") <- length(test) / length(occ)
  if (regime == "spatial") attr(out, "block_deg") <- size
  out
}

## One spatial hold-out at one block size (make_block_split(): one grid, one draw over the union of
## blocks), or NULL when it holds out more than `max_share` or misses the minimum counts.
.block_holdout <- function(ll, ip, ib, size, test_frac, max_share, seed) {
  bp <- .deg_block(ll[ip, , drop = FALSE], size)
  bb <- .deg_block(ll[ib, , drop = FALSE], size)
  ub <- .with_seed(seed, sample(unique(c(bp, bb))), default_kind = TRUE)
  all_b <- c(bp, bb)
  cum <- cumsum(as.numeric(table(all_b)[ub])) / length(all_b)
  n_take <- which(cum >= test_frac)[1]
  if (is.na(n_take)) n_take <- length(ub)
  if (cum[n_take] > max_share) return(NULL)
  tb <- ub[seq_len(n_take)]
  pt <- bp %in% tb
  bt <- bb %in% tb
  if (sum(pt) < 5 || sum(!pt) < 10 || sum(bt) < 10 || sum(!bt) < 10) return(NULL)
  c(ip[pt], ib[bt])
}

.deg_block <- function(xy, size) paste(floor(xy[, "lon"] / size), floor(xy[, "lat"] / size), sep = "_")

#' Reliability-diagram bins after refitting each species' intercept
#'
#' The data behind the paper's reliability diagrams. For each species (`group`) the intercept
#' is refitted first, by a binomial GLM of the survey outcome with the logit of the prediction
#' as an offset; the diagram therefore shows the shape of calibration, the quantity the
#' calibration slope measures, and not overall prevalence (which a presence-background model
#' cannot know). Sites are then pooled and cut into `n_bins` equal-count bins of the refitted
#' probability (as `dplyr::ntile()`); each bin gets its mean refitted prediction, the observed
#' frequency and a Jeffreys interval (`level`, 68% in the paper).
#'
#' Species with only one class at their sites cannot have an intercept refitted and are left
#' out. Predictions are clamped to \eqn{[10^{-6}, 1 - 10^{-6}]}.
#'
#' @param truth Survey outcome at each site (1/0, logical or `"yes"`/`"no"`).
#' @param pred Predicted probability at each site.
#' @param group Species (or any grouping) of each site; `NULL` treats all sites as one group.
#' @param n_bins Number of bins (the paper: 12).
#' @param refit_intercept Refit each group's intercept first (the paper: `TRUE`).
#' @param level Interval level.
#' @return A data frame with `bin`, `n`, `mean_pred`, `obs_freq`, `lower`, `upper`.
#' @export
#' @examples
#' set.seed(1)
#' p <- runif(500)
#' y <- rbinom(500, 1, p)
#' reliability_bins(y, p, n_bins = 5)
reliability_bins <- function(truth, pred, group = NULL, n_bins = 12L, refit_intercept = TRUE,
                             level = 0.68) {
  y <- .as_occ01(truth)
  pred <- as.numeric(pred)
  if (length(y) != length(pred)) stop("`truth` and `pred` differ in length.", call. = FALSE)
  g <- if (is.null(group)) rep("all", length(y)) else as.character(group)
  ok <- !is.na(y) & !is.na(pred) & !is.na(g)
  y <- y[ok]; pred <- pred[ok]; g <- g[ok]
  eps <- 1e-6
  lp <- stats::qlogis(pmin(pmax(pred, eps), 1 - eps))
  if (refit_intercept) {
    keep <- rep(FALSE, length(y))
    padj <- rep(NA_real_, length(y))
    for (k in unique(g)) {
      i <- which(g == k)
      if (length(unique(y[i])) < 2) next
      a <- stats::coef(suppressWarnings(stats::glm(y[i] ~ 1 + offset(lp[i]), family = stats::binomial())))[1]
      padj[i] <- stats::plogis(lp[i] + a)
      keep[i] <- TRUE
    }
    y <- y[keep]; padj <- padj[keep]
  } else {
    padj <- pred
  }
  if (length(y) < n_bins) stop("Fewer sites than bins.", call. = FALSE)
  bin <- .ntile(padj, n_bins)
  a <- (1 - level) / 2
  out <- do.call(rbind, lapply(sort(unique(bin)), function(b) {
    i <- bin == b
    n <- sum(i)
    k <- sum(y[i])
    data.frame(bin = b, n = n, mean_pred = mean(padj[i]), obs_freq = k / n,
               lower = stats::qbeta(a, k + 0.5, n - k + 0.5),
               upper = stats::qbeta(1 - a, k + 0.5, n - k + 0.5))
  }))
  rownames(out) <- NULL
  out
}

## dplyr::ntile() (dplyr >= 1.1): ties broken by position, bucket sizes differ by at most one,
## larger buckets first.
.ntile <- function(x, n) {
  r <- rank(x, ties.method = "first", na.last = "keep")
  len <- sum(!is.na(r))
  n <- as.integer(min(n, len))
  n_larger <- len %% n
  larger <- ceiling(len / n)
  smaller <- floor(len / n)
  thr <- larger * n_larger
  out <- ifelse(r <= thr, (r + (larger - 1)) / larger, (r + (-thr + smaller - 1)) / smaller + n_larger)
  as.integer(floor(out))
}
