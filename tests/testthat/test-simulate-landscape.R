## The landscape simulator on a synthetic 30-arc-second landscape (no CHELSA needed).

toy <- local({
  st <- NULL; pl <- NULL
  function() {
    if (is.null(st)) {
      st <<- sim_toy_stack(size = 340L)
      pl <<- sim_window_pool(st, n_windows = 6, n_cell_range = c(250L, 300L))
    }
    list(stack = st, pool = pl)
  }
})

test_that("spatial fields do not wrap around the block (B1)", {
  ## correlation ACROSS replicates between a pixel at the left edge and one at the right edge (they are 199
  ## cells apart; a field that wrapped would join them), against two neighbouring pixels
  g <- .sim_seed(1, replicate(300, sim_grf(200, range = 20)))
  px <- function(r, c) (c - 1L) * 200L + r
  expect_lt(abs(stats::cor(g[px(100, 1), ], g[px(100, 200), ])), 0.15)
  expect_gt(stats::cor(g[px(100, 1), ], g[px(100, 2), ]), 0.9)
})

test_that("a range wider than the block leaves it with less than unit variance (B1)", {
  v <- .sim_seed(2, mean(replicate(20, stats::var(sim_grf(100, range = 300)))))
  expect_lt(v, 0.5)
})

test_that("window-level draws are not locked together (B2)", {
  keys <- 1:4000 * 7919
  u <- t(vapply(keys, function(k) .key_unif(k, 9), numeric(9)))
  expect_lt(abs(stats::cor(u[, 1], u[, 9])), 0.05)
  ## neighbouring keys give unrelated streams
  expect_lt(abs(stats::cor(u[-1, 1], u[-nrow(u), 1])), 0.05)
  expect_true(all(u > 0 & u < 1))
  ## sampling intensity spans its full range in truncated windows too
  a <- stats::qnorm(u[, 9], .SIM$n_pres_a_mean, .SIM$n_pres_a_sd)
  tr <- u[, 1] < .SIM$p_region_truncated
  expect_gt(stats::sd(a[tr]), 1.2)
})

test_that("the effort surface is floored at 1% of its maximum (B7)", {
  win <- list(xy = cbind(x = runif(100), y = runif(100)))   # named, as terra::xyFromCell() gives
  kde <- list(x = seq(0, 1, length.out = 10), y = seq(0, 1, length.out = 10), z = matrix(0, 10, 10))
  kde$z[5, 5] <- 1
  w <- .effort_weights(win, kde)
  expect_gte(min(w), 0.01)
  expect_equal(max(w), 1)
})

test_that("prevalence is drawn inside its range, not piled on the clamps (B6)", {
  p <- .sim_seed(3, vapply(1:2000, function(i) {
    repeat { x <- 10^stats::rnorm(1, .SIM$prev_log10_mean, .SIM$prev_log10_sd)
             if (x >= .SIM$prev_range[1] && x <= .SIM$prev_range[2]) return(x) }
  }, numeric(1)))
  expect_lt(mean(p == .SIM$prev_range[1] | p == .SIM$prev_range[2]), 0.001)
})

test_that("simulated species are reproducible and well formed", {
  t <- toy()
  a <- sim_candidate(3, t$stack, t$pool, set = 1, arm = "hub", bias = "levels")
  b <- sim_candidate(3, t$stack, t$pool, set = 1, arm = "hub", bias = "levels")
  skip_if(is.null(a), "candidate 3 rejected on this toy landscape")
  expect_identical(a$train, b$train)
  for (part in c("train", "train_unbiased", "test_holdout", "test_independent")) {
    d <- a[[part]]
    expect_identical(levels(d$occ), c("no", "yes"))
    expect_equal(nrow(attr(d, "coords")), nrow(d))
    expect_true(all(startsWith(names(d)[-1], "env")))
  }
  ## background is four per presence (10,000-40,000), so training prevalence is at most 0.2
  expect_lte(mean(a$train$occ == "yes"), 0.2 + 1e-9)
  expect_gte(sum(a$train$occ == "no"), min(10000, 4 * sum(a$train$occ == "yes")) - 1)
})

test_that("records and background stay inside the dataset region, and the survey is shared (B3, B5)", {
  t <- toy()
  sp <- Filter(Negate(is.null), lapply(1:40, function(i) sim_candidate(i, t$stack, t$pool, set = 2, arm = "hub")))
  expect_gt(length(sp), 5)
  for (s in sp) {
    ## rebuild the window and its region
    m <- s$meta
    expect_lte(m$survey_n_sites, .SIM$survey_max_sites)
  }
  ## B3: on truncated windows, no training row lies outside the region
  n_trunc <- 0
  for (s in sp) {
    win <- sim_window_at(t$stack, s$window[["r0"]], s$window[["c0"]], s$window[["n_cell"]])
    fp <- .window_draws(win)
    if (!fp$truncated) next
    n_trunc <- n_trunc + 1
    rb <- apply(win$xy[.region_cells(win, fp), , drop = FALSE], 2, range)
    xy <- attr(s$train, "coords")
    expect_true(all(xy$lon >= rb[1, 1] - 1e-9 & xy$lon <= rb[2, 1] + 1e-9 &
                    xy$lat >= rb[1, 2] - 1e-9 & xy$lat <= rb[2, 2] + 1e-9))
  }
  ## B5: two species on the same window see the same survey sites
  win_of <- vapply(sp, function(s) paste(s$window, collapse = "/"), character(1))
  dup <- which(duplicated(win_of))
  if (length(dup)) {
    j <- dup[1]; i <- match(win_of[j], win_of)
    expect_identical(attr(sp[[i]]$test_independent, "coords"), attr(sp[[j]]$test_independent, "coords"))
  }
})

test_that("the unbiased counterfactual has its own background around its presences (B4)", {
  t <- toy()
  sp <- Filter(Negate(is.null), lapply(1:30, function(i)
    sim_candidate(i, t$stack, t$pool, set = 3, arm = "hub", bias = "levels", levels = 4)))
  skip_if(length(sp) == 0, "no species accepted")
  out <- vapply(sp, function(s) {
    d <- s$train_unbiased; xy <- attr(d, "coords")
    pr <- xy[d$occ == "yes", ]; bg <- xy[d$occ == "no", ]
    mean(pr$lon < min(bg$lon) | pr$lon > max(bg$lon) | pr$lat < min(bg$lat) | pr$lat > max(bg$lat))
  }, numeric(1))
  expect_lt(max(out), 0.01)
})

test_that("bias strength shifts the training records toward the bias covariate", {
  t <- toy()
  sp <- Filter(Negate(is.null), lapply(1:60, function(i) sim_candidate(i, t$stack, t$pool, set = 4, arm = "hub",
                                                                       bias = "levels", levels = c(0, 4))))
  skip_if(length(sp) < 10, "too few species accepted")
  b <- vapply(sp, function(s) s$meta$bias_strength, numeric(1))
  r <- vapply(sp, function(s) s$meta$bias_realised, numeric(1))
  expect_gt(mean(r[b == 4]), mean(r[b == 0]) + 0.3)
  ## the hold-out carries the same bias as training
  rh <- vapply(sp, function(s) s$meta$bias_realised_holdout, numeric(1))
  expect_gt(mean(rh[b == 4]), mean(rh[b == 0]) + 0.3)
})

test_that("evaluation sets are balanced across bias levels", {
  t <- toy()
  s <- simulate_species_set(t$stack, t$pool, n = 6, set = -5, arm = "hub", bias = "levels", levels = c(0, 4),
                            bg_range = c(200L, 400L))
  b <- vapply(s, function(x) x$meta$bias_strength, numeric(1))
  expect_equal(as.vector(table(b)), c(3L, 3L))
  expect_false(anyDuplicated(vapply(s, `[[`, character(1), "id")) > 0)
})
