corpus <- simulate_sdm_corpus()
sp <- corpus$species$sp1

## The paper's run_tabpfn_ss() draws, verbatim, as the reference for the package's draws.
original_draws <- function(y_train, n_estimators = 16L, seed = 32639L) {
  presence_idx <- which(y_train == 1) - 1L
  absence_idx <- which(y_train == 0) - 1L
  n_absence_actual <- length(presence_idx)
  lapply(seq_len(n_estimators), function(i) {
    set.seed(seed + i)
    sampled_absence <- sample(absence_idx, n_absence_actual, replace = FALSE)
    idx <- c(presence_idx, sampled_absence)
    idx <- sample(idx)
    as.integer(idx)
  })
}

test_that("subsamples are the paper's draws exactly", {
  fit <- fit_tabpfn_sdm(sp$train)
  ref <- withr::with_preserve_seed(original_draws(sp$train$occ))
  expect_identical(unclass(fit$subsample_indices)[seq_along(ref)], ref)
})

test_that("every member holds all presences and an equal number of background rows", {
  fit <- fit_tabpfn_sdm(sp$train)
  pres <- which(sp$train$occ == 1) - 1L
  expect_length(fit$subsample_indices, 16L)
  for (ii in fit$subsample_indices) {
    expect_true(all(pres %in% ii))
    expect_equal(sum(sp$train$occ[ii + 1L] == 0), length(pres))
    expect_false(anyDuplicated(ii) > 0)
  }
  bgs <- lapply(fit$subsample_indices, \(ii) sort(ii[sp$train$occ[ii + 1L] == 0]))
  expect_gt(length(unique(bgs)), 1)
})

test_that("fitting leaves the caller's random stream alone", {
  set.seed(1)
  a <- runif(3)
  set.seed(1)
  fit_tabpfn_sdm(sp$train)
  b <- runif(3)
  expect_identical(a, b)
})

test_that("presences/background inputs and the occ-column form agree", {
  pres <- sp$train[sp$train$occ == 1, -1]
  bg <- sp$train[sp$train$occ == 0, -1]
  f1 <- fit_tabpfn_sdm(pres, bg)
  f2 <- fit_tabpfn_sdm(sp$train)
  expect_identical(f1$y, f2$y)
  expect_identical(f1$subsample_indices, f2$subsample_indices)
  d <- sp$train
  d$occ <- ifelse(d$occ == 1, "yes", "no")
  expect_identical(fit_tabpfn_sdm(d)$y, f2$y)
})

test_that("\"auto\" and unknown checkpoints are refused", {
  expect_error(fit_tabpfn_sdm(sp$train, checkpoint = "auto"), "not allowed")
  expect_error(fit_tabpfn_sdm(sp$train, checkpoint = "v9_magic"), "Unknown checkpoint")
  expect_equal(fit_tabpfn_sdm(sp$train)$checkpoint, "v3_default")
})

test_that("too little background warns and uses all of it", {
  d <- sp$train[c(which(sp$train$occ == 1), which(sp$train$occ == 0)[1:20]), ]
  expect_warning(fit <- fit_tabpfn_sdm(d), "not balanced")
  expect_equal(fit$n_background, 20L)
})

test_that("fit and predict never touch Python except through the one bridge", {
  local_mocked_bindings(.tabpfn_predict_proba = fake_tabpfn)
  fit <- fit_tabpfn_sdm(sp$train, n_estimators = 4)
  p <- predict(fit, sp$test)
  expect_length(p, nrow(sp$test))
  expect_true(all(p > 0 & p < 1))
  expect_null(tabpfnsdm:::.pkgenv$py)
  a <- fake_calls$last
  expect_equal(dim(a$X_train), c(nrow(sp$train), 5L))
  expect_equal(dim(a$X_test), c(nrow(sp$test), 5L))
  expect_length(a$subsample_indices, 4L)
  expect_equal(a$checkpoint, "v3_default")
  expect_equal(a$seed, 32639L)
  expect_gt(score_sdm(sp$test$occ, p)$.estimate[1], 0.6)
})

test_that("the full training table, not one member, is what reaches the network", {
  local_mocked_bindings(.tabpfn_predict_proba = fake_tabpfn)
  fit <- fit_tabpfn_sdm(sp$train, n_estimators = 2)
  predict(fit, sp$test)
  ## balance_probabilities uses the class counts of y_train, so it must be the whole table
  expect_equal(fake_calls$last$y_train, as.integer(sp$train$occ))
})

test_that("factors become 0-based codes of the training levels and are flagged categorical", {
  local_mocked_bindings(.tabpfn_predict_proba = fake_tabpfn)
  d <- sp$train
  d$soil <- factor(rep(c("clay", "loam", "sand"), length.out = nrow(d)))
  te <- sp$test
  te$soil <- factor(rep(c("sand", "clay"), length.out = nrow(te)))   # different level set
  fit <- fit_tabpfn_sdm(d)
  expect_equal(fit$categorical, "soil")
  predict(fit, te)
  a <- fake_calls$last
  expect_equal(a$cat_indices, 5L)
  expect_equal(unique(a$X_train[, "soil"]), c(0, 1, 2))
  expect_equal(a$X_test[1:2, "soil"], c(2, 0))   # sand, clay in the TRAINING coding
})

test_that("missing predictor values pass through to TabPFN", {
  local_mocked_bindings(.tabpfn_predict_proba = fake_tabpfn)
  te <- sp$test
  te$bio3[1:5] <- NA
  fit <- fit_tabpfn_sdm(sp$train, n_estimators = 2)
  p <- predict(fit, te)
  expect_length(p, nrow(te))
  expect_true(anyNA(fake_calls$last$X_test))
})

test_that("raster prediction keeps NA cells and fills the rest", {
  skip_if_not_installed("terra")
  local_mocked_bindings(.tabpfn_predict_proba = fake_tabpfn)
  fit <- fit_tabpfn_sdm(sp$train, n_estimators = 2)
  r <- terra::rast(nrows = 6, ncols = 5, nlyrs = 5, xmin = 10, xmax = 14, ymin = 45, ymax = 48)
  names(r) <- paste0("bio", 1:5)
  terra::values(r) <- as.matrix(sp$test[1:30, paste0("bio", 1:5)])
  r[[3]][1] <- NA
  out <- predict(fit, r)
  v <- terra::values(out)[, 1]
  expect_true(is.na(v[1]))
  expect_false(anyNA(v[-1]))
  expect_equal(v[2:30], predict(fit, sp$test[2:30, ]), tolerance = 1e-12)
})
