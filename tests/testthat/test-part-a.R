corpus <- simulate_sdm_corpus()
sp <- corpus$species$sp1

## ---- unbalanced TabPFN (M5) ------------------------------------------------------------------
test_that("the unbalanced variant passes the whole table with 8 estimators and no subsamples", {
  local_mocked_bindings(.tabpfn_predict_proba = fake_tabpfn)
  fit <- fit_tabpfn_sdm(sp$train, balanced = FALSE)
  expect_null(fit$subsample_indices)
  expect_equal(fit$n_estimators, 8L)
  expect_output(print(fit), "Unbalanced TabPFN \\(8 estimators")
  p <- predict(fit, sp$test)
  expect_length(p, nrow(sp$test))
  expect_false(fake_calls$last$balanced)
  expect_equal(fake_calls$last$n_estimators, 8L)
  expect_true(fit_tabpfn_sdm(sp$train)$balanced)
  expect_equal(fit_tabpfn_sdm(sp$train)$n_estimators, 16L)
})

## ---- RF settings grid (R1.4) ---------------------------------------------------------------
test_that("the RF grid is the paper's 27 settings", {
  g <- rf_grid()
  expect_equal(nrow(g), 27L)
  expect_setequal(unique(g$mtry), c(2, 4, 8))
  expect_setequal(unique(g$nodesize), c(1, 10, 50))
  expect_true(all(c("m4_n1_xinf", "m2_n50_x50", "m8_n10_x500") %in% g$setting))
})

test_that("an RF setting is fitted as run_rf_tune_corpus.R did", {
  skip_if_not_installed("randomForest")
  st <- rf_grid()[rf_grid()$setting == "m8_n10_x50", ]
  d <- sp$train
  d$occ <- factor(ifelse(d$occ == 1, "yes", "no"), levels = c("no", "yes"))
  ref <- withr::with_preserve_seed({
    set.seed(32639)
    np <- sum(d$occ == "yes")
    m <- randomForest::randomForest(occ ~ ., data = d, ntree = 1000, mtry = 5, nodesize = 10, maxnodes = 50,
                                    sampsize = c(no = np, yes = np), replace = TRUE)   # mtry 8 capped at p = 5
    unname(predict(m, sp$test[, -1], type = "prob")[, "yes"])
  })
  got <- predict(fit_comparators(sp$train, models = "rf", rf_setting = st), sp$test)$rf
  expect_equal(got, ref)
  ## the default setting (NULL) is still Table 1's RF
  expect_equal(fit_comparators(sp$train, models = "rf")$fits$rf$mtry, floor(sqrt(5)))
})

test_that("tune_rf picks the setting with the best mean selection ROC-AUC", {
  skip_on_cran()
  skip_if_not_installed("randomForest")
  g <- rf_grid()[c(1, 14, 27), ]
  ## randomForest warns that maxnodes 500 exceeds what the toy data allow, and caps it (as in the paper's runs)
  tr <- suppressWarnings(tune_rf(corpus$species, n_select = 2, grid = g))
  expect_equal(nrow(tr$scores), 2 * 3)
  expect_equal(tr$summary$mean_roc_auc,
               sort(tapply(tr$scores$roc_auc, tr$scores$setting, mean), decreasing = TRUE), ignore_attr = TRUE)
  expect_equal(tr$chosen$setting, tr$summary$setting[1])
  ## the species sample is the paper's: set.seed(32639); sort(sample(sorted pool, n))
  ref <- withr::with_preserve_seed({ set.seed(32639); sort(sample(sort(names(corpus$species)), 2)) })
  expect_setequal(unique(tr$scores$species), ref)
})

## ---- hold-out splits -------------------------------------------------------------------------
test_that("the random hold-out holds out about 20% of each class", {
  h <- holdout_splits(sp$train, regime = "random")
  expect_setequal(c(h$train, h$test), seq_len(nrow(sp$train)))
  expect_length(intersect(h$train, h$test), 0)
  expect_equal(attr(h, "test_share"), 0.2, tolerance = 0.25)
  expect_true(all(c(0, 1) %in% sp$train$occ[h$test]))
  ## reproduces the corpus builder's draw: presences first, then background
  ref <- withr::with_preserve_seed({
    set.seed(32639)
    ip <- which(sp$train$occ == 1); ib <- which(sp$train$occ == 0)
    tp <- sample(c(TRUE, FALSE), length(ip), TRUE, c(0.2, 0.8))
    tb <- sample(c(TRUE, FALSE), length(ib), TRUE, c(0.2, 0.8))
    sort(c(ip[tp], ib[tb]))
  })
  expect_equal(h$test, ref)
})

test_that("the spatial hold-out takes whole blocks, of the largest size that holds out ~20%", {
  sp4 <- simulate_sdm_corpus(n_presence = 200, n_background = 600, seed = 7)$species$sp1
  h <- holdout_splits(sp4$train, sp4$train_xy, "spatial")
  expect_false(is.null(h))
  size <- attr(h, "block_deg")
  expect_true(size %in% 2^(3:-4))
  blk <- paste(floor(sp4$train_xy$lon / size), floor(sp4$train_xy$lat / size), sep = "_")
  expect_length(intersect(blk[h$test], blk[h$train]), 0)       # no block split across train and test
  expect_gte(attr(h, "test_share"), 0.2)
  expect_lte(attr(h, "test_share"), 0.25)
  ## every larger candidate fails (too much held out, or too few presences on one side)
  larger <- 2^(3:-4)[2^(3:-4) > size]
  for (s in larger) expect_null(holdout_splits(sp4$train, sp4$train_xy, "spatial", block_deg = s))
  ## a fixed size is the corpus builder's original rule, with the share limit
  h2 <- holdout_splits(sp4$train, sp4$train_xy, "spatial", block_deg = 2, tol = Inf)
  expect_equal(attr(h2, "block_deg"), 2)
  expect_gte(attr(h2, "test_share"), 0.2)
  expect_null(holdout_splits(sp$train[1:30, ], regime = "random"))   # too few presences to hold out
  expect_error(holdout_splits(sp$train, regime = "spatial"), "needs `xy`")
})

test_that("a species name seeds the hold-out on its own", {
  a <- holdout_splits(sp$train, regime = "random", species = "awt01")
  expect_equal(holdout_splits(sp$train, regime = "random", species = "awt01"), a)
  expect_equal(holdout_splits(sp$train, regime = "random", seed = tabpfnsdm:::.species_seed("awt01")), a)
  expect_false(identical(holdout_splits(sp$train, regime = "random", species = "awt02")$test, a$test))
  withr::with_seed(1, x1 <- holdout_splits(sp$train, regime = "random", species = "awt01"))
  expect_equal(x1, a)                                   # independent of the global random state
  ## and of the generator the caller runs under (the classical runner uses L'Ecuyer-CMRG)
  sp4 <- simulate_sdm_corpus(n_presence = 200, n_background = 600, seed = 7)$species$sp1
  s0 <- holdout_splits(sp4$train, sp4$train_xy, "spatial", species = "nz05")
  old <- RNGkind()
  RNGkind("L'Ecuyer-CMRG")
  r1 <- holdout_splits(sp4$train, regime = "random", species = "awt01")
  s1 <- holdout_splits(sp4$train, sp4$train_xy, "spatial", species = "nz05")
  kind_after <- RNGkind()[1]
  RNGkind(old[1], old[2], old[3])
  expect_equal(kind_after, "L'Ecuyer-CMRG")             # the caller's generator is left alone
  expect_equal(r1, holdout_splits(sp4$train, regime = "random", species = "awt01"))
  expect_equal(s1, s0)
})

## ---- reliability bins ------------------------------------------------------------------------
test_that("bins are equal-count as dplyr::ntile()", {
  skip_if_not_installed("dplyr")
  set.seed(3)
  for (n in c(10, 37, 100)) {
    x <- round(runif(n), 1)
    expect_equal(tabpfnsdm:::.ntile(x, 12), dplyr::ntile(x, 12))
  }
})

test_that("refitting the intercept removes a constant shift of the odds", {
  set.seed(4)
  n <- 3000
  g <- rep(paste0("s", 1:6), each = n / 6)
  lp <- rnorm(n)
  y <- rbinom(n, 1, plogis(lp))
  a <- reliability_bins(y, plogis(lp), g)
  b <- reliability_bins(y, plogis(lp + 2), g)                 # odds of every prediction x e^2
  expect_equal(a, b, tolerance = 1e-6)
  expect_equal(nrow(a), 12L)
  expect_equal(sum(a$n), n)
  expect_lt(max(abs(a$obs_freq - a$mean_pred)), 0.08)          # calibrated data stay on the diagonal
  expect_true(all(a$lower <= a$obs_freq & a$obs_freq <= a$upper))
  ## without the refit the shift shows
  c0 <- reliability_bins(y, plogis(lp + 2), g, refit_intercept = FALSE)
  expect_gt(mean(c0$mean_pred - c0$obs_freq), 0.1)
})

## ---- slopes in the joint model (M4) ---------------------------------------------------------
test_that("compare_models recovers a known slope difference", {
  skip_if_not_installed("lme4")
  set.seed(5)
  d <- expand.grid(corpus = paste0("c", 1:6), sp = 1:30, model = c("default", "ft"), stringsAsFactors = FALSE)
  d$species <- paste(d$corpus, d$sp)
  npres <- setNames(round(10^runif(length(unique(d$species)), 1, 4)), unique(d$species))
  d$n_pres <- npres[d$species]
  lx <- log10(d$n_pres) - 2.5
  ce <- setNames(rnorm(6, 0, 0.03), paste0("c", 1:6))
  se <- setNames(rnorm(length(npres), 0, 0.05), names(npres))
  d$value <- 0.75 + ce[d$corpus] + se[d$species] + 0.03 * lx + (d$model == "ft") * (0.01 - 0.02 * lx) +
    rnorm(nrow(d), 0, 0.01)
  r <- compare_models(d, slopes = "n_pres", nsim = 100)
  s <- r[r$term == "n_pres" & r$model == "ft", ]
  expect_equal(s$diff, -0.02, tolerance = 0.3)                # relative: within 30% of -0.02
  expect_true(s$diff_lo < -0.02 && s$diff_hi > -0.02)
  expect_equal(r$mean[r$term == "n_pres" & r$model == "default"], 0.03, tolerance = 0.3)
  expect_named(attr(r, "centre"), "n_pres")
  expect_equal(unique(r$term), c("level", "n_pres"))
  ## two covariates, random forest as the reference, as the second M4 fit
  d$extent_km2 <- 10^(runif(length(npres), 3, 6))[match(d$species, names(npres))]
  r2 <- compare_models(d, reference = "ft", slopes = c("n_pres", "extent_km2"), nsim = 20)
  expect_setequal(unique(r2$term), c("level", "n_pres", "extent_km2"))
})
