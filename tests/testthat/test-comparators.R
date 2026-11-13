sp <- simulate_sdm_corpus()$species$sp1

test_that("RF, MaxNet and GAM fit with the paper's settings and predict sensibly", {
  skip_if_not_installed("randomForest")
  skip_if_not_installed("maxnet")
  skip_if_not_installed("mgcv")
  fits <- fit_comparators(sp$train, models = c("rf", "maxnet", "gam"))
  expect_s3_class(fits, "sdm_comparators")
  rf <- fits$fits$rf
  expect_equal(rf$ntree, 1000)
  gam <- fits$fits$gam
  expect_equal(gam$method, "REML")
  expect_equal(unique(gam$prior.weights[gam$y == 0]), 60 / 300)
  expect_equal(unique(gam$prior.weights[gam$y == 1]), 1)
  p <- predict(fits, sp$test)
  expect_named(p, c("rf", "maxnet", "gam"))
  expect_true(all(p >= 0 & p <= 1))
  auc <- vapply(p, \(x) score_sdm(sp$test$occ, x)$.estimate[1], 1)
  expect_true(all(auc > 0.6))
})

test_that("RF reproduces run_RF_downsamp() exactly", {
  skip_if_not_installed("randomForest")
  d <- sp$train
  d$occ <- factor(ifelse(d$occ == 1, "yes", "no"), levels = c("no", "yes"))
  ref <- withr::with_preserve_seed({
    set.seed(32639)
    prNum <- sum(d$occ == "yes")
    m <- randomForest::randomForest(formula = occ ~ ., data = d, ntree = 1000,
                                    sampsize = c(no = prNum, yes = prNum), replace = TRUE)
    predict(m, sp$test[, -1], type = "prob")[, 2]
  })
  ours <- predict(fit_comparators(sp$train, models = "rf"), sp$test)$rf
  expect_equal(ours, unname(ref))
})

test_that("the GAM formula follows the paper's basis-size rule", {
  f <- sdm_gam_formula(sp$train)
  expect_match(deparse1(f), "s(bio1, k = 10)", fixed = TRUE)
  wide <- sp$train
  for (i in 6:13) wide[[paste0("bio", i)]] <- rnorm(nrow(wide))
  expect_match(deparse1(sdm_gam_formula(wide)), "s(bio1, k = 5)", fixed = TRUE)
  few <- data.frame(occ = c(0, 1, 0, 1), a = c(1, 2, 1, 2), g = factor(c("x", "y", "x", "y")))
  expect_equal(deparse1(sdm_gam_formula(few)), "occ ~ s(a, k = 3) + g")
})

test_that("a fixed GAM formula replaces the automatic one; Elith et al.'s region formulas", {
  skip_if_not_installed("mgcv")
  expect_equal(elith_gam_formula("nz"),
               paste("occ ~ s(deficit) + s(hillshade) + s(mas) + s(mat) + s(r2pet) + s(slope) + s(sseas) +",
                     "s(tseas) + s(vpd) + age"))
  expect_match(elith_gam_formula("NSW"), "s(topo) + soilfert + disturb + vegsys", fixed = TRUE)
  expect_false(grepl("toxicats", elith_gam_formula("NZ")))
  expect_error(elith_gam_formula("XX"), "Unknown")
  fit <- fit_comparators(sp$train, models = "gam", gam_formula = "occ ~ s(bio1) + bio2")
  expect_equal(deparse1(stats::formula(fit$fits$gam)), "occ ~ s(bio1) + bio2")
  ref <- withr::with_seed(32639L, {
    dd <- sp$train; dd$occ <- as.numeric(dd$occ == 1 | dd$occ == "yes")
    wt <- ifelse(dd$occ == 1, 1, sum(dd$occ == 1) / sum(dd$occ == 0))
    mgcv::gam(occ ~ s(bio1) + bio2, data = dd, family = binomial(), weights = wt, method = "REML")
  })
  expect_equal(predict(fit, sp$test)$gam, as.numeric(predict(ref, sp$test, type = "response")), tolerance = 1e-8)
})

test_that("rows with missing predictors are dropped in training and NA in prediction", {
  skip_if_not_installed("randomForest")
  d <- sp$train
  d$bio2[c(1, 100)] <- NA
  fits <- fit_comparators(d, models = "rf")
  expect_equal(fits$n_dropped_na, 2L)
  te <- sp$test
  te$bio4[3] <- NA
  p <- predict(fits, te)$rf
  expect_true(is.na(p[3]))
  expect_false(anyNA(p[-3]))
})

test_that("missing comparator packages give a clear error", {
  local_mocked_bindings(.need = function(pkg, what) stop("needs the '", pkg, "' package"))
  expect_error(fit_comparators(sp$train, models = "gam"), "needs the 'mgcv' package")
})

test_that("the MLP trains, selects a width and predicts", {
  skip_on_cran()
  skip_if_not_installed("rsample")
  skip_if_not_installed("torch")
  skip_if_not(torch::torch_is_installed(), "libtorch not installed")
  ## Fitting twice with the same seed gives the same network.
  f1 <- fit_comparators(sp$train, models = "mlp", mlp_widths = c(16L, 32L))
  f2 <- fit_comparators(sp$train, models = "mlp", mlp_widths = c(16L, 32L))
  m <- f1$fits$mlp
  expect_true(m$width %in% c(16L, 32L))
  expect_true(is.finite(m$val_auc))
  p <- predict(f1, sp$test)$mlp
  expect_equal(p, predict(f2, sp$test)$mlp)
  expect_true(all(p >= 0 & p <= 1))
  expect_gt(score_sdm(sp$test$occ, p)$.estimate[1], 0.6)
})
