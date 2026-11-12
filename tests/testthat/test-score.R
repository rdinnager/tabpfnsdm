test_that("ROC-AUC matches hand-computed cases", {
  expect_equal(score_sdm(c(0, 0, 1, 1), c(0.1, 0.2, 0.8, 0.9))$.estimate[1], 1)
  expect_equal(score_sdm(c(0, 0, 1, 1), c(0.9, 0.8, 0.2, 0.1))$.estimate[1], 0)
  ## one tie between a presence and an absence counts one half: (3 + 0.5) / 4
  expect_equal(score_sdm(c(0, 0, 1, 1), c(0.1, 0.5, 0.5, 0.9))$.estimate[1], 3.5 / 4)
})

test_that("PR-AUC matches a hand-computed case", {
  ## sorted: 0.9 (1), 0.8 (0), 0.7 (1). Points (recall, precision):
  ## (0, 1), (0.5, 1), (0.5, 0.5), (1, 2/3); trapezoids: 0.5 * 1 + 0 + 0.5 * (0.5 + 2/3) / 2
  pr <- score_sdm(c(1, 0, 1), c(0.9, 0.8, 0.7))$.estimate[2]
  expect_equal(pr, 0.5 + 0.5 * (0.5 + 2 / 3) / 2)
})

test_that("ROC-AUC and PR-AUC agree with yardstick, ties included", {
  skip_if_not_installed("yardstick")
  set.seed(4)
  for (i in 1:5) {
    y <- rbinom(300, 1, 0.2)
    p <- round(plogis(rnorm(300) + y), 1)   # rounding forces ties
    f <- factor(ifelse(y == 1, "yes", "no"), levels = c("no", "yes"))
    s <- score_sdm(y, p)$.estimate
    expect_equal(s[1], yardstick::roc_auc_vec(f, p, event_level = "second"))
    expect_equal(s[2], yardstick::pr_auc_vec(f, p, event_level = "second"))
  }
})

test_that("calibration slope recovers a known slope and matches modEvA", {
  set.seed(5)
  lp <- rnorm(5000)
  y <- rbinom(5000, 1, plogis(0.3 + 0.5 * lp))   # true slope on logit(p) is 0.5
  p <- plogis(lp)
  s <- score_sdm(y, p)
  expect_equal(s$.metric, c("roc_auc", "pr_auc", "calibration_slope"))
  expect_equal(s$.estimate[3], 0.5, tolerance = 0.1)
  ## a constant shift of the predictions' odds leaves the slope alone
  expect_equal(score_sdm(y, plogis(lp + 2))$.estimate[3], s$.estimate[3], tolerance = 1e-6)
  skip_if_not_installed("modEvA")
  m <- modEvA::MillerCalib(obs = y, pred = pmax(pmin(p, 1 - 1e-7), 1e-7), plot = FALSE)
  expect_equal(s$.estimate[3], unname(m$slope), tolerance = 1e-8)
})

test_that("factor truth, missing values and one-class input are handled", {
  f <- factor(c("no", "yes", "no", "yes"), levels = c("no", "yes"))
  expect_equal(score_sdm(f, c(0.1, 0.9, 0.2, 0.8))$.estimate[1], 1)
  expect_equal(score_sdm(c(0, 1, NA, 1), c(0.1, 0.9, 0.5, NA))$.estimate[1], 1)
  expect_true(all(is.na(score_sdm(c(1, 1, 1), c(0.1, 0.2, 0.3))$.estimate)))
  expect_error(score_sdm(c(0, 1), 0.5), "length")
})
