
test_that("effort_slopes is label-free without survey labels", {
  set.seed(1)
  e <- rpois(80, 20)
  s <- data.frame(species = "a", model = rep(c("steep", "flat"), each = 80), effort = c(e, e))
  s$p <- plogis(c(rep(1, 80), rep(0.1, 80)) * log1p(s$effort) - 3 + rnorm(160, sd = 0.05))
  out <- effort_slopes(s)
  expect_equal(nrow(out), 2)
  expect_true(all(is.na(out$b_truth)) && all(is.na(out$rel)))
  expect_equal(out$b_effort[out$model == "steep"], 1, tolerance = 0.05)
  expect_lt(abs(out$b_effort[out$model == "flat"] - 0.1), 0.03)
  expect_lt(out$b_effort[out$model == "flat"], out$b_effort[out$model == "steep"])
  expect_equal(out$corpus, c("all", "all"))
})
