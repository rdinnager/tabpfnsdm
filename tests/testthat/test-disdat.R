test_that("build_disdat_benchmark() builds one region from the raw disdat data", {
  skip_if_not_installed("disdat"); skip_if_not_installed("recipes"); skip_if_not_installed("sf")
  b <- build_disdat_benchmark("SA")
  expect_true(length(b$species) > 0)
  expect_true(all(startsWith(b$species, "sa")))
  s <- b$species[1]
  expect_identical(names(b$train[[s]]), c("occ", disdat_covariates()$SA))
  expect_identical(levels(b$train[[s]]$occ), c("no", "yes"))
  expect_equal(nrow(b$train_xy[[s]]), nrow(b$train[[s]]))
  expect_equal(nrow(b$test_xy[[s]]), nrow(b$test[[s]]))
  ## numeric predictors standardised on the training table
  expect_equal(unname(colMeans(b$train[[s]][, -1])), rep(0, 8), tolerance = 1e-8)
  ## SA is South America in Elith et al. (2020)
  expect_true(all(b$test_xy[[s]]$lon > -85 & b$test_xy[[s]]$lon < -30))
})

test_that("Swiss coordinates land in Switzerland", {
  skip_if_not_installed("disdat"); skip_if_not_installed("recipes"); skip_if_not_installed("sf")
  b <- build_disdat_benchmark("SWI")
  xy <- do.call(rbind, b$test_xy)
  expect_true(all(xy$lon > 5.5 & xy$lon < 11) && all(xy$lat > 45.5 & xy$lat < 48.1))
})
