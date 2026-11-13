d <- withr::local_tempdir()
write_toy_benchmark(d)

test_that("the toy release reads back and passes the data contract", {
  expect_equal(benchmark_corpora(d), c("toyA", "toyB"))
  sp <- read_benchmark(d, "toyA")
  expect_length(sp, 3L)
  s1 <- sp[[1]]
  expect_setequal(names(s1$train), c("occ", benchmark_predictors()))
  expect_equal(nrow(s1$train_xy), nrow(s1$train))
  expect_equal(nrow(s1$test_xy), nrow(s1$test))
  chk <- check_benchmark(sp)
  expect_true(attr(chk, "ok"))
  expect_setequal(unique(chk$check), c("columns_train", "columns_test", "labels", "complete_survey",
                                       "coordinates", "no_site_cells"))
  expect_length(benchmark_predictors(), 24L)
})

test_that("each contract violation is caught", {
  sp <- read_benchmark(d, "toyA")
  bad <- sp
  bad[[1]]$train$bio01 <- NULL                                   # a predictor missing
  bad[[2]]$train_xy[1, ] <- bad[[2]]$test_xy[1, c("lon", "lat")] # a training row at a survey site
  bad[[3]]$test_xy <- NULL                                       # no site coordinates
  bad[[3]]$test$bio02[1] <- NA                                   # a site with a missing predictor
  chk <- check_benchmark(bad)
  expect_false(attr(chk, "ok"))
  fails <- chk[!chk$ok, c("species", "check")]
  expect_true(any(fails$species == names(sp)[1] & fails$check == "columns_train"))
  expect_true(any(fails$species == names(sp)[2] & fails$check == "no_site_cells"))
  expect_true(any(fails$species == names(sp)[3] & fails$check == "coordinates"))
  expect_true(any(fails$species == names(sp)[3] & fails$check == "complete_survey"))
  expect_match(chk$detail[chk$species == names(sp)[1] & chk$check == "columns_train"], "missing: bio01")
})

test_that("a read corpus feeds the package's model functions directly", {
  sp <- read_benchmark(d, "toyB")[[1]]
  cv <- block_cv_folds(sp$train_xy, sp$test_xy, sp$train$occ, sp$test$occ, species = "x")
  expect_s3_class(cv, "sdm_block_cv")
  skip_if_not_installed("mgcv")
  f <- fit_comparators(sp$train, models = "gam")
  expect_length(predict(f, sp$test)$gam, nrow(sp$test))
})
