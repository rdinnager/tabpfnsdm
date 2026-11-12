sp <- simulate_sdm_corpus()$species$sp1
as_sdm <- function(d) {
  d$present <- factor(ifelse(d$occ == 1, "present", "absent"))   # tidysdm's coding
  d$occ <- NULL
  d
}
train <- as_sdm(sp$train)
test <- as_sdm(sp$test)

test_that("the model is registered with parsnip", {
  expect_true("tabpfn_sdm" %in% parsnip::get_model_env()$models)
  spec <- tabpfn_sdm(n_estimators = 8)
  expect_s3_class(spec, c("tabpfn_sdm", "model_spec"))
  expect_equal(spec$engine, "tabpfnsdm")
  expect_error(tabpfn_sdm(mode = "regression"), "classification")
  spec2 <- update(spec, n_estimators = 4)
  expect_equal(rlang::eval_tidy(spec2$args$n_estimators), 4)
})

test_that("parsnip fit and predict give tidymodels-shaped output", {
  local_mocked_bindings(.tabpfn_predict_proba = fake_tabpfn)
  spec <- tabpfn_sdm(n_estimators = 4)
  fit <- parsnip::fit(spec, present ~ ., data = train)
  pr <- predict(fit, test, type = "prob")
  expect_named(pr, c(".pred_absent", ".pred_present"))
  expect_equal(nrow(pr), nrow(test))
  expect_equal(pr$.pred_absent + pr$.pred_present, rep(1, nrow(test)))
  cl <- predict(fit, test, type = "class")
  expect_equal(levels(cl$.pred_class), c("absent", "present"))
  expect_equal(cl$.pred_class == "present", pr$.pred_present >= 0.5)
  ## the same numbers as the direct interface, members included
  direct <- predict(fit_tabpfn_sdm(train, response = "present", n_estimators = 4), test)
  expect_equal(pr$.pred_present, direct)
})

test_that("engine arguments reach the fit, and the presence level is never guessed", {
  local_mocked_bindings(.tabpfn_predict_proba = fake_tabpfn)
  spec <- parsnip::set_engine(tabpfn_sdm(), "tabpfnsdm", checkpoint = "v3_binary", seed = 7L)
  fit <- parsnip::fit(spec, present ~ ., data = train)
  expect_equal(fit$fit$checkpoint, "v3_binary")
  expect_equal(fit$fit$seed, 7L)
  expect_equal(fit$fit$presence_level, "present")

  odd <- train
  odd$present <- factor(ifelse(odd$present == "present", "P", "B"))
  expect_error(parsnip::fit(tabpfn_sdm(), present ~ ., data = odd), "presence_level")
  spec_p <- parsnip::set_engine(tabpfn_sdm(), "tabpfnsdm", presence_level = "P")
  fit_p <- parsnip::fit(spec_p, present ~ ., data = odd)
  expect_named(predict(fit_p, test, type = "prob"), c(".pred_B", ".pred_P"))
})

test_that("it works inside a workflow with a recipe", {
  skip_if_not_installed("workflows")
  skip_if_not_installed("recipes")
  local_mocked_bindings(.tabpfn_predict_proba = fake_tabpfn)
  rec <- recipes::recipe(present ~ ., data = train)
  wf <- workflows::add_model(workflows::add_recipe(workflows::workflow(), rec), tabpfn_sdm(n_estimators = 2))
  wfit <- parsnip::fit(wf, data = train)
  pr <- predict(wfit, test, type = "prob")
  expect_equal(ncol(pr), 2L)
  expect_gt(score_sdm(test$present, pr$.pred_present)$.estimate[1], 0.6)
})

test_that("ENMTools 2.0 usage works: outcome `presence` as \"0\"/\"1\", .pred_1, terra::predict", {
  skip_if_not_installed("workflows")
  skip_if_not_installed("terra")
  local_mocked_bindings(.tabpfn_predict_proba = fake_tabpfn)
  ## as make_analysis.df() + enmtools.prep() build it: x, y, layers, presence factor c("0","1")
  d <- cbind(sp$train_xy, sp$train[, -1])
  names(d)[1:2] <- c("x", "y")
  d$presence <- as.factor(sp$train$occ)
  wf <- workflows::add_formula(workflows::workflow(), presence ~ bio1 + bio2 + bio3 + bio4 + bio5)
  wf <- workflows::add_model(wf, tabpfn_sdm())
  wfit <- parsnip::fit(wf, data = d)
  pr <- predict(wfit, new_data = sp$test, type = "prob")
  expect_named(pr, c(".pred_0", ".pred_1"))
  direct <- predict(fit_tabpfn_sdm(sp$train), sp$test)
  expect_equal(pr$.pred_1, direct)
  ## y handed over as a one-column data frame
  f2 <- tabpfn_sdm_fit_xy(sp$train[, -1], data.frame(presence = d$presence))
  expect_equal(f2$presence_level, "1")
  ## raster prediction the ENMTools way, block by block through terra
  r <- terra::rast(nrows = 10, ncols = 20, nlyrs = 5, xmin = 10, xmax = 14, ymin = 45, ymax = 48)
  names(r) <- paste0("bio", 1:5)
  terra::values(r) <- as.matrix(sp$test[, paste0("bio", 1:5)])
  suit <- terra::predict(r, wfit, type = "prob", na.rm = TRUE)$.pred_1
  expect_equal(as.numeric(terra::values(suit)), direct, tolerance = 1e-8)
})
