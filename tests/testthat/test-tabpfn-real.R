## The real network, on CPU, end to end. Skipped unless TABPFNSDM_TEST_PYTHON names a Python
## with tabpfn and the TabPFN-3 weights in its cache, and the source tree (with python/) is
## available. It runs in a separate R process: Python's PyTorch and the R torch package used
## by the MLP comparator cannot share one process on Windows.

test_that("default TabPFN runs on CPU through the direct and the parsnip interfaces", {
  skip_on_cran()
  skip_if_not_installed("callr")
  skip_if_not_installed("pkgload")
  py <- Sys.getenv("TABPFNSDM_TEST_PYTHON")
  skip_if(!nzchar(py) || !file.exists(py), "TABPFNSDM_TEST_PYTHON not set")
  root <- normalizePath(test_path("..", ".."), winslash = "/", mustWork = FALSE)
  skip_if(!file.exists(file.path(root, "python", "tabpfnsdm", "__init__.py")), "source tree not available")

  res <- callr::r(function(root, py) {
    Sys.setenv(RETICULATE_PYTHON = py)
    pkgload::load_all(root, quiet = TRUE, export_all = FALSE)
    sp <- simulate_sdm_corpus()$species$sp1
    t0 <- Sys.time()
    fit <- fit_tabpfn_sdm(sp$train, device = "cpu")
    p <- predict(fit, sp$test)
    secs <- as.numeric(difftime(Sys.time(), t0, units = "secs"))
    ## the cached classifier, used in pieces, gives the same numbers as one call
    t1 <- Sys.time()
    p_pieces <- c(predict(fit, sp$test[1:70, ]), predict(fit, sp$test[71:200, ]))
    secs_cached <- as.numeric(difftime(Sys.time(), t1, units = "secs"))
    tr <- sp$train
    tr$occ <- factor(ifelse(tr$occ == 1, "present", "absent"))
    spec <- parsnip::set_engine(tabpfn_sdm(), "tabpfnsdm", device = "cpu")
    pf <- parsnip::fit(spec, occ ~ ., data = tr)
    pp <- predict(pf, sp$test, type = "prob")
    p_unb <- predict(fit_tabpfn_sdm(sp$train, device = "cpu", balanced = FALSE), sp$test)
    list(p_unb = p_unb, score_unb = score_sdm(sp$test$occ, p_unb), p = p, pp = pp$.pred_present, p_pieces = p_pieces, secs = secs, secs_cached = secs_cached,
         score = score_sdm(sp$test$occ, p))
  }, args = list(root = root, py = py), timeout = 1800)

  expect_length(res$p, 200L)
  expect_true(all(res$p >= 0 & res$p <= 1))
  expect_gt(res$score$.estimate[1], 0.6)
  expect_equal(res$pp, res$p, tolerance = 1e-6)
  expect_equal(res$p_pieces, res$p, tolerance = 1e-6)
  expect_length(res$p_unb, 200L)
  expect_gt(res$score_unb$.estimate[1], 0.6)
  expect_gt(max(abs(res$p_unb - res$p)), 1e-3)                # a different model, not the balanced one
  message(sprintf("real TabPFN on CPU: %.0f s first call, %.0f s for two cached calls; ROC-AUC %.3f, PR-AUC %.3f, calibration slope %.2f",
                  res$secs, res$secs_cached, res$score$.estimate[1], res$score$.estimate[2], res$score$.estimate[3]))
})
