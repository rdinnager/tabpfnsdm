## The paper's results, checked against what the code produces now.
##
## A fixed subset of the Elith et al. (2020) benchmark: 10 species of the two regions without factor predictors (AWT,
## SA). The benchmark is rebuilt from the disdat package (build_disdat_benchmark(), about a minute), and random forest,
## MaxNet, GAM and default TabPFN are fitted and scored on each species' presence-absence survey exactly as the
## `elith` project does (analysis/R/scoring.R). The scores are compared with the paper's per-species scores in
## fixtures/elith_reference.csv, copied from the revision's result files (data/v3_results/classical/disdat*.rds,
## 7 Sept 2026), which the v16 rerun on the cluster reproduced exactly for these models and regions (16 Nov 2026).
##
## Tolerances follow how deterministic each model is:
##   * GAM and MaxNet are deterministic: every score to 1e-6.
##   * Random forest is seeded, but its result can depend on the platform (on Windows one of these species, awt18,
##     moves by 0.016 in ROC-AUC): at least 8 of the 10 species exact, all within 0.025 on any metric.
##   * Default TabPFN ran on a GPU for the paper and runs on a CPU here; the floating-point differences move single
##     predictions. Measured on a Windows CPU: ROC-AUC within 0.0063, PR-AUC within 0.061, calibration slope within
##     0.035. Allowed: 0.015, 0.08 and 0.06 per species, and the mean ROC-AUC change over the 10 species within 0.005.
##
## Slow (a few minutes) and needs Python with tabpfn and the TabPFN-3 weights, so it runs only when asked:
## TABPFNSDM_RESULTS_CHECK=true for the classical models, and TABPFNSDM_TEST_PYTHON for default TabPFN. The
## tabpfn-tests workflow sets both.

elith_reference <- function() {
  read.csv(test_path("fixtures", "elith_reference.csv"), stringsAsFactors = FALSE)
}

elith_check_setup <- function() {
  skip_on_cran()
  skip_if_not(identical(Sys.getenv("TABPFNSDM_RESULTS_CHECK"), "true"), "TABPFNSDM_RESULTS_CHECK not set")
  for (p in c("disdat", "randomForest", "maxnet", "mgcv", "callr")) skip_if_not_installed(p)
  an <- test_path("..", "..", "analysis", "R")
  skip_if_not(dir.exists(an), "analysis/ not available (installed package)")
  e <- new.env()
  for (f in c("scoring.R", "elith.R")) sys.source(file.path(an, f), envir = e)
  e
}

## the built benchmark, shared by both tests in this file
elith_species <- local({
  cache <- NULL
  function(e) {
    if (is.null(cache)) {
      ref <- elith_reference()
      sp <- e$disdat_species(build_disdat_benchmark())
      cache <<- sp[unique(ref$species)]
    }
    cache
  }
})

compare_scores <- function(new, ref, model) {
  r <- ref[ref$model == model, ]
  n <- new[new$model == model & new$regime == "survey", c("species", "metric", "value")]
  m <- merge(r, n, by = c("species", "metric"), suffixes = c(".ref", ".new"), all.x = TRUE)
  m$diff <- m$value.new - m$value.ref
  m
}

report <- function(m) {
  bad <- m[order(-abs(m$diff)), ][seq_len(min(5, nrow(m))), c("species", "metric", "value.ref", "value.new", "diff")]
  paste(utils::capture.output(print(bad, row.names = FALSE, digits = 4)), collapse = "\n")
}

test_that("random forest, MaxNet and GAM reproduce the paper's Elith et al. survey scores", {
  e <- elith_check_setup()
  ref <- elith_reference()
  sp <- elith_species(e)
  expect_length(sp, 10L)
  new <- e$classical_species_list(sp, "disdat", c("rf", "maxnet", "gam"), regimes = "survey")

  for (model in c("maxnet", "gam")) {
    m <- compare_scores(new, ref, model)
    expect_false(anyNA(m$value.new), info = model)
    expect_true(all(abs(m$diff) <= 1e-6), info = paste0(model, ", largest differences:\n", report(m)))
  }

  m <- compare_scores(new, ref, "rf")
  expect_false(anyNA(m$value.new))
  exact <- tapply(abs(m$diff) <= 1e-6, m$species, all)
  expect_gte(sum(exact), 8L)
  expect_true(all(abs(m$diff) <= 0.025), info = paste0("rf, largest differences:\n", report(m)))
})

test_that("default TabPFN reproduces the paper's Elith et al. survey scores on CPU, within GPU-vs-CPU tolerance", {
  e <- elith_check_setup()
  py <- Sys.getenv("TABPFNSDM_TEST_PYTHON")
  skip_if(!nzchar(py) || !file.exists(py), "TABPFNSDM_TEST_PYTHON not set")
  skip_if_not(requireNamespace("tabpfnsdm", quietly = TRUE), "tabpfnsdm not installed (TabPFN runs in a fresh R process)")
  withr::local_envvar(RETICULATE_PYTHON = py)
  ref <- elith_reference()
  sp <- elith_species(e)
  new <- e$tabpfn_species_list(sp, "disdat", regimes = "survey", device = "cpu")

  m <- compare_scores(new, ref, "default")
  expect_false(anyNA(m$value.new))
  tol <- c(roc_auc = 0.015, pr_auc = 0.08, calibration_slope = 0.06)
  for (metric in names(tol)) {
    mm <- m[m$metric == metric, ]
    expect_true(all(abs(mm$diff) <= tol[[metric]]), info = paste0("default TabPFN, ", metric, ":\n", report(mm)))
  }
  roc <- m[m$metric == "roc_auc", ]
  expect_lte(abs(mean(roc$diff)), 0.005)
  message(sprintf("default TabPFN vs the paper (CPU vs GPU): ROC-AUC max |diff| %.4f, mean diff %+.4f",
                  max(abs(roc$diff)), mean(roc$diff)))
})
