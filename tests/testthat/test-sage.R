## SAGE: the corpus builder, the benchmark draws and data, and the evaluator, on a small synthetic SAGE download.
## The full-size checks against the real data and the authors' Python are in the report
## (notes/2026-11-13_tabpfnsdm_sage_reptiles_report.md in the private project).

toy_sage <- local({
  dir <- NULL
  function() {
    if (is.null(dir)) { dir <<- file.path(tempdir(), "toy_sage"); write_toy_sage(dir) }
    dir
  }
})

test_that(".npy files round-trip", {
  f <- tempfile(fileext = ".npy")
  write_npy_int(c(5L, 0L, 123456L, 7L), f)
  expect_identical(as.integer(read_npy(f)), c(5L, 0L, 123456L, 7L))
  expect_equal(attr(read_npy(f), "npy_shape"), 4)
})

test_that("sage_auroc() is the tie-corrected Mann-Whitney AUROC over in-range plots", {
  y <- c(1, 0, 1, 0, -1, 1); p <- c(0.9, 0.2, 0.4, 0.4, 0.99, 0.1)
  ## pairs (pos, neg): (0.9,0.2)=1 (0.9,0.4)=1 (0.4,0.2)=1 (0.4,0.4)=0.5 (0.1,0.2)=0 (0.1,0.4)=0
  expect_equal(sage_auroc(y, p), 3.5 / 6)
  expect_true(is.na(sage_auroc(c(1, 1, -1), c(0.1, 0.2, 0.3))))
})

test_that("sage_auprg() matches SAGE's Python on hand cases", {
  ## values from src/metrics/precision_recall_gain.py::_compute_auprg_single (sage-sdm-benchmark ce4a70e)
  expect_equal(sage_auprg(c(1, 0, 1, 0, 1, 0), c(0.9, 0.8, 0.7, 0.4, 0.3, 0.1)), 0.2916666666666667, tolerance = 1e-12)
  expect_equal(sage_auprg(c(1, 0, 1, 1, 0, 0, 0, 1), c(0.9, 0.9, 0.5, 0.5, 0.5, 0.2, 0.1, 0.1)), 0.19444444444444448,
               tolerance = 1e-12)
  expect_equal(sage_auprg(c(1, 1, 0, 1, 0, 0, 0, 0, 0, 0), c(0.95, 0.6, 0.55, 0.5, 0.45, 0.4, 0.3, 0.2, 0.1, 0.05)),
               0.9617346938775511, tolerance = 1e-12)
  expect_equal(sage_auprg(c(1, 1, 0, 0), c(0.1, 0.2, 0.3, 0.4)), -0.5, tolerance = 1e-12)
  expect_true(is.na(sage_auprg(c(0, 0, -1), c(0.1, 0.2, 0.3))))
})

test_that("theil_sen() matches scipy.stats.theilslopes", {
  d <- utils::read.csv(test_path("fixtures", "theil_xy.csv"), header = FALSE)
  expect_equal(unname(theil_sen(d$V2, d$V1)), c(0.33413115068105353, 0.09961035607163052, 0.584960251992114),
               tolerance = 1e-12)
})

test_that("build_sage_corpus() builds species in the corpus form from a SAGE download", {
  skip_if_not_installed("rhdf5")
  dir <- toy_sage()
  sp <- build_sage_corpus(dir, n_species = 10, min_test = 30, progress = FALSE)
  expect_true(length(sp) >= 3)
  expect_false("Toyus species01" %in% names(sp))      # 15 training cells < min_pres
  s <- sp[[1]]
  expect_identical(names(s$train), c("occ", sage_predictors("corpus")))
  expect_identical(names(s$test), names(s$train))
  expect_identical(levels(s$train$occ), c("no", "yes"))
  expect_equal(nrow(s$train_xy), nrow(s$train)); expect_equal(nrow(s$test_xy), nrow(s$test))
  expect_false(any(grepl("hfp|lon|lat", names(s$train))))  # no human footprint, no coordinates
  ## the survey is the in-range test plots of the species, both classes
  st <- sage_benchmark_setup(dir)
  tv <- sage_test_targets(st, s$meta$species_id)[, 1]
  expect_equal(nrow(s$test), sum(tv >= 0)); expect_equal(sum(s$test$occ == "yes"), sum(tv == 1))
  ## background: 4 per presence, at least n_bg (capped by the pool)
  expect_true(all(vapply(sp, \(x) x$meta$n_bg >= min(4 * x$meta$n_pres, 200), logical(1))))
  ## same seed, same corpus
  expect_identical(build_sage_corpus(dir, n_species = 10, min_test = 30, progress = FALSE)[[1]]$train, s$train)
})

test_that("SAGE benchmark draws follow SAGE's rule", {
  skip_if_not_installed("rhdf5")
  st <- sage_benchmark_setup(toy_sage())
  ids <- st$species$species_id
  dr <- sage_benchmark_draws(st, ids, cap = 100L, draw = "r")
  for (d in dr) {
    sid <- d$species_id
    expect_true(all(d$pres %in% st$subsample))
    expect_lte(length(d$pres), 100)
    pool <- setdiff(.sage_bench_tgb(st, sid), d$pres); pool <- pool[pool %in% st$subsample]
    expect_true(all(d$bg %in% pool))
    ## as many background points as presences, or the whole pool when it is smaller
    expect_equal(length(d$bg), if (length(pool) >= length(d$pres)) length(d$pres) else length(pool))
    expect_setequal(d$perm, seq_len(length(d$pres) + length(d$bg)))
  }
  ## the 10,000 cutoff of SAGE's classical models
  d10 <- sage_benchmark_draws(st, ids[3], cap = 100L, draw = "r", bg_cutoff = "ten_k")[[1]]
  expect_gte(length(d10$bg), length(dr[[3]]$bg))
})

test_that("SAGE's own draws are reproduced through Python when available", {
  skip_if_not_installed("rhdf5")
  py <- Sys.getenv("TABPFNSDM_TEST_PYTHON")
  skip_if(!nzchar(py), "TABPFNSDM_TEST_PYTHON not set")
  Sys.setenv(RETICULATE_PYTHON = py)
  skip_if_not(reticulate::py_module_available("torch"))
  st <- sage_benchmark_setup(toy_sage())
  a <- sage_benchmark_draws(st, 0:5, cap = 100L, draw = "sage", job_size = 3L)
  b <- sage_benchmark_draws(st, 4, cap = 100L, draw = "sage", job_size = 3L)[[1]]
  expect_identical(a[[5]], b)          # the job's earlier capped species are replayed
  expect_true(all(lengths(lapply(a, `[[`, "pres")) <= 100))
  ## the R draw makes different, but equally sized, draws
  r <- sage_benchmark_draws(st, 0:5, cap = 100L, draw = "r", job_size = 3L)
  expect_identical(lengths(lapply(a, `[[`, "pres")), lengths(lapply(r, `[[`, "pres")))
  ## a species with ONE presence (SAGE has some): the vectors must reach Python as sequences, not scalars
  one <- reticulate::py_to_r(.sage_py()(.py_vec(7), .py_vec(c(7, 8, 9)), .py_vec(c(7, 8, 9)), 100L, 0L, 1L,
                                        reticulate::r_to_py(list()), FALSE))
  expect_identical(as.numeric(unlist(one$pres)), 7)
  expect_length(unlist(one$bg), 1L)
})

test_that("SAGE benchmark data are normalised as SAGE does and keep the in-range test plots", {
  skip_if_not_installed("rhdf5")
  st <- sage_benchmark_setup(toy_sage())
  X <- sage_benchmark_predictors(st)
  expect_identical(colnames(X$train), sage_predictors("benchmark"))
  expect_false(anyNA(X$train)); expect_false(anyNA(X$test))     # NaN -> mean -> 0
  d <- sage_benchmark_draws(st, 2L, cap = 100L, draw = "r")[[1]]
  dat <- sage_benchmark_data(st, d, X)
  expect_identical(names(dat$train), c("occ", sage_predictors("benchmark")))
  expect_equal(sum(dat$train$occ), length(d$pres))
  tv <- sage_test_targets(st, 2L)[, 1]
  expect_identical(dat$test_rows, which(tv >= 0))
  expect_identical(dat$test$occ, tv[tv >= 0])
})

test_that("sage_evaluate() scores matrices and lists the same way", {
  skip_if_not_installed("rhdf5")
  st <- sage_benchmark_setup(toy_sage())
  Tm <- sage_test_targets(st)
  P <- sage_read_predictions(file.path(st$dir, "toy_deepsdm_predictions.h5"))
  e <- sage_evaluate(P, Tm)
  expect_equal(e$auroc[2], sage_auroc(Tm[, 2], P[, 2]))
  el <- sage_evaluate(lapply(1:ncol(P), \(j) P[, j]), lapply(1:ncol(Tm), \(j) Tm[, j]))
  expect_equal(e$auprg, el$auprg)
  m <- sage_macro(e)
  expect_equal(m$auroc, 100 * mean(e$auroc[is.finite(e$auroc)]))
})

test_that("sage_paired() and sage_slopes() compare models by training records", {
  set.seed(3)
  n <- 60
  sc <- rbind(data.frame(species = 1:n, model = "a", metric = "auroc", value = runif(n, 0.7, 0.9)),
              data.frame(species = 1:n, model = "b", metric = "auroc", value = runif(n, 0.7, 0.9)))
  sc$n_records <- rep(round(10^runif(n, 1, 5)), 2)
  p <- sage_paired(sc, "a", "b")
  expect_identical(p$bin[1], "all"); expect_equal(p$n[1], n)
  expect_equal(sum(p$n[-1]), n)
  expect_equal(p$mean_diff[1], 100 * mean(sc$value[1:n] - sc$value[n + 1:n]))
  s <- sage_slopes(sc, c("a", "b"), list(c("a", "b")), theil = FALSE)
  expect_equal(s$ols_slope[3], s$ols_slope[1] - s$ols_slope[2], tolerance = 1e-10)
})
