## The multi-species deep SDMs (DeepSDM, MaskSDM): data table, networks, loss, training loop, resume, collapse
## restart. Tiny networks on a simulated corpus, CPU, a few epochs. The checks against the revision's Python
## trainer are in notes/2026-11-13_deep_sdm_r_port_report.md (they need the private data).

skip_if_no_torch <- function() {
  skip_if_not_installed("torch")
  skip_if_not(torch::torch_is_installed(), "libtorch not installed")
}

sim <- simulate_sdm_corpus(n_species = 5, n_presence = 60, n_background = 300, n_sites = 150)
tiny_deep <- list(width = 16L, n_blocks = 1L)
tiny_mask <- list(d = 8L, n_blocks = 1L, h = 2L)

test_that("deep_sdm_data builds the multi-species table from corpora", {
  d <- deep_sdm_data(list(toyA = sim$species), validation = "toyA/sp5")
  expect_s3_class(d, "deep_sdm_data")
  expect_equal(nrow(d$species), 5)
  expect_equal(d$species$is_val, c(FALSE, FALSE, FALSE, FALSE, TRUE))
  ## one labelled pair per training row, every row's predictors recoverable from its cell
  expect_equal(nrow(d$train_lab), sum(vapply(sim$species, \(s) nrow(s$train), 1L)))
  s2 <- sim$species$sp2$train
  lab <- d$train_lab[d$train_lab[, "species"] == 2, ]
  expect_equal(unname(d$x_train[lab[, "cell"], ]), unname(as.matrix(s2[, d$predictors])))
  expect_equal(unname(lab[, "y"]), s2$occ)
  expect_false(anyDuplicated(d$x_train) > 0)              # cells are unique predictor vectors
  expect_equal(d$species$n_pos, rep(60L, 5))
  expect_equal(nrow(d$test_lab), 5 * 150)
  ## two corpora: offsets stack
  d2 <- deep_sdm_data(list(a = sim$species[1:2], b = sim$species[3:5]))
  expect_equal(d2$corpus$sp_off, c(0, 2))
  expect_equal(range(d2$train_lab[, "species"]), c(1, 5))
  expect_error(deep_sdm_data(list(a = sim$species), predictors = c("bio1", "nope")), "lacks predictors")
})

test_that("the block regime trains and tests on each species' chosen fold", {
  d <- deep_sdm_data(list(toyA = sim$species), regime = "block")
  s <- sim$species$sp1
  f <- block_cv_folds(s$train_xy, s$test_xy, s$train$occ, s$test$occ, species = "sp1")$chosen
  skip_if(is.null(f), "no fold for sp1")
  expect_equal(sum(d$train_lab[, "species"] == 1), length(f$train))
  expect_equal(sum(d$test_lab[, "species"] == 1), length(f$test))
  expect_equal(d$regime, "block")
})

test_that("read_deep_export reads the revision's binary layout", {
  d <- deep_sdm_data(list(toyA = sim$species[1:3]), validation = "toyA/sp3")
  root <- withr::local_tempdir()
  dir <- file.path(root, "asis", "toyA"); dir.create(dir, recursive = TRUE)
  wb <- function(v, f, size = 4, int = FALSE) {
    con <- file(file.path(dir, f), "wb"); on.exit(close(con))
    if (int) writeBin(as.integer(v), con, size = 4) else writeBin(as.double(v), con, size = 4)
  }
  wb(t(d$x_train), "X_train.f32"); wb(t(d$x_test), "X_test.f32")
  wb(t(cbind(d$train_lab[, 1:2] - 1L, d$train_lab[, 3])), "train_lab.i32", int = TRUE)
  wb(t(cbind(d$test_lab[, 1:2] - 1L, d$test_lab[, 3])), "test_lab.i32", int = TRUE)
  writeLines(d$predictors, file.path(dir, "feats.txt"))
  utils::write.csv(data.frame(idx = 0:2, d$species[c("species", "is_val", "n_pos", "n_neg", "n_test", "n_test_pos")]),
                   file.path(dir, "species.csv"), row.names = FALSE)
  e <- read_deep_export(root, "asis")
  expect_equal(e$regime, "survey")
  expect_equal(unname(e$train_lab), unname(d$train_lab))
  expect_equal(unname(e$test_lab), unname(d$test_lab))
  expect_equal(e$x_train, d$x_train, tolerance = 1e-6, ignore_attr = TRUE)   # float32 on disk
  expect_equal(e$species$is_val, d$species$is_val)
})

test_that("only labelled (cell, species) pairs receive gradient", {
  skip_if_no_torch()
  net <- tabpfnsdm:::.deep_build_net("deepsdm", 3L, 5L, tiny_deep)
  h <- torch::torch_randn(4, 16, requires_grad = TRUE)
  rows <- torch::torch_tensor(c(1L, 3L), dtype = torch::torch_long())
  sp <- torch::torch_tensor(c(2L, 4L), dtype = torch::torch_long())
  lg <- tabpfnsdm:::.deep_pair_logits(net, h, rows, sp)
  y <- torch::torch_tensor(c(1, 0)); w <- torch::torch_tensor(c(3, 1))
  (w * torch::nnf_binary_cross_entropy_with_logits(lg, y, reduction = "none"))$mean()$backward()
  g <- as.matrix(net$head$weight$grad)
  expect_true(all(g[c(1, 3, 5), ] == 0))                 # species without a labelled pair: no gradient
  expect_true(any(g[2, ] != 0) && any(g[4, ] != 0))
  expect_true(all(as.matrix(h$grad)[c(2, 4), ] == 0))    # rows without a labelled pair: no gradient
})

test_that("the networks have the paper's shapes, and MaskSDM's mask token stands in for hidden predictors", {
  skip_if_no_torch()
  torch::torch_manual_seed(1)
  ds <- tabpfnsdm:::.deep_build_net("deepsdm", 23L, 10L)
  n_ds <- sum(vapply(ds$parameters, \(p) p$numel(), 1))
  expect_equal(n_ds, 23 * 1024 + 1024 + 8 * (1024 * 2 + 1024 * 2048 + 2048 + 2048 * 1024 + 1024) + 2048 + 1024 * 10 + 10)
  ms <- tabpfnsdm:::.deep_build_net("masksdm", 5L, 3L, tiny_mask)
  ms$eval()
  x <- torch::torch_randn(4, 5)
  keep <- torch::torch_tensor(matrix(c(TRUE, FALSE, TRUE, TRUE, FALSE), 4, 5, byrow = TRUE))
  x2 <- x$clone(); x2[, 2] <- 99; x2[, 5] <- -7
  h1 <- ms$embed(x, keep); h2 <- ms$embed(x2, keep)
  expect_equal(as.matrix(h1), as.matrix(h2), tolerance = 1e-6)       # hidden values do not matter
  x3 <- x$clone(); x3[, 2] <- NaN; x3[, 5] <- NaN
  expect_equal(as.matrix(ms$embed(x3)), as.matrix(h1), tolerance = 1e-6)   # NaN = hidden
  expect_equal(dim(as.matrix(ms(x))), c(4, 3))
})

test_that("the plateau schedule follows PyTorch's ReduceLROnPlateau(mode = 'max', patience = 5)", {
  lr <- 1
  pl <- list(best = -Inf, bad = 0L)
  for (m in c(0.5, 0.6, rep(0.6, 6))) pl <- tabpfnsdm:::.deep_plateau_step(pl, m, \() lr, \(v) lr <<- v)
  expect_equal(lr, 0.5)                                  # 6th epoch without gain halves the rate
  expect_equal(pl$bad, 0L)
})

test_that("the selection metric is the macro ROC-AUC of score_sdm()", {
  sp <- rep(1:3, each = 20); y <- rep(c(0, 1), 30); p <- stats::runif(60)
  a <- tabpfnsdm:::.deep_macro_auc(sp, y, p)
  ref <- vapply(1:3, \(k) score_sdm(y[sp == k], p[sp == k])$.estimate[1], 1)
  expect_equal(a$auc, mean(ref))
  expect_equal(a$n, 3)
})

test_that("DeepSDM and MaskSDM train, predict and score on CPU", {
  skip_if_no_torch()
  d <- deep_sdm_data(list(toyA = sim$species), validation = "toyA/sp5")
  for (m in c("deepsdm", "masksdm")) {
    fit <- fit_deep_sdm(d, m, max_epochs = 3, batch_size = 64, warmup = 5,
                        arch = if (m == "deepsdm") tiny_deep else tiny_mask,
                        collapse_check = FALSE, threads = 2, verbose = FALSE)
    expect_s3_class(fit, "deep_sdm_fit")
    expect_length(fit$preds, nrow(d$test_lab))
    expect_true(all(fit$preds > 0 & fit$preds < 1))
    expect_equal(nrow(fit$history), 3)
    expect_true(all(is.finite(fit$history$train_loss)))
    expect_equal(fit$history$n_sel, rep(4L, 3))          # the validation species never selects
    expect_equal(predict_deep_sdm(fit, d), fit$preds, tolerance = 1e-6)
    s <- score_deep_sdm(d, fit)
    expect_setequal(unique(s$metric), c("roc_auc", "pr_auc", "calibration_slope"))
    expect_equal(nrow(s), 5 * 3)
    expect_equal(unique(s$model), m)
  }
})

test_that("a run resumed from its checkpoint ends exactly where an uninterrupted one does", {
  skip_if_no_torch()
  d <- deep_sdm_data(list(toyA = sim$species), validation = "toyA/sp5")
  args <- list(data = d, model = "masksdm", batch_size = 64, warmup = 5, arch = tiny_mask, collapse_check = FALSE,
               patience = 100, threads = 2, verbose = FALSE)
  a <- do.call(fit_deep_sdm, c(args, list(max_epochs = 3, run_dir = withr::local_tempdir())))
  rd <- withr::local_tempdir()
  do.call(fit_deep_sdm, c(args, list(max_epochs = 2, run_dir = rd)))
  unlink(file.path(rd, "done.rds"))                     # as if stopped after epoch 2 of 3
  b <- do.call(fit_deep_sdm, c(args, list(max_epochs = 3, run_dir = rd)))
  expect_equal(b$history$train_loss, a$history$train_loss)
  expect_equal(b$preds, a$preds)
  ## a finished run is returned as it is
  expect_identical(do.call(fit_deep_sdm, c(args, list(max_epochs = 3, run_dir = rd)))$preds, b$preds)
})

test_that("a collapsed fit restarts with a new torch seed and records the attempt", {
  skip_if_no_torch()
  d <- deep_sdm_data(list(toyA = sim$species), validation = "toyA/sp5")
  calls <- 0L
  real <- tabpfnsdm:::.deep_macro_auc
  local_mocked_bindings(.deep_macro_auc = function(...) {
    calls <<- calls + 1L
    r <- real(...)
    ## the first epoch of attempt 0 looks collapsed; later epochs pass (a toy fit can be weak at epoch 0)
    r$auc <- if (calls == 1L) 0.5 else max(r$auc, 0.6)
    r
  })
  fit <- fit_deep_sdm(d, "deepsdm", max_epochs = 2, batch_size = 64, arch = tiny_deep, threads = 2,
                      verbose = FALSE)
  expect_equal(fit$attempt, 1L)
  expect_equal(nrow(fit$history), 2)
})

test_that("the corpus project's deep targets build their tables and guard the slow fits", {
  an <- test_path("..", "..", "analysis", "R")
  skip_if_not(dir.exists(an), "analysis/ not available (installed package)")
  e <- new.env()
  for (f in c("config.R", "slow.R", "deep_sdm.R")) sys.source(file.path(an, f), envir = e)
  out <- withr::local_tempdir()
  bench <- file.path(out, "bench"); write_toy_benchmark(bench)
  corpora <- lapply(benchmark_corpora(bench), \(k) read_benchmark(bench, k))
  withr::local_envvar(TABPFNSDM_ALLOW_SLOW = "false")
  cfg <- list(paths = list(output = out), run = list(allow_slow = FALSE),
              deep_sdm = list(reduced = FALSE, seeds = 32639L))
  s <- e$deep_settings(cfg)
  expect_equal(s$device, "cuda")
  expect_equal(s$fit_args$max_epochs, 250L)
  ## in the corpus project: the species split's set-aside species (the ones every finetuned model is scored on)
  split <- data.frame(corpus = c("toyA", "toyA", "toyB", "toyB", "other"), species = c("sp1", "sp2", "sp3", "sp1", "sp9"),
                      role = c("finetune", "validation", "validation", "unscored", "validation"))
  vs <- e$deep_validation_species(cfg, corpora, split, roles = "validation")
  expect_equal(paste(vs$corpus, vs$species), c("toyA sp2", "toyB sp3"))
  v <- e$deep_validation_species(cfg, corpora)           # without a split: a seeded draw
  expect_equal(nrow(v), 2)                               # 15 % of 3 species, at least one, per corpus
  expect_error(e$deep_data_file(cfg, corpora, "survey", v), "slow step")
  cfg$deep_sdm$reduced <- TRUE                           # the reduced twin builds it
  f <- e$deep_data_file(cfg, corpora, "survey", v)
  d <- readRDS(f)
  expect_s3_class(d, "deep_sdm_data")
  expect_equal(nrow(d$corpus), 2)
  expect_equal(sum(d$species$is_val), 2)
  cfg$deep_sdm$reduced <- FALSE                          # a full fit without a finished run directory stops
  expect_error(e$deep_fit_scores(cfg, f, "deepsdm", 32639L), "slow step")
})
