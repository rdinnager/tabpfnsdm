## The multi-species deep SDMs (DeepSDM, MaskSDM): the joint training table, its export for the Python trainer,
## scoring, the corpus project's targets, and (when TABPFNSDM_TEST_PYTHON names a Python with torch) a real fit of
## tiny networks on CPU through reticulate. The trainer's own tests are python/tests/test_deep_sdm.py.

sim <- simulate_sdm_corpus(n_species = 5, n_presence = 60, n_background = 300, n_sites = 150)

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
  ## one corpus at a time through a reader: the same object, in the order of the names given
  cs <- list(a = sim$species[1:2], b = sim$species[3:5])
  read <- function(k) cs[[k]]
  expect_identical(deep_sdm_data(c("a", "b"), read = read), d2)
  expect_identical(deep_sdm_data(c("a", "b"), "block", validation = "b/sp4", read = read),
                   deep_sdm_data(cs, "block", validation = "b/sp4"))
  expect_equal(deep_sdm_data(c("b", "a"), read = read)$corpus$corpus, c("b", "a"))
  expect_error(deep_sdm_data(cs, read = read), "character vector")
  ## a validation species that matches no species is an error, not a silent selection species
  expect_error(deep_sdm_data(list(toyA = sim$species), validation = c("toyA/sp5", "toyA/nope")),
               "1 of 2 validation species")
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

test_that("write_deep_export writes the trainer's layout and read_deep_export reads it back", {
  d <- deep_sdm_data(list(a = sim$species[1:2], b = sim$species[3:5]), validation = c("a/sp2", "b/sp5"))
  root <- withr::local_tempdir()
  write_deep_export(d, root)
  expect_setequal(list.files(file.path(root, "asis")), c("a", "b"))
  expect_setequal(list.files(file.path(root, "asis", "a")),
                  c("X_train.f32", "X_test.f32", "train_lab.i32", "test_lab.i32", "species.csv", "feats.txt", "dims.txt"))
  e <- read_deep_export(root, "asis")
  expect_equal(e$regime, "survey")
  expect_equal(unname(e$train_lab), unname(d$train_lab))
  expect_equal(unname(e$test_lab), unname(d$test_lab))
  expect_equal(e$x_train, d$x_train, tolerance = 1e-6, ignore_attr = TRUE)   # float32 on disk
  expect_equal(e$species$is_val, d$species$is_val)
  expect_equal(e$corpus$cell_off, d$corpus$cell_off)
  expect_error(write_deep_export(d, root), "refusing to overwrite")
})

test_that("score_deep_sdm scores each species' test pairs", {
  d <- deep_sdm_data(list(toyA = sim$species), validation = "toyA/sp5")
  p <- stats::plogis(d$x_test[d$test_lab[, "site"], "bio1"] - 10)
  s <- score_deep_sdm(d, p, model = "toy")
  expect_equal(nrow(s), 5 * 3)
  expect_setequal(unique(s$metric), c("roc_auc", "pr_auc", "calibration_slope"))
  i <- d$test_lab[, "species"] == 3
  expect_equal(s$value[s$species == "sp3" & s$metric == "roc_auc"], score_sdm(d$test_lab[i, "y"], p[i])$.estimate[1])
  expect_error(score_deep_sdm(d, p[-1]), "do not match")
})

test_that("DeepSDM and MaskSDM train through the Python trainer, predict, score and resume", {
  skip_on_cran()
  skip_if_not_installed("callr")
  skip_if_not_installed("pkgload")
  py <- Sys.getenv("TABPFNSDM_TEST_PYTHON")
  skip_if(!nzchar(py) || !file.exists(py), "TABPFNSDM_TEST_PYTHON not set")
  root <- normalizePath(test_path("..", ".."), winslash = "/", mustWork = FALSE)
  skip_if(!file.exists(file.path(root, "python", "tabpfnsdm", "deep_sdm.py")), "source tree not available")
  log <- withr::local_tempfile(fileext = ".log")
  run <- function() callr::r(function(root, py) {
    Sys.setenv(RETICULATE_PYTHON = py, CUDA_VISIBLE_DEVICES = "")
    pkgload::load_all(root, quiet = TRUE, export_all = FALSE)
    sim <- simulate_sdm_corpus(n_species = 5, n_presence = 60, n_background = 300, n_sites = 150)
    d <- deep_sdm_data(list(a = sim$species[1:2], b = sim$species[3:5]), validation = "b/sp5")
    out <- list()
    for (m in c("deepsdm", "masksdm")) {
      rd <- tempfile(m)
      arch <- if (m == "deepsdm") list(width = 16L, n_blocks = 1L) else list(d = 8L, n_blocks = 1L, h = 2L)
      fit <- fit_deep_sdm(d, m, run_dir = rd, device = "cpu", max_epochs = 3L, batch_size = 64L, warmup = 5L,
                          arch = arch, threads = 2L)
      again <- fit_deep_sdm(d, m, run_dir = rd, device = "cpu", max_epochs = 3L, batch_size = 64L, warmup = 5L,
                            arch = arch, threads = 2L)                       # finished: read back, not retrained
      out[[m]] <- list(fit = fit, same = identical(again$preds, fit$preds), scores = score_deep_sdm(d, fit),
                       n_test = nrow(d$test_lab))
    }
    out
  }, args = list(root = root, py = py), stdout = log, stderr = "2>&1")
  ## if the child process dies (a crash in Python or torch), show what it printed
  res <- tryCatch(run(), error = function(e) {
    out <- if (file.exists(log)) readLines(log, warn = FALSE) else character()
    stop(conditionMessage(e), "
Last output of the R process:
", paste(utils::tail(out, 60), collapse = "
"),
         call. = FALSE)
  })
  for (m in names(res)) {
    r <- res[[m]]
    expect_s3_class(r$fit, "deep_sdm_fit")
    expect_length(r$fit$preds, r$n_test)
    expect_true(all(r$fit$preds > 0 & r$fit$preds < 1))
    expect_gte(nrow(r$fit$history), 1)
    expect_true(all(r$fit$history$n_sel == 4L))          # the validation species never selects
    expect_true(r$same)
    expect_equal(nrow(r$scores), 5 * 3)
  }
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
  ## from the corpus project's chunk files, one corpus at a time: the same table
  cdir <- file.path(out, "chunks"); dir.create(cdir)
  files <- c(file.path(cdir, "toyA_chunk0001.rds"), file.path(cdir, "toyA_chunk0002.rds"), file.path(cdir, "toyB_chunk0001.rds"))
  saveRDS(corpora[[1]][1:2], files[1]); saveRDS(corpora[[1]][-(1:2)], files[2]); saveRDS(corpora[[2]], files[3])
  expect_equal(e$deep_corpus_source(files)$names, c("toyA", "toyB"))
  expect_identical(e$deep_validation_species(cfg, files), v)
  cfg2 <- cfg; cfg2$paths$output <- file.path(out, "from_chunks")
  expect_identical(readRDS(e$deep_data_file(cfg2, files, "survey", v)), d)
  ## as targets hands them over: named by branch. The names must not reach the species (v16 run, 2026-11-18)
  named <- stats::setNames(files, paste0("chunk_files_", c("aa", "bb", "cc"), "_1"))
  expect_identical(e$deep_validation_species(cfg, named), v)
  expect_equal(names(e$deep_corpus_source(named)$read("toyA")), names(corpora[[1]]))
  cfg3 <- cfg; cfg3$paths$output <- file.path(out, "from_named")
  expect_identical(readRDS(e$deep_data_file(cfg3, named, "survey", v)), d)
  cfg3$paths$output <- file.path(out, "from_named_block")
  db <- readRDS(e$deep_data_file(cfg3, named, "block", v))
  expect_identical(db, deep_sdm_data(corpora, "block", validation = v))
  cfg$deep_sdm$reduced <- FALSE                          # a full fit without a finished run directory stops
  expect_error(e$deep_fit_scores(cfg, f, "deepsdm", 32639L), "slow step")
})
