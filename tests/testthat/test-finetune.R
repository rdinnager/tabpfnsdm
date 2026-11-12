corpus <- simulate_sdm_corpus()

test_that("species become tasks with aligned predictors, labels and coordinates", {
  got <- NULL
  local_mocked_bindings(.finetune_bridge = function(tasks, output, cfg) {
    got <<- list(tasks = tasks, output = output, cfg = cfg)
    data.frame(epoch = 1L, train_loss = 0.5)
  })
  sp <- corpus$species
  sp$sp2$source <- "other"
  w <- finetune_tabpfn_sdm(sp, file.path(tempdir(), "w.pt"), block_cv = TRUE)
  expect_equal(attr(w, "history")$epoch, 1L)
  t1 <- got$tasks$sp1
  expect_equal(t1$source, "all")
  expect_equal(got$tasks$sp2$source, "other")
  expect_equal(dim(t1$X_train), c(nrow(sp$sp1$train), 5L))
  expect_equal(t1$y_train, as.integer(sp$sp1$train$occ))
  expect_equal(t1$y_test, as.integer(sp$sp1$test$occ))
  expect_equal(t1$features, paste0("bio", 1:5))
  expect_equal(unname(t1$train_xy[, 1]), sp$sp1$train_xy$lon)
  ## the recipe's defaults, as run in the revision
  cfg <- got$cfg
  expect_equal(cfg[c("checkpoint", "epochs", "lr", "grad_accum", "warmup_pct", "weight_decay",
                     "max_context", "max_query", "target_per_source", "cap_sources", "augment")],
               list(checkpoint = "v3_default", epochs = 40L, lr = 1e-6, grad_accum = 8L, warmup_pct = 0.05,
                    weight_decay = 0.01, max_context = 1500L, max_query = 1500L,
                    target_per_source = 2270L, cap_sources = FALSE, augment = TRUE))
  expect_true(cfg$block_cv)
})

test_that("bad input is refused before any Python", {
  local_mocked_bindings(.finetune_bridge = function(...) stop("should not be reached"))
  expect_error(finetune_tabpfn_sdm(corpus$species, "w.pt", checkpoint = "auto"), "not allowed")
  expect_error(finetune_tabpfn_sdm(list(a = list(train = corpus$species$sp1$train)), "w.pt"), "needs `train` and `test`")
  nocoords <- lapply(corpus$species, \(s) s[c("train", "test")])
  expect_error(finetune_tabpfn_sdm(nocoords, "w.pt", block_cv = TRUE), "block_cv needs")
  expect_error(fit_tabpfn_sdm(corpus$species$sp1$train, weights = "no/such/file.pt"), "existing finetuned")
})

test_that("missing coordinates are flagged, since blanking needs them", {
  local_mocked_bindings(.finetune_bridge = function(...) data.frame(epoch = 1L))
  nocoords <- lapply(corpus$species, \(s) s[c("train", "test")])
  expect_warning(finetune_tabpfn_sdm(nocoords, "w.pt"), "3 of 3 species have no `train_xy`")
  expect_no_warning(finetune_tabpfn_sdm(corpus$species, "w.pt"))
  expect_equal(formals(finetune_tabpfn_sdm)$model_seed, 32639L)
})

## Each augmentation acting on real tasks built from simulate_sdm_corpus(), through the same
## R-to-Python task conversion finetuning uses. Needs Python with numpy (not TabPFN); run in a
## separate process like the other Python tests.
test_that("noise predictors reach context and query, and blanking removes spatial blocks", {
  skip_on_cran()
  skip_if_not_installed("callr")
  skip_if_not_installed("pkgload")
  py <- Sys.getenv("TABPFNSDM_TEST_PYTHON")
  skip_if(!nzchar(py) || !file.exists(py), "TABPFNSDM_TEST_PYTHON not set")
  root <- normalizePath(test_path("..", ".."), winslash = "/", mustWork = FALSE)
  skip_if(!file.exists(file.path(root, "python", "tabpfnsdm", "tasks.py")), "source tree not available")
  res <- callr::r(function(root, py) {
    Sys.setenv(RETICULATE_PYTHON = py)
    pkgload::load_all(root, quiet = TRUE)
    sp <- simulate_sdm_corpus()$species
    tk <- .sdm_tasks(sp)
    pyt <- .tabpfn_py()
    T <- reticulate::import("tabpfnsdm.tasks")
    np <- reticulate::import("numpy", convert = FALSE)
    task <- do.call(pyt$make_task, .py_task_args(tk$sp1))
    only <- list(p_var_drop = 0, p_noise_var = 0, p_prevalence = 0, p_jitter = 0, p_blank = 0, p_subsample = 0)
    d <- T$build_task_dataset(task, np$random$default_rng(4L), augment = TRUE,
                              augment_args = modifyList(only, list(p_noise_var = 1)))
    info <- reticulate::py_dict(list(), list())
    bl <- T$augment_context(task$X_train, task$y_train, task$features, np$random$default_rng(2L),
                            xy = task$train_xy, info = info, p_var_drop = 0, p_noise_var = 0,
                            p_prevalence = 0, p_jitter = 0, p_blank = 1, p_subsample = 0)
    b <- reticulate::py_to_r(info)$blank
    xy <- tk$sp1$train_xy
    ## block labels as Python writes them: f"{a} {b}" of floats, e.g. "3.0 45.0"
    blk <- sprintf("%.1f %.1f", floor(xy[, 1] / b$block_size), floor(xy[, 2] / b$block_size))
    list(features = unlist(d$features), ctx = dim(d$X_train), qry = dim(d$X_test),
         noise_sd_q = apply(d$X_test[, grepl("^noise", unlist(d$features)), drop = FALSE], 2, sd),
         rows_in = b$rows_in, rows_out = b$rows_out, n_out = nrow(bl[[1]]),
         removed_by_block = sum(blk %in% unlist(b$dropped)))
  }, args = list(root = root, py = py), timeout = 600)
  noise <- grepl("^noise", res$features)
  expect_true(any(noise))
  expect_equal(res$ctx[2], length(res$features))
  expect_equal(res$qry[2], length(res$features))           # the noise columns are in the query too
  expect_true(all(res$noise_sd_q > 0.5))
  expect_lt(res$rows_out, res$rows_in)                      # blanking ran on a real task
  expect_equal(res$n_out, res$rows_out)
  expect_equal(res$removed_by_block, res$rows_in - res$rows_out)   # exactly the dropped blocks' rows
})

test_that("finetuned weights reach the TabPFN bridge", {
  local_mocked_bindings(.tabpfn_predict_proba = fake_tabpfn)
  w <- tempfile(fileext = ".pt")
  writeLines("x", w)
  fit <- fit_tabpfn_sdm(corpus$species$sp1$train, weights = w)
  expect_output(print(fit), "Finetuned TabPFN")
  predict(fit, corpus$species$sp1$test)
  expect_equal(fake_calls$last$checkpoint, "v3_default")
})

## Real finetuning on CPU: two optimizer steps on tiny caps, then save -> load -> predict. Runs
## in a separate R process (Python torch and R torch cannot share one on Windows), and only
## when TABPFNSDM_TEST_PYTHON names a Python with tabpfn and the cached TabPFN-3 weights.
test_that("finetuning runs on CPU and its weights load and predict", {
  skip_on_cran()
  skip_if_not_installed("callr")
  skip_if_not_installed("pkgload")
  py <- Sys.getenv("TABPFNSDM_TEST_PYTHON")
  skip_if(!nzchar(py) || !file.exists(py), "TABPFNSDM_TEST_PYTHON not set")
  root <- normalizePath(test_path("..", ".."), winslash = "/", mustWork = FALSE)
  skip_if(!file.exists(file.path(root, "python", "tabpfnsdm", "finetuning.py")), "source tree not available")
  res <- callr::r(function(root, py) {
    Sys.setenv(RETICULATE_PYTHON = py)
    pkgload::load_all(root, quiet = TRUE, export_all = FALSE)
    sp <- simulate_sdm_corpus()$species
    w <- file.path(tempdir(), "ft_smoke.pt")
    t0 <- Sys.time()
    w <- finetune_tabpfn_sdm(sp[1:2], w, epochs = 1L, max_steps = 2L, grad_accum = 1L, lr = 1e-4,
                             max_context = 60L, max_query = 60L, target_per_source = 2L, device = "cpu")
    secs <- as.numeric(difftime(Sys.time(), t0, units = "secs"))
    p_def <- predict(fit_tabpfn_sdm(sp$sp3$train, device = "cpu"), sp$sp3$test)
    f1 <- fit_tabpfn_sdm(sp$sp3$train, device = "cpu", weights = w)
    p_ft <- predict(f1, sp$sp3$test)
    p_ft2 <- predict(fit_tabpfn_sdm(sp$sp3$train, device = "cpu", weights = w), sp$sp3$test)
    bad <- tryCatch({ predict(fit_tabpfn_sdm(sp$sp3$train, device = "cpu", weights = w,
                                             checkpoint = "v3_binary"), sp$sp3$test); "accepted" },
                    error = function(e) conditionMessage(e))
    list(hist = attr(w, "history"), secs = secs, p_def = p_def, p_ft = p_ft, p_ft2 = p_ft2, bad = bad)
  }, args = list(root = root, py = py), timeout = 1800)
  expect_equal(res$hist$steps[nrow(res$hist)], 2)
  expect_true(all(is.finite(res$hist$train_loss)))
  expect_length(res$p_ft, 200L)
  expect_equal(res$p_ft, res$p_ft2)                       # a reload predicts the same
  expect_gt(max(abs(res$p_ft - res$p_def)), 1e-6)         # and differs from the base model
  expect_match(res$bad, "finetuned from")
  message(sprintf("CPU finetune smoke: 2 steps in %.0f s; mean |finetuned - default| = %.4f",
                  res$secs, mean(abs(res$p_ft - res$p_def))))
})
