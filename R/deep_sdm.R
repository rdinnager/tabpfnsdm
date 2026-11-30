#' Fit a multi-species deep SDM (DeepSDM or MaskSDM)
#'
#' The paper's two deep-learning comparators (M3), each one network trained jointly on every
#' species of every corpus, with one output logit per species. The training is the revision's
#' Python trainer (the package's Python module `tabpfnsdm.deep_sdm`), run in a separate Python
#' process; this function writes the training table for it ([write_deep_export()]), runs it,
#' and reads the predictions back. The trainer runs outside the R process because, inside an R
#' process that links the system OpenBLAS (Ubuntu's R, for example), PyTorch's batched matrix
#' products segfault.
#'
#' **Models.**
#' * `"deepsdm"`: SAGE's optimised DeepSDM, a ResNet of width 1024 with 8 blocks (inner width
#'   x2, dropout 0.1 / 0), batch-norm pre-normalisation, no location input. AdamW (learning
#'   rate 1e-4, weight decay 1e-4), batch 512 cells. A missing predictor counts as its mean.
#' * `"masksdm"`: an FT-Transformer with periodic embeddings (48 frequencies, sigma 0.01),
#'   7 blocks, width 192, 8 heads, dropout 0.1, mean-pooled, plus a learned mask token that
#'   replaces any missing or deliberately hidden predictor. In training each batch draws
#'   p ~ U(0, 1) and keeps each predictor with probability p (MaskSDM's schedule). AdamW
#'   (1e-3, weight decay 0.01) with a 1,000-step linear warm-up, batch 256 cells.
#'
#' **Loss** (both): masked multi-label binary cross-entropy. A (species, cell) pair contributes
#' only if it is one of that species' training rows (its presences and target-group
#' background; under block CV only its fold's training rows). Presences are weighted
#' n_neg / n_pos of their species, background 1. One global mean and standard deviation per
#' predictor over all training cells.
#'
#' **Model selection:** after every epoch, the macro ROC-AUC over the test pairs of the
#' *non-validation* species; a plateau schedule (halve after 5 flat epochs) runs on it, and
#' training stops after `patience` epochs without a gain over `min_delta` (SAGE's rule); the
#' best epoch's weights are kept. A fit that collapses in its first epoch (embedding constant
#' across a batch, or selection ROC-AUC below 0.55) restarts with a new torch seed
#' (`seed + 100000 * attempt`), up to `max_attempts` times; the attempt is recorded.
#'
#' Runs in Python's PyTorch; do not call it in a process where R's `torch` package (used by
#' the MLP comparator) is loaded. On the full 15 corpora it is a GPU job (about 1 h per
#' DeepSDM and 2 h per MaskSDM fit on an RTX 4000 Ada). Fits are checkpointed every epoch and
#' resume.
#'
#' @param data A [deep_sdm_data()] object.
#' @param model `"deepsdm"` or `"masksdm"`.
#' @param seed Seed.
#' @param run_dir Directory for the export and the run. A finished run there is read back
#'   without training; an unfinished one resumes. Default: a temporary directory.
#' @param device `"cuda"` or `"cpu"`.
#' @param max_epochs,patience,min_delta Training length and early stopping.
#' @param batch_size,warmup Overrides of the recipe (`NULL`: the paper's values).
#' @param arch Network size overrides as a named list (tests only; e.g.
#'   `list(width = 32, n_blocks = 2)` or `list(d = 16, n_blocks = 1, h = 2)`).
#' @param max_steps_per_epoch Cap on steps per epoch (0 = none; smoke tests only).
#' @param max_attempts Collapse restarts allowed.
#' @param threads CPU threads for PyTorch (`NULL` leaves its default).
#' @return An object of class `deep_sdm_fit`: `preds` (probabilities for every row of
#'   `data$test_lab`, from the best epoch), `history` (one row per epoch), `best_epoch`,
#'   `best_sel_auroc`, `attempt`, `model`, `seed`, `regime`, `run_dir`.
#' @seealso [deep_sdm_data()], [score_deep_sdm()]
#' @export
fit_deep_sdm <- function(data, model = c("deepsdm", "masksdm"), seed = 32639L, run_dir = NULL,
                         device = "cuda", max_epochs = 250L, patience = 10L, min_delta = 0.01,
                         batch_size = NULL, warmup = NULL, arch = NULL, max_steps_per_epoch = 0L,
                         max_attempts = 5L, threads = NULL) {
  if (!inherits(data, "deep_sdm_data")) stop("`data` must come from deep_sdm_data().", call. = FALSE)
  model <- match.arg(model)
  seed <- as.integer(seed)
  T <- data$test_lab
  sel <- !data$species$is_val[T[, "species"]]
  both <- tapply(T[sel, "y"], T[sel, "species"], \(y) length(unique(y)) == 2)
  if (!any(both))
    stop("No non-validation species has test pairs with both classes: nothing to select epochs on.", call. = FALSE)
  regime <- .deep_regime_dir(data$regime)
  run_dir <- run_dir %||% tempfile(paste0(model, "_s", seed, "_"))
  dir.create(run_dir, recursive = TRUE, showWarnings = FALSE)
  export <- file.path(run_dir, "export")
  if (!dir.exists(file.path(export, regime))) write_deep_export(data, export)
  runs <- file.path(run_dir, "runs")
  args <- list(export = export, runs = runs, model = model, regime = regime, seed = seed,
               corpora = as.list(data$corpus$corpus), max_attempts = as.integer(max_attempts),
               device = device, max_epochs = as.integer(max_epochs), patience = as.integer(patience),
               min_delta = min_delta, batch_size = if (!is.null(batch_size)) as.integer(batch_size),
               warmup = if (!is.null(warmup)) as.integer(warmup), arch = if (length(arch)) as.list(arch),
               max_steps_per_epoch = as.integer(max_steps_per_epoch),
               threads = if (!is.null(threads)) as.integer(threads))
  run <- .deep_fit_subprocess(args, run_dir)
  .read_deep_run(run, data, model, seed, regime)
}

## Run tabpfnsdm.deep_sdm.fit() in its own Python process (the Python reticulate would use) and return the run
## directory it reports. The trainer's log goes to the R console as before.
.deep_fit_subprocess <- function(args, run_dir) {
  if (!requireNamespace("jsonlite", quietly = TRUE))
    stop("fit_deep_sdm() needs the R package 'jsonlite'.", call. = FALSE)
  py <- .deep_python()
  path <- tabpfnsdm_python_path()
  if (is.null(path)) stop("The package's Python module was not found (see tabpfnsdm_python_path()).", call. = FALSE)
  args <- Filter(Negate(is.null), args)
  args_file <- file.path(run_dir, "fit_args.json")
  out_file <- file.path(run_dir, "fit_result.txt")
  jsonlite::write_json(args, args_file, auto_unbox = TRUE, digits = NA)
  unlink(out_file)
  code <- paste0("import json, sys; sys.path.insert(0, ", deparse(path), "); ",
                 "from tabpfnsdm.deep_sdm import fit; a = json.load(open(", deparse(args_file), ")); ",
                 "a['corpora'] = list(a['corpora']) if isinstance(a.get('corpora'), list) else a.get('corpora'); ",
                 "r = fit(**a); open(", deparse(out_file), ", 'w').write(str(r))")
  status <- system2(py, c("-c", shQuote(code)), stdout = "", stderr = "")
  if (!identical(as.integer(status), 0L) || !file.exists(out_file))
    stop("The deep-SDM trainer failed (Python exit status ", status, "); its log is in ", run_dir, ".", call. = FALSE)
  readLines(out_file, warn = FALSE)[1]
}

## The Python executable for the trainer: RETICULATE_PYTHON, else the one reticulate is using or would use,
## checked for the modules the trainer needs.
.deep_python <- function() {
  py <- Sys.getenv("RETICULATE_PYTHON")
  if (!nzchar(py)) {
    py <- if (reticulate::py_available()) reticulate::py_config()$python else reticulate::py_discover_config()$python
  }
  if (is.null(py) || !nzchar(py) || !file.exists(py))
    stop("fit_deep_sdm() needs a Python with numpy, pandas and torch; set RETICULATE_PYTHON.", call. = FALSE)
  for (m in c("numpy", "pandas", "torch")) {
    ok <- system2(py, c("-c", shQuote(paste("import", m))), stdout = FALSE, stderr = FALSE)
    if (!identical(as.integer(ok), 0L))
      stop("fit_deep_sdm() needs the Python module '", m, "' in ", py, ".", call. = FALSE)
  }
  py
}

## The export / run directory name of a regime: "asis" for the survey test (the revision's name), else the regime.
.deep_regime_dir <- function(regime) if (identical(regime, "survey")) "asis" else regime

## A finished Python run directory -> deep_sdm_fit (predictions in data$test_lab order).
.read_deep_run <- function(run, data, model, seed, regime) {
  done <- .read_done_json(file.path(run, "done.json"))
  T <- data$test_lab
  sp_corpus <- data$species$corpus[T[, "species"]]
  preds <- numeric(nrow(T))
  for (k in data$corpus$corpus) {
    i <- which(sp_corpus == k)
    f <- file.path(run, paste0("preds_", k, ".f32"))
    p <- readBin(f, "double", n = file.size(f) / 4, size = 4, endian = "little")
    if (length(p) != length(i)) stop("Predictions for ", k, " do not match its test pairs.", call. = FALSE)
    preds[i] <- p
  }
  structure(list(preds = preds, history = utils::read.csv(file.path(run, "history.csv")),
                 best_epoch = as.integer(done$best_epoch), best_sel_auroc = as.numeric(done$best_sel_auroc),
                 attempt = as.integer(done$attempt), model = model, seed = seed,
                 regime = if (regime == "asis") "survey" else regime, run_dir = run),
            class = "deep_sdm_fit")
}

## the three numbers needed from the trainer's done.json, without a JSON dependency
.read_done_json <- function(path) {
  txt <- paste(readLines(path, warn = FALSE), collapse = " ")
  get <- function(k) sub(paste0('.*"', k, '":\\s*([^,}]+).*'), "\\1", txt)
  list(best_epoch = as.numeric(get("best_epoch")), best_sel_auroc = as.numeric(get("best_sel_auroc")),
       attempt = as.numeric(get("attempt")))
}

#' @export
print.deep_sdm_fit <- function(x, ...) {
  cat(sprintf("<deep_sdm_fit> %s, seed %d (attempt %d), regime %s: best epoch %d of %d, selection ROC-AUC %.4f\n",
              x$model, x$seed, x$attempt, x$regime, x$best_epoch, nrow(x$history), x$best_sel_auroc))
  cat(sprintf("  %d test pairs predicted; run %s\n", length(x$preds), x$run_dir))
  invisible(x)
}

#' Write the deep-SDM training table in the trainer's binary layout
#'
#' One directory per corpus under `dir/<regime>/` (`asis` for the survey regime, `block`),
#' holding `X_train.f32` and `X_test.f32` (float32, row-major), `train_lab.i32` and
#' `test_lab.i32` (int32 triplets species, cell or site, y; 0-based within the corpus),
#' `species.csv`, `feats.txt` and `dims.txt`: the layout of the revision's export
#' (`export_m3_deep.R`), which the Python trainer reads. Each corpus is written to a temporary
#' directory and renamed into place.
#'
#' @param data A [deep_sdm_data()] object.
#' @param dir Export root.
#' @return `dir`, invisibly.
#' @seealso [read_deep_export()]
#' @export
write_deep_export <- function(data, dir) {
  regime <- .deep_regime_dir(data$regime)
  root <- file.path(dir, regime)
  dir.create(root, recursive = TRUE, showWarnings = FALSE)
  wb <- function(v, path, int = FALSE) {
    con <- file(path, "wb"); on.exit(close(con))
    if (int) writeBin(as.integer(v), con, size = 4, endian = "little")
    else writeBin(as.double(v), con, size = 4, endian = "little")
  }
  for (j in seq_len(nrow(data$corpus))) {
    ci <- data$corpus[j, ]
    out <- file.path(root, ci$corpus)
    if (dir.exists(out)) stop("Export exists, refusing to overwrite: ", out, call. = FALSE)
    tmp <- paste0(out, ".tmp", Sys.getpid())
    dir.create(tmp)
    cells <- ci$cell_off + seq_len(ci$n_cells); sites <- ci$site_off + seq_len(ci$n_sites)
    spp <- ci$sp_off + seq_len(ci$n_species)
    L <- data$train_lab[data$train_lab[, "species"] %in% spp, , drop = FALSE]
    T <- data$test_lab[data$test_lab[, "species"] %in% spp, , drop = FALSE]
    wb(t(data$x_train[cells, , drop = FALSE]), file.path(tmp, "X_train.f32"))
    wb(t(data$x_test[sites, , drop = FALSE]), file.path(tmp, "X_test.f32"))
    ## triplets in the layout named by .deep_lab_cols (rows of the rbind, selected by name)
    wb(rbind(species = L[, "species"] - 1L - ci$sp_off, cell = L[, "cell"] - 1L - ci$cell_off,
             y = L[, "y"])[.deep_lab_cols$train, , drop = FALSE], file.path(tmp, "train_lab.i32"), TRUE)
    wb(rbind(species = T[, "species"] - 1L - ci$sp_off, site = T[, "site"] - 1L - ci$site_off,
             y = T[, "y"])[.deep_lab_cols$test, , drop = FALSE], file.path(tmp, "test_lab.i32"), TRUE)
    s <- data$species[spp, ]
    utils::write.csv(data.frame(idx = seq_along(spp) - 1L, species = s$species, is_val = ifelse(s$is_val, "TRUE", "FALSE"),
                                n_pos = s$n_pos, n_neg = s$n_neg, n_test = s$n_test, n_test_pos = s$n_test_pos),
                     file.path(tmp, "species.csv"), row.names = FALSE)
    writeLines(data$predictors, file.path(tmp, "feats.txt"))
    writeLines(c(sprintf("corpus=%s", ci$corpus), sprintf("regime=%s", regime), sprintf("n_species=%d", length(spp)),
                 sprintf("n_cells=%d", ci$n_cells), sprintf("n_sites=%d", ci$n_sites), sprintf("n_train_lab=%d", nrow(L)),
                 sprintf("n_test_lab=%d", nrow(T)), sprintf("n_feats=%d", length(data$predictors)),
                 sprintf("n_val=%d", sum(s$is_val))), file.path(tmp, "dims.txt"))
    if (any(file.size(list.files(tmp, full.names = TRUE)) == 0 & nrow(T) > 0)) stop("empty write in ", tmp, call. = FALSE)
    if (!file.rename(tmp, out)) stop("rename failed: ", tmp, call. = FALSE)
  }
  invisible(dir)
}

#' Score a deep SDM's predictions species by species
#'
#' [score_sdm()] on each species' test pairs (survey sites, or its block-CV fold's sites).
#'
#' @param data A [deep_sdm_data()] object.
#' @param fit A [fit_deep_sdm()] result, or a vector of probabilities aligned with
#'   `data$test_lab`.
#' @param model Model label for the output; default the fit's model.
#' @return A data frame: `corpus`, `species`, `regime`, `model`, `metric`, `value`, `n_sites`,
#'   `is_val`; one row per species with test pairs and statistic.
#' @export
score_deep_sdm <- function(data, fit, model = NULL) {
  p <- if (inherits(fit, "deep_sdm_fit")) fit$preds else as.numeric(fit)
  model <- model %||% if (inherits(fit, "deep_sdm_fit")) fit$model else "deep"
  T <- data$test_lab
  if (length(p) != nrow(T)) stop("Predictions do not match data$test_lab.", call. = FALSE)
  regime <- data$regime
  by_sp <- split(seq_len(nrow(T)), T[, "species"])
  out <- lapply(names(by_sp), function(k) {
    i <- by_sp[[k]]; s <- data$species[as.integer(k), ]
    sc <- score_sdm(T[i, "y"], p[i])
    data.frame(corpus = s$corpus, species = s$species, regime = regime, model = model,
               metric = sc$.metric, value = sc$.estimate, n_sites = length(i), is_val = s$is_val)
  })
  do.call(rbind, out)
}
