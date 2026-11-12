#' Finetune TabPFN on a set of species
#'
#' Adjusts the pretrained TabPFN weights so that its in-context predictions improve on
#' presence-background species distribution modelling, with the recipe of the paper's revision
#' runs. Each task is one species: the context is its presence-background table, the query
#' its survey sites, and the survey labels are the targets.
#'
#' The recipe, as run (defaults below):
#' * every parameter trained, none frozen; AdamW with weight decay 0.01;
#' * base learning rate `lr` (1e-6), scaled by the square root of `grad_accum` (8), so a peak
#'   of 2.83e-6; linear warm-up from 1/25 of the peak over the first 5% of optimizer steps,
#'   then cosine decay to 1/25,000 of the peak, over all `epochs` (40);
#' * cross-entropy over the query sites, mean-reduced per task, gradients accumulated over
#'   `grad_accum` tasks;
#' * each epoch, every task's context is augmented: predictor dropout, injected noise
#'   predictors (drawn for the query too, so they reach the model), prevalence resampling,
#'   jitter, spatial blanking of contiguous blocks (which needs `train_xy`), and row
#'   subsampling; then the
#'   context and the query are each balanced (all presences, as many absences) and capped at
#'   1,500 rows;
#' * sources are weighted to about `target_per_source` tasks per epoch by duplicating species
#'   (per-dataset models: 2,270); with `cap_sources = TRUE` a source with more species than the
#'   target gets that many slots, refilled each epoch from its whole pool (the all-datasets
#'   models: target 2,258 / number of sources);
#' * with `block_cv = TRUE`, each task's context and query are one block-CV fold
#'   ([block_cv_folds()]), drawn fresh for each species in each epoch;
#' * the final epoch's weights are saved; nothing is selected by validation.
#'
#' A full run needs a GPU (hours per model). For CPU smoke tests use a few `max_steps` and
#' small caps. The weights file records the base checkpoint it was trained from; load it with
#' `fit_tabpfn_sdm(..., weights = )`. For cluster runs, [write_sdm_tasks()] writes the same
#' tasks for the command-line interface (`python -m tabpfnsdm finetune`).
#'
#' Draws use numpy, so a run is not the paper's run draw for draw; the procedure is the same.
#'
#' @param species A named list of species. Each element is a list with `train` (a data frame
#'   of presence and background rows with an `occ` column, as in [fit_tabpfn_sdm()]), `test`
#'   (survey sites, same predictors, with `occ`), optionally `train_xy` and `test_xy`
#'   (longitude and latitude, row-aligned; needed for `block_cv` and spatial blanking) and
#'   optionally `source` (the dataset it belongs to; default `"all"`). Give `train_xy`
#'   (coordinates of every presence and background row) for every species: without it the
#'   spatial-blanking augmentation cannot run, and a warning says so.
#' @param output Path of the weights file to write (`.pt`).
#' @param checkpoint Base TabPFN checkpoint; never `"auto"`.
#' @param epochs,lr,grad_accum,warmup_pct,weight_decay Optimisation settings (see above).
#' @param max_context,max_query Row caps for the balanced context and query.
#' @param target_per_source Tasks per source per epoch.
#' @param cap_sources Cap large sources at `target_per_source` slots refilled each epoch.
#' @param block_cv Train each task on one block-CV fold.
#' @param augment Augment the context each epoch.
#' @param device `"auto"`, `"cuda"` or `"cpu"`.
#' @param seed Seed for the data draws.
#' @param model_seed Seed for torch and TabPFN. 32639, the paper's seed (the revision's runs
#'   used 12345 here; changed for the rerun, Russell 2026-11-12).
#' @param max_steps Stop after this many optimizer steps (for smoke tests); `NULL` runs all epochs.
#' @return The path to the weights file, invisibly, with the per-epoch history (epoch, mean
#'   training loss, tasks, optimizer steps, learning rate, seconds) as attribute `history`.
#' @seealso [fit_tabpfn_sdm()], [write_sdm_tasks()]
#' @export
#' @examples
#' \dontrun{
#' corpus <- simulate_sdm_corpus()
#' w <- finetune_tabpfn_sdm(corpus$species, tempfile(fileext = ".pt"), epochs = 1,
#'                          max_steps = 2, max_context = 60, max_query = 60, device = "cpu")
#' attr(w, "history")
#' fit <- fit_tabpfn_sdm(corpus$species$sp1$train, weights = w)
#' }
finetune_tabpfn_sdm <- function(species, output, checkpoint = "v3_default", epochs = 40L,
                                lr = 1e-6, grad_accum = 8L, warmup_pct = 0.05, weight_decay = 0.01,
                                max_context = 1500L, max_query = 1500L, target_per_source = 2270L,
                                cap_sources = FALSE, block_cv = FALSE, augment = TRUE,
                                device = "auto", seed = 32639L, model_seed = 32639L,
                                max_steps = NULL) {
  checkpoint <- .check_checkpoint(checkpoint)
  device <- match.arg(device, c("auto", "cuda", "cpu"))
  if (!is.character(output) || length(output) != 1L) stop("`output` must be one file path.", call. = FALSE)
  tasks <- .sdm_tasks(species, need_xy = block_cv)
  no_xy <- vapply(tasks, \(t) is.null(t$train_xy), logical(1))
  if (isTRUE(augment) && any(no_xy)) {
    warning(sprintf("%d of %d species have no `train_xy`; spatial blanking cannot run on them.",
                    sum(no_xy), length(no_xy)), call. = FALSE)
  }
  cfg <- list(checkpoint = checkpoint, epochs = as.integer(epochs), lr = as.numeric(lr),
              grad_accum = as.integer(grad_accum), warmup_pct = as.numeric(warmup_pct),
              weight_decay = as.numeric(weight_decay), max_context = as.integer(max_context),
              max_query = as.integer(max_query), target_per_source = as.integer(target_per_source),
              cap_sources = isTRUE(cap_sources), block_cv = isTRUE(block_cv), augment = isTRUE(augment),
              device = device, seed = as.integer(seed), model_seed = as.integer(model_seed),
              max_steps = if (is.null(max_steps)) NULL else as.integer(max_steps))
  hist <- .finetune_bridge(tasks, normalizePath(output, winslash = "/", mustWork = FALSE), cfg)
  out <- normalizePath(output, winslash = "/", mustWork = FALSE)
  attr(out, "history") <- hist
  invisible(out)
}

#' Write species as task files for the command-line interface
#'
#' Writes one `.npz` file per species (predictor matrices, labels, feature names, source and
#' species, and the coordinates `train_xy` / `test_xy`) for `python -m tabpfnsdm finetune` and
#' `python -m tabpfnsdm score`, e.g. on a cluster where R is not wanted in the job. Factors
#' are written as 0-based codes of their training levels.
#'
#' @inheritParams finetune_tabpfn_sdm
#' @param dir Directory to write into (created if needed).
#' @return The paths written, invisibly.
#' @export
write_sdm_tasks <- function(species, dir) {
  tasks <- .sdm_tasks(species, need_xy = FALSE)
  no_xy <- vapply(tasks, \(t) is.null(t$train_xy), logical(1))
  if (any(no_xy)) {
    warning(sprintf("%d of %d species have no `train_xy`; finetuning cannot blank spatial blocks for them.",
                    sum(no_xy), length(no_xy)), call. = FALSE)
  }
  py <- .tabpfn_py()
  paths <- vapply(tasks, function(t) {
    py_task <- do.call(py$make_task, .py_task_args(t))
    as.character(py$save_task(py_task, normalizePath(dir, winslash = "/", mustWork = FALSE)))
  }, character(1))
  invisible(paths)
}

## ---- internals ---------------------------------------------------------------------------

#' Species list -> plain R task lists (numeric matrices, 0/1 labels, coordinates)
#' @noRd
.sdm_tasks <- function(species, need_xy = FALSE) {
  if (!is.list(species) || !length(species)) stop("`species` must be a non-empty list.", call. = FALSE)
  ids <- names(species) %||% paste0("sp", seq_along(species))
  ids[!nzchar(ids)] <- paste0("sp", which(!nzchar(ids)))
  Map(function(sp, id) {
    if (is.null(sp$train) || is.null(sp$test)) stop("Species ", id, " needs `train` and `test`.", call. = FALSE)
    tab <- .pb_table(sp$train)
    levels <- lapply(tab$x[vapply(tab$x, is.factor, logical(1))], levels)
    te <- .drop_geometry(sp$test)
    if (!"occ" %in% names(te)) stop("Species ", id, ": `test` needs an `occ` column.", call. = FALSE)
    Xte <- .tabpfn_matrix(.align_newdata(te, names(tab$x), levels), levels)
    yte <- .as_occ01(te$occ)
    xy <- function(z, n, what) {
      if (is.null(z)) {
        if (need_xy) stop("Species ", id, ": block_cv needs `", what, "`.", call. = FALSE)
        return(NULL)
      }
      z <- as.matrix(.lonlat(z))
      if (nrow(z) != n) stop("Species ", id, ": `", what, "` has ", nrow(z), " rows, not ", n, ".", call. = FALSE)
      z
    }
    list(source = as.character(sp$source %||% "all"), species = id,
         X_train = .tabpfn_matrix(tab$x, levels), y_train = tab$y, X_test = Xte, y_test = yte,
         features = names(tab$x), train_xy = xy(sp$train_xy, nrow(tab$x), "train_xy"),
         test_xy = xy(sp$test_xy, nrow(Xte), "test_xy"))
  }, species, ids)
}

.py_task_args <- function(t) {
  list(source = t$source, species = t$species, X_train = t$X_train, y_train = as.integer(t$y_train),
       X_test = t$X_test, y_test = as.integer(t$y_test), features = as.list(t$features),
       train_xy = t$train_xy, test_xy = t$test_xy)
}

#' The one place finetuning hands data to Python (mocked in the package's tests)
#' @noRd
.finetune_bridge <- function(tasks, output, cfg) {
  py <- .tabpfn_py()
  ft <- reticulate::import("tabpfnsdm.finetuning")   # a submodule of the package .tabpfn_py() loaded
  ## unname(): a named R list becomes a Python dict, and finetune() would iterate its keys
  py_tasks <- unname(lapply(tasks, \(t) do.call(py$make_task, .py_task_args(t))))
  conf <- do.call(ft$FinetuneConfig, cfg)
  hist <- ft$finetune(py_tasks, output, conf)
  do.call(rbind, lapply(hist, \(h) as.data.frame(h)))
}
