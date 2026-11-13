#' Fit default TabPFN to presence-background data
#'
#' Sets up TabPFN the way the paper runs it ("default TabPFN"): an ensemble of
#' `n_estimators` balanced subsamples. Every member sees all presences and an equal number of
#' background points drawn at random; the members' logits are averaged before the softmax,
#' and the output probabilities are rescaled by the class frequencies of the full training
#' table (TabPFN's `balance_probabilities`).
#'
#' TabPFN fits no parameters to a new dataset: the training rows are its context and are
#' passed through the network together with the rows to be predicted. So this function only
#' checks the data and draws the subsamples; the network runs in [predict()][predict.tabpfn_sdm_fit]. For tidymodels, use the
#' parsnip model [tabpfn_sdm()].
#' No Python is needed until then.
#'
#' @section What the ensemble does, exactly:
#' Member `i` (1, ..., `n_estimators`) uses the rows drawn by `set.seed(seed + i)`: a sample
#' of `n_background` background rows without replacement, appended to all presence rows, then
#' shuffled. These are the draws of `run_tabpfn_ss()` in the paper's code, reproduced exactly.
#' The rows go to TabPFN's `SUBSAMPLE_SAMPLES` inference option, one index set per member,
#' with `average_before_softmax = TRUE`, `balance_probabilities = TRUE`,
#' `ignore_pretraining_limits = TRUE`, `inference_precision = float32` and
#' `random_state = seed`. TabPFN's own defaults apply otherwise; in particular its
#' `softmax_temperature` of 0.9 divides the averaged logits before the softmax, and each
#' member also gets TabPFN's usual per-member preprocessing and feature shuffling.
#'
#' `balance_probabilities` divides each class probability by that class's share of the
#' training table passed to TabPFN (all presences and all background, not one member's
#' balanced subsample) and renormalises. For two classes this multiplies the odds of
#' presence by a constant, so ranking metrics are unchanged and only the calibration
#' intercept moves.
#'
#' @param presences Either a data frame of predictor values at presence points, or one data
#'   frame holding presences and background together with an `occ` column (1/0, `TRUE`/`FALSE`
#'   or `"yes"`/`"no"`), in which case `background` is left `NULL`.
#' @param background Data frame of predictor values at background points, or `NULL`.
#' @param predictors Optional character vector of predictor columns. By default every column
#'   the inputs share, except `occ`, `siteid`, `spid` and geometry columns.
#' @param checkpoint TabPFN checkpoint, a name from [tabpfn_checkpoints()] or a file path.
#'   Defaults to `"v3_default"`, the TabPFN-3 checkpoint used for default TabPFN in the paper.
#'   `"auto"` is refused.
#' @param n_estimators Number of ensemble members: balanced subsamples (the paper uses 16), or,
#'   with `balanced = FALSE`, TabPFN's own estimators (the paper's unbalanced run used 8).
#' @param n_background Background points per member. `NULL` (the paper's setting) uses as
#'   many as there are presences. When there are fewer background points than that, every
#'   member uses all of them and a warning is given.
#' @param categorical Names of categorical predictors. By default the factor columns.
#'   Factors are passed to TabPFN as 0-based integer codes of their training levels.
#' @param device `"auto"` (GPU if available), `"cuda"` or `"cpu"`.
#' @param seed Random seed for the subsample draws and TabPFN's own randomness.
#' @param weights Optional path to finetuned weights ([finetune_tabpfn_sdm()], or a file from
#'   the paper's runs). The ensemble is then exactly as for default TabPFN with the finetuned
#'   network in it, as the paper scored its finetuned models. `checkpoint` must be the base the
#'   weights were trained from; files written by [finetune_tabpfn_sdm()] record it and a
#'   mismatch is an error, while the paper's own files record none (they came from `"v3_default"`).
#' @param balanced `TRUE` (default TabPFN as the paper runs it). `FALSE` gives the unbalanced
#'   variant of the paper's sensitivity analysis (M5): TabPFN on the whole, unbalanced training
#'   table with its library settings, i.e. `n_estimators` (8) estimators over all rows, no
#'   balanced subsamples, no averaging of logits before the softmax, no `balance_probabilities`,
#'   softmax temperature 0.9, `memory_saving_mode = TRUE` and TabPFN's automatic inference
#'   precision (the balanced ensemble uses float32).
#' @param response Name of the 0/1 response column when `presences` holds presences and
#'   background together (`"present"` for tidysdm's `sdm_data`).
#' @return An object of class `tabpfn_sdm_fit`.
#' @seealso [predict.tabpfn_sdm_fit()], [tabpfn_sdm()] (parsnip), [fit_comparators()], [score_sdm()]
#' @export
#' @examples
#' corpus <- simulate_sdm_corpus()
#' sp <- corpus$species[[1]]
#' fit <- fit_tabpfn_sdm(sp$train)
#' fit
#' \dontrun{
#' # Needs Python with tabpfn and the TabPFN-3 weights:
#' p <- predict(fit, sp$test)
#' score_sdm(sp$test$occ, p)
#' }
fit_tabpfn_sdm <- function(presences, background = NULL, predictors = NULL,
                           checkpoint = "v3_default", n_estimators = if (balanced) 16L else 8L,
                           n_background = NULL, categorical = NULL, device = "auto", seed = 32639L,
                           response = "occ", weights = NULL, balanced = TRUE) {
  checkpoint <- .check_checkpoint(checkpoint)
  balanced <- isTRUE(balanced)
  if (!is.null(weights)) {
    if (!is.character(weights) || length(weights) != 1L || !file.exists(weights)) {
      stop("`weights` must be the path of an existing finetuned weights file.", call. = FALSE)
    }
    weights <- normalizePath(weights, winslash = "/")
  }
  device <- match.arg(device, c("auto", "cuda", "cpu"))
  n_estimators <- as.integer(n_estimators)
  if (length(n_estimators) != 1L || is.na(n_estimators) || n_estimators < 1L) {
    stop("`n_estimators` must be a positive integer.", call. = FALSE)
  }
  tab <- .pb_table(presences, background, predictors, response)
  x <- tab$x
  y <- tab$y
  fac <- names(x)[vapply(x, is.factor, logical(1))]
  categorical <- categorical %||% fac
  miss <- setdiff(categorical, names(x))
  if (length(miss)) stop("Categorical predictors not found: ", paste(miss, collapse = ", "), call. = FALSE)
  for (v in setdiff(categorical, fac)) x[[v]] <- factor(x[[v]])
  levels <- lapply(x[categorical], levels)

  idx <- if (balanced) .balanced_subsamples(y, n_estimators, n_background, seed) else NULL
  structure(list(
    x = x, y = y, predictors = names(x), levels = levels, categorical = categorical,
    subsample_indices = idx, n_background = if (balanced) attr(idx, "n_background") else sum(y == 0L),
    checkpoint = checkpoint, n_estimators = n_estimators, device = device, seed = as.integer(seed),
    weights = weights, balanced = balanced, cache = new.env(parent = emptyenv())
  ), class = "tabpfn_sdm_fit")
}

#' Balanced subsample row indices, as the paper draws them
#'
#' @return A list of `n_estimators` integer vectors of **0-based** row indices (for Python),
#'   each holding every presence row and `n_background` background rows, shuffled.
#' @noRd
.balanced_subsamples <- function(y, n_estimators, n_background = NULL, seed = 32639L) {
  presence_idx <- which(y == 1L) - 1L
  absence_idx <- which(y == 0L) - 1L
  n_bg <- n_background %||% length(presence_idx)
  if (n_bg > length(absence_idx)) {
    warning(sprintf(paste0("%d background points for %d presences: each ensemble member uses all ",
                           "%d, so members are not balanced and do not differ in background."),
                    length(absence_idx), length(presence_idx), length(absence_idx)), call. = FALSE)
    n_bg <- length(absence_idx)
  }
  ## sample.int() indexing gives exactly the draws of sample(x, n) / sample(x) in the paper's
  ## code for vectors longer than one, without sample()'s 1:x trap for a vector of length one.
  out <- lapply(seq_len(n_estimators), function(i) {
    .with_seed(seed + i, {
      b <- absence_idx[sample.int(length(absence_idx), n_bg)]
      ii <- c(presence_idx, b)
      as.integer(ii[sample.int(length(ii))])
    }, default_kind = TRUE)
  })
  attr(out, "n_background") <- n_bg
  out
}

#' Numeric design matrix for TabPFN: factors as 0-based codes of their training levels
#' @noRd
.tabpfn_matrix <- function(x, levels) {
  for (v in names(x)) {
    if (v %in% names(levels)) {
      x[[v]] <- as.numeric(factor(as.character(x[[v]]), levels = levels[[v]])) - 1
    } else {
      x[[v]] <- as.numeric(x[[v]])
    }
  }
  m <- as.matrix(x)
  storage.mode(m) <- "double"
  m
}

#' Predict with default TabPFN
#'
#' Runs the balanced ensemble described in [fit_tabpfn_sdm()] on new data. Missing predictor
#' values are passed to TabPFN, which handles them natively.
#'
#' @param object A `tabpfn_sdm_fit` from [fit_tabpfn_sdm()].
#' @param newdata A data frame with the training predictors, or a `terra` SpatRaster whose
#'   layer names include them (cells with a missing layer value are returned as `NA`).
#' @param ... Unused.
#' @return Predicted presence probabilities: a numeric vector for a data frame, a one-layer
#'   SpatRaster for a raster.
#' @section Python and R torch in one session:
#' Python's PyTorch (loaded by TabPFN) and the R `torch` package (used by the MLP comparator)
#' cannot both be loaded into one R process on Windows: whichever loads second fails. Run
#' TabPFN and the MLP in separate R sessions.
#' @export
predict.tabpfn_sdm_fit <- function(object, newdata, ...) {
  if (inherits(newdata, "SpatRaster")) {
    return(.predict_raster(newdata, object$predictors, \(d) predict.tabpfn_sdm_fit(object, d)))
  }
  nd <- .align_newdata(newdata, object$predictors, object$levels)
  if (!nrow(nd)) return(numeric())
  p <- .tabpfn_predict_proba(
    X_train = .tabpfn_matrix(object$x, object$levels),
    y_train = object$y,
    X_test = .tabpfn_matrix(nd, object$levels),
    subsample_indices = object$subsample_indices,
    cat_indices = match(object$categorical, object$predictors) - 1L,
    checkpoint = object$checkpoint,
    device = object$device,
    seed = object$seed,
    cache = object$cache,
    weights = object$weights,
    balanced = !isFALSE(object$balanced),
    n_estimators = object$n_estimators
  )
  p <- as.numeric(p)
  if (length(p) != nrow(nd)) stop("TabPFN returned ", length(p), " predictions for ", nrow(nd), " rows.",
                                  call. = FALSE)
  p
}

#' The one place R hands data to Python (mocked in the package's tests)
#'
#' The TabPFN classifier, with its training context preprocessed, is built on the first
#' prediction and kept in the fit's `cache` environment, so repeated predictions (raster
#' blocks, evaluation tables) do not rebuild it. Each test row is predicted from the training
#' context alone, so predicting in pieces gives the same numbers as predicting at once. A
#' fit restored from disk has a dead Python pointer and is rebuilt.
#' @noRd
.tabpfn_predict_proba <- function(X_train, y_train, X_test, subsample_indices, cat_indices,
                                  checkpoint, device, seed, cache = NULL, weights = NULL,
                                  balanced = TRUE, n_estimators = NULL) {
  py <- .tabpfn_py()
  clf <- if (!is.null(cache)) cache$clf
  if (is.null(clf) || reticulate::py_is_null_xptr(clf)) {
    clf <- py$fit_balanced_ensemble(
      X_train = X_train, y_train = as.integer(y_train),
      subsample_indices = if (balanced) lapply(subsample_indices, as.integer) else NULL,
      cat_indices = if (length(cat_indices)) as.list(as.integer(cat_indices)) else NULL,
      checkpoint = checkpoint, device = device, seed = as.integer(seed), weights = weights,
      balanced = balanced, n_estimators = if (balanced) NULL else as.integer(n_estimators)
    )
    if (!is.null(cache)) cache$clf <- clf
  }
  py$predict_presence(clf, X_test)
}

#' @export
print.tabpfn_sdm_fit <- function(x, ...) {
  if (isFALSE(x$balanced)) {
    cat(sprintf("Unbalanced TabPFN (%d estimators on the whole table), checkpoint %s\n", x$n_estimators, x$checkpoint))
    cat(sprintf("  %d presences, %d background\n", sum(x$y == 1L), sum(x$y == 0L)))
    return(invisible(x))
  }
  cat(if (is.null(x$weights)) sprintf("Default TabPFN (balanced ensemble), checkpoint %s\n", x$checkpoint)
      else sprintf("Finetuned TabPFN (balanced ensemble), weights %s on base %s\n", basename(x$weights), x$checkpoint))
  cat(sprintf("  %d presences, %d background; %d members of %d presences + %d background\n",
              sum(x$y == 1L), sum(x$y == 0L), x$n_estimators, sum(x$y == 1L), x$n_background))
  cat(sprintf("  %d predictors%s; device %s; seed %d\n", length(x$predictors),
              if (length(x$categorical)) paste0(" (categorical: ", paste(x$categorical, collapse = ", "), ")") else "",
              x$device, x$seed))
  invisible(x)
}
