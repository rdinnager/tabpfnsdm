#' Build the multi-species training table for the deep SDMs
#'
#' The deep comparators ([fit_deep_sdm()]) are one network for all species of all corpora, with
#' one output per species. Their training data is therefore a table of unique cells (a cell's
#' 23 or 24 predictor values) with labelled (species, cell) pairs, rather than one table per
#' species. This builds it from corpora in the form [read_benchmark()] returns, exactly as the
#' revision's export (`export_m3_deep.R`, REANALYSIS_LOG §CX) did:
#'
#' * a species' training pairs are its own presence and background rows (its accessible area),
#'   one pair per row, so a cell repeated across species or rows keeps its weight;
#' * training rows are de-duplicated by their predictor values within each corpus (the
#'   target-group background repeats cells across species), and so are the survey sites;
#' * `regime = "survey"`: every training row trains and every survey site tests; `"block"`: a
#'   species trains on its block-CV fold's training rows and is tested on the fold's sites
#'   ([block_cv_folds()]`$chosen`, the fold the paper scores); a species with no fold keeps all
#'   its training rows and has no test pairs.
#'
#' Every corpus must carry the same predictors; that shared feature set is the deep SDMs'
#' structural limit (TabPFN needs none).
#'
#' @param corpora A list of corpora, each a named list of species as from [read_benchmark()]
#'   (`train`, `test`, `train_xy`, `test_xy`, `source`). Names of the outer list, or each
#'   species' `source`, give the corpus names.
#' @param regime `"survey"` or `"block"`.
#' @param validation Validation species, never used for training-time model selection: a data
#'   frame with columns `corpus` and `species`, or a character vector of `"corpus/species"`.
#'   `NULL` means none.
#' @param predictors Predictor columns; default the columns of the first species' training table
#'   other than `occ`.
#' @return An object of class `deep_sdm_data`: `x_train` (matrix, cells x predictors), `x_test`
#'   (sites x predictors), `train_lab` and `test_lab` (integer matrices with columns `species`,
#'   `cell` or `site`, and `y`, 1-based), `species` (one row per species: `corpus`, `species`,
#'   `is_val`, `n_pos`, `n_neg`, `n_test`, `n_test_pos`), `corpus` (offsets of each corpus's
#'   species, cells and sites), `predictors` and `regime`.
#' @seealso [fit_deep_sdm()], [read_deep_export()]
#' @export
#' @examples
#' sim <- simulate_sdm_corpus(n_species = 2)
#' d <- deep_sdm_data(list(toy = sim$species))
#' d
deep_sdm_data <- function(corpora, regime = c("survey", "block"), validation = NULL, predictors = NULL) {
  regime <- match.arg(regime)
  if (!length(corpora)) stop("No corpora given.", call. = FALSE)
  cn <- names(corpora)
  if (is.null(cn) || any(!nzchar(cn)))
    cn <- vapply(corpora, \(cc) cc[[1]]$source %||% NA_character_, "")
  if (anyNA(cn) || anyDuplicated(cn)) stop("Corpora need unique names (or `source` fields).", call. = FALSE)
  first <- corpora[[1]][[1]]
  predictors <- predictors %||% setdiff(names(first$train), .id_cols)
  val <- .deep_val_keys(validation)

  parts <- vector("list", length(corpora))
  sp_off <- 0L; cell_off <- 0L; site_off <- 0L
  for (k in seq_along(corpora)) {
    cc <- corpora[[k]]
    SP <- names(cc)
    if (is.null(SP) || anyDuplicated(SP)) stop("Species of corpus ", cn[k], " need unique names.", call. = FALSE)
    trl <- vector("list", length(SP)); tel <- vector("list", length(SP)); meta <- vector("list", length(SP))
    for (i in seq_along(SP)) {
      s <- cc[[SP[i]]]
      tr <- as.data.frame(s$train); te <- as.data.frame(s$test)
      for (part in list(tr, te)) {
        miss <- setdiff(predictors, names(part))
        if (length(miss)) stop(sprintf("%s/%s lacks predictors: %s", cn[k], SP[i], paste(miss, collapse = ", ")),
                               call. = FALSE)
      }
      ri <- seq_len(nrow(tr)); ti <- seq_len(nrow(te))
      if (regime == "block") {
        f <- if (is.null(s$train_xy) || is.null(s$test_xy)) NULL else
          block_cv_folds(s$train_xy, s$test_xy, s$train$occ, s$test$occ, species = SP[i])$chosen
        if (!is.null(f)) { ri <- f$train; ti <- f$test } else ti <- integer(0)
      }
      ytr <- .as_occ01(tr$occ[ri]); yte <- .as_occ01(te$occ[ti])
      trl[[i]] <- list(x = tr[ri, predictors, drop = FALSE], y = ytr)
      tel[[i]] <- list(x = te[ti, predictors, drop = FALSE], y = yte)
      meta[[i]] <- data.frame(corpus = cn[k], species = SP[i], is_val = paste0(cn[k], "/", SP[i]) %in% val,
                              n_pos = sum(ytr == 1L), n_neg = sum(ytr == 0L), n_test = length(ti),
                              n_test_pos = sum(yte == 1L))
    }
    tr_cells <- .deep_dedupe(lapply(trl, `[[`, "x"), predictors)
    te_cells <- .deep_dedupe(lapply(tel, `[[`, "x"), predictors)
    nsp <- rep(seq_along(SP), vapply(trl, \(z) length(z$y), 1L))
    nte <- rep(seq_along(SP), vapply(tel, \(z) length(z$y), 1L))
    parts[[k]] <- list(
      x_train = tr_cells$x, x_test = te_cells$x,
      train_lab = cbind(species = nsp + sp_off, cell = tr_cells$id + cell_off,
                        y = unlist(lapply(trl, `[[`, "y"), use.names = FALSE)),
      test_lab = cbind(species = nte + sp_off, site = te_cells$id + site_off,
                       y = unlist(lapply(tel, `[[`, "y"), use.names = FALSE)),
      species = do.call(rbind, meta),
      corpus = data.frame(corpus = cn[k], sp_off = sp_off, n_species = length(SP), cell_off = cell_off,
                          n_cells = nrow(tr_cells$x), site_off = site_off, n_sites = nrow(te_cells$x)))
    sp_off <- sp_off + length(SP); cell_off <- cell_off + nrow(tr_cells$x); site_off <- site_off + nrow(te_cells$x)
  }
  .deep_assemble(parts, predictors, regime)
}

.deep_val_keys <- function(validation) {
  if (is.null(validation)) return(character())
  if (is.data.frame(validation)) return(paste0(validation$corpus, "/", validation$species))
  as.character(validation)
}

## Unique predictor vectors of a list of row sets, numbered by first appearance (NA is its own value), as
## data.table's .GRP in the revision's export. Returns the unique matrix and each row's 1-based cell id.
.deep_dedupe <- function(xs, predictors) {
  X <- do.call(rbind, xs)
  X <- vapply(X[predictors], as.double, numeric(nrow(X)))
  if (!is.matrix(X)) X <- matrix(X, ncol = length(predictors))
  colnames(X) <- predictors
  if (!nrow(X)) return(list(x = X, id = integer(0)))
  ## grouped on the double values, as the export did (it wrote float32 afterwards)
  key <- if (requireNamespace("data.table", quietly = TRUE)) {
    r <- data.table::frankv(data.table::as.data.table(X), cols = predictors, ties.method = "dense", na.last = TRUE)
    match(r, unique(r))
  } else {
    k <- do.call(paste, c(lapply(as.data.frame(X), \(v) sprintf("%.17g", v)), sep = "\r"))
    match(k, unique(k))
  }
  first <- !duplicated(key)
  list(x = X[first, , drop = FALSE][order(key[first]), , drop = FALSE], id = as.integer(key))
}

.deep_assemble <- function(parts, predictors, regime) {
  x_train <- do.call(rbind, lapply(parts, `[[`, "x_train"))
  x_test <- do.call(rbind, lapply(parts, `[[`, "x_test"))
  colnames(x_train) <- colnames(x_test) <- predictors
  structure(list(
    x_train = x_train, x_test = x_test,
    train_lab = do.call(rbind, lapply(parts, `[[`, "train_lab")),
    test_lab = do.call(rbind, lapply(parts, `[[`, "test_lab")),
    species = do.call(rbind, lapply(parts, `[[`, "species")),
    corpus = do.call(rbind, lapply(parts, `[[`, "corpus")),
    predictors = predictors, regime = regime), class = "deep_sdm_data")
}

#' @export
print.deep_sdm_data <- function(x, ...) {
  cat(sprintf("<deep_sdm_data> regime %s: %d corpora, %d species (%d validation), %d predictors\n",
              x$regime, nrow(x$corpus), nrow(x$species), sum(x$species$is_val), length(x$predictors)))
  cat(sprintf("  training: %s cells, %s labelled pairs; test: %s sites, %s pairs\n",
              format(nrow(x$x_train), big.mark = ","), format(nrow(x$train_lab), big.mark = ","),
              format(nrow(x$x_test), big.mark = ","), format(nrow(x$test_lab), big.mark = ",")))
  invisible(x)
}

#' Read the revision's binary export of the deep-SDM training table
#'
#' The revision trained the deep SDMs in Python from a binary export written by
#' `export_m3_deep.R` (one directory per regime and corpus: `X_train.f32`, `X_test.f32`,
#' `train_lab.i32`, `test_lab.i32`, `species.csv`, `feats.txt`, `dims.txt`). This reads it into
#' a [deep_sdm_data()] object, so the R models can be checked against the Python ones on
#' identical data.
#'
#' @param dir Export root (holding `asis/` and `block/`).
#' @param regime `"asis"` (the survey test) or `"block"`.
#' @param corpora Corpus names; default every corpus under `dir/regime`.
#' @return A `deep_sdm_data` object (`regime` is `"survey"` for `"asis"`).
#' @export
read_deep_export <- function(dir, regime = c("asis", "block"), corpora = NULL) {
  regime <- match.arg(regime)
  root <- file.path(dir, regime)
  corpora <- corpora %||% sort(list.dirs(root, full.names = FALSE, recursive = FALSE))
  rbin <- function(path, what) {
    n <- file.size(path) / 4
    con <- file(path, "rb"); on.exit(close(con))
    if (what == "f32") readBin(con, "double", n = n, size = 4, endian = "little")
    else readBin(con, "integer", n = n, size = 4, endian = "little")
  }
  parts <- vector("list", length(corpora)); predictors <- NULL
  sp_off <- 0L; cell_off <- 0L; site_off <- 0L
  for (k in seq_along(corpora)) {
    d <- file.path(root, corpora[k])
    feats <- readLines(file.path(d, "feats.txt"))
    feats <- feats[nzchar(feats)]
    if (is.null(predictors)) predictors <- feats
    if (!identical(feats, predictors)) stop("Predictors differ in ", d, call. = FALSE)
    p <- length(feats)
    X <- matrix(rbin(file.path(d, "X_train.f32"), "f32"), ncol = p, byrow = TRUE)
    XT <- matrix(rbin(file.path(d, "X_test.f32"), "f32"), ncol = p, byrow = TRUE)
    L <- matrix(rbin(file.path(d, "train_lab.i32"), "i32"), ncol = 3, byrow = TRUE)
    T <- matrix(rbin(file.path(d, "test_lab.i32"), "i32"), ncol = 3, byrow = TRUE)
    S <- utils::read.csv(file.path(d, "species.csv"), stringsAsFactors = FALSE)
    is_val <- if (is.logical(S$is_val)) S$is_val else toupper(S$is_val) == "TRUE"
    parts[[k]] <- list(
      x_train = X, x_test = XT,
      train_lab = cbind(species = L[, 1] + 1L + sp_off, cell = L[, 2] + 1L + cell_off, y = L[, 3]),
      test_lab = cbind(species = T[, 1] + 1L + sp_off, site = T[, 2] + 1L + site_off, y = T[, 3]),
      species = data.frame(corpus = corpora[k], species = S$species, is_val = is_val, n_pos = S$n_pos,
                           n_neg = S$n_neg, n_test = S$n_test, n_test_pos = S$n_test_pos),
      corpus = data.frame(corpus = corpora[k], sp_off = sp_off, n_species = nrow(S), cell_off = cell_off,
                          n_cells = nrow(X), site_off = site_off, n_sites = nrow(XT)))
    sp_off <- sp_off + nrow(S); cell_off <- cell_off + nrow(X); site_off <- site_off + nrow(XT)
  }
  .deep_assemble(parts, predictors, if (regime == "asis") "survey" else "block")
}
