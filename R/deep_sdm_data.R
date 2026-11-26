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
#'   its training rows and has no test pairs. `"holdout_random"` / `"holdout_spatial"`: the
#'   presence-background hold-outs of [holdout_splits()] (seeded on the species name, as the other
#'   models are scored): a species trains on its kept rows and is tested on its held-out presence
#'   and background rows; a species without a split keeps all its rows and has no test pairs.
#'
#' Every corpus must carry the same predictors; that shared feature set is the deep SDMs'
#' structural limit (TabPFN needs none).
#'
#' The table is built one corpus at a time. With `read`, each corpus is read only when its turn
#' comes and released once its cells are de-duplicated, so memory peaks near the finished table
#' plus the largest corpus rather than every corpus at once (the full benchmark runs to tens of
#' GB in R).
#'
#' @param corpora A list of corpora, each a named list of species as from [read_benchmark()]
#'   (`train`, `test`, `train_xy`, `test_xy`, `source`); names of the outer list, or each
#'   species' `source`, give the corpus names. With `read`: a character vector of corpus names.
#' @param regime `"survey"`, `"block"`, `"holdout_random"` or `"holdout_spatial"`.
#' @param validation Validation species, never used for training-time model selection: a data
#'   frame with columns `corpus` and `species`, or a character vector of `"corpus/species"`.
#'   Every one must be a species of the corpora given (an error otherwise).
#'   `NULL` means none.
#' @param predictors Predictor columns; default the columns of the first species' training table
#'   other than `occ`.
#' @param read Optional function of one corpus name returning that corpus (a named list of
#'   species), e.g. `function(k) read_benchmark(dir, k)`. The result is the same as passing the
#'   corpora themselves, in the order of `corpora`.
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
#' ## one corpus at a time
#' d2 <- deep_sdm_data("toy", read = function(k) sim$species)
#' identical(d, d2)
deep_sdm_data <- function(corpora, regime = c("survey", "block", "holdout_random", "holdout_spatial"),
                          validation = NULL, predictors = NULL, read = NULL) {
  regime <- match.arg(regime)
  if (!length(corpora)) stop("No corpora given.", call. = FALSE)
  if (is.null(read)) {
    cn <- names(corpora)
    if (is.null(cn) || any(!nzchar(cn)))
      cn <- vapply(corpora, \(cc) cc[[1]]$source %||% NA_character_, "")
    get <- function(k) corpora[[k]]
  } else {
    if (!is.character(corpora)) stop("With `read`, `corpora` is a character vector of corpus names.", call. = FALSE)
    cn <- corpora
    get <- function(k) read(cn[k])
  }
  if (anyNA(cn) || anyDuplicated(cn)) stop("Corpora need unique names (or `source` fields).", call. = FALSE)
  val <- .deep_val_keys(validation)

  parts <- vector("list", length(cn))
  xtr <- vector("list", length(cn)); xte <- vector("list", length(cn))
  sp_off <- 0L; cell_off <- 0L; site_off <- 0L
  for (k in seq_along(cn)) {
    cc <- get(k)
    if (is.null(predictors)) predictors <- setdiff(names(cc[[1]]$train), .id_cols)
    SP <- names(cc)
    if (is.null(SP) || anyDuplicated(SP)) stop("Species of corpus ", cn[k], " need unique names.", call. = FALSE)
    trl <- vector("list", length(SP)); tel <- vector("list", length(SP)); meta <- vector("list", length(SP))
    for (i in seq_along(SP)) {
      s <- cc[[SP[i]]]
      if (!is.null(read)) cc[SP[i]] <- list(NULL)       # the corpus is ours: release each species once taken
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
      } else if (startsWith(regime, "holdout_")) {
        ## the presence-background hold-outs the other models are scored on (holdout_splits(), seeded on the
        ## species name as in analysis/R/scoring.R regime_split()): train on the kept rows, test on the held-out
        ## presence and background rows; a species without a split keeps all its rows and has no test pairs
        kind <- sub("^holdout_", "", regime)
        h <- if (kind == "spatial" && is.null(s$train_xy)) NULL else
          holdout_splits(s$train, s$train_xy, kind, species = SP[i])
        te <- tr
        if (!is.null(h)) { ri <- h$train; ti <- h$test } else ti <- integer(0)
      }
      ytr <- .as_occ01(tr$occ[ri]); yte <- .as_occ01(te$occ[ti])
      trl[[i]] <- list(x = .deep_cols(tr, ri, predictors), y = ytr)
      tel[[i]] <- list(x = .deep_cols(te, ti, predictors), y = yte)
      meta[[i]] <- data.frame(corpus = cn[k], species = SP[i], is_val = paste0(cn[k], "/", SP[i]) %in% val,
                              n_pos = sum(ytr == 1L), n_neg = sum(ytr == 0L), n_test = length(ti),
                              n_test_pos = sum(yte == 1L))
      rm(s, tr, te)
    }
    rm(cc)
    ntr <- vapply(trl, \(z) length(z$y), 1L); nte <- vapply(tel, \(z) length(z$y), 1L)
    y_tr <- unlist(lapply(trl, `[[`, "y"), use.names = FALSE)
    y_te <- unlist(lapply(tel, `[[`, "y"), use.names = FALSE)
    tr_cells <- .deep_dedupe(.deep_stack(trl, predictors), predictors); rm(trl)
    te_cells <- .deep_dedupe(.deep_stack(tel, predictors), predictors); rm(tel)
    xtr[[k]] <- tr_cells$x; xte[[k]] <- te_cells$x
    parts[[k]] <- list(
      train_lab = cbind(species = rep(seq_along(SP), ntr) + sp_off, cell = tr_cells$id + cell_off, y = y_tr),
      test_lab = cbind(species = rep(seq_along(SP), nte) + sp_off, site = te_cells$id + site_off, y = y_te),
      species = do.call(rbind, meta),
      corpus = data.frame(corpus = cn[k], sp_off = sp_off, n_species = length(SP), cell_off = cell_off,
                          n_cells = nrow(tr_cells$x), site_off = site_off, n_sites = nrow(te_cells$x)))
    sp_off <- sp_off + length(SP); cell_off <- cell_off + nrow(tr_cells$x); site_off <- site_off + nrow(te_cells$x)
    rm(tr_cells, te_cells); gc()
  }
  ## the cell matrices go into one preallocated matrix, each released as it is copied (rbind would hold both; done
  ## here, not in a helper, so the per-corpus matrices are really released)
  x_train <- matrix(0, sum(vapply(xtr, nrow, 1L)), length(predictors), dimnames = list(NULL, predictors))
  off <- 0L
  for (k in seq_along(xtr)) {
    m <- nrow(xtr[[k]]); if (m) x_train[off + seq_len(m), ] <- xtr[[k]]
    off <- off + m; xtr[k] <- list(NULL)
  }
  x_test <- matrix(0, sum(vapply(xte, nrow, 1L)), length(predictors), dimnames = list(NULL, predictors))
  off <- 0L
  for (k in seq_along(xte)) {
    m <- nrow(xte[[k]]); if (m) x_test[off + seq_len(m), ] <- xte[[k]]
    off <- off + m; xte[k] <- list(NULL)
  }
  ## a validation species that matches nothing would silently join epoch selection: refuse
  keys <- unlist(lapply(parts, \(p) paste0(p$species$corpus, "/", p$species$species)), use.names = FALSE)
  miss <- setdiff(val, keys)
  if (length(miss))
    stop(sprintf("%d of %d validation species are not in the corpora (e.g. %s); species seen look like %s",
                 length(miss), length(val), paste(utils::head(miss, 3), collapse = ", "),
                 paste(utils::head(keys, 2), collapse = ", ")), call. = FALSE)
  .deep_assemble(parts, predictors, regime, x_train, x_test)
}

.deep_val_keys <- function(validation) {
  if (is.null(validation)) return(character())
  if (is.data.frame(validation)) return(paste0(validation$corpus, "/", validation$species))
  as.character(validation)
}

## The predictor columns of rows `i` of a table, as a list of double vectors.
.deep_cols <- function(df, i, predictors) lapply(predictors, \(p) as.double(df[[p]][i]))

## Stack the per-species column lists of a corpus into one list of columns.
.deep_stack <- function(sets, predictors) {
  out <- vector("list", length(predictors))
  for (j in seq_along(predictors))
    out[[j]] <- unlist(lapply(sets, \(z) z$x[[j]]), use.names = FALSE) %||% double(0)
  names(out) <- predictors
  out
}

## Unique predictor vectors of a corpus's rows (a list of columns), numbered by first appearance (NA is its own
## value), as data.table's .GRP in the revision's export. Returns the unique matrix and each row's 1-based cell id.
.deep_dedupe <- function(cols, predictors) {
  n <- length(cols[[1]])
  if (!n) return(list(x = matrix(double(0), 0, length(predictors), dimnames = list(NULL, predictors)),
                      id = integer(0)))
  ## grouped on the double values, as the export did (it wrote float32 afterwards)
  key <- if (requireNamespace("data.table", quietly = TRUE)) {
    r <- data.table::frankv(data.table::setDT(cols), cols = predictors, ties.method = "dense", na.last = TRUE)
    match(r, unique(r))
  } else {
    k <- do.call(paste, c(lapply(cols, \(v) sprintf("%.17g", v)), sep = "\r"))
    match(k, unique(k))
  }
  first <- which(!duplicated(key))
  first <- first[order(key[first])]
  X <- matrix(0, length(first), length(predictors), dimnames = list(NULL, predictors))
  for (j in seq_along(predictors)) X[, j] <- cols[[j]][first]
  list(x = X, id = as.integer(key))
}

.deep_assemble <- function(parts, predictors, regime, x_train = NULL, x_test = NULL) {
  x_train <- x_train %||% do.call(rbind, lapply(parts, `[[`, "x_train"))
  x_test <- x_test %||% do.call(rbind, lapply(parts, `[[`, "x_test"))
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

## The column layout of the export's headerless label files (int32 triplets, row-major), named once here and
## in the Python trainer (deep_sdm.py LAB_*): every use indexes by these names, never by position.
.deep_lab_cols <- list(train = c("species", "cell", "y"), test = c("species", "site", "y"))

#' Read the revision's binary export of the deep-SDM training table
#'
#' The revision trained the deep SDMs in Python from a binary export written by
#' `export_m3_deep.R` (one directory per regime and corpus: `X_train.f32`, `X_test.f32`,
#' `train_lab.i32`, `test_lab.i32`, `species.csv`, `feats.txt`, `dims.txt`). This reads it into
#' a [deep_sdm_data()] object, so the R models can be checked against the Python ones on
#' identical data.
#'
#' @param dir Export root (holding `asis/` and `block/`).
#' @param regime `"asis"` (the survey test), `"block"`, `"holdout_random"` or `"holdout_spatial"`.
#' @param corpora Corpus names; default every corpus under `dir/regime`.
#' @return A `deep_sdm_data` object (`regime` is `"survey"` for `"asis"`).
#' @export
read_deep_export <- function(dir, regime = c("asis", "block", "holdout_random", "holdout_spatial"),
                             corpora = NULL) {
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
    L <- matrix(rbin(file.path(d, "train_lab.i32"), "i32"), ncol = 3, byrow = TRUE,
                dimnames = list(NULL, .deep_lab_cols$train))
    T <- matrix(rbin(file.path(d, "test_lab.i32"), "i32"), ncol = 3, byrow = TRUE,
                dimnames = list(NULL, .deep_lab_cols$test))
    S <- utils::read.csv(file.path(d, "species.csv"), stringsAsFactors = FALSE)
    is_val <- if (is.logical(S$is_val)) S$is_val else toupper(S$is_val) == "TRUE"
    parts[[k]] <- list(
      x_train = X, x_test = XT,
      train_lab = cbind(species = L[, "species"] + 1L + sp_off, cell = L[, "cell"] + 1L + cell_off, y = L[, "y"]),
      test_lab = cbind(species = T[, "species"] + 1L + sp_off, site = T[, "site"] + 1L + site_off, y = T[, "y"]),
      species = data.frame(corpus = corpora[k], species = S$species, is_val = is_val, n_pos = S$n_pos,
                           n_neg = S$n_neg, n_test = S$n_test, n_test_pos = S$n_test_pos),
      corpus = data.frame(corpus = corpora[k], sp_off = sp_off, n_species = nrow(S), cell_off = cell_off,
                          n_cells = nrow(X), site_off = site_off, n_sites = nrow(XT)))
    sp_off <- sp_off + nrow(S); cell_off <- cell_off + nrow(X); site_off <- site_off + nrow(XT)
  }
  .deep_assemble(parts, predictors, if (regime == "asis") "survey" else regime)
}
