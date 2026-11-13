## Small internal helpers shared by the fitting, scoring and CV functions.

`%||%` <- function(a, b) if (is.null(a)) b else a

#' Run code under a fixed seed, then restore the caller's RNG state
#'
#' The paper's scripts call `set.seed()` directly, which changes the global stream. A package
#' must not do that to its caller, so this evaluates `code` after `set.seed(seed)` and puts the
#' previous `.Random.seed` back afterwards. The draws inside `code` are exactly those of
#' `set.seed(seed); code`, so results match the original scripts bit for bit.
#' @noRd
.with_seed <- function(seed, code, default_kind = FALSE) {
  genv <- globalenv()
  had <- exists(".Random.seed", envir = genv, inherits = FALSE)
  old <- if (had) get(".Random.seed", envir = genv, inherits = FALSE) else NULL
  old_kind <- RNGkind()
  on.exit({
    RNGkind(old_kind[1], old_kind[2], old_kind[3])
    if (had) assign(".Random.seed", old, envir = genv) else
      if (exists(".Random.seed", envir = genv, inherits = FALSE)) rm(".Random.seed", envir = genv)
  }, add = TRUE)
  ## default_kind = TRUE: draw with R's default generator whatever the caller has set, so a data split
  ## (hold-out, block folds, subsamples) is the same in every process; a caller running under
  ## L'Ecuyer-CMRG (the classical runner) would otherwise get different splits from the same seed.
  if (default_kind) set.seed(seed, kind = "Mersenne-Twister", normal.kind = "Inversion", sample.kind = "Rejection")
  else set.seed(seed)
  force(code)
}

#' Coerce an occurrence column to 0/1 integers
#'
#' Accepts the encodings found in the corpora: factor or character `"yes"`/`"no"`, logical,
#' or numeric 0/1. Mirrors `clean()` in the paper's corpus runners.
#' @noRd
.as_occ01 <- function(occ) {
  if (is.factor(occ)) occ <- as.character(occ)
  out <- as.integer(occ %in% c("yes", "present", "presence", "1", "TRUE", "true", 1, TRUE))
  out[is.na(occ)] <- NA_integer_
  out
}

#' Coerce an occurrence column to the factor `c("no", "yes")`
#' @noRd
.as_occ_factor <- function(occ) {
  factor(ifelse(.as_occ01(occ) == 1L, "yes", "no"), levels = c("no", "yes"))
}

## Columns that identify rows or carry geometry, never predictors (`DROP` in the corpus runners,
## plus tidysdm's `pnts` / `pnt_origin`).
.id_cols <- c("occ", "siteid", "spid", "geometry", "geom", "pnts", "pnt_origin")

#' Drop geometry columns (sf or list columns) so sf input works without sf loaded
#' @noRd
.drop_geometry <- function(d) {
  if (is.null(d)) return(NULL)
  d <- as.data.frame(d)
  class(d) <- "data.frame"
  d[!vapply(d, is.list, logical(1))]
}

#' Assemble a presence-background training table from the supported input forms
#'
#' Either `presences` and `background` are two data frames of predictor values, or
#' `presences` is a single data frame with a response column (`occ` by default, the corpus
#' format) and `background` is `NULL`. sf objects are accepted; their geometry is dropped.
#'
#' @return `list(x = data.frame of predictors, y = integer 0/1)`.
#' @noRd
.pb_table <- function(presences, background = NULL, predictors = NULL, response = "occ") {
  presences <- .drop_geometry(presences)
  background <- .drop_geometry(background)
  if (is.null(background)) {
    if (!is.data.frame(presences) || !response %in% names(presences)) {
      stop("Either give `presences` and `background` as two data frames, or one data frame ",
           "with a `", response, "` column (1/0, TRUE/FALSE, \"yes\"/\"no\" or ",
           "\"present\"/\"absent\").", call. = FALSE)
    }
    y <- .as_occ01(presences[[response]])
    if (anyNA(presences[[response]])) stop("`", response, "` contains missing values.", call. = FALSE)
    x <- presences[, setdiff(names(presences), c(.id_cols, response)), drop = FALSE]
  } else {
    presences <- as.data.frame(presences)
    background <- as.data.frame(background)
    keep <- predictors %||% intersect(setdiff(names(presences), .id_cols),
                                      setdiff(names(background), .id_cols))
    miss <- setdiff(keep, intersect(names(presences), names(background)))
    if (length(miss)) stop("Predictors missing from presences or background: ",
                           paste(miss, collapse = ", "), call. = FALSE)
    x <- rbind(presences[, keep, drop = FALSE], background[, keep, drop = FALSE])
    y <- c(rep(1L, nrow(presences)), rep(0L, nrow(background)))
  }
  if (!is.null(predictors)) {
    miss <- setdiff(predictors, names(x))
    if (length(miss)) stop("Predictors not found: ", paste(miss, collapse = ", "), call. = FALSE)
    x <- x[, predictors, drop = FALSE]
  }
  x <- as.data.frame(x)
  chr <- vapply(x, is.character, logical(1))
  x[chr] <- lapply(x[chr], factor)
  bad <- !vapply(x, \(v) is.numeric(v) || is.factor(v) || is.logical(v), logical(1))
  if (any(bad)) stop("Predictors must be numeric or factor: ", paste(names(x)[bad], collapse = ", "),
                     call. = FALSE)
  if (!ncol(x)) stop("No predictor columns.", call. = FALSE)
  if (length(unique(y)) < 2) stop("Training data need both presences and background.", call. = FALSE)
  list(x = x, y = y)
}

#' Align new data to the predictors and factor levels seen in training
#' @noRd
.align_newdata <- function(newdata, predictors, levels) {
  newdata <- as.data.frame(newdata)
  miss <- setdiff(predictors, names(newdata))
  if (length(miss)) stop("`newdata` lacks predictors: ", paste(miss, collapse = ", "), call. = FALSE)
  nd <- newdata[, predictors, drop = FALSE]
  for (v in names(levels)) nd[[v]] <- factor(as.character(nd[[v]]), levels = levels[[v]])
  nd
}

#' Predict over a terra SpatRaster with a function of a data frame
#'
#' Cells with any missing predictor are left `NA`; the rest are predicted in chunks.
#' @noRd
.predict_raster <- function(raster, predictors, fun, chunk = 50000L) {
  miss <- setdiff(predictors, names(raster))
  if (length(miss)) stop("Raster lacks layers: ", paste(miss, collapse = ", "), call. = FALSE)
  r <- raster[[predictors]]
  v <- as.data.frame(terra::values(r, mat = TRUE))
  names(v) <- predictors
  ok <- which(stats::complete.cases(v))
  out <- rep(NA_real_, nrow(v))
  for (st in seq(1L, length(ok), by = chunk)) {
    ii <- ok[st:min(st + chunk - 1L, length(ok))]
    out[ii] <- fun(v[ii, , drop = FALSE])
  }
  res <- terra::rast(r, nlyrs = 1)
  terra::values(res) <- out
  names(res) <- "suitability"
  res
}
