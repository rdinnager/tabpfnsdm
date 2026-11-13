#' Predictors of the rebuilt survey benchmark
#'
#' The 20 CHELSA V2.1 (1981-2010) variables and 4 EarthEnv topographic layers every corpus of
#' the rebuilt benchmark carries, as decided for `sdm-survey-benchmark`. The data-contract check
#' compares a release against this list; pass your own to [check_benchmark()] if the release
#' names them differently.
#' @return A character vector of 24 predictor names.
#' @export
benchmark_predictors <- function() {
  c("bio01", "bio02", "bio04", "bio05", "bio06", sprintf("bio%02d", 10:17),
    "fcf", "gsl", "gsp", "scd", "swe", "dtp", "fhalf_logit",
    "elevation", "slope", "roughness", "tpi")
}

#' Read one corpus of the survey benchmark
#'
#' A release directory holds, per corpus, `<corpus>.rds` (a named list of species, each with a
#' `survey` element `list(train, test)`: presence-background rows and survey sites, both with
#' `occ` and the predictors) and `<corpus>_coords.rds` (per species, `train` = longitude and
#' latitude of every training row and `test` = site, longitude and latitude of every survey
#' site, in the same row order). This is the format of the paper's corpora; the rebuilt release
#' is expected to keep it.
#'
#' @param dir Release directory.
#' @param corpus Corpus name.
#' @return A named list of species, each `list(train, test, train_xy, test_xy, source)` (the
#'   form [fit_tabpfn_sdm()], [fit_comparators()], [block_cv_folds()] and
#'   [finetune_tabpfn_sdm()] take).
#' @seealso [check_benchmark()], [benchmark_corpora()]
#' @export
read_benchmark <- function(dir, corpus) {
  f <- file.path(dir, paste0(corpus, ".rds"))
  fc <- file.path(dir, paste0(corpus, "_coords.rds"))
  if (!file.exists(f)) stop("No corpus file ", f, call. = FALSE)
  cc <- readRDS(f)
  co <- if (file.exists(fc)) readRDS(fc) else NULL
  cc <- cc[vapply(cc, \(x) is.list(x) && !is.null(x$survey), logical(1))]
  out <- lapply(stats::setNames(names(cc), names(cc)), function(s) {
    x <- cc[[s]]
    list(train = as.data.frame(x$survey$train), test = as.data.frame(x$survey$test),
         train_xy = if (!is.null(co[[s]])) as.data.frame(co[[s]]$train) else NULL,
         test_xy = if (!is.null(co[[s]])) as.data.frame(co[[s]]$test) else NULL,
         source = corpus)
  })
  out
}

#' The corpora in a release directory
#' @param dir Release directory.
#' @return Corpus names (files `<corpus>.rds` with a `<corpus>_coords.rds` beside them or not).
#' @export
benchmark_corpora <- function(dir) {
  f <- list.files(dir, pattern = "[.]rds$")
  sort(sub("[.]rds$", "", f[!grepl("_coords[.]rds$", f)]))
}

#' Check a benchmark corpus against its data contract
#'
#' Before any model runs on a corpus, every species must pass:
#' * `columns`: the training and survey tables have exactly `occ` plus `predictors`;
#' * `labels`: `occ` is binary, training rows include presences and background, the survey has
#'   presences and absences;
#' * `complete_survey`: no survey site has a missing predictor;
#' * `coordinates`: longitude and latitude for every training row and survey site, row-aligned,
#'   finite and in range;
#' * `no_site_cells`: no presence or background row lies in the same 30-arc-second cell as any
#'   survey site of the corpus (the leakage rule of the rebuild).
#'
#' @param species A corpus as returned by [read_benchmark()].
#' @param predictors Expected predictor names; default [benchmark_predictors()].
#' @param cell_deg Grid cell size for `no_site_cells`, in degrees (30 arc seconds).
#' @return A data frame with one row per species and check: `species`, `check`, `ok`, `detail`.
#'   `attr(, "ok")` is `TRUE` when every row passes.
#' @export
#' @examples
#' d <- tempfile()
#' write_toy_benchmark(d)
#' chk <- check_benchmark(read_benchmark(d, "toyA"))
#' attr(chk, "ok")
check_benchmark <- function(species, predictors = benchmark_predictors(), cell_deg = 1 / 120) {
  cell <- function(xy) paste(floor((xy[, 1] + 180) / cell_deg), floor((90 - xy[, 2]) / cell_deg))
  site_cells <- unique(unlist(lapply(species, \(s) if (!is.null(s$test_xy)) cell(as.matrix(.lonlat(s$test_xy))))))
  rows <- list()
  add <- function(sp, check, ok, detail = "") {
    rows[[length(rows) + 1L]] <<- data.frame(species = sp, check = check, ok = isTRUE(ok), detail = detail)
  }
  for (s in names(species)) {
    x <- species[[s]]
    want <- c("occ", predictors)
    for (part in c("train", "test")) {
      got <- names(x[[part]])
      extra <- setdiff(got, want); miss <- setdiff(want, got)
      add(s, paste0("columns_", part), !length(extra) && !length(miss),
          paste(c(if (length(miss)) paste("missing:", paste(miss, collapse = ",")),
                  if (length(extra)) paste("extra:", paste(extra, collapse = ","))), collapse = "; "))
    }
    ytr <- .as_occ01(x$train$occ); yte <- .as_occ01(x$test$occ)
    add(s, "labels", !anyNA(ytr) && !anyNA(yte) && length(unique(ytr)) == 2 && length(unique(yte)) == 2,
        sprintf("training %d/%d, survey %d/%d presences", sum(ytr == 1, na.rm = TRUE), length(ytr),
                sum(yte == 1, na.rm = TRUE), length(yte)))
    pv <- intersect(predictors, names(x$test))
    na_sites <- sum(!stats::complete.cases(x$test[, pv, drop = FALSE]))
    add(s, "complete_survey", na_sites == 0, if (na_sites) sprintf("%d sites with a missing predictor", na_sites) else "")
    okxy <- function(xy, n) {
      if (is.null(xy)) return("absent")
      m <- as.matrix(.lonlat(xy))
      if (nrow(m) != n) return(sprintf("%d rows for %d", nrow(m), n))
      if (any(!is.finite(m))) return("non-finite")
      if (any(abs(m[, 1]) > 180 | abs(m[, 2]) > 90)) return("out of range")
      ""
    }
    msg <- c(train = okxy(x$train_xy, nrow(x$train)), test = okxy(x$test_xy, nrow(x$test)))
    add(s, "coordinates", all(msg == ""), paste(sprintf("%s: %s", names(msg)[msg != ""], msg[msg != ""]), collapse = "; "))
    if (msg[["train"]] == "") {
      hit <- sum(cell(as.matrix(.lonlat(x$train_xy))) %in% site_cells)
      add(s, "no_site_cells", hit == 0, if (hit) sprintf("%d training rows in survey-site cells", hit) else "")
    } else {
      add(s, "no_site_cells", FALSE, "no training coordinates")
    }
  }
  out <- do.call(rbind, rows)
  attr(out, "ok") <- all(out$ok)
  out
}

#' Write a small toy release in the benchmark's format
#'
#' Two corpora (`toyA`, `toyB`) of simulated species ([simulate_sdm_corpus()]) carrying the
#' 24 contract predictors (the five simulated ones plus smooth functions of position and noise
#' under the remaining names), coordinates, and no training row in a survey-site cell. For
#' testing pipelines end to end without the real release.
#'
#' @param dir Directory to write into.
#' @param n_species Species per corpus.
#' @param seed Random seed.
#' @return The corpus file paths, invisibly.
#' @export
write_toy_benchmark <- function(dir, n_species = 3L, seed = 32639L) {
  dir.create(dir, recursive = TRUE, showWarnings = FALSE)
  pn <- benchmark_predictors()
  paths <- character()
  for (k in 1:2) {
    nm <- c("toyA", "toyB")[k]
    sim <- simulate_sdm_corpus(n_species = n_species, seed = seed + k)
    .with_seed(seed + 100L + k, {
      extra <- function(xy) {
        u <- (xy$lon - 10) / 4; v <- (xy$lat - 45) / 3
        m <- sapply(seq_len(19), \(j) sin(j * u) + cos(j * v / 2) + stats::rnorm(length(u), sd = 0.2))
        colnames(m) <- pn[6:24]
        as.data.frame(m)
      }
      sites <- unique(unlist(lapply(sim$species, \(s) paste(floor((s$test_xy$lon + 180) * 120),
                                                            floor((90 - s$test_xy$lat) * 120)))))
      cc <- list(); co <- list()
      for (s in names(sim$species)) {
        x <- sim$species[[s]]
        keep <- !paste(floor((x$train_xy$lon + 180) * 120), floor((90 - x$train_xy$lat) * 120)) %in% sites
        tr <- x$train[keep, ]; trxy <- x$train_xy[keep, ]
        names(tr)[2:6] <- pn[1:5]; te <- x$test; names(te)[2:6] <- pn[1:5]
        tr <- cbind(tr, extra(trxy)); te <- cbind(te, extra(x$test_xy))
        tr$occ <- factor(ifelse(tr$occ == 1, "yes", "no"), levels = c("no", "yes"))
        te$occ <- factor(ifelse(te$occ == 1, "yes", "no"), levels = c("no", "yes"))
        cc[[s]] <- list(survey = list(train = tr, test = te))
        co[[s]] <- list(train = trxy, test = data.frame(site = seq_len(nrow(te)), x$test_xy))
      }
    }, default_kind = TRUE)
    f <- file.path(dir, paste0(nm, ".rds"))
    .save_rds_atomic(cc, f)
    .save_rds_atomic(co, file.path(dir, paste0(nm, "_coords.rds")))
    paths <- c(paths, f)
  }
  invisible(paths)
}

.save_rds_atomic <- function(obj, path) {
  tmp <- paste0(path, ".tmp")
  saveRDS(obj, tmp)
  if (!file.exists(tmp) || file.size(tmp) == 0) stop("empty write: ", tmp, call. = FALSE)
  file.rename(tmp, path)
}
