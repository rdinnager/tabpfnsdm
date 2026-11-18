## Regression check of the corpus project against the revision: run on the revision's own (legacy) corpora, the
## project's per-species survey scores should reproduce the ones the revision reported, species by species.
## The reported scores are the revision's per-species result files, data/v3_results/classical/<corpus>.rds (families
## maxnet, rf, gam, mlp) and <corpus>_tabpfn_default.rds (default TabPFN), with columns species, family, ok, .metric,
## .estimate. Modelled on elith_regression() (analysis/R/elith.R), which does the same for the Elith et al. benchmark.

#' The revision's reported survey scores of some corpora, long: corpus, species, model, metric, value.
#' Models are named as the corpus project names them (tabpfn_default -> default); miller_slope is the calibration slope.
current_corpus_scores <- function(dir, corpora, metrics = c("roc_auc", "pr_auc", "calibration_slope")) {
  out <- lapply(corpora, function(cp) {
    fs <- file.path(dir, paste0(cp, c(".rds", "_tabpfn_default.rds")))
    fs <- fs[file.exists(fs)]
    if (!length(fs)) stop("no reported scores for ", cp, " in ", dir)
    do.call(rbind, lapply(fs, function(f) {
      x <- as.data.frame(readRDS(f))
      x <- x[x$ok %in% TRUE, ]
      if ("regime" %in% names(x)) x <- x[x$regime == "survey", ]   # the revision's files hold survey scores only
      metric <- sub("^miller_slope$", "calibration_slope", x$.metric)
      k <- metric %in% metrics
      data.frame(corpus = cp, species = x$species[k], model = sub("^tabpfn_default$", "default", x$family[k]),
                 metric = metric[k], value = x$.estimate[k])
    }))
  })
  do.call(rbind, out)
}

#' Compare the corpus project's survey scores (`new`, scores.csv) with the reported ones (`current`, from
#' current_corpus_scores()), per corpus x species x model x metric.
#' * status: "same" (|new - current| <= tol), "CHANGED", "missing_new", "missing_current".
#' * `tol` is one number or a vector named by model with an optional "default_tol" entry for the rest; default TabPFN
#'   on a different GPU or library version is not bitwise reproducible, so a looser tolerance there is reasonable.
#' * `only_new_species = TRUE` compares only species the new run scored at all (a smoke run on a few species), so the
#'   species it did not run are not reported missing.
corpus_regression <- function(new, current, tol = 1e-6, only_new_species = TRUE) {
  new <- new[new$regime == "survey" & new$corpus %in% unique(current$corpus) & new$model %in% unique(current$model),
             c("corpus", "species", "model", "metric", "value")]
  names(new)[5] <- "new"
  cur <- current[current$metric %in% unique(new$metric) | !nrow(new), ]
  names(cur)[names(cur) == "value"] <- "current"
  if (only_new_species) cur <- cur[paste(cur$corpus, cur$species) %in% paste(new$corpus, new$species), ]
  m <- merge(cur[, c("corpus", "species", "model", "metric", "current")], new,
             by = c("corpus", "species", "model", "metric"), all = TRUE)
  m$diff <- m$new - m$current
  tl <- if (length(tol) == 1 && is.null(names(tol))) rep(tol, nrow(m)) else {
    d <- if ("default_tol" %in% names(tol)) tol[["default_tol"]] else 1e-6
    ifelse(m$model %in% names(tol), tol[m$model], d)
  }
  m$tol <- unname(tl)
  m$status <- ifelse(is.na(m$new) & is.na(m$current), "both_missing",
              ifelse(is.na(m$new), "missing_new",
              ifelse(is.na(m$current), "missing_current",
              ifelse(abs(m$diff) <= m$tol, "same", "CHANGED"))))
  m[order(m$status != "CHANGED", m$corpus, m$model, m$species, m$metric), ]
}

#' Counts per corpus, model and status, with the median and largest absolute difference among compared rows.
summarise_corpus_regression <- function(reg) {
  g <- split(reg, list(reg$corpus, reg$model, reg$status), drop = TRUE)
  out <- do.call(rbind, lapply(g, function(x) {
    a <- abs(x$diff[is.finite(x$diff)])
    data.frame(corpus = x$corpus[1], model = x$model[1], status = x$status[1], n = nrow(x),
               n_species = length(unique(x$species)),
               median_abs_diff = if (length(a)) stats::median(a) else NA_real_,
               max_abs_diff = if (length(a)) max(a) else NA_real_)
  }))
  rownames(out) <- NULL
  out[order(out$corpus, out$model, out$status), ]
}
