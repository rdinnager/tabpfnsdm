## Fitting and scoring species, shared by the corpus, elith, sage and reptiles projects.
## Long format throughout: corpus, species, regime, model, metric, value.

long_scores <- function(corpus, species, regime, model, truth, pred) {
  s <- tabpfnsdm::score_sdm(truth, pred)
  data.frame(corpus = corpus, species = species, regime = regime, model = model,
             metric = s$.metric, value = s$.estimate, n_sites = sum(!is.na(pred)))
}

## The fold the paper scores for a species under block CV (one fold, chosen by species name).
species_fold <- function(sp, key) {
  if (is.null(sp$train_xy) || is.null(sp$test_xy)) return(NULL)
  tabpfnsdm::block_cv_folds(sp$train_xy, sp$test_xy, sp$train$occ, sp$test$occ, species = key)$chosen
}

#' Classical models on one species, for each regime: "survey" (all training rows, every site)
#' and "block" (the species' block-CV fold). Factor predictors are kept (as in the submission).
classical_species <- function(sp, name, corpus, models, regimes = c("survey", "block"), seed = 32639L,
                              rng_kind = "L'Ecuyer-CMRG") {
  ## The revision's classical runner fitted inside furrr with `seed = 32639`, which switches each worker to
  ## the L'Ecuyer-CMRG generator; set.seed(32639) then gives a different stream than under R's default
  ## Mersenne-Twister. Using the same generator reproduces its RF scores exactly (checked on awt01).
  old <- RNGkind()[1]; RNGkind(rng_kind); on.exit(RNGkind(old), add = TRUE)
  out <- list()
  for (rg in regimes) {
    tr <- sp$train; te <- sp$test
    if (rg == "block") {
      f <- species_fold(sp, name)
      if (is.null(f)) next
      tr <- tr[f$train, , drop = FALSE]; te <- te[f$test, , drop = FALSE]
    }
    ## One model at a time, as the revision's runner did: a failure (GAM's "inner loop 3", glmnet's
    ## infeasible path, an MLP validation split with one class) must not take the other models with it.
    ## A failed model gives NA scores with n_sites = 0, so it shows in the scores rather than vanishing.
    for (m in models) {
      ## sp$gam_formula: a fixed GAM formula for the dataset (Elith et al.'s region formulas on disdat);
      ## NULL gives the automatic formula.
      fit <- tryCatch(tabpfnsdm::fit_comparators(tr, models = m, seed = seed, gam_formula = sp$gam_formula),
                      error = function(e) { message(corpus, "/", name, " ", rg, " ", m, ": ", conditionMessage(e)); NULL })
      out[[length(out) + 1L]] <- if (is.null(fit)) {
        data.frame(corpus = corpus, species = name, regime = rg, model = m,
                   metric = c("roc_auc", "pr_auc", "calibration_slope"), value = NA_real_, n_sites = 0L)
      } else long_scores(corpus, name, rg, m, te$occ, predict(fit, te)[[m]])
    }
  }
  if (length(out)) do.call(rbind, out) else NULL
}

classical_species_list <- function(species, corpus, models, regimes = c("survey", "block"), seed = 32639L) {
  r <- lapply(names(species), \(s) classical_species(species[[s]], s, corpus, models, regimes, seed))
  do.call(rbind, r)
}

#' Default (or finetuned / unbalanced) TabPFN on a list of species, in a fresh R process: Python's
#' PyTorch and R's torch (the MLP) cannot share one process on Windows.
tabpfn_species_list <- function(species, corpus, regimes = c("survey", "block"), device = "auto",
                                model = "default", weights = NULL, balanced = TRUE) {
  callr::r(function(species, corpus, regimes, device, model, weights, balanced, fold_fun, long_fun) {
    out <- list()
    for (s in names(species)) {
      sp <- species[[s]]
      for (rg in regimes) {
        tr <- sp$train; te <- sp$test
        if (rg == "block") {
          f <- fold_fun(sp, s)
          if (is.null(f)) next
          tr <- tr[f$train, , drop = FALSE]; te <- te[f$test, , drop = FALSE]
        }
        fit <- tabpfnsdm::fit_tabpfn_sdm(tr, device = device, weights = weights, balanced = balanced)
        out[[length(out) + 1L]] <- long_fun(corpus, s, rg, model, te$occ, predict(fit, te))
      }
    }
    do.call(rbind, out)
  }, args = list(species = species, corpus = corpus, regimes = regimes, device = device, model = model,
                 weights = weights, balanced = balanced, fold_fun = species_fold, long_fun = long_scores),
  env = c(callr::rcmd_safe_env(), RETICULATE_PYTHON = Sys.getenv("RETICULATE_PYTHON"),
          R_LIBS = Sys.getenv("R_LIBS")), timeout = 7 * 24 * 3600)
}

#' Stop the pipeline when a corpus fails its data contract; return the check table otherwise.
check_corpus <- function(species, predictors = NULL, stop_on_fail = TRUE) {
  chk <- tabpfnsdm::check_benchmark(species, predictors %||% tabpfnsdm::benchmark_predictors())
  chk$corpus <- if (length(species)) species[[1]]$source else NA_character_
  if (stop_on_fail && !attr(chk, "ok")) {
    bad <- chk[!chk$ok, ]
    stop(sprintf("corpus %s fails its data contract (%d checks): %s", chk$corpus[1], nrow(bad),
                 paste(utils::head(sprintf("%s/%s %s", bad$species, bad$check, bad$detail), 5), collapse = "; ")))
  }
  as.data.frame(chk)
}

chunk_names <- function(x, size) unname(split(x, ceiling(seq_along(x) / size)))

#' Write a dataset's species to small chunk files, one per branch, so that a worker receives only its
#' chunk (shipping a whole corpus to every worker crashed the crew workers on the 325 MB Elith et al.
#' bundle, and the rebuilt corpora are several GB each). Returns the file paths.
write_species_chunks <- function(species, dir, label, size) {
  dir.create(dir, recursive = TRUE, showWarnings = FALSE)
  old <- list.files(dir, pattern = paste0("^", label, "_chunk[0-9]+[.]rds$"), full.names = TRUE)
  unlink(old)
  ch <- chunk_names(names(species), size)
  vapply(seq_along(ch), function(i) {
    f <- file.path(dir, sprintf("%s_chunk%04d.rds", label, i))
    tmp <- paste0(f, ".tmp")
    saveRDS(species[ch[[i]]], tmp)
    if (!file.exists(tmp) || file.size(tmp) == 0) stop("empty write: ", tmp)
    file.rename(tmp, f)
    f
  }, character(1))
}
