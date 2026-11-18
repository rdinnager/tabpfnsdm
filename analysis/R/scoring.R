## Fitting and scoring species, shared by the corpus, elith, sage and reptiles projects.
## Long format throughout: corpus, species, regime, model, metric, value.

long_scores <- function(corpus, species, regime, model, truth, pred, secs = NA_real_, n_train = NA_integer_) {
  s <- tabpfnsdm::score_sdm(truth, pred)
  data.frame(corpus = corpus, species = species, regime = regime, model = model,
             metric = s$.metric, value = s$.estimate, n_sites = sum(!is.na(pred)),
             secs = secs, n_train = n_train)
}

#' Per-site survey predictions of one species and model, one small file each (temp file, then rename), for
#' the paper's reliability diagrams and recording-effort analysis. `site` is the row of the species' survey
#' table, so coordinates join from the species data. Self-contained: shipped to the TabPFN process too.
write_site_preds <- function(dir, corpus, species, model, truth, pred) {
  if (is.null(dir)) return(invisible(NULL))
  dir.create(dir, recursive = TRUE, showWarnings = FALSE)
  y <- as.character(truth)
  d <- data.frame(corpus = corpus, species = species, model = model, site = seq_along(pred),
                  y = as.integer(y %in% c("1", "yes", "TRUE", "present")), p = as.numeric(pred))
  f <- file.path(dir, sprintf("%s__%s__%s.rds", corpus, gsub("[^A-Za-z0-9_.-]", "_", species), model))
  tmp <- paste0(f, ".tmp")
  saveRDS(d, tmp)
  if (!file.exists(tmp) || file.size(tmp) == 0) stop("empty write: ", tmp)
  file.rename(tmp, f)
  invisible(f)
}

#' Training and test rows of one species under a regime, or NULL when the regime cannot be built:
#' * "survey": all presence-background rows, scored at every survey site;
#' * "block": the species' block-CV fold over the survey sites;
#' * "holdout_random" / "holdout_spatial": the ordinary presence-background hold-outs of
#'   tabpfnsdm::holdout_splits() (the corpus rule: rows held out independently with p = 0.2, or
#'   2-degree blocks over presences and background taken until 20% of points are out), seeded on the
#'   species name; scored on the held-out presence and background rows, not the survey.
#' Self-contained (only tabpfnsdm:: calls): it is shipped to the separate TabPFN process.
regime_split <- function(sp, name, regime) {
  switch(regime,
    survey = list(train = sp$train, test = sp$test),
    ## simulated species: the biased hold-out drawn by the simulator
    holdout_biased = if (is.null(sp$holdout)) NULL else list(train = sp$train, test = sp$holdout),
    block = {
      ## the fold the paper scores for a species under block CV (one fold, chosen by species name)
      f <- if (is.null(sp$train_xy) || is.null(sp$test_xy)) NULL else
        tabpfnsdm::block_cv_folds(sp$train_xy, sp$test_xy, sp$train$occ, sp$test$occ, species = name)$chosen
      if (is.null(f)) NULL else list(train = sp$train[f$train, , drop = FALSE], test = sp$test[f$test, , drop = FALSE])
    },
    holdout_random = , holdout_spatial = {
      kind <- sub("^holdout_", "", regime)
      if (kind == "spatial" && is.null(sp$train_xy)) return(NULL)
      h <- tabpfnsdm::holdout_splits(sp$train, sp$train_xy, kind, species = name)
      if (is.null(h)) NULL else list(train = sp$train[h$train, , drop = FALSE], test = sp$train[h$test, , drop = FALSE])
    },
    stop("unknown regime: ", regime))
}

#' Classical models on one species, for each regime (see regime_split()). Factor predictors are kept
#' (as in the submission).
classical_species <- function(sp, name, corpus, models, regimes = c("survey", "block"), seed = 32639L,
                              rng_kind = "L'Ecuyer-CMRG", site_dir = NULL) {
  ## The revision's classical runner fitted inside furrr with `seed = 32639`, which switches each worker to
  ## the L'Ecuyer-CMRG generator; set.seed(32639) then gives a different stream than under R's default
  ## Mersenne-Twister. Using the same generator reproduces its RF scores exactly (checked on awt01).
  old <- RNGkind()[1]; RNGkind(rng_kind); on.exit(RNGkind(old), add = TRUE)
  out <- list()
  for (rg in regimes) {
    s <- regime_split(sp, name, rg)
    if (is.null(s)) next
    tr <- s$train; te <- s$test
    ## One model at a time, as the revision's runner did: a failure (GAM's "inner loop 3", glmnet's
    ## infeasible path, an MLP validation split with one class) must not take the other models with it.
    ## A failed model gives NA scores with n_sites = 0, so it shows in the scores rather than vanishing.
    for (m in models) {
      ## sp$gam_formula: a fixed GAM formula for the dataset (Elith et al.'s region formulas on disdat);
      ## NULL gives the automatic formula.
      ## secs: fitting the species and predicting its test rows, as the paper's timing (S17)
      t0 <- proc.time()[["elapsed"]]
      fit <- tryCatch(tabpfnsdm::fit_comparators(tr, models = m, seed = seed, gam_formula = sp$gam_formula),
                      error = function(e) { message(corpus, "/", name, " ", rg, " ", m, ": ", conditionMessage(e)); NULL })
      out[[length(out) + 1L]] <- if (is.null(fit)) {
        data.frame(corpus = corpus, species = name, regime = rg, model = m,
                   metric = c("roc_auc", "pr_auc", "calibration_slope"), value = NA_real_, n_sites = 0L,
                   secs = NA_real_, n_train = nrow(tr))
      } else {
        pr <- predict(fit, te)[[m]]
        if (rg == "survey") write_site_preds(site_dir, corpus, name, m, te$occ, pr)
        long_scores(corpus, name, rg, m, te$occ, pr, secs = proc.time()[["elapsed"]] - t0, n_train = nrow(tr))
      }
    }
  }
  if (length(out)) do.call(rbind, out) else NULL
}

classical_species_list <- function(species, corpus, models, regimes = c("survey", "block"), seed = 32639L,
                                   site_dir = NULL) {
  r <- lapply(names(species), \(s) classical_species(species[[s]], s, corpus, models, regimes, seed,
                                                     site_dir = site_dir))
  do.call(rbind, r)
}

#' Default (or finetuned / unbalanced) TabPFN on a list of species, in a fresh R process: Python's
#' PyTorch and R's torch (the MLP) cannot share one process on Windows.
tabpfn_species_list <- function(species, corpus, regimes = c("survey", "block"), device = "auto",
                                model = "default", weights = NULL, balanced = TRUE, site_dir = NULL) {
  callr::r(function(species, corpus, regimes, device, model, weights, balanced, split_fun, long_fun, site_dir,
                    site_fun) {
    out <- list()
    for (s in names(species)) {
      sp <- species[[s]]
      for (rg in regimes) {
        sx <- split_fun(sp, s, rg)
        if (is.null(sx)) next
        tr <- sx$train; te <- sx$test
        t0 <- proc.time()[["elapsed"]]
        fit <- tabpfnsdm::fit_tabpfn_sdm(tr, device = device, weights = weights, balanced = balanced)
        pr <- predict(fit, te)
        if (rg == "survey") site_fun(site_dir, corpus, s, model, te$occ, pr)
        out[[length(out) + 1L]] <- long_fun(corpus, s, rg, model, te$occ, pr,
                                            secs = proc.time()[["elapsed"]] - t0, n_train = nrow(tr))
      }
    }
    do.call(rbind, out)
  }, args = list(species = species, corpus = corpus, regimes = regimes, device = device, model = model,
                 weights = weights, balanced = balanced, split_fun = regime_split, long_fun = long_scores,
                 site_dir = site_dir, site_fun = write_site_preds),
  env = c(callr::rcmd_safe_env(), RETICULATE_PYTHON = Sys.getenv("RETICULATE_PYTHON"),
          R_LIBS = Sys.getenv("R_LIBS")), timeout = 7 * 24 * 3600)
}

#' Stop the pipeline when a corpus fails its data contract; return the check table otherwise.
#' `release = "auto"` takes the contract from the corpus's format: the v16 release (24 predictors, survey-site cells
#' checked) or the revision's legacy corpora (23 predictors, no site-cell check, coordinates optional).
check_corpus <- function(species, predictors = NULL, stop_on_fail = TRUE, release = "auto", ...) {
  chk <- tabpfnsdm::check_benchmark(species, predictors, release = release, ...)
  chk$corpus <- if (length(species)) species[[1]]$source else NA_character_
  chk$release <- attr(chk, "release")
  if (stop_on_fail && !attr(chk, "ok")) {
    bad <- chk[!chk$ok, ]
    stop(sprintf("corpus %s fails its data contract (%d checks): %s", chk$corpus[1], nrow(bad),
                 paste(utils::head(sprintf("%s/%s %s", bad$species, bad$check, bad$detail), 5), collapse = "; ")))
  }
  as.data.frame(chk)
}

chunk_names <- function(x, size) unname(split(x, ceiling(seq_along(x) / size)))

#' Piece k of n of a set of chunk files ("k/n", k = 1..n): every n-th chunk, starting at the k-th, in the files'
#' sorted order, so the n pieces partition the chunks. NULL or "" keeps them all.
chunk_piece <- function(files, piece = NULL) {
  if (is.null(piece) || !nzchar(piece)) return(files)
  kn <- as.integer(strsplit(as.character(piece), "/", fixed = TRUE)[[1]])
  if (length(kn) != 2 || anyNA(kn) || kn[2] < 1 || kn[1] < 1 || kn[1] > kn[2]) stop("piece must be \"k/n\" with 1 <= k <= n: ", piece)
  files <- sort(files)
  files[(seq_along(files) - 1L) %% kn[2] == kn[1] - 1L]
}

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
