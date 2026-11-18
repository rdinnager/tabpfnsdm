## Helpers for the "sage" and "reptiles" projects: settings, the SAGE-benchmark scoring job, the scores tables and the
## regression checks against the corpora the revision used.

## ---- settings ----------------------------------------------------------------------------------------------------
#' The `sage:` / `reptiles:` section of the configuration, with paths overridable by environment variables.
project_settings <- function(cfg, project) {
  S <- cfg[[project]] %||% list()
  env <- switch(project,
    sage = c(dir = "TABPFNSDM_SAGE_DIR", deepsdm_predictions = "TABPFNSDM_SAGE_DEEPSDM",
             reference_corpus = "TABPFNSDM_SAGE_REFERENCE", reference_coords = "TABPFNSDM_SAGE_REFERENCE_COORDS"),
    reptiles = c(occurrences = "TABPFNSDM_REPTILE_OCC", ranges = "TABPFNSDM_REPTILE_RANGES",
                 chelsa_dir = "TABPFNSDM_CHELSA_DIR", reference_corpus = "TABPFNSDM_REPTILE_REFERENCE",
                 env_cells = "TABPFNSDM_REPTILE_ENV"))
  for (k in names(env)) {
    v <- Sys.getenv(env[[k]])
    if (nzchar(v)) S[[k]] <- v
  }
  if (project == "sage") {
    ## TABPFNSDM_SAGE_SPECIES: "all", a count ("100") or a 0-based range ("450-549"); TABPFNSDM_SAGE_MODELS: "default,all_datasets"
    v <- Sys.getenv("TABPFNSDM_SAGE_SPECIES")
    if (nzchar(v)) S$benchmark_species <- if (v == "all") "all" else as.integer(strsplit(v, "-", fixed = TRUE)[[1]])
    v <- Sys.getenv("TABPFNSDM_SAGE_MODELS")
    if (nzchar(v)) S$benchmark_models <- trimws(strsplit(v, ",", fixed = TRUE)[[1]])
  }
  S
}

has_file <- function(p) !is.null(p) && length(p) == 1 && nzchar(p) && file.exists(p)

## ---- the SAGE benchmark ------------------------------------------------------------------------------------------
#' The finetuned models scored on SAGE's own benchmark: `list(name = weights path)`, default TabPFN as NULL.
sage_bench_models <- function(manifest, names, weights_needed = TRUE) {
  out <- list()
  for (m in names) {
    if (m == "default") { out["default"] <- list(NULL); next }
    w <- manifest$weights[manifest$model == m]
    if (!length(w)) stop("no finetuned model '", m, "' in the manifest")
    if (weights_needed && !file.exists(w)) stop("missing finetuned weights for '", m, "': ", w)
    out[[m]] <- w
  }
  out
}

#' One job of SAGE's benchmark (`job_size` species, as SAGE's own runs grouped them): SAGE's training draws, then
#' TabPFN (default and finetuned) predicting the in-range test plots. Runs in its own R process (Python's PyTorch
#' and R's torch cannot share one) and writes one file per job (temporary file, then rename), so a stopped run
#' resumes at the next job.
sage_bench_job <- function(dir, ids, models, out_file, draw = "sage", job_size = 50L, device = "auto") {
  dir.create(dirname(out_file), recursive = TRUE, showWarnings = FALSE)
  ## resume across stores (e.g. the parallel array in hpc/sage_benchmark.sh): a finished job file for the same
  ## species and models is kept, not recomputed (files are only ever written whole, by temp + rename)
  if (file.exists(out_file)) {
    old <- tryCatch(readRDS(out_file), error = function(e) NULL)
    if (!is.null(old) && identical(as.integer(vapply(old, `[[`, numeric(1), "species_id")), as.integer(ids)) &&
        all(vapply(old, function(s) setequal(names(s$pred), names(models)), logical(1)))) return(out_file)
  }
  callr::r(function(dir, ids, models, out_file, draw, job_size, device) withCallingHandlers({
    st <- tabpfnsdm::sage_benchmark_setup(dir)
    dr <- tabpfnsdm::sage_benchmark_draws(st, ids, draw = draw, job_size = job_size)
    X <- tabpfnsdm::sage_benchmark_predictors(st)
    res <- lapply(dr, function(d) {
      dat <- tabpfnsdm::sage_benchmark_data(st, d, X)
      t0 <- proc.time()[["elapsed"]]
      pred <- lapply(models, function(w)
        stats::predict(tabpfnsdm::fit_tabpfn_sdm(dat$train, device = device, weights = w), dat$test))
      list(species_id = d$species_id, test_rows = dat$test_rows, y = dat$test$occ, pred = pred,
           n_pres = length(d$pres), n_bg = length(d$bg), secs = proc.time()[["elapsed"]] - t0)
    })
    dir.create(dirname(out_file), recursive = TRUE, showWarnings = FALSE)
    tmp <- paste0(out_file, ".tmp")
    saveRDS(res, tmp)
    if (!file.exists(tmp) || file.size(tmp) == 0) stop("empty write: ", tmp)
    file.rename(tmp, out_file)
    out_file
  }, error = function(e) {
    ## a Python exception carries objects the parent cannot unserialise, which callr reports as "R crashed";
    ## print the real message to the job's log and re-raise it as a plain error
    message("[sage job ", ids[1], "] ", conditionMessage(e))
    stop(paste0("sage job ", ids[1], ": ", conditionMessage(e)), call. = FALSE)
  }),
  args = list(dir = dir, ids = ids, models = models, out_file = out_file, draw = draw, job_size = job_size,
              device = device),
  env = c(callr::rcmd_safe_env(), RETICULATE_PYTHON = Sys.getenv("RETICULATE_PYTHON"), R_LIBS = Sys.getenv("R_LIBS")),
  stdout = paste0(out_file, ".log"), stderr = "2>&1",
  timeout = 7 * 24 * 3600)
}

#' Score the benchmark job files with SAGE's evaluator: long table species, model, metric, value.
sage_bench_scores <- function(files) {
  do.call(rbind, lapply(files, function(f) do.call(rbind, lapply(readRDS(f), function(s) {
    do.call(rbind, lapply(names(s$pred), function(m) data.frame(
      species = s$species_id, model = m, metric = c("auroc", "auprg"),
      value = c(tabpfnsdm::sage_auroc(s$y, s$pred[[m]]), tabpfnsdm::sage_auprg(s$y, s$pred[[m]])))))
  }))))
}

#' The DeepSDM (or any multi-species model) from its predictions in SAGE's format, scored the same way.
sage_predictions_scores <- function(setup, path, model = "deepsdm") {
  P <- tabpfnsdm::sage_read_predictions(path)
  Tm <- tabpfnsdm::sage_test_targets(setup)
  if (!identical(dim(P), dim(Tm))) stop("predictions ", paste(dim(P), collapse = "x"), " do not match SAGE's test targets ",
                                        paste(dim(Tm), collapse = "x"))
  s <- tabpfnsdm::sage_evaluate(P, Tm)
  rbind(data.frame(species = seq_len(nrow(s)) - 1L, model = model, metric = "auroc", value = s$auroc),
        data.frame(species = seq_len(nrow(s)) - 1L, model = model, metric = "auprg", value = s$auprg))
}

#' Add the species' name, training records and whether it is in the SAGE corpus (whose survey labels are SAGE's
#' test plots, so a model finetuned on the corpus has seen them).
sage_annotate <- function(scores, setup, corpus_names) {
  scores$species_name <- setup$species$species_name[scores$species + 1L]
  scores$n_records <- setup$n_records[scores$species + 1L]
  scores$in_corpus <- scores$species_name %in% corpus_names
  scores
}

#' The paper's SAGE comparisons: macro scores, paired differences by record class, slopes on log10 records.
#' Models trained on the SAGE corpus (all_datasets, per_dataset_sage) are compared on the species outside it.
sage_comparisons <- function(scores, theil = TRUE) {
  saw_corpus <- c("all_datasets", "per_dataset_sage", "blk_all_datasets")
  models <- unique(scores$model)
  outside <- unique(scores$species[!scores$in_corpus])
  macro <- do.call(rbind, lapply(models, function(m) {
    s <- scores[scores$model == m, ]
    w <- stats::reshape(s[, c("species", "metric", "value", "in_corpus")], idvar = c("species", "in_corpus"),
                        timevar = "metric", direction = "wide")
    names(w) <- sub("^value[.]", "", names(w))
    rbind(cbind(model = m, species_set = "all", tabpfnsdm::sage_macro(w)),
          cbind(model = m, species_set = "outside_corpus", tabpfnsdm::sage_macro(w[!w$in_corpus, ])))
  }))
  pairs <- Filter(\(p) all(p %in% models), list(c("default", "deepsdm"), c("all_datasets", "deepsdm"),
                                                 c("all_datasets", "default"), c("loo_sage", "deepsdm"),
                                                 c("loo_sage", "default")))
  paired <- do.call(rbind, lapply(pairs, function(p) do.call(rbind, lapply(c("auroc", "auprg"), function(mt) {
    sp <- if (any(p %in% saw_corpus)) outside else NULL
    cbind(species_set = if (is.null(sp)) "all" else "outside_corpus", tabpfnsdm::sage_paired(scores, p[1], p[2], mt, sp))
  }))))
  slopes <- do.call(rbind, lapply(c("auroc", "auprg"), \(mt) tabpfnsdm::sage_slopes(scores, models, pairs, mt, theil = theil)))
  list(macro = macro, paired = paired, slopes = slopes)
}

#' Mean and median per model and metric over the held-out reptile species (the paper quotes mean ROC-AUC).
reptile_summary <- function(scores) {
  s <- scores[is.finite(scores$value), ]
  do.call(rbind, lapply(split(s, list(s$model, s$metric), drop = TRUE), function(x)
    data.frame(model = x$model[1], metric = x$metric[1], n_species = nrow(x), mean = mean(x$value),
               median = stats::median(x$value))))
}

## ---- regression checks against the revision's corpora --------------------------------------------------------------
same_frame <- function(a, b) isTRUE(all.equal(as.data.frame(a), as.data.frame(b), check.attributes = FALSE, tolerance = 0))

#' The SAGE corpus rebuilt from the raw download against the revision's `sage.rds` (+ `sage_coords.rds`).
sage_check_reference <- function(built, ref, coords = NULL) {
  old <- readRDS(ref); oc <- if (has_file(coords)) readRDS(coords) else NULL
  do.call(rbind, lapply(union(names(old), names(built)), function(s) {
    o <- old[[s]]; n <- built[[s]]
    data.frame(species = s, in_reference = !is.null(o), in_rebuilt = !is.null(n),
               train = !is.null(o) && !is.null(n) && same_frame(o$survey$train, n$train),
               test = !is.null(o) && !is.null(n) && same_frame(o$survey$test, n$test),
               coords = is.null(oc) || (!is.null(n) && !is.null(oc[[s]]) && same_frame(oc[[s]]$train, n$train_xy) &&
                                          same_frame(oc[[s]]$test, n$test_xy)))
  }))
}

#' The reptile corpus rebuilt from raw downloads against the revision's `reptile_corpus.rds` (E2).
reptile_check_reference <- function(built, ref) {
  C <- readRDS(ref)
  one <- function(new, old, set) do.call(rbind, lapply(union(names(old), names(new)), function(s) data.frame(
    set = set, species = s, in_reference = !is.null(old[[s]]), in_rebuilt = !is.null(new[[s]]),
    train = !is.null(old[[s]]) && !is.null(new[[s]]) && same_frame(new[[s]]$train, old[[s]]$train),
    test = !is.null(old[[s]]) && !is.null(new[[s]]) && same_frame(new[[s]]$test, old[[s]]$test))))
  rbind(one(built$finetune, C$finetune, "finetune"), one(built$holdout, C$holdout, "holdout"))
}

summarise_check <- function(x) {
  v <- setdiff(names(x)[vapply(x, is.logical, logical(1))], character())
  data.frame(check = v, n_true = vapply(v, \(k) sum(x[[k]]), 0), n = nrow(x))
}
