## The corpus project's cross-dataset steps: the species split of every finetuning source, the finetunes trained on
## the finetuning species only, the per-dataset tuned random forest (R1.4) and the unbalanced TabPFN run (M5).
## Sources are the 15 survey corpora (this project's chunk files) and, when their projects have run, the Elith et al.
## benchmark (elith) and the SAGE corpus (sage), read from their chunk files.
## Ported from TabPFN-SDM/scripts/run_e4_combined.R (load_survey_source(): the 15% rule), R/make_species_split.R and
## scripts/make_species_split_v3.R (the Elith et al. three-way split), hpc/jobs/e7-arms.sh, e7-loo.sh, e7-blk.sh (the
## finetunes), scripts/run_rf_tune_corpus.R (tuned RF) and the M5 job (unbalanced TabPFN).

#' A file list with content hashes, so that a target reading the files reruns when they change.
file_index <- function(files) data.frame(file = as.character(files), md5 = unname(tools::md5sum(as.character(files))))

#' Chunk files of the other finetuning sources (Elith et al., SAGE), when their projects have written them.
other_source_chunks <- function(cfg) {
  dirs <- c(out_path(cfg, "elith", "chunks"), out_path(cfg, "sage", "chunks"))
  sort(unlist(lapply(dirs, \(d) list.files(d, pattern = "_chunk[0-9]+[.]rds$", full.names = TRUE))))
}

#' Read chunk files into one named species list (names made unique across sources as "source::species").
read_chunks <- function(files) {
  out <- list()
  for (f in files) {
    sp <- readRDS(f)
    for (s in names(sp)) {
      x <- sp[[s]]
      x$source <- x$source %||% "unknown"
      x$species <- s
      out[[paste0(x$source, "::", s)]] <- x
    }
  }
  out
}

#' The species split of every source: the 15% rule for the survey corpora and SAGE (species sorted by name, so the
#' draw does not depend on file order), the stratified three-way split for the Elith et al. benchmark. Species
#' without both survey classes are left out of the draw (they cannot be scored) and marked "unscored".
split_from_chunks <- function(files, frac = 0.15, seed = 32639L) {
  sp <- read_chunks(files)
  src <- vapply(sp, `[[`, "", "source")
  two <- vapply(sp, \(x) length(unique(as.character(x$test$occ))) == 2, TRUE)
  out <- lapply(sort(unique(src)), function(s) {
    k <- which(src == s)
    nm <- vapply(sp[k], `[[`, "", "species")
    if (s == "disdat") {
      np <- vapply(sp[k], \(x) sum(as.character(x$train$occ) %in% c("1", "yes")), 0)
      rg <- vapply(sp[k], \(x) x$region %||% toupper(sub("[0-9]+$", "", x$species)), "")
      d <- tabpfnsdm::species_split(nm, "stratified", n_pres = np, region = rg, seed = seed)
    } else {
      ok <- two[k]
      d <- rbind(tabpfnsdm::species_split(sort(nm[ok]), "random", frac = frac, seed = seed)[, c("species", "role")],
                 if (any(!ok)) data.frame(species = nm[!ok], role = "unscored"))
    }
    cbind(corpus = s, d[, c("species", "role")])
  })
  do.call(rbind, out)
}

#' Keep only the species with a scored role (the set-aside species), as a species list keyed by species name.
scored_species <- function(species, corpus, split, roles = "validation") {
  keep <- split$species[split$corpus == corpus & split$role %in% roles]
  species[names(species) %in% keep]
}

#' One species as a hold-out finetuning task (Russell 2026-11-17: the mirror of the survey finetunes). The context is
#' the species' presence-background rows outside its hold-out and the query is the held-out presence-background rows,
#' split by the same tabpfnsdm::holdout_splits() call, seed and species name the hold-out evaluation uses
#' (regime_split()), so the model learns to predict exactly what the hold-out regimes score. NULL when the species
#' has no valid hold-out (too few presences), as in evaluation.
holdout_task <- function(x, kind = c("spatial", "random")) {
  kind <- match.arg(kind)
  if (kind == "spatial" && is.null(x$train_xy)) return(NULL)
  h <- tabpfnsdm::holdout_splits(x$train, x$train_xy, kind, species = x$species)
  if (is.null(h)) return(NULL)
  xy <- x$train_xy
  list(train = x$train[h$train, , drop = FALSE], test = x$train[h$test, , drop = FALSE],
       train_xy = if (!is.null(xy)) xy[h$train, , drop = FALSE], test_xy = if (!is.null(xy)) xy[h$test, , drop = FALSE],
       source = x$source, species = x$species)
}

#' Train one finetuned model on the finetuning species of its sources. Settings come from the corpus section of the
#' configuration (`finetune:`); the all-datasets and leave-one-out models give every source an equal share of
#' `total` tasks per epoch, refilled from the whole pool (`cap_sources`), the per-dataset models duplicate their
#' species up to `target_per_source`.
train_finetune <- function(row, files, split, S, device = "auto") {
  srcs <- strsplit(row$sources, ",", fixed = TRUE)[[1]]
  sp <- read_chunks(files)
  ft <- split[split$role == "finetune" & split$corpus %in% srcs, ]
  sp <- sp[paste0(ft$corpus, "::", ft$species)]
  sp <- sp[!vapply(sp, is.null, TRUE)]
  ## hold-out finetunes (manifest column `holdout`): each species' task becomes its presence-background hold-out
  ho <- if (is.null(row$holdout) || is.na(row$holdout)) "" else as.character(row$holdout)
  if (nzchar(ho)) {
    sp <- lapply(sp, holdout_task, kind = ho)
    sp <- sp[!vapply(sp, is.null, TRUE)]
  }
  if (!length(sp)) stop("no finetuning species for ", row$model)
  F <- S$finetune %||% list()
  multi <- row$kind != "per_dataset"
  args <- list(species = sp, output = row$weights, device = F$device %||% device,
               block_cv = isTRUE(row$block_cv), cap_sources = multi,
               target_per_source = if (multi) max(1L, as.integer(floor((F$total %||% 2258L) / length(srcs))))
                                   else as.integer(F$target_per_source %||% 2270L))
  for (k in intersect(c("epochs", "lr", "grad_accum", "max_context", "max_query", "max_steps", "checkpoint"), names(F)))
    args[[k]] <- F[[k]]
  dir.create(dirname(row$weights), recursive = TRUE, showWarnings = FALSE)
  as.character(do.call(tabpfnsdm::finetune_tabpfn_sdm, args))
}

#' R1.4: tune random forest on one source's finetuning species (tabpfnsdm::tune_rf(), the 27-setting grid).
rf_tune_source <- function(files, split, source, n_select = 20L) {
  ## read only this source's chunk files (all sources at once in every parallel worker ran a 192 G node out of
  ## memory, 2026-11-17); chunk files are named <source>_chunkNNNN.rds
  own <- files[startsWith(basename(files), paste0(source, "_chunk"))]
  sp <- read_chunks(if (length(own)) own else files)
  ft <- split[split$role == "finetune" & split$corpus == source, ]
  sel <- sp[paste0(ft$corpus, "::", ft$species)]
  sel <- sel[!vapply(sel, is.null, TRUE)]
  names(sel) <- vapply(sel, `[[`, "", "species")
  r <- tabpfnsdm::tune_rf(sel, n_select = n_select)
  list(source = source, chosen = r$chosen, summary = cbind(source = source, r$summary))
}

#' The tuned random forest on a list of (scored) species, survey test; model "rf_tuned".
rf_tuned_species_list <- function(species, corpus, tuned, seed = 32639L) {
  st <- NULL
  for (t in tuned) if (identical(t$source, corpus)) st <- t$chosen
  if (is.null(st) || !length(species)) return(NULL)
  out <- lapply(names(species), function(s) {
    x <- species[[s]]
    t0 <- proc.time()[["elapsed"]]
    fit <- tryCatch(tabpfnsdm::fit_comparators(x$train, models = "rf", rf_setting = st, seed = seed), error = \(e) NULL)
    if (is.null(fit)) return(data.frame(corpus = corpus, species = s, regime = "survey", model = "rf_tuned",
                                        metric = c("roc_auc", "pr_auc", "calibration_slope"), value = NA_real_,
                                        n_sites = 0L, secs = NA_real_, n_train = nrow(x$train)))
    long_scores(corpus, s, "survey", "rf_tuned", x$test$occ, predict(fit, x$test)$rf,
                secs = proc.time()[["elapsed"]] - t0, n_train = nrow(x$train))
  })
  do.call(rbind, out)
}

## ---- Steps the v16 rerun ran as stand-alone Vulcan jobs (hpc/jobs/v16/ft-cross.R, ft-loo-all.R, rf-species.R in the
## private repo), ported here so the corpus project produces them (2026-11-28).

#' Supplement S20 (transfer between datasets): every OTHER dataset's per-dataset finetune scored on this corpus's
#' set-aside species, survey and block tests. Model labels keep the source, "per_dataset_<source>", so the cross
#' matrix can be built; the corpus's own per-dataset finetune is the diagonal (from `finetuned`).
cross_species_list <- function(species, corpus, manifest, device, regimes = c("survey", "block")) {
  mm <- manifest[manifest$kind == "per_dataset" & !manifest$block_cv & manifest$holdout %in% c("", NA) &
                   manifest$sources != corpus, ]
  if (!nrow(mm) || !length(species)) return(NULL)
  miss <- mm$weights[!file.exists(mm$weights)]
  if (length(miss)) stop("missing finetuned weights: ", paste(basename(miss), collapse = ", "))
  do.call(rbind, lapply(seq_len(nrow(mm)), \(i) tabpfn_species_list(species, corpus, regimes = regimes, device = device,
                                                                     model = mm$model[i], weights = mm$weights[i])))
}

#' Results 3.1 / Supplement S22 and S16 ("on the 3,747 finetuning species of the datasets withheld from it"): the
#' leave-one-out finetune loo_<corpus> never saw any species of `corpus`, so it is also scored on the corpus's
#' finetuning species (the ones not set aside), all four regimes, model "loo".
loo_all_species_list <- function(species, corpus, manifest, device,
                                 regimes = c("survey", "block", "holdout_random", "holdout_spatial"), site_dir = NULL) {
  mm <- manifest[manifest$model == paste0("loo_", corpus) & !manifest$block_cv & manifest$holdout %in% c("", NA), ]
  if (!nrow(mm) || !length(species)) return(NULL)
  finetuned_species_list(species, corpus, mm, device, regimes = regimes, site_dir = site_dir)
}

#' Supplement S15 (Random Forest tuned per species on its own spatial hold-out; survey labels never used):
#' tabpfnsdm::tune_rf_species() picks one of the 27 settings on the species' spatial presence-background hold-out,
#' and the chosen setting is fitted and scored on the survey and block tests, model "rf_tuned_species".
rf_species_list <- function(species, corpus, regimes = c("survey", "block"), seed = 32639L) {
  out <- lapply(names(species), function(s) {
    x <- species[[s]]
    tu <- tabpfnsdm::tune_rf_species(x$train, x$train_xy, s)
    ch <- if (is.null(tu$chosen)) "none" else tu$chosen$setting
    sc <- do.call(rbind, lapply(regimes, function(rg) {
      z <- regime_split(x, s, rg)
      if (is.null(z)) return(NULL)
      if (is.null(tu$chosen)) return(data.frame(corpus = corpus, species = s, regime = rg, model = "rf_tuned_species",
                                                metric = c("roc_auc", "pr_auc", "calibration_slope"), value = NA_real_,
                                                n_sites = 0L, secs = NA_real_, n_train = nrow(z$train)))
      t1 <- proc.time()[["elapsed"]]
      fit <- tabpfnsdm::fit_comparators(z$train, models = "rf", rf_setting = tu$chosen, seed = seed)
      long_scores(corpus, s, rg, "rf_tuned_species", z$test$occ, predict(fit, z$test)$rf,
                  secs = proc.time()[["elapsed"]] - t1, n_train = nrow(z$train))
    }))
    if (is.null(sc)) return(NULL)
    sc$chosen <- ch
    sc
  })
  do.call(rbind, out)
}

#' Section 3.4 / Supplement S12 (finetuning on the hold-out): the hold-out finetunes (config finetunes: holdout:),
#' ho_per_dataset_<corpus>, ho_all_datasets and ho_loo_<corpus>, scored like the survey finetunes on the set-aside
#' species, all four regimes; model labels "ho_per_dataset", "ho_all_datasets", "ho_loo". (The v16 rerun scored them
#' with hpc/jobs/v16/ft-score.R in its hold-out mode.)
holdout_ft_species_list <- function(species, corpus, manifest, device,
                                    regimes = c("survey", "block", "holdout_random", "holdout_spatial"), site_dir = NULL) {
  mm <- manifest[manifest$model %in% paste0("ho_", c(paste0("per_dataset_", corpus), "all_datasets", paste0("loo_", corpus))), ]
  if (!nrow(mm) || !length(species)) return(NULL)
  miss <- mm$weights[!file.exists(mm$weights)]
  if (length(miss)) stop("missing hold-out finetune weights: ", paste(basename(miss), collapse = ", "))
  do.call(rbind, lapply(seq_len(nrow(mm)), \(i) tabpfn_species_list(species, corpus, regimes = regimes, device = device,
    model = sub(paste0("_", corpus, "$"), "", mm$model[i]), weights = mm$weights[i], site_dir = site_dir)))
}
