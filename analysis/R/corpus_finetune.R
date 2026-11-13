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
  sp <- read_chunks(files)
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
