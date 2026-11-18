## The finetuned models of the rerun and which weights each project's scores depend on.

#' One row per finetuned model: name, kind, training sources, block-CV training, weights file. `sources` overrides
#' the configured survey sources (the corpus project passes the sources whose species data exist, e.g. in a toy run).
finetune_manifest <- function(cfg, sources = NULL) {
  src <- sources %||% unlist(cfg$finetunes$survey_sources)
  wf <- function(m) file.path(cfg$paths$weights, paste0(m, ".pt"))
  rows <- list(
    data.frame(model = paste0("per_dataset_", src), kind = "per_dataset", sources = src, block_cv = FALSE),
    data.frame(model = "all_datasets", kind = "all_datasets", sources = paste(src, collapse = ","), block_cv = FALSE),
    data.frame(model = paste0("loo_", src), kind = "leave_one_out",
               sources = vapply(src, \(s) paste(setdiff(src, s), collapse = ","), ""), block_cv = FALSE),
    data.frame(model = "blk_all_datasets", kind = "all_datasets_block_cv", sources = paste(src, collapse = ","),
               block_cv = TRUE),
    ## the leave-one-out models trained with block CV, as hpc/jobs/e7-blk.sh did (Table 1, block rows)
    data.frame(model = paste0("blk_loo_", src), kind = "leave_one_out_block_cv",
               sources = vapply(src, \(s) paste(setdiff(src, s), collapse = ","), ""), block_cv = TRUE))
  if (isTRUE(cfg$finetunes$reptile_only))
    rows <- c(rows, list(data.frame(model = "reptile_only", kind = "reptile_only", sources = "reptile", block_cv = FALSE)))
  m <- do.call(rbind, rows)
  m$holdout <- ""
  ## hold-out finetunes (config finetunes: holdout: spatial|random): the same per-dataset, all-datasets and
  ## leave-one-out models, trained to predict each species' presence-background hold-out instead of its survey
  ## (Russell 2026-11-17), named ho_<model>
  ho <- cfg$finetunes$holdout %||% ""
  if (nzchar(ho)) {
    h <- m[!m$block_cv & m$kind %in% c("per_dataset", "all_datasets", "leave_one_out"), ]
    h$model <- paste0("ho_", h$model); h$holdout <- ho
    m <- rbind(m, h)
  }
  m$weights <- wf(m$model)
  rownames(m) <- NULL
  m
}

#' The finetuned models scored on one dataset: its own per-dataset model, the all-datasets model and
#' its leave-one-out model (survey test), and the two block-CV-trained models (all datasets, and the one leaving it
#' out; block test).
models_for_dataset <- function(manifest, dataset) {
  if (dataset == "reptile") return(manifest[manifest$model %in% c("reptile_only", "all_datasets"), ])
  manifest[manifest$model %in% c(paste0("per_dataset_", dataset), "all_datasets", paste0("loo_", dataset),
                                 "blk_all_datasets", paste0("blk_loo_", dataset)), ]
}

#' Score every finetuned model that applies to a list of species. Needs the weights files. The block-CV-trained
#' model is scored under block CV only; the others on every regime in `regimes` (the hold-outs feed the paper's
#' hold-out-versus-survey comparison).
finetuned_species_list <- function(species, corpus, manifest, device,
                                   regimes = c("survey", "block", "holdout_random", "holdout_spatial"),
                                   site_dir = NULL) {
  mm <- models_for_dataset(manifest, corpus)
  miss <- mm$weights[!file.exists(mm$weights)]
  if (length(miss)) stop("missing finetuned weights: ", paste(basename(miss), collapse = ", "))
  out <- lapply(seq_len(nrow(mm)), function(i) {
    rg <- if (mm$block_cv[i]) intersect("block", regimes) else regimes
    tabpfn_species_list(species, corpus, regimes = rg, device = device,
                        model = sub(paste0("_", corpus, "$"), "", mm$model[i]), weights = mm$weights[i],
                        site_dir = site_dir)
  })
  do.call(rbind, out)
}
