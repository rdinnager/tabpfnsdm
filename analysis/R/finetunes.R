## The finetuned models of the rerun and which weights each project's scores depend on.

#' One row per finetuned model: name, kind, training sources, block-CV training, weights file.
finetune_manifest <- function(cfg) {
  src <- unlist(cfg$finetunes$survey_sources)
  wf <- function(m) file.path(cfg$paths$weights, paste0(m, ".pt"))
  rows <- list(
    data.frame(model = paste0("per_dataset_", src), kind = "per_dataset", sources = src, block_cv = FALSE),
    data.frame(model = "all_datasets", kind = "all_datasets", sources = paste(src, collapse = ","), block_cv = FALSE),
    data.frame(model = paste0("loo_", src), kind = "leave_one_out",
               sources = vapply(src, \(s) paste(setdiff(src, s), collapse = ","), ""), block_cv = FALSE),
    data.frame(model = "blk_all_datasets", kind = "all_datasets_block_cv", sources = paste(src, collapse = ","),
               block_cv = TRUE))
  if (isTRUE(cfg$finetunes$reptile_only))
    rows <- c(rows, list(data.frame(model = "reptile_only", kind = "reptile_only", sources = "reptile", block_cv = FALSE)))
  m <- do.call(rbind, rows)
  m$weights <- wf(m$model)
  rownames(m) <- NULL
  m
}

#' The finetuned models scored on one dataset: its own per-dataset model, the all-datasets model and
#' its leave-one-out model (survey test), and the block-CV-trained model (block test).
models_for_dataset <- function(manifest, dataset) {
  if (dataset == "reptile") return(manifest[manifest$model %in% c("reptile_only", "all_datasets"), ])
  manifest[manifest$model %in% c(paste0("per_dataset_", dataset), "all_datasets", paste0("loo_", dataset),
                                 "blk_all_datasets"), ]
}

#' Score every finetuned model that applies to a list of species. Needs the weights files.
finetuned_species_list <- function(species, corpus, manifest, device) {
  mm <- models_for_dataset(manifest, corpus)
  miss <- mm$weights[!file.exists(mm$weights)]
  if (length(miss)) stop("missing finetuned weights: ", paste(basename(miss), collapse = ", "))
  out <- lapply(seq_len(nrow(mm)), function(i) {
    regimes <- if (mm$block_cv[i]) "block" else c("survey", "block")
    tabpfn_species_list(species, corpus, regimes = regimes, device = device,
                        model = sub(paste0("_", corpus, "$"), "", mm$model[i]), weights = mm$weights[i])
  })
  do.call(rbind, out)
}
