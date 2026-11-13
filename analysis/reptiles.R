## Project "reptiles": the reptile range-map corpus, used for validation only (Russell, 2026-11-12), built from the
## user's own downloads: GBIF reptile records and expert range polygons (IUCN / GARD; licensed: nothing derived from
## them goes into the repository or the public release).
##
##   build:   records cleaned and thinned to CHELSA's 30" grid, CHELSA extracted at every recorded cell, 800 species
##            drawn by presence-count decile, 600 of them (by decile) for the reptile-only finetune and the rest held
##            out; each species trains on its presence cells and half its target-group background and is tested on
##            the other half, labelled by its range polygon (tabpfnsdm::build_reptile_corpus()). Checked row for row
##            against the revision's corpus when that file is given.
##   scoring: default TabPFN, the reptile-only finetune and the all-datasets finetune on the held-out species
##            (models_for_dataset(manifest, "reptile")), ROC-AUC, PR-AUC and calibration slope.
##   also:    every GBIF reptile record's coordinates, as the effort points of the simulation project
##            (output/reptiles/reptile_occurrences.parquet; point simulation: effort_points at it).
##
## Slow steps (guarded, R/slow.R): the CHELSA extraction (~1 M cells x 19 global layers), the reptile-only finetune
## (GPU, hours) and scoring finetuned models. The toy configuration (reptiles: toy: true) writes a small synthetic
## download (tabpfnsdm::write_toy_reptiles()) and runs everything on CPU.
library(targets)
for (f in list.files("R", pattern = "[.]R$", full.names = TRUE)) source(f)
cfg <- analysis_config()
S <- project_settings(cfg, "reptiles")
toy <- isTRUE(S$toy)
slow <- function(what, how = "a GPU node (see hpc/README.md)") if (!toy) guard_slow(cfg, what, how)
tar_option_set(packages = "tabpfnsdm", error = "stop")

if (project_mode(cfg, "reptiles") == "load") {
  list(tar_target(scores_file, released_path(cfg, "reptiles", "scores.csv"), format = "file"),
       tar_target(scores, read_csv_plain(scores_file)))
} else {

toy_dl <- if (toy) list(tar_target(toy_download, tabpfnsdm::write_toy_reptiles(out_path(cfg, "reptiles", "toy_reptiles"))))
inputs <- list(
  tar_target(occ_file, if (toy) toy_download$occurrences else S$occurrences, format = "file"),
  tar_target(ranges_file, if (toy) toy_download$ranges else S$ranges, format = "file"),
  tar_target(effort_points_file, tabpfnsdm::write_reptile_effort_points(
    occ_file, out_path(cfg, "reptiles", "reptile_occurrences.parquet")), format = "file"),
  tar_target(thinned, tabpfnsdm::reptile_thin(tabpfnsdm::reptile_occurrences(occ_file))),
  ## CHELSA at every unique recorded cell; an earlier extraction (`env_cells`, an .rds) can stand in for it
  tar_target(env_cells, {
    if (has_file(S$env_cells)) return(readRDS(S$env_cells))
    slow("CHELSA extraction at ~1 M cells", "a workstation with CHELSA on local disk")
    u <- thinned[!duplicated(thinned[, c("ix", "iy")]), c("ix", "iy", "lon", "lat")]
    tabpfnsdm::reptile_extract(u, tabpfnsdm::chelsa_bioclim_files(if (toy) toy_download$chelsa_dir else
      S$chelsa_dir %||% cfg$simulation$chelsa_dir))
  }, memory = "transient"),
  tar_target(corpus, tabpfnsdm::build_reptile_corpus(occ_file, ranges_file, env = env_cells,
                                                      n_species = S$n_species %||% 800L,
                                                      n_finetune = S$n_finetune %||% 600L)),
  tar_target(species_drawn_file, write_csv_atomic(attr(corpus, "per"), out_path(cfg, "reptiles", "species_drawn.csv")),
             format = "file"),
  if (has_file(S$reference_corpus)) tar_target(corpus_check, write_csv_atomic(
    reptile_check_reference(corpus, S$reference_corpus), out_path(cfg, "reptiles", "corpus_regression.csv")),
    format = "file"),
  ## the finetuning species (the reptile-only model's training set) and the held-out species, as files
  tar_target(corpus_files, c(
    { f <- out_path(cfg, "reptiles", "reptile_finetune.rds"); t <- paste0(f, ".tmp"); saveRDS(corpus$finetune, t); file.rename(t, f); f },
    { f <- out_path(cfg, "reptiles", "reptile_holdout.rds"); t <- paste0(f, ".tmp"); saveRDS(corpus$holdout, t); file.rename(t, f); f }),
    format = "file"),
  tar_target(manifest, finetune_manifest(cfg))
)

scoring <- list(
  tar_target(tabpfn_default, if (isTRUE(cfg$run$tabpfn))
    tabpfn_species_list(corpus$holdout, "reptile", regimes = "survey", device = cfg$run$tabpfn_device)),
  if (isTRUE(S$classical)) tar_target(classical, classical_species_list(corpus$holdout, "reptile",
                                                                         unlist(cfg$run$classical), regimes = "survey")),
  ## the reptile-only finetune, trained here when allowed (the 36 other models are trained from the corpus project's
  ## manifest); its weights file is the manifest's
  if (isTRUE(S$train_finetune)) tar_target(reptile_weights, {
    slow("reptile-only finetune", "a GPU node (hours)")
    w <- manifest$weights[manifest$model == "reptile_only"]
    dir.create(dirname(w), recursive = TRUE, showWarnings = FALSE)
    F <- S$finetune %||% list()
    as.character(do.call(tabpfnsdm::finetune_tabpfn_sdm, c(list(species = corpus$finetune, output = w,
                                                                device = cfg$run$tabpfn_device), F)))
  }, format = "file"),
  if (isTRUE(cfg$run$finetuned)) tar_target(finetuned, {
    if (isTRUE(S$train_finetune)) reptile_weights
    slow("scoring finetuned TabPFN on the reptiles")
    finetuned_species_list(corpus$holdout, "reptile", manifest, cfg$run$tabpfn_device, regimes = "survey")
  }),
  tar_target(scores, rbind(tabpfn_default, if (isTRUE(S$classical)) classical, if (isTRUE(cfg$run$finetuned)) finetuned)),
  tar_target(scores_file, write_csv_atomic(scores, out_path(cfg, "reptiles", "scores.csv")), format = "file"),
  tar_target(summary_file, write_csv_atomic(reptile_summary(scores), out_path(cfg, "reptiles", "summary.csv")),
             format = "file")
)

Filter(Negate(is.null), c(toy_dl, inputs, scoring))
}
