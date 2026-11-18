## Project "elith": the Elith et al. (2020) benchmark (226 species, six regions).
##   compute: classical models and default TabPFN on the survey test and on the two ordinary presence-background
##            hold-outs, with a regression check of the survey scores against the ones the revision reported
##            (which species differ, and whether the difference is expected);
##   load:    the released classical and default-TabPFN scores.
##   finetuned: the per-dataset, all-datasets and leave-one-out models always rescore (their weights retrain).
## Factor predictors (vegsys, ontveg, age, toxicats, calc) are KEPT for every model, as in the submission;
## the revision's classical runner had dropped them, so those regions' classical scores are expected to change.
## Hold-outs: the same rule as the survey corpora (Russell, 2026-11-12: "Use the same hold out strategy for disdat
## as for the corpora"), tabpfnsdm::holdout_splits() seeded per species. The revision's disdat hold-outs used
## rsample::initial_split() and spatialsample::spatial_block_cv() instead, so its hold-out scores are not a reference.
library(targets)
for (f in list.files("R", pattern = "[.]R$", full.names = TRUE)) source(f)
cfg <- analysis_config()
regimes <- unlist(cfg$run$elith_regimes %||% c("survey", "block", "holdout_random", "holdout_spatial"))
tar_option_set(packages = "tabpfnsdm", error = "stop",
               controller = if (cfg$run$workers > 1) crew::crew_controller_local(workers = cfg$run$workers,
                                                                              seconds_idle = 60))
ref <- function(f) file.path(cfg$paths$reference, f)

## The benchmark is built from the raw data in the disdat package (about a minute); the version is a target so a
## new disdat release rebuilds it.
has_bundle <- nzchar(cfg$paths$disdat_bundle %||% "") && file.exists(cfg$paths$disdat_bundle) &&
  nzchar(cfg$paths$disdat_coords %||% "") && file.exists(cfg$paths$disdat_coords)
base <- list(
  tar_target(disdat_version, as.character(utils::packageVersion("disdat")), cue = tar_cue("always")),
  tar_target(disdat_built, {disdat_version; tabpfnsdm::build_disdat_benchmark()}),
  tar_target(disdat, disdat_species(disdat_built)),
  ## check against the bundle the revision used, when it is available (it is not part of the release)
  if (has_bundle) tar_target(bundle_check,
                             disdat_check_bundle(disdat_built, cfg$paths$disdat_bundle, cfg$paths$disdat_coords)),
  tar_target(chunk_files, write_species_chunks(disdat, out_path(cfg, "elith", "chunks"), "disdat", cfg$run$chunk),
             format = "file"),
  tar_target(chunk_list, chunk_files),
  tar_target(manifest, finetune_manifest(cfg))
)

computed <- list(
  tar_target(classical, classical_species_list(readRDS(chunk_list), "disdat", unlist(cfg$run$classical),
                                               regimes = regimes, site_dir = sites_dir(cfg, "elith")),
             pattern = map(chunk_list)),
  tar_target(tabpfn_default, if (isTRUE(cfg$run$tabpfn))
               tabpfn_species_list(readRDS(chunk_list), "disdat", regimes = regimes, device = cfg$run$tabpfn_device,
                                   site_dir = sites_dir(cfg, "elith")),
             pattern = map(chunk_list), deployment = "main"),
  tar_target(scores, rbind(classical, tabpfn_default)),
  tar_target(scores_file, write_csv_atomic(scores, out_path(cfg, "elith", "scores.csv")), format = "file"),
  ## ---- regression against the revision's reported per-species scores --------------------------------
  tar_target(ref_classical, ref("classical/disdat.rds"), format = "file"),
  tar_target(ref_tabpfn, ref("classical/disdat_tabpfn_default.rds"), format = "file"),
  tar_target(current, current_disdat_scores(ref_classical, ref_tabpfn)),
  tar_target(regression, elith_regression(scores, current[current$model %in% unique(scores$model), ])),
  tar_target(regression_file, write_csv_atomic(regression, out_path(cfg, "elith", "regression.csv")), format = "file"),
  tar_target(regression_summary, summarise_regression(regression)),
  tar_target(regression_summary_file,
             write_csv_atomic(regression_summary, out_path(cfg, "elith", "regression_summary.csv")), format = "file")
)

loaded <- list(
  tar_target(scores_file, released_path(cfg, "elith", "scores.csv"), format = "file"),
  tar_target(scores, read_csv_plain(scores_file))
)

finetuned <- if (isTRUE(cfg$run$finetuned)) list(
  tar_target(weights_files, models_for_dataset(manifest, "disdat")$weights, format = "file"),
  tar_target(finetuned_scores, {
    weights_files
    ## only the species no finetune trained on (the corpus project's split, which exists once the finetunes do)
    split <- read_csv_plain(out_path(cfg, "corpus", "species_split.csv"))
    ## disdat is scored on all its set-aside species, validation and test (84; Russell, 2026-11-16)
    sp <- scored_species(readRDS(chunk_list), "disdat", split,
                         unlist(cfg$run$elith_scored_roles %||% c("validation", "test")))
    if (!length(sp)) return(NULL)
    finetuned_species_list(sp, "disdat", manifest, cfg$run$tabpfn_device, regimes = regimes,
                           site_dir = sites_dir(cfg, "elith"))
  }, pattern = map(chunk_list), deployment = "main"),
  tar_target(finetuned_file, write_csv_atomic(finetuned_scores, out_path(cfg, "elith", "finetuned_scores.csv")),
             format = "file")
)

Filter(Negate(is.null), c(base, if (project_mode(cfg, "elith") == "compute") computed else loaded, finetuned))
