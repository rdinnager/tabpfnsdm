## Project "corpus": the 15 rebuilt survey corpora of sdm-survey-benchmark.
##   classical models and default TabPFN, survey test and block CV; finetuned models when their weights exist;
##   every corpus checked against its data contract before anything runs on it; DeepSDM and MaskSDM (M3).
## Run:  Sys.setenv(TAR_PROJECT = "corpus"); targets::tar_make()     (from analysis/)
library(targets)
for (f in list.files("R", pattern = "[.]R$", full.names = TRUE)) source(f)
cfg <- analysis_config()
## corpus settings (config `corpus:`): which cross-dataset steps run, the finetuning recipe, the scored roles. In a toy
## run (corpus: toy: true) the slow steps run at toy size on CPU; otherwise they are guarded (R/slow.R).
S <- cfg$corpus %||% list()
toy <- isTRUE(S$toy)
slow <- function(what, how = "a GPU node (see hpc/README.md)") if (!toy) guard_slow(cfg, what, how)
scored_roles <- unlist(S$scored_roles %||% "validation")
tar_option_set(packages = "tabpfnsdm", error = "stop",
               controller = if (cfg$run$workers > 1) crew::crew_controller_local(workers = cfg$run$workers,
                                                                              seconds_idle = 60))

if (project_mode(cfg, "corpus") == "load") {
  list(tar_target(scores_file, released_path(cfg, "corpus", "scores.csv"), format = "file"))
} else {
  c(Filter(Negate(is.null), list(
    tar_target(corpora,tabpfnsdm::benchmark_corpora(cfg$paths$benchmark)),
    tar_target(corpus_data, tabpfnsdm::read_benchmark(cfg$paths$benchmark, corpora),
               pattern = map(corpora), iteration = "list"),
    ## the data contract: a failing corpus stops the build here, before any model runs on it
    tar_target(contract, check_corpus(corpus_data), pattern = map(corpus_data)),
    tar_target(contract_file, write_csv_atomic(contract, out_path(cfg, "corpus", "contract.csv")), format = "file"),
    ## chunk files: written only after the corpus passed its contract; one branch per chunk downstream
    tar_target(chunk_files, {
      contract
      write_species_chunks(corpus_data, out_path(cfg, "corpus", "chunks"), corpus_data[[1]]$source, cfg$run$chunk)
    }, pattern = map(corpus_data, contract), format = "file"),
    tar_target(chunk_list, chunk_files),
    tar_target(classical, {
      sp <- readRDS(chunk_list)
      classical_species_list(sp, sp[[1]]$source, unlist(cfg$run$classical), unlist(cfg$run$regimes),
                             site_dir = sites_dir(cfg, "corpus"))
    }, pattern = map(chunk_list)),
    tar_target(tabpfn_default, if (isTRUE(cfg$run$tabpfn)) {
      sp <- readRDS(chunk_list)
      tabpfn_species_list(sp, sp[[1]]$source, unlist(cfg$run$regimes), device = cfg$run$tabpfn_device,
                          site_dir = sites_dir(cfg, "corpus"))
    }, pattern = map(chunk_list), deployment = "main"),
    ## ---- the species split of every finetuning source (this project's corpora, and Elith et al. and SAGE when
    ## their projects have written their chunk files): finetunes train on "finetune" species only, and finetuned,
    ## tuned and unbalanced models are scored on the set-aside species (`scored_roles`)
    tar_target(other_chunk_index, file_index(other_source_chunks(cfg)), cue = tar_cue("always")),
    tar_target(all_chunks, c(chunk_files, other_chunk_index$file)),
    tar_target(species_split, split_from_chunks(all_chunks)),
    tar_target(species_split_file, write_csv_atomic(species_split, out_path(cfg, "corpus", "species_split.csv")),
               format = "file"),
    tar_target(ft_sources, {
      have <- sort(unique(species_split$corpus))
      if (toy) have else intersect(unlist(cfg$finetunes$survey_sources), have)
    }),
    tar_target(manifest, finetune_manifest(cfg, sources = ft_sources)),
    tar_target(manifest_file, write_csv_atomic(manifest, out_path(cfg, "corpus", "finetune_manifest.csv")),
               format = "file"),
    ## ---- the finetunes (GPU, hours each; the reptile-only model is the reptiles project's)
    tar_target(train_rows, manifest[manifest$kind != "reptile_only", ]),
    if (isTRUE(S$train_finetunes)) tar_target(weights, {
      slow(paste("finetuning", train_rows$model), "a GPU node (hours per model)")
      train_finetune(train_rows, all_chunks, species_split, S, device = cfg$run$tabpfn_device)
    }, pattern = map(train_rows), format = "file", deployment = "main"),
    tar_target(finetuned, if (isTRUE(S$score_finetunes %||% cfg$run$finetuned)) {
      if (isTRUE(S$train_finetunes)) weights
      sp <- readRDS(chunk_list); cp <- sp[[1]]$source
      sp <- scored_species(sp, cp, species_split, scored_roles)
      if (!length(sp)) return(NULL)
      slow(paste("scoring finetuned TabPFN on", cp))
      finetuned_species_list(sp, cp, manifest, cfg$run$tabpfn_device,
                             regimes = unlist(S$finetune_regimes %||% cfg$run$regimes), site_dir = sites_dir(cfg, "corpus"))
    }, pattern = map(chunk_list), deployment = "main"),
    ## ---- R1.4: random forest tuned per dataset on its finetuning species, scored on the set-aside species
    tar_target(all_chunk_list, all_chunks),
    if (isTRUE(S$rf_tuned)) tar_target(rf_tune, {
      slow(paste("random-forest tuning on", ft_sources), "a many-core CPU node (27 settings x 20 species)")
      rf_tune_source(all_chunks, species_split, ft_sources, n_select = S$rf_n_select %||% 20L)
    }, pattern = map(ft_sources), iteration = "list"),
    if (isTRUE(S$rf_tuned)) tar_target(rf_tune_file, write_csv_atomic(
      do.call(rbind, lapply(rf_tune, \(r) cbind(r$summary, chosen = r$summary$setting == r$chosen$setting))),
      out_path(cfg, "corpus", "rf_tune_settings.csv")), format = "file"),
    tar_target(rf_tuned, if (isTRUE(S$rf_tuned)) {
      sp <- readRDS(all_chunk_list); cp <- sp[[1]]$source
      rf_tuned_species_list(scored_species(sp, cp, species_split, scored_roles), cp, rf_tune)
    }, pattern = map(all_chunk_list)),
    ## ---- M5: TabPFN on the full, unbalanced training table (GPU), both survey tests, set-aside species
    tar_target(unbalanced, if (isTRUE(S$unbalanced)) {
      sp <- readRDS(all_chunk_list); cp <- sp[[1]]$source
      sp <- scored_species(sp, cp, species_split, scored_roles)
      if (!length(sp)) return(NULL)
      slow(paste("unbalanced TabPFN on", cp))
      tabpfn_species_list(sp, cp, regimes = intersect(c("survey", "block"), unlist(cfg$run$regimes)),
                          device = cfg$run$tabpfn_device, model = "unbalanced", balanced = FALSE)
    }, pattern = map(all_chunk_list), deployment = "main"),
    tar_target(scores, rbind(classical, tabpfn_default, finetuned, rf_tuned, unbalanced)),
    tar_target(scores_file, write_csv_atomic(scores, out_path(cfg, "corpus", "scores.csv")), format = "file")
  )),
  ## M3: the multi-species deep SDMs on all corpora jointly (slow; see R/deep_sdm.R)
  deep_sdm_targets(cfg))
}
