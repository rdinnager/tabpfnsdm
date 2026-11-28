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
## disdat is scored on all its set-aside species, validation + test (84; Russell 2026-11-16, "All 84"), as in the elith
## project (run: elith_scored_roles); every other source on `scored_roles`
roles_for <- function(cp) if (identical(cp, "disdat")) unlist(cfg$run$elith_scored_roles %||% c("validation", "test")) else scored_roles
tar_option_set(packages = "tabpfnsdm", error = "stop",
               controller = if (cfg$run$workers > 1) crew::crew_controller_local(workers = cfg$run$workers,
                                                                              seconds_idle = 60))

if (project_mode(cfg, "corpus") == "load") {
  list(tar_target(scores_file, released_path(cfg, "corpus", "scores.csv"), format = "file"))
} else {
  c(Filter(Negate(is.null), list(
    ## `corpus: corpora:` limits the run to named corpora (e.g. the parity run on the revision's corpora, whose folder
    ## also holds sage.rds); default: every corpus in the release
    tar_target(corpora, {
      all <- tabpfnsdm::benchmark_corpora(cfg$paths$benchmark)
      want <- unlist(S$corpora)
      if (length(want) && length(miss <- setdiff(want, all))) stop("corpora not in the release: ", paste(miss, collapse = ", "))
      if (length(want)) intersect(all, want) else all
    }),
    ## read, check and chunk each corpus in batches of species (R/corpus_chunks.R), so no worker holds a whole corpus:
    ## the data contract stops the build at a failing corpus before any model runs on it, and its chunk files are put
    ## in place only when every batch has passed. `corpus: read_rows:` caps the training rows read at once.
    tar_target(corpus_build, build_corpus_chunks(cfg$paths$benchmark, corpora, out_path(cfg, "corpus", "chunks"),
                                                 cfg$run$chunk, max_rows = S$read_rows %||% 2e6),
               pattern = map(corpora), iteration = "list"),
    tar_target(contract, corpus_build$contract, pattern = map(corpus_build)),
    tar_target(contract_file, write_csv_atomic(contract, out_path(cfg, "corpus", "contract.csv")), format = "file"),
    ## chunk files: one branch per chunk downstream (a deleted chunk file: invalidate corpus_build to rewrite it)
    tar_target(chunk_files, {
      f <- corpus_build$files
      if (!all(file.exists(f))) stop("chunk files missing; run tar_invalidate(corpus_build): ", paste(f[!file.exists(f)], collapse = ", "))
      f
    }, pattern = map(corpus_build), format = "file"),
    ## `corpus: piece: "k/n"` keeps only every n-th chunk (k = 1..n), so one corpus can be split over n jobs, each
    ## with its own store and output; the pieces' scores and site files are merged afterwards. Default: all chunks.
    tar_target(chunk_list, chunk_piece(chunk_files, S$piece)),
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
    ## weights trained outside this store (hpc/finetune_array.sh): hash them, so the scores rerun when a file changes
    if (!isTRUE(S$train_finetunes)) tar_target(weights_index, {
      w <- manifest$weights[file.exists(manifest$weights)]
      if (length(w)) file_index(w) else data.frame(file = character(), md5 = character())
    }, cue = tar_cue("always")),
    tar_target(finetuned, if (isTRUE(S$score_finetunes %||% cfg$run$finetuned)) {
      if (isTRUE(S$train_finetunes)) weights else weights_index
      sp <- readRDS(chunk_list); cp <- sp[[1]]$source
      sp <- scored_species(sp, cp, species_split, roles_for(cp))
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
      rf_tuned_species_list(scored_species(sp, cp, species_split, roles_for(cp)), cp, rf_tune)
    }, pattern = map(all_chunk_list)),
    ## ---- M5: TabPFN on the full, unbalanced training table (GPU), both survey tests, set-aside species
    tar_target(unbalanced, if (isTRUE(S$unbalanced)) {
      sp <- readRDS(all_chunk_list); cp <- sp[[1]]$source
      sp <- scored_species(sp, cp, species_split, roles_for(cp))
      if (!length(sp)) return(NULL)
      slow(paste("unbalanced TabPFN on", cp))
      tabpfn_species_list(sp, cp, regimes = intersect(c("survey", "block"), unlist(cfg$run$regimes)),
                          device = cfg$run$tabpfn_device, model = "unbalanced", balanced = FALSE)
    }, pattern = map(all_chunk_list), deployment = "main"),
    ## ---- Section 3.4 / S12: the hold-out finetunes (ho_*) on the set-aside species, all regimes
    tar_target(holdout_ft, if (isTRUE(S$score_holdout_finetunes)) {
      if (isTRUE(S$train_finetunes)) weights else weights_index
      sp <- readRDS(chunk_list); cp <- sp[[1]]$source
      sp <- scored_species(sp, cp, species_split, roles_for(cp))
      if (!length(sp)) return(NULL)
      slow(paste("scoring the hold-out finetunes on", cp))
      holdout_ft_species_list(sp, cp, manifest, cfg$run$tabpfn_device, regimes = unlist(cfg$run$regimes),
                              site_dir = sites_dir(cfg, "corpus"))
    }, pattern = map(chunk_list), deployment = "main"),
    ## ---- S20: every other dataset's per-dataset finetune on this corpus's set-aside species (the transfer matrix)
    tar_target(cross, if (isTRUE(S$cross)) {
      if (isTRUE(S$train_finetunes)) weights else weights_index
      sp <- readRDS(chunk_list); cp <- sp[[1]]$source
      sp <- scored_species(sp, cp, species_split, roles_for(cp))
      if (!length(sp)) return(NULL)
      slow(paste("scoring the other datasets' per-dataset finetunes on", cp))
      cross_species_list(sp, cp, manifest, cfg$run$tabpfn_device)
    }, pattern = map(chunk_list), deployment = "main"),
    tar_target(cross_file, write_csv_atomic(cross, out_path(cfg, "corpus", "cross_scores.csv")), format = "file"),
    ## ---- S22 / S16: the leave-one-out finetune on the finetuning species of the dataset it never saw
    tar_target(loo_all, if (isTRUE(S$loo_all)) {
      if (isTRUE(S$train_finetunes)) weights else weights_index
      sp <- readRDS(chunk_list); cp <- sp[[1]]$source
      sp <- scored_species(sp, cp, species_split, "finetune")
      if (!length(sp)) return(NULL)
      slow(paste("scoring the leave-one-out finetune on all of", cp))
      loo_all_species_list(sp, cp, manifest, cfg$run$tabpfn_device, regimes = unlist(cfg$run$regimes),
                           site_dir = sites_dir(cfg, "corpus_loo_all"))
    }, pattern = map(chunk_list), deployment = "main"),
    tar_target(loo_all_file, write_csv_atomic(loo_all, out_path(cfg, "corpus", "loo_all_scores.csv")), format = "file"),
    ## ---- S15: Random Forest tuned per species on its own spatial hold-out, every species (CPU, 27 fits each)
    tar_target(rf_species, if (isTRUE(S$rf_species)) {
      sp <- readRDS(chunk_list); cp <- sp[[1]]$source
      slow(paste("per-species random-forest tuning on", cp), "a many-core CPU node (27 settings per species)")
      rf_species_list(sp, cp, regimes = intersect(c("survey", "block"), unlist(cfg$run$regimes)))
    }, pattern = map(chunk_list)),
    tar_target(rf_species_file, write_csv_atomic(
      if (is.null(rf_species)) data.frame(corpus = character(), species = character(), chosen = character())
      else unique(rf_species[, c("corpus", "species", "chosen")]),
      out_path(cfg, "corpus", "rf_species_settings.csv")), format = "file"),
    tar_target(scores, rbind(classical, tabpfn_default, finetuned, holdout_ft, rf_tuned, unbalanced,
                             if (!is.null(rf_species)) rf_species[, setdiff(names(rf_species), "chosen")])),
    tar_target(scores_file, write_csv_atomic(scores, out_path(cfg, "corpus", "scores.csv")), format = "file")
  )),
  ## M3: the multi-species deep SDMs on all corpora jointly (slow; see R/deep_sdm.R)
  deep_sdm_targets(cfg))
}
