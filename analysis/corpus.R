## Project "corpus": the 15 rebuilt survey corpora of sdm-survey-benchmark.
##   classical models and default TabPFN, survey test and block CV; finetuned models when their weights exist;
##   every corpus checked against its data contract before anything runs on it.
## Run:  Sys.setenv(TAR_PROJECT = "corpus"); targets::tar_make()     (from analysis/)
library(targets)
for (f in list.files("R", pattern = "[.]R$", full.names = TRUE)) source(f)
cfg <- analysis_config()
tar_option_set(packages = "tabpfnsdm", error = "stop",
               controller = if (cfg$run$workers > 1) crew::crew_controller_local(workers = cfg$run$workers,
                                                                              seconds_idle = 60))

if (project_mode(cfg, "corpus") == "load") {
  list(tar_target(scores_file, released_path(cfg, "corpus", "scores.csv"), format = "file"))
} else {
  list(
    tar_target(corpora, tabpfnsdm::benchmark_corpora(cfg$paths$benchmark)),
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
      classical_species_list(sp, sp[[1]]$source, unlist(cfg$run$classical), unlist(cfg$run$regimes))
    }, pattern = map(chunk_list)),
    tar_target(tabpfn_default, if (isTRUE(cfg$run$tabpfn)) {
      sp <- readRDS(chunk_list)
      tabpfn_species_list(sp, sp[[1]]$source, unlist(cfg$run$regimes), device = cfg$run$tabpfn_device)
    }, pattern = map(chunk_list), deployment = "main"),
    tar_target(manifest, finetune_manifest(cfg)),
    tar_target(manifest_file, write_csv_atomic(manifest, out_path(cfg, "corpus", "finetune_manifest.csv")),
               format = "file"),
    tar_target(finetuned, if (isTRUE(cfg$run$finetuned)) {
      sp <- readRDS(chunk_list)
      finetuned_species_list(sp, sp[[1]]$source, manifest, cfg$run$tabpfn_device)
    }, pattern = map(chunk_list), deployment = "main"),
    tar_target(scores, rbind(classical, tabpfn_default, finetuned)),
    tar_target(scores_file, write_csv_atomic(scores, out_path(cfg, "corpus", "scores.csv")), format = "file")
  )
}
