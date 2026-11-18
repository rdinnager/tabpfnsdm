## Project "sage": SAGE (Arens et al. 2026), from the user's own download of its data (Zenodo 21297133).
##
## Two parts, both from the raw HDF5 files (R/sage.R):
##   corpus:    the 300-species SAGE corpus (tabpfnsdm::build_sage_corpus(), a finetuning source like the survey
##              corpora; human footprint and coordinates excluded), checked row for row against the revision's corpus
##              when that file is given; classical models and default TabPFN on it as in the corpus project;
##              finetuned models when their weights exist.
##   benchmark: SAGE's own benchmark, all 5,771 species trained as SAGE trains its single-species models (its own
##              random draws, reproduced exactly; 52 predictors) and scored with SAGE's evaluator ported to R
##              (tabpfnsdm::sage_evaluate()); default TabPFN and the finetuned models against the multi-species
##              DeepSDM, whose predictions come in SAGE's format (from the deep-SDM port or the authors' code).
##   Outputs: species_scores.csv (AUROC, the paper project's input), species_metrics.csv (AUROC and AUPRG),
##   sage_macro.csv, sage_paired.csv (by training records), sage_slopes.csv.
##
## Slow steps (guarded, R/slow.R): the corpus build (~tens of minutes of HDF5 reads), and the benchmark's TabPFN runs
## (~27 s per species and model on a GPU: about 45 GPU-hours per model for 5,771 species). The toy configuration
## (sage: toy: true) writes a small synthetic SAGE download (tabpfnsdm::write_toy_sage()) and runs everything on CPU.
library(targets)
for (f in list.files("R", pattern = "[.]R$", full.names = TRUE)) source(f)
cfg <- analysis_config()
S <- project_settings(cfg, "sage")
toy <- isTRUE(S$toy)
slow <- function(what, how = "a GPU node (see hpc/README.md)") if (!toy) guard_slow(cfg, what, how)
regimes <- unlist(cfg$run$regimes %||% c("survey", "block", "holdout_random", "holdout_spatial"))
tar_option_set(packages = "tabpfnsdm", error = "stop",
               controller = if (cfg$run$workers > 1) crew::crew_controller_local(workers = cfg$run$workers,
                                                                              seconds_idle = 60))

if (project_mode(cfg, "sage") == "load") {
  list(tar_target(scores_file, released_path(cfg, "sage", "species_scores.csv"), format = "file"),
       tar_target(scores, read_csv_plain(scores_file)))
} else {

data <- list(
  ## the toy download goes to local disk: HDF5 cannot open files on a synced drive (Google Drive)
  tar_target(sage_dir, if (toy) tabpfnsdm::write_toy_sage(S$toy_dir %||% file.path(tools::R_user_dir("tabpfnsdm", "cache"),
                                                                                    "toy_sage")) else
    tabpfnsdm::sage_check_dir(S$dir, benchmark = isTRUE(S$benchmark %||% TRUE))),
  ## the species table stands for the download: a new SAGE release changes it and rebuilds everything
  tar_target(sage_species_file, file.path(sage_dir, "targets", "species_properties_1km.csv"), format = "file"),
  tar_target(manifest, finetune_manifest(cfg))
)

corpus <- list(
  tar_target(corpus_species, {sage_species_file; slow("SAGE corpus build (HDF5 reads)", "a workstation with the SAGE data on local disk")
    tabpfnsdm::build_sage_corpus(sage_dir, n_species = S$n_species %||% 300L, n_bg = S$n_bg %||% 10000L,
                                 bg_max = S$bg_max %||% 40000L, min_test = S$min_test %||% 50L, progress = FALSE)}),
  tar_target(corpus_meta, do.call(rbind, lapply(corpus_species, `[[`, "meta"))),
  tar_target(corpus_meta_file, write_csv_atomic(corpus_meta, out_path(cfg, "sage", "corpus_meta.csv")), format = "file"),
  if (has_file(S$reference_corpus)) tar_target(corpus_check, {
    x <- sage_check_reference(corpus_species, S$reference_corpus, S$reference_coords)
    write_csv_atomic(x, out_path(cfg, "sage", "corpus_regression.csv"))}, format = "file"),
  ## the corpus as one file (it is a finetuning source) and as chunks for the scoring branches
  tar_target(corpus_file, { f <- out_path(cfg, "sage", "sage_corpus.rds"); t <- paste0(f, ".tmp")
    saveRDS(lapply(corpus_species, \(s) s[c("train", "test", "train_xy", "test_xy", "source")]), t); file.rename(t, f); f },
    format = "file"),
  tar_target(chunk_files, write_species_chunks(corpus_species, out_path(cfg, "sage", "chunks"), "sage", cfg$run$chunk),
             format = "file"),
  tar_target(chunk_list, chunk_files),
  tar_target(classical, classical_species_list(readRDS(chunk_list), "sage", unlist(cfg$run$classical), regimes = regimes),
             pattern = map(chunk_list)),
  tar_target(tabpfn_default, if (isTRUE(cfg$run$tabpfn))
    tabpfn_species_list(readRDS(chunk_list), "sage", regimes = regimes, device = cfg$run$tabpfn_device),
    pattern = map(chunk_list), deployment = "main"),
  if (isTRUE(cfg$run$finetuned)) tar_target(finetuned, finetuned_species_list(readRDS(chunk_list), "sage", manifest,
                                                                              cfg$run$tabpfn_device, regimes = regimes),
                                           pattern = map(chunk_list), deployment = "main"),
  tar_target(corpus_scores, rbind(classical, tabpfn_default, if (isTRUE(cfg$run$finetuned)) finetuned)),
  tar_target(corpus_scores_file, write_csv_atomic(corpus_scores, out_path(cfg, "sage", "scores.csv")), format = "file")
)

bench_models <- unlist(S$benchmark_models %||% "default")
benchmark <- if (isTRUE(S$benchmark %||% TRUE)) list(
  tar_target(bench_setup, {sage_species_file; tabpfnsdm::sage_benchmark_setup(sage_dir)}),
  ## benchmark_species: all, a count (the first n), or [from, to] (0-based ids, e.g. a smoke run on chosen jobs)
  tar_target(bench_ids, { n <- nrow(bench_setup$species); b <- unlist(S$benchmark_species)
    if (is.numeric(b) && length(b) == 2) { lo <- max(0L, as.integer(b[1])); hi <- min(n - 1L, as.integer(b[2]))
      if (lo > hi) integer() else seq.int(lo, hi) }
    else if (is.numeric(b)) seq_len(min(n, b)) - 1L else seq_len(n) - 1L }),
  ## one branch per job of `job_size` species, the grouping SAGE's own runs used (its random draws depend on it)
  tar_target(bench_jobs, unname(split(bench_ids, bench_ids %/% (S$job_size %||% 50L)))),
  tar_target(bench_job_files, {
    slow("TabPFN on SAGE's benchmark (~27 s per species and model)")
    models <- sage_bench_models(manifest, bench_models)
    sage_bench_job(sage_dir, bench_jobs[[1]], models,
                   out_path(cfg, "sage", sprintf("benchmark/job_%05d.rds", bench_jobs[[1]][1])),
                   draw = S$draw %||% "sage", job_size = S$job_size %||% 50L, device = cfg$run$tabpfn_device)
  }, pattern = map(bench_jobs), format = "file", deployment = "main"),
  tar_target(deepsdm_file, if (toy) file.path(sage_dir, "toy_deepsdm_predictions.h5") else S$deepsdm_predictions %||% "",
             format = if (toy || has_file(S$deepsdm_predictions)) "file" else "rds"),
  tar_target(bench_scores, {
    s <- sage_bench_scores(bench_job_files)
    if (nzchar(deepsdm_file)) s <- rbind(s, sage_predictions_scores(bench_setup, deepsdm_file))
    sage_annotate(s, bench_setup, names(corpus_species))
  }),
  tar_target(comparisons, sage_comparisons(bench_scores)),
  tar_target(bench_files, c(
    write_csv_atomic(bench_scores, out_path(cfg, "sage", "species_metrics.csv")),
    ## the paper project's input: AUROC (0-1) per species and model
    write_csv_atomic(bench_scores[bench_scores$metric == "auroc", c("species", "species_name", "model", "value",
                                                                     "n_records", "in_corpus")],
                     out_path(cfg, "sage", "species_scores.csv")),
    write_csv_atomic(comparisons$macro, out_path(cfg, "sage", "sage_macro.csv")),
    write_csv_atomic(comparisons$paired, out_path(cfg, "sage", "sage_paired.csv")),
    write_csv_atomic(comparisons$slopes, out_path(cfg, "sage", "sage_slopes.csv"))), format = "file")
)

Filter(Negate(is.null), c(data, corpus, benchmark))
}
