## Project "paper_extra": the paper's results the v16 rerun computed outside the pipeline, now computed here from the
## corpus and elith projects' outputs (R/paper_extra.R). All fast (CPU). Kept as its own project for now so it could
## be added while the `paper` project was being edited elsewhere; merge it into paper.R once both are settled.
##   cross matrix ("transfer between datasets": table, figure, and the main text's overall off-diagonal change),
##   finetuning gain against the number of finetuning species, the leave-one-out finetunes on all finetuning species
##   of the dataset they never saw, the hold-out finetunes, per-species tuned Random Forest, the Elith et al. dataset
##   by region, per-dataset counts for the benchmark table, and main-text Figure 2 with the per-dataset maps.
## Run:  Sys.setenv(TAR_PROJECT = "paper_extra"); targets::tar_make(callr_function = NULL)     (from analysis/)
library(targets)
for (f in list.files("R", pattern = "[.]R$", full.names = TRUE)) source(f)
cfg <- analysis_config()
tar_option_set(packages = "tabpfnsdm", error = "stop")
P <- \(f) out_path(cfg, "paper", f)
note_or <- function(x, path, what) write_csv_atomic(if (is.null(x) || !NROW(x)) data.frame(note = paste("not available:", what)) else x, path)
opt <- function(f) if (file.exists(f)) read_csv_plain(f) else NULL
save_fig <- function(p, path, w, h) {
  for (ext in c("png", "pdf")) {
    f <- paste0(path, ".", ext); tmp <- paste0(path, ".tmp.", ext)
    ggplot2::ggsave(tmp, p, width = w, height = h, units = "cm", dpi = 300, bg = "white")
    stopifnot(file.size(tmp) > 0); file.rename(tmp, f)
  }
  paste0(path, c(".png", ".pdf"))
}

list(
  tar_target(score_index, file_index(paper_score_files(cfg)), cue = tar_cue("always")),
  tar_target(scores_all, read_paper_scores(score_index$file)),
  tar_target(split_file, Filter(file.exists, out_path(cfg, "corpus", "species_split.csv")), cue = tar_cue("always")),
  tar_target(split, if (length(split_file)) read_csv_plain(split_file) else NULL),
  tar_target(scores, restrict_to_validation(scores_all, split_file, roles = unlist(cfg$corpus$scored_roles %||% "validation"),
                                            roles_by_corpus = list(disdat = unlist(cfg$run$elith_scored_roles %||% c("validation", "test"))))),
  tar_target(extra_index, file_index(Filter(file.exists, out_path(cfg, "corpus", c("cross_scores.csv", "loo_all_scores.csv")))),
             cue = tar_cue("always")),
  tar_target(cross, opt(out_path(cfg, "corpus", "cross_scores.csv"))),
  tar_target(loo_all, opt(out_path(cfg, "corpus", "loo_all_scores.csv"))),
  tar_target(chunk_index, file_index(paper_chunk_files(cfg)), cue = tar_cue("always")),

  tar_target(cm, { extra_index; cross_matrix(scores, cross) }),
  tar_target(cm_file, note_or(cm, P("cross_matrix_long.csv"), "cross-dataset scores (corpus: cross: true)"), format = "file"),
  tar_target(cm_summary_file, note_or({ extra_index; cross_summary(scores, cross) }, P("cross_summary.csv"),
                                      "cross-dataset scores"), format = "file"),
  tar_target(cm_fig, if (!is.null(cm) && nrow(cm)) save_fig(fig_cross_matrix(cm), P("fig_cross_dataset_transfer"), 18, 23) else character(),
             format = "file"),
  tar_target(gain_n, gain_vs_finetuning_species(scores, split)),
  tar_target(gain_n_files, c(note_or(gain_n, P("gain_vs_finetuning_species.csv"), "per-dataset finetune scores"),
                             note_or(attr(gain_n, "test"), P("gain_vs_finetuning_species_test.csv"), "per-dataset finetune scores")),
             format = "file"),
  tar_target(loo_all_file, note_or({ extra_index; loo_all_summary(loo_all, scores_all) }, P("loo_all_summary.csv"),
                                   "leave-one-out scores on all species (corpus: loo_all: true)"), format = "file"),
  tar_target(ho_file, note_or(holdout_finetune_summary(scores), P("holdout_finetune_summary.csv"),
                              "hold-out finetune scores (corpus: score_holdout_finetunes: true)"), format = "file"),
  tar_target(rf_file, note_or(rf_tuning_summary(scores), P("rf_tuning_summary.csv"), "tuned random forest scores"), format = "file"),
  tar_target(elith_file, note_or(elith_regions(scores), P("elith_by_region.csv"), "Elith et al. finetuned scores"), format = "file"),
  tar_target(counts_file, note_or(dataset_counts(chunk_index$file, split), P("dataset_counts.csv"), "chunk files"), format = "file"),
  ## Results 3.5 ("the leave-one-out finetunes halved the ratio on the 3,361 species of datasets they never saw"): the
  ## effort-to-truth comparison of the leave-one-out finetune and default TabPFN on the finetuning species of the
  ## dataset each leave-one-out model never saw (site predictions from the corpus project's loo_all step)
  tar_target(loo_site_index, file_index(sort(c(
    list.files(out_path(cfg, "corpus_loo_all", "sites"), pattern = "[.]rds$", full.names = TRUE),
    list.files(out_path(cfg, "corpus", "sites"), pattern = "__default[.]rds$", full.names = TRUE)))), cue = tar_cue("always")),
  tar_target(loo_effort, { if (!nrow(loo_site_index) || is.null(loo_all)) return(NULL)
    s <- read_site_preds(loo_site_index$file)
    s <- s[paste(s$corpus, s$species) %in% paste(loo_all$corpus, loo_all$species), ]
    if (!any(s$model == "loo")) return(NULL)
    effort_analysis(s, site_effort_from_chunks(chunk_index$file), loo_all) }),
  tar_target(loo_effort_file, note_or(loo_effort$comparison, P("effort_dependence_loo_all.csv"),
                                      "leave-one-out site predictions on all species"), format = "file"),
  tar_target(maps, { chunk_index
    sage <- cfg$paths$sage_eval_locations
    sp <- if (length(sage) && file.exists(sage) && requireNamespace("rhdf5", quietly = TRUE)) {
      ev <- rhdf5::h5read(sage, "predictor_data"); data.frame(lon = ev[1, ], lat = ev[2, ]) } else NULL
    fig_benchmark_maps(chunk_index$file, sp) }),
  tar_target(map_files, c(save_fig(maps$global, P("fig_benchmark_map"), 18.3, if (inherits(maps$global, "patchwork")) 18.8 else 10),
                          save_fig(maps$by_dataset, P("figS_benchmark_map_by_dataset"), 18.3, 26.7)), format = "file")
)
