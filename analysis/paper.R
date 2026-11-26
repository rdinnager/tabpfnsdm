## Project "paper": every table, figure and quoted number of the paper and its Supplement, computed from the other
## projects' outputs (score files, the species data they wrote as chunk files, per-site survey predictions). Nothing
## here reads a released result. All targets are fast (CPU, minutes; the joint models' bootstraps dominate).
## Smoke run: config_toy.yaml sets run: paper_standins: true, which stands in copies of default TabPFN for the
## finetuned, tuned and unbalanced models a toy release cannot have, so every target runs (see paper_standins()).
library(targets)
for (f in list.files("R", pattern = "[.]R$", full.names = TRUE)) source(f)
cfg <- analysis_config()
tar_option_set(packages = "tabpfnsdm", error = "stop")
NSIM <- as.integer(cfg$run$nsim %||% 1000L)
NCPU <- as.integer(cfg$run$paper_cpus %||% 1L)
P <- \(f) out_path(cfg, "paper", f)
## index of a set of input files by content, so a changed or added file reruns what depends on it
## a table, or a one-row note when its input is not available yet
write_or_note <- function(x, path, what) {
  if (is.null(x) || !NROW(x)) x <- data.frame(note = sprintf("not available: %s", what))
  write_csv_atomic(x, path)
}
## a figure, or a labelled placeholder when its input is not available yet
placeholder <- function(what) ggplot2::ggplot() + ggplot2::annotate("text", x = 0, y = 0, label = paste("Not available:", what),
                                                                   size = 8 / ggplot2::.pt) + ggplot2::theme_void()

inputs <- list(
  tar_target(score_index, file_index(paper_score_files(cfg)), cue = tar_cue("always")),
  tar_target(scores_all, read_paper_scores(score_index$file)),
  tar_target(split_index, file_index(Filter(file.exists, out_path(cfg, "corpus", "species_split.csv"))), cue = tar_cue("always")),
  tar_target(scores_split, restrict_to_validation(scores_all, split_index$file,
                                                         roles = unlist(cfg$corpus$scored_roles %||% "validation"),
                                                         roles_by_corpus = list(disdat = unlist(
                                                           cfg$run$elith_scored_roles %||% c("validation", "test"))))),
  tar_target(chunk_index, file_index(paper_chunk_files(cfg)), cue = tar_cue("always")),
  tar_target(measures, species_measures_from_chunks(chunk_index$file)),
  tar_target(effort, site_effort_from_chunks(chunk_index$file)),
  tar_target(site_index, file_index(paper_site_files(cfg)), cue = tar_cue("always")),
  tar_target(sites_raw, read_site_preds(site_index$file)),
  tar_target(standin, if (isTRUE(cfg$run$paper_standins)) paper_standins(scores_split, sites_raw) else scores_split),
  tar_target(scores, { s <- standin; attr(s, "sites") <- NULL; s }),
  tar_target(sites, if (isTRUE(cfg$run$paper_standins)) attr(standin, "sites") else sites_raw),
  tar_target(inputs_note, data.frame(
    item = c("score files", "species split", "chunk files", "site prediction files", "stand-in models (smoke run only)"),
    value = c(paste(basename(score_index$file), collapse = "; "), attr(scores_split, "split"),
              nrow(chunk_index), nrow(site_index), paste(attr(standin, "standins") %||% "none", collapse = ", ")))),
  tar_target(inputs_note_file, write_csv_atomic(inputs_note, P("inputs.csv")), format = "file"),
  ## projects other sessions own: read when present
  tar_target(other_index, { f <- c(
    sage.macro = out_path(cfg, "sage", "sage_macro.csv"), sage.paired = out_path(cfg, "sage", "sage_paired.csv"),
    sage.slopes = out_path(cfg, "sage", "sage_slopes.csv"), reptiles = out_path(cfg, "reptiles", "summary.csv"),
    simulation.did_overall = out_path(cfg, "simulation", "did_overall.csv"),
    simulation.did_by_level = out_path(cfg, "simulation", "did_by_level.csv"),
    simulation.did_slope = out_path(cfg, "simulation", "did_slope.csv"))
    f <- f[file.exists(f)]; cbind(name = names(f), file_index(unname(f))) }, cue = tar_cue("always")),
  tar_target(others, lapply(stats::setNames(other_index$file, other_index$name), read_csv_plain))
)

analyses <- list(
  ## Table 1 and Figure 2
  tar_target(table1, table1_joint(scores, nsim = NSIM, ncpus = NCPU)),
  tar_target(table1_files, c(write_csv_atomic(table1, P("table1.csv")),
                             { f <- P("table1.md"); t <- paste0(f, ".tmp"); writeLines(table1_markdown(table1), t, useBytes = TRUE)
                               file.rename(t, f); f }), format = "file"),
  ## Figure 3's bars: the joint mixed model's paired 68% intervals (Russell 2026-11-26)
  tar_target(table1_m68, table1_joint(scores, nsim = NSIM, ncpus = NCPU, method = "mixed", level = 0.68)),
  tar_target(table1_m68_file, write_csv_atomic(table1_m68, P("table1_mixed68.csv")), format = "file"),
  ## deep SDMs beside default, finetuned TabPFN and RF on the species they were scored on (Supplement figure, Results)
  tar_target(deep_t1, table1_joint(scores, nsim = NSIM, ncpus = NCPU, models = DEEP_FIG_MODELS, optional = NULL)),
  tar_target(deep_m68, table1_joint(scores, nsim = NSIM, ncpus = NCPU, models = DEEP_FIG_MODELS, optional = NULL,
                                    method = "mixed", level = 0.68)),
  tar_target(deep_t1_files, c(write_csv_atomic(deep_t1, P("deep_comparison.csv")),
                              write_csv_atomic(deep_m68, P("deep_comparison_mixed68.csv"))), format = "file"),
  ## rank-based tests (Friedman aligned ranks, post hoc; Valavi et al. 2022)
  tar_target(ranks_main, rank_tests(scores)),
  tar_target(ranks_deep, rank_tests(scores, DEEP_FIG_MODELS)),
  tar_target(ranks_files, c(write_csv_atomic(ranks_main$omnibus, P("ranks_friedman.csv")),
                            write_csv_atomic(ranks_main$pairs, P("ranks_posthoc.csv")),
                            write_csv_atomic(ranks_main$ranks, P("ranks_mean.csv")),
                            write_csv_atomic(ranks_deep$omnibus, P("ranks_deep_friedman.csv")),
                            write_csv_atomic(ranks_deep$pairs, P("ranks_deep_posthoc.csv")),
                            write_csv_atomic(ranks_deep$ranks, P("ranks_deep_mean.csv"))), format = "file"),
  tar_target(s21, table_s21(scores)),
  tar_target(s21_file, write_csv_atomic(s21, P("tableS21_dataset_means.csv")), format = "file"),
  tar_target(species_tab, species_table(scores, measures)),
  tar_target(species_tab_file, write_csv_atomic(species_tab, P("tableS_species_metrics.csv")), format = "file"),
  ## hold-out versus survey (R1.7)
  tar_target(holdout, holdout_analysis(scores, nsim = NSIM, ncpus = NCPU)),
  tar_target(holdout_files, c(write_or_note(holdout$gaps, P("holdout_vs_survey_gaps.csv"), "hold-out scores"),
                              write_or_note(holdout$means, P("holdout_vs_survey_means.csv"), "hold-out scores")), format = "file"),
  ## block-CV cost (M6)
  tar_target(blockcost, block_cost_analysis(scores, nsim = NSIM, ncpus = NCPU)),
  tar_target(blockcost_file, write_or_note(blockcost, P("block_cost.csv"), "both tests"), format = "file"),
  ## sample size and extent (M4)
  tar_target(m4, m4_analysis(scores, measures, nsim = NSIM, ncpus = NCPU)),
  tar_target(m4_files, c(write_csv_atomic(m4$slopes, P("m4_npres_slopes.csv")),
                         write_csv_atomic(m4$slopes_vs_rf, P("m4_npres_slopes_vs_rf.csv")),
                         write_csv_atomic(m4$diff_at, P("m4_npres_diff_at.csv")),
                         write_csv_atomic(m4$extent, P("m4_extent_slopes_vs_rf.csv"))), format = "file"),
  ## calibration (R1.5), where finetuning helps (R2.6), blanketing (R2.3)
  tar_target(calibration, calibration_analysis(scores)),
  tar_target(calibration_file, write_csv_atomic(calibration, P("calibration_slopes.csv")), format = "file"),
  tar_target(hardness, hardness_analysis(scores)),
  tar_target(hardness_files, c(write_or_note(hardness$cor, P("hardness_correlations.csv"), "per-dataset finetune"),
                               write_or_note(hardness$by_dataset, P("hardness_by_dataset.csv"), "per-dataset finetune")),
             format = "file"),
  tar_target(blanket, blanketing_analysis(scores, measures)),
  tar_target(blanket_files, c(write_or_note(blanket$within, P("blanketing_within.csv"), "per-dataset finetune and coordinates"),
                              write_or_note(blanket$between, P("blanketing_between.csv"), "per-dataset finetune and coordinates"),
                              write_or_note(blanket$by_dataset, P("blanketing_by_dataset.csv"), "per-dataset finetune and coordinates")),
             format = "file"),
  ## per-site analyses: recording effort, reliability diagrams
  tar_target(effort_res, effort_analysis(sites, effort, scores)),
  tar_target(effort_files, c(write_or_note(effort_res$comparison, P("effort_dependence.csv"), "per-site predictions"),
                             write_or_note(effort_res$slopes, P("effort_slopes_species.csv"), "per-site predictions")),
             format = "file"),
  tar_target(reliability, reliability_analysis(sites, scores)),
  tar_target(reliability_file, write_or_note(reliability, P("reliability_bins.csv"), "per-site predictions"), format = "file"),
  ## R1.4, M5, M3, timing
  tar_target(rf_tuned, rf_tuned_analysis(scores, nsim = NSIM, ncpus = NCPU)),
  tar_target(rf_tuned_files, c(write_or_note(rf_tuned$contrasts, P("rf_tuned.csv"), "tuned random forest scores"),
                               write_or_note(rf_tuned$by_corpus, P("rf_tuned_by_corpus.csv"), "tuned random forest scores"),
                               write_or_note(rf_tuned$calibration, P("rf_tuned_calibration.csv"), "tuned random forest scores")),
             format = "file"),
  tar_target(unbalanced, unbalanced_analysis(scores, nsim = NSIM, ncpus = NCPU)),
  tar_target(unbalanced_files, c(write_or_note(unbalanced$contrasts, P("unbalanced.csv"), "unbalanced TabPFN scores"),
                                 write_or_note(unbalanced$calibration, P("unbalanced_calibration.csv"), "unbalanced TabPFN scores")),
             format = "file"),
  tar_target(deep, deep_analysis(scores)),
  tar_target(deep_file, write_or_note(deep, P("deep_sdm_paired.csv"), "DeepSDM / MaskSDM scores"), format = "file"),
  tar_target(timing, timing_analysis(scores)),
  tar_target(timing_file, write_or_note(timing, P("timing.csv"), "fit times in the score files"), format = "file"),
  ## SAGE, reptiles and simulations: which of those projects' summaries were found
  tar_target(others_file, write_or_note(other_index, P("other_projects.csv"),
                                        "no SAGE, reptile or simulation summaries yet"), format = "file")
)

figures <- list(
  tar_target(fig_results_files, save_figure(fig_results(table1, table1_m68), P("fig_results"), 18, 9.8), format = "file"),
  tar_target(fig_deep_files, save_figure(fig_results(deep_t1, deep_m68), P("figS_deep_sdm"), 18, 9.8), format = "file"),
  tar_target(fig_holdout_files, unlist(lapply(c("roc_auc", "pr_auc"), \(m) save_figure(
    if (is.null(holdout$means)) placeholder("hold-out scores") else fig_holdout(holdout$means, m),
    P(paste0("fig_holdout_vs_survey_", m)), 18, 9))), format = "file"),
  tar_target(fig_npres_files, save_figure(fig_npres(m4, "roc_auc"), P("fig_npres_roc_auc"), 18, 13), format = "file"),
  tar_target(fig_npres_vs_rf_files, save_figure(fig_npres_vs_rf(m4, "roc_auc"), P("figS_npres_vs_rf_roc_auc"), 18, 22),
             format = "file"),
  tar_target(fig_species_files, unlist(lapply(c("survey", "block"), \(r) save_figure(fig_species(species_tab, r, "roc_auc"),
                                                                                     P(paste0("fig_species_", r, "_roc_auc")), 18, 24))),
             format = "file"),
  tar_target(fig_reliability_files, save_figure(if (is.null(reliability)) placeholder("per-site predictions") else
                                                  fig_reliability(reliability), P("figS_reliability"), 11, 12.5), format = "file"),
  tar_target(fig_overview_files, save_figure(fig_overview(length(unique(scores$corpus)), length(tabpfnsdm::benchmark_predictors())),
                                             P("fig_overview"), 18, 9.4), format = "file"),
  tar_target(schematic, fig_tabpfn_schematic(length(tabpfnsdm::benchmark_predictors()))),
  tar_target(fig_schematic_files, c(save_figure(schematic$full, P("figS_tabpfn_schematic"), 18, 12.5),
                                    save_figure(schematic$main, P("fig_tabpfn_one_species"), 11, 6.5)), format = "file")
)

numbers <- list(
  tar_target(numbers_all, list(
    numbers_table1(table1),
    as_numbers(table1[table1$term == "level" & table1$model == "default", ], "counts.table1", c("regime", "metric"),
               c("n_species", "n_corpora"), "table1"),
    as_numbers(s21, "s21", c("regime", "metric", "model"), c("n_corpora", "mean", "diff", "corpora_above_reference"), "table_s21"),
    as_numbers(holdout$gaps, "holdout", c("holdout", "metric", "model"),
               c("n_species", "gap", "gap_lo95", "gap_hi95", "gap_vs_baseline", "vs_baseline_lo95", "vs_baseline_hi95",
                 "vs_baseline_p", "holdout_vs_reference", "survey_vs_reference", "did", "did_lo95", "did_hi95", "did_p"),
               "holdout_vs_survey"),
    as_numbers(blockcost, "blockcost", c("metric", "model"),
               c("n_species", "survey", "block", "drop", "drop_lo95", "drop_hi95", "drop_vs_baseline", "vs_baseline_lo95",
                 "vs_baseline_hi95", "vs_baseline_p"), "block_cost"),
    as_numbers(m4$slopes_vs_rf, "m4.npres_vs_rf", c("regime", "metric", "model"), c("slope", "slope_diff", "lo95", "hi95", "p"), "m4"),
    as_numbers(m4$extent, "m4.extent", c("regime", "metric", "spec", "term", "model"), c("slope", "slope_diff", "lo95", "hi95", "p"), "m4"),
    as_numbers(m4$diff_at, "m4.diff_at", c("regime", "metric", "model", "value"), c("est", "lo68", "hi68"), "m4"),
    as_numbers(calibration, "calibration", c("regime", "model"),
               c("n", "median_slope", "median_abs_dev", "abs_dev_q25", "abs_dev_q75", "share_below_1"), "calibration"),
    as_numbers(hardness$cor, "hardness", c("regime", "test"), c("rho", "p", "n", "n_datasets"), "hardness"),
    as_numbers(blanket$within, "blanketing.within", c("regime", "model"), c("estimate", "se", "t"), "blanketing"),
    as_numbers(blanket$between, "blanketing.between", "regime", c("rho", "p", "n_datasets"), "blanketing"),
    as_numbers(effort_res$comparison, "effort", "model",
               c("n_species", "median_rel", "median_rel_reference", "reduction", "share_species_lower", "datasets_lower",
                 "n_datasets", "sign_p", "abs_sd_balanced", "abs_sd_balanced_reference", "wilcox_p"), "effort"),
    as_numbers(rf_tuned$contrasts, "rf_tuned", c("metric", "contrast"),
               c("n_species", "n_corpora", "diff", "diff_lo", "diff_hi", "diff_p", "corpora_above_reference", "share_a_better"),
               "rf_tuned"),
    as_numbers(rf_tuned$calibration, "rf_tuned.calibration", "model", c("median_slope", "median_abs_dev"), "rf_tuned"),
    as_numbers(unbalanced$contrasts, "unbalanced", c("regime", "metric"),
               c("n_species", "diff", "diff_lo", "diff_hi", "diff_p", "share_unbalanced_better"), "unbalanced"),
    as_numbers(unbalanced$calibration, "unbalanced.calibration", c("regime", "model"), c("median_slope", "median_abs_dev"), "unbalanced"),
    as_numbers(deep, "deep", c("regime", "metric", "a", "b"), c("n_species", "mean_diff", "median_diff", "share_a_better", "wilcox_p"), "deep_sdm"),
    as_numbers(timing, "timing", "model", c("n", "median_secs", "q90_secs", "median_train_rows", "median_sites"), "timing"),
    if (!is.null(reliability)) data.frame(id = "reliability.n_species", value = attr(reliability, "n_species"),
                                          description = "species in the reliability diagrams", source = "reliability"),
    do.call(rbind, lapply(names(others), \(nm) numbers_generic(others[[nm]], nm, sub("[.].*$", "", nm)))))),
  tar_target(numbers_file, write_numbers(numbers_all, P("numbers.csv")), format = "file")
)

c(inputs, analyses, figures, numbers)
