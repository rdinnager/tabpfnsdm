## Project "xai": what finetuning changes inside TabPFN (Results 3.5; main-text Figures 7 and 8; Supplement S23 with
## Table S15 and Figures S8-S13 and S21; the vote-broadening tests behind the Discussion, Section S[X]).
## Every step is a script in analysis/xai/ (ported 2026-11-28 from the private xai/ folder, which produced the paper's
## numbers on Vulcan, 2026-11-17/18 and 2026-11-27/28); each is resumable per species on its own, and runs here as one
## target per corpus (or per task). Inputs: the corpus project's output (chunk files, species split, per-site survey
## predictions), the finetuned weights (paths: weights), and for the simulated arms of the vote-broadening tests the
## biassim project's species. GPU steps (vote maps, the bias probe, loss-change allocation, the context-length test,
## the 2 x 2 finetunes and their votes) are guarded (R/slow.R); the rest is CPU and fast.
## Run:  Sys.setenv(TAR_PROJECT = "xai"); targets::tar_make(callr_function = NULL)     (from analysis/)
library(targets)
for (f in list.files("R", pattern = "[.]R$", full.names = TRUE)) source(f)
cfg <- analysis_config()
X <- cfg$xai %||% list()
toy <- isTRUE(X$toy)
slow <- function(what, how = "a GPU node (see hpc/README.md)") if (!toy) guard_slow(cfg, what, how)
tar_option_set(error = "stop")

xai_out <- normalizePath(out_path(cfg, "xai", "."), winslash = "/", mustWork = FALSE)
corpus_out <- normalizePath(out_path(cfg, "corpus", "."), winslash = "/", mustWork = FALSE)
env <- c(TABPFNSDM_REPO = normalizePath("..", winslash = "/"),
         TABPFNSDM_RUNS = normalizePath(out_path(cfg, "runs", "."), winslash = "/", mustWork = FALSE),
         TABPFNSDM_WEIGHTS_DIR = normalizePath(cfg$paths$weights, winslash = "/", mustWork = FALSE),
         TABPFNSDM_CORPUS_OUT = corpus_out, TABPFNSDM_XAI_OUT = xai_out,
         BIASSIM_ROOT = normalizePath(out_path(cfg, "biassim", "."), winslash = "/", mustWork = FALSE),
         TABPFNSDM_SITE_DIRS = normalizePath(out_path(cfg, "corpus", "sites"), winslash = "/", mustWork = FALSE),
         TABPFNSDM_XAI_DEVICE = if (toy) "cpu" else "cuda")
python <- X$python %||% Sys.getenv("RETICULATE_PYTHON", "python")

#' Run one step of analysis/xai/ with the project's paths: an R script through callr, a Python script with the
#' configured interpreter. Returns `outputs` (paths under the xai output folder) after checking they exist.
run_xai <- function(script, args = character(), outputs = character()) {
  s <- file.path("xai", script)
  if (grepl("[.]py$", script)) {
    old <- Sys.getenv(names(env), unset = NA); do.call(Sys.setenv, as.list(env))
    on.exit(for (k in names(old)) if (is.na(old[[k]])) Sys.unsetenv(k) else do.call(Sys.setenv, stats::setNames(list(old[[k]]), k)))
    rc <- system2(python, c(shQuote(s), shQuote(as.character(args))))
    if (rc != 0) stop(script, " failed (exit ", rc, ")")
  } else {
    callr::rscript(s, cmdargs = as.character(args), env = c(callr::rcmd_safe_env(), env), show = TRUE)
  }
  f <- file.path(xai_out, outputs)
  if (length(f) && !all(file.exists(f))) stop(script, ": expected output missing: ", paste(f[!file.exists(f)], collapse = ", "))
  f
}

## the 15 paired surveys (the xai analyses use their 590 test species; Elith et al. and SAGE are not in them)
paired <- setdiff(unlist(cfg$finetunes$survey_sources), c("disdat", "sage"))
donors <- unlist(X$donors %||% c("wet_tropics", "nwca", "czech", "uk"))
pa_sims <- expand.grid(arm = unlist(X$pa_arms %||% c("A", "C", "D", "E")), k = seq_len(X$pa_datasets %||% 6L),
                       stringsAsFactors = FALSE)
cells <- expand.grid(cell = c("pb_random", "pb_spatial", "pa_random", "pa_spatial"),
                     src = unlist(X$cell_sources %||% c("sim:C:1", "sim:A:1", "real:ausplots", "real:nwca")),
                     stringsAsFactors = FALSE)
cells$weights <- file.path(xai_out, "pa", "weights", paste0(cells$cell, "_", gsub("^(sim|real):", "", gsub(":(\\d)$", "_d0\\1", cells$src)), ".pt"))

list(
  tar_target(scripts, list.files("xai", pattern = "[.](R|py)$", full.names = TRUE), format = "file"),
  tar_target(corpora, if (length(X$corpora)) intersect(unlist(X$corpora), paired) else
    intersect(paired, unique(utils::read.csv(file.path(corpus_out, "species_split.csv"))$corpus))),
  ## ---- per corpus: tasks, effort grids, site tables (CPU)
  tar_target(tasks, { scripts; run_xai("export_tasks.R", c(corpora, 1L)); corpora }, pattern = map(corpora)),
  tar_target(effort, { scripts; run_xai("export_effort.R", corpora, file.path("effort", paste0(corpora, ".csv"))) },
             pattern = map(corpora), format = "file"),
  tar_target(sites, { tasks; effort; run_xai("export_sites.py", c("--corpus", corpora)); corpora }, pattern = map(corpora)),
  tar_target(sitepreds, { effort; run_xai("export_sitepreds.R", corpora, file.path("sitepreds", paste0(corpora, ".csv.gz"))) },
             pattern = map(corpora), format = "file"),
  ## ---- per corpus, GPU: vote maps (default, the three finetunes, RF leaf weights; the hold-out finetunes; donors),
  ## the effort probe, loss-change allocation and the context-length test
  tar_target(votes, { tasks; slow(paste("vote maps on", corpora)); run_xai("vote_maps.py", c("--corpus", corpora)); corpora },
             pattern = map(corpora)),
  tar_target(votes_ho, { tasks; slow(paste("hold-out finetune vote maps on", corpora))
                         run_xai("vote_maps.py", c("--corpus", corpora, "--models", "ho_per_dataset", "ho_loo", "ho_all_datasets")); corpora },
             pattern = map(corpora)),
  tar_target(votes_donor, { tasks; slow(paste("donor vote maps on", corpora))
                            run_xai("vote_maps.py", c("--corpus", corpora, "--models", "default", "--donors", donors)); corpora },
             pattern = map(corpora)),
  tar_target(bias, { tasks; effort; slow(paste("effort probe on", corpora)); run_xai("bias.py", c("--corpus", corpora)); corpora },
             pattern = map(corpora)),
  tar_target(bias_ho, { tasks; effort; slow(paste("hold-out effort probe on", corpora))
                        run_xai("bias.py", c("--corpus", corpora, "--prefix", "ho_")); corpora }, pattern = map(corpora)),
  tar_target(lca, { tasks; slow(paste("loss-change allocation on", corpora)); run_xai("lca.py", c("--corpus", corpora)); corpora },
             pattern = map(corpora)),
  tar_target(ctxlen, { tasks; slow(paste("context-length test on", corpora)); run_xai("ctxlen.py", c("--corpus", corpora)); corpora },
             pattern = map(corpora)),
  tar_target(vote_one, { tasks; slow("the one-species vote map")
                         run_xai("vote_one.py", c("--corpus", X$map_corpus %||% "uk", "--species", X$map_species %||% "4T4PL")) }),
  ## ---- weights only (CPU): task-vector geometry of the finetunes
  tar_target(taskvec, { scripts; run_xai("taskvec.py", c(env[["TABPFNSDM_WEIGHTS_DIR"]], X$default_checkpoint %||% "v3_default",
                                                          file.path(xai_out, "taskvec"))) }),
  tar_target(taskvec_ho, { scripts; run_xai("ho_taskvec.py") }),
  ## ---- analysis tables (CPU, seconds): an/
  tar_target(an_votes, { votes; votes_ho; votes_donor; run_xai("analyse_votes.py", c(file.path(xai_out, "votes"), file.path(xai_out, "an")),
                                                                "an/species_votes.csv") }, format = "file"),
  tar_target(an_bias, { bias; run_xai("analyse_bias.py", c(file.path(xai_out, "bias"), file.path(xai_out, "an")),
                                      c("an/bias_species.csv", "an/bias_probe.csv")) }, format = "file"),
  tar_target(an_bias_ho, { bias_ho; run_xai("analyse_bias.py", c(file.path(xai_out, "bias_ho"), file.path(xai_out, "an_ho"), "ho")) }),
  tar_target(an_lca, { lca; run_xai("analyse_lca.py", c(file.path(xai_out, "lca"), file.path(xai_out, "an"))) }),
  tar_target(an_richness, { sitepreds
    run_xai("analyse_richness.py", c(file.path(xai_out, "sitepreds"), file.path(xai_out, "an")))
    run_xai("analyse_richness.py", c(file.path(xai_out, "sitepreds"), file.path(xai_out, "an"), "prev"), "an/richness_prev_corpus.csv")
  }, format = "file"),
  tar_target(an_community, { votes; sites; run_xai("analyse_community.py", c(file.path(xai_out, "votes"), file.path(xai_out, "sites"),
                                                                            file.path(xai_out, "an"))) }),
  ## ---- the vote-broadening tests (2026-11-27/28): contexts pb / pa / pbm for the 15 corpora and the simulated arms;
  ## the 2 x 2 finetunes of context labels x context/query split; votes; summaries; survey sites by distance
  tar_target(pa_real, { tasks; run_xai("export_pa.R", c("real", corpora, file.path(xai_out, "pa", "tasks"))); corpora },
             pattern = map(corpora)),
  tar_target(pa_sim, { scripts; run_xai("export_pa.R", c("sim", pa_sims$arm, pa_sims$k, file.path(xai_out, "pa", "tasks")))
                       sprintf("%s_d%02d", pa_sims$arm, pa_sims$k) }, pattern = map(pa_sims)),
  tar_target(pa_cells, cells),
  tar_target(pa_ft, { scripts; slow(paste("2 x 2 finetune", pa_cells$cell, pa_cells$src), "a GPU node (~2.5 h per model)")
                      s <- strsplit(pa_cells$src, ":", fixed = TRUE)[[1]]
                      run_xai("ft_pa.R", c(pa_cells$cell, s, pa_cells$weights)); pa_cells$weights },
             pattern = map(pa_cells)),
  tar_target(pa_votes_real, { pa_real; slow(paste("context-test votes on", corpora))
    w <- env[["TABPFNSDM_WEIGHTS_DIR"]]
    for (arm in c("pb", "pa", "pbm")) run_xai("vote_ctx.py", c("--tasks", file.path(xai_out, "pa/tasks", arm, corpora),
      "--out", file.path(xai_out, "pa/votes", arm, corpora), "--models", "default",
      paste0("per_dataset=", file.path(w, paste0("per_dataset_", corpora, ".pt"))),
      paste0("all_datasets=", file.path(w, "all_datasets.pt")),
      paste0("ho_per_dataset=", file.path(w, paste0("ho_per_dataset_", corpora, ".pt")))))
    corpora }, pattern = map(corpora)),
  tar_target(pa_votes_sim, { pa_sim; slow(paste("context-test votes on", pa_sim))
    bw <- file.path(env[["BIASSIM_ROOT"]], "weights", pa_sims$arm)
    for (arm in c("pb", "pa", "pbm")) run_xai("vote_ctx.py", c("--tasks", file.path(xai_out, "pa/tasks", arm, pa_sim),
      "--out", file.path(xai_out, "pa/votes", arm, pa_sim), "--models", "default",
      paste0("own=", file.path(bw, sprintf("pd_d%02d.pt", pa_sims$k))), paste0("all=", file.path(bw, "all.pt"))))
    pa_sim }, pattern = map(pa_sim, pa_sims)),
  tar_target(pa_votes_cells, { pa_ft; pa_real; pa_sim; slow("votes of the 2 x 2 finetunes")
    for (src in unique(cells$src)) {
      nm <- gsub("^(sim|real):", "", gsub(":(\\d)$", "_d0\\1", src)); nm <- sub(":", "_", nm)
      ms <- cells[cells$src == src, ]
      for (arm in c("pb", "pa", "pbm")) run_xai("vote_ctx.py", c("--tasks", file.path(xai_out, "pa/tasks", arm, nm),
        "--out", file.path(xai_out, "pa/votes", arm, nm), "--models", paste0("ft_", ms$cell, "=", ms$weights)))
    }
    TRUE }),
  tar_target(an_pa, { pa_votes_real; pa_votes_sim; pa_votes_cells
                      run_xai("analyse_pa.py", c(file.path(xai_out, "pa/votes"), file.path(xai_out, "pa/an"))) }),
  tar_target(survey_dist, { pa_votes_real; pa_votes_sim
                            run_xai("survey_dist.py", c("--pa", file.path(xai_out, "pa"), "--out", file.path(xai_out, "pa/sd"))) }),
  ## ---- figures: main-text Figures 7 and 8 (fig_main.R), and the Supplement's S8-S13 (make_figures*.R)
  tar_target(scores_file, file.path(corpus_out, "scores.csv"), format = "file"),
  tar_target(fig_main, { an_votes; an_bias; an_richness
                         run_xai("fig_main.R", c(xai_out, scores_file, file.path(xai_out, "figures")))
                         list.files(file.path(xai_out, "figures"), "^fig_(attention_vote|auc_vs_effort)[.]", full.names = TRUE) },
             format = "file"),
  tar_target(fig_supplement, { an_votes; an_bias; an_lca; an_richness; an_community; taskvec
    for (s in c("make_figures.R", "make_figures_bias.R", "make_figures_ho.R", "make_figures_scatter.R")) run_xai(s)
    list.files(file.path(xai_out, "figures"), full.names = TRUE) }, format = "file")
)
