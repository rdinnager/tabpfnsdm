## One deep SDM fit of the corpus project: task DEEP_SDM_TASK (0-based) of models x regimes x seeds from the config's
## `deep_sdm:` section. Called by hpc/deep_sdm.sh with the working directory set to analysis/. The fit is the corpus
## target's own function (analysis/R/deep_sdm.R deep_fit_scores()), so `tar_make()` later reuses the finished run.
## DEEP_SDM_LIST=1 prints the task table and exits. Exit 3: the regime's joint table is not built yet.
for (f in list.files("R", pattern = "[.]R$", full.names = TRUE)) source(f)
cfg <- analysis_config()
s <- deep_settings(cfg)
tasks <- expand.grid(seed = s$seeds, regime = s$regimes, model = s$models, stringsAsFactors = FALSE)[
  c("model", "regime", "seed")]
tasks$task <- seq_len(nrow(tasks)) - 1L
if (nzchar(Sys.getenv("DEEP_SDM_LIST"))) { print(tasks, row.names = FALSE); quit(status = 0) }

i <- as.integer(Sys.getenv("DEEP_SDM_TASK", "0"))
if (is.na(i) || i < 0 || i >= nrow(tasks)) stop(sprintf("task %s is outside 0-%d", Sys.getenv("DEEP_SDM_TASK"),
                                                        nrow(tasks) - 1L))
tk <- tasks[i + 1L, ]
data_file <- file.path(deep_dir(cfg), paste0("data_", tk$regime, ".rds"))
cat(sprintf("[deep] task %d of %d: %s, regime %s, seed %d; device %s; config %s; table %s\n", i, nrow(tasks),
            tk$model, tk$regime, tk$seed, s$device, Sys.getenv("TABPFNSDM_CONFIG", "config.yaml"), data_file))
if (!file.exists(data_file)) {
  message("joint table missing: ", data_file, "\nbuild it first: TAR_PROJECT=corpus TABPFNSDM_ALLOW_SLOW=true ",
          "Rscript -e 'targets::tar_make(names = deep_data)' (from analysis/)")
  quit(status = 3)
}

t0 <- Sys.time()
sc <- deep_fit_scores(cfg, data_file, tk$model, tk$seed)
run_dir <- file.path(deep_dir(cfg), sprintf("%s_%s_s%d", tk$model, tk$regime, tk$seed))
f <- write_csv_atomic(sc, file.path(run_dir, "scores.csv"))
auc <- function(v) mean(sc$value[sc$metric == "roc_auc" & sc$is_val == v], na.rm = TRUE)
cat(sprintf(paste0("[deep] done in %.2f h: attempt %s, best epoch %s, %d species scored; mean ROC-AUC %.4f on the ",
                   "validation species, %.4f on the selection species -> %s\n"),
            as.numeric(difftime(Sys.time(), t0, units = "hours")), sc$attempt[1], sc$best_epoch[1],
            length(unique(paste(sc$corpus, sc$species))), auc(TRUE), auc(FALSE), f))
