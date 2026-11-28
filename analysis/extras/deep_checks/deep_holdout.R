## Deep SDMs on the presence-background hold-outs (2026-11-26, tabpfn-rev-orch). Russell: "start a run with held-out
## data too, just so we have everything all the other models have". Two steps, one per call:
##   Rscript deep_holdout.R build <regime> <out_dir>
##     the joint table for regime holdout_random | holdout_spatial (tabpfnsdm::deep_sdm_data(); the same
##     holdout_splits() rows, seeded on the species name, as the other models' hold-out scores), from the v16_deep2
##     corpus store's chunk files and set-aside species -> <out_dir>/data_<regime>.rds (CPU, tens of GB)
##   Rscript deep_holdout.R fit <regime> <model> <seed> <out_dir>
##     tabpfnsdm::fit_deep_sdm() on that table (resumes an unfinished run; a finished one is read back), then
##     score_deep_sdm() -> <out_dir>/<model>_<regime>_s<seed>/scores.csv (GPU)
## Model selection uses the regime's own test rows of the non-set-aside species (their held-out presence and
## background rows), as the survey regime selects on the survey sites of those species.
suppressPackageStartupMessages(library(tabpfnsdm))
a <- commandArgs(TRUE)
## Paths (ported 2026-11-28 from the private repo, where they were fixed to the Vulcan project folder): PROJ is the
## folder that holds this repository as tabpfnsdm/ and the run folder tabpfnsdm_runs/ (TABPFNSDM_PROJECT; default the
## parent of this repository), REPO this repository, RUNS the run folder (TABPFNSDM_RUNS).
REPO <- Sys.getenv("TABPFNSDM_REPO", normalizePath(file.path(dirname(sub("^--file=", "", grep("^--file=", commandArgs(FALSE), value = TRUE)[1])), "..", "..", ".."), winslash = "/", mustWork = FALSE))
PROJ <- Sys.getenv("TABPFNSDM_PROJECT", dirname(REPO))
RUNS <- Sys.getenv("TABPFNSDM_RUNS", file.path(PROJ, "tabpfnsdm_runs"))
P <- PROJ
say <- function(...) cat(format(Sys.time(), "%H:%M:%S"), ..., "\n")
atomic_rds <- function(x, f) { tmp <- paste0(f, ".tmp"); saveRDS(x, tmp, compress = FALSE)
  stopifnot(file.size(tmp) > 0, file.rename(tmp, f)) }
if (a[1] == "build") {
  regime <- a[2]; out <- a[3]; dir.create(out, recursive = TRUE, showWarnings = FALSE)
  f <- file.path(out, paste0("data_", regime, ".rds"))
  if (file.exists(f)) { say(f, "exists"); quit(status = 0) }
  S <- file.path(RUNS, "v16_deep2/_targets")
  chunks <- unname(targets::tar_read(chunk_files, store = S))
  val <- targets::tar_read(deep_validation, store = S)
  say(length(chunks), "chunk files,", nrow(val), "set-aside species; building", regime)
  corpus <- sub("_chunk[0-9]+[.]rds$", "", basename(chunks))
  groups <- split(chunks, factor(corpus, levels = unique(corpus)))
  d <- deep_sdm_data(names(groups), regime, validation = val, read = function(k) do.call(c, lapply(groups[[k]], readRDS)))
  print(d)
  atomic_rds(d, f); say("wrote", f)
} else if (a[1] == "fit") {
  regime <- a[2]; model <- a[3]; seed <- as.integer(a[4]); out <- a[5]
  d <- readRDS(file.path(out, paste0("data_", regime, ".rds")))
  run_dir <- file.path(out, sprintf("%s_%s_s%d", model, regime, seed))
  t0 <- Sys.time()
  fit <- fit_deep_sdm(d, model = model, seed = seed, run_dir = run_dir, device = "cuda")
  sc <- score_deep_sdm(d, fit)
  sc$seed <- seed; sc$attempt <- fit$attempt; sc$best_epoch <- fit$best_epoch
  f <- file.path(run_dir, "scores.csv"); tmp <- paste0(f, ".tmp")
  utils::write.csv(sc, tmp, row.names = FALSE); stopifnot(file.size(tmp) > 0, file.rename(tmp, f))
  auc <- function(v) mean(sc$value[sc$metric == "roc_auc" & sc$is_val == v], na.rm = TRUE)
  say(sprintf("%s %s seed %d done in %.2f h: best epoch %d; mean ROC-AUC %.4f set-aside, %.4f selection -> %s",
              model, regime, seed, as.numeric(difftime(Sys.time(), t0, units = "hours")), fit$best_epoch,
              auc(TRUE), auc(FALSE), f))
} else stop("usage: deep_holdout.R build <regime> <out> | fit <regime> <model> <seed> <out>")
