## Out-of-corpus species (OOCS) check, step 2: predict each new species at its dataset's survey sites with default
## TabPFN, the dataset's own finetune (per_dataset), the finetune that never saw the dataset (loo) and the
## all-datasets finetune. One file per species x model (resumable: an existing file is skipped).
## Input: <in_dir>/<corpus>.rds from scripts/oocs_build.R. Output: <out_dir>/<corpus>__<species>__<model>.rds with
## columns site, p.  2026-11-25, tabpfn-rev-orch.
##   Rscript oocs_predict.R <in_dir> <out_dir> <corpus> [n_species]
suppressPackageStartupMessages(library(tabpfnsdm))
a <- commandArgs(TRUE)
IN <- a[1]; OUTD <- a[2]; CP <- a[3]; N <- if (length(a) > 3) as.integer(a[4]) else Inf
W <- Sys.getenv("TABPFNSDM_WEIGHTS_DIR", file.path(Sys.getenv("TABPFNSDM_RUNS", "tabpfnsdm_runs"), "weights"))
dir.create(OUTD, recursive = TRUE, showWarnings = FALSE)
say <- function(...) cat(format(Sys.time(), "%H:%M:%S"), " ", ..., "\n", sep = "")
x <- readRDS(file.path(IN, paste0(CP, ".rds")))
models <- list(default = NULL, per_dataset = file.path(W, paste0("per_dataset_", CP, ".pt")),
               loo = file.path(W, paste0("loo_", CP, ".pt")), all_datasets = file.path(W, "all_datasets.pt"))
stopifnot(all(file.exists(unlist(models))))
sites <- x$sites
sp <- names(x$species); if (is.finite(N)) sp <- head(sp, N)
say(CP, ": ", length(sp), " species, ", nrow(sites), " sites")
for (s in sp) for (m in names(models)) {
  f <- file.path(OUTD, sprintf("%s__%s__%s.rds", CP, s, m))
  if (file.exists(f)) next
  t0 <- Sys.time()
  tr <- x$species[[s]]
  fit <- fit_tabpfn_sdm(tr, device = "cuda", weights = models[[m]])
  p <- predict(fit, sites[, fit$predictors, drop = FALSE])
  tmp <- paste0(f, ".tmp"); saveRDS(data.frame(site = sites$site, p = p), tmp); file.rename(tmp, f)
  say(s, " ", m, ": ", round(as.numeric(difftime(Sys.time(), t0, units = "secs"))), " s")
}
say("done")
