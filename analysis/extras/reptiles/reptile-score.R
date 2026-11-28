## Score the reptile-only and all-datasets (v16) finetunes and the classical models (RF, MaxNet, GAM, MLP) on the 196
## held-out reptile species, survey test (Russell 2026-11-18: "Finetunes + classical"). Default TabPFN is already in
## output/reptiles/scores.csv. Resumable per part. 2026-11-18 tabpfn-rev-orch.
## Paths (ported 2026-11-28 from the private repo, where they were fixed to the Vulcan project folder): PROJ is the
## folder that holds this repository as tabpfnsdm/ and the run folder tabpfnsdm_runs/ (TABPFNSDM_PROJECT; default the
## parent of this repository), REPO this repository, RUNS the run folder (TABPFNSDM_RUNS).
REPO <- Sys.getenv("TABPFNSDM_REPO", normalizePath(file.path(dirname(sub("^--file=", "", grep("^--file=", commandArgs(FALSE), value = TRUE)[1])), "..", "..", ".."), winslash = "/", mustWork = FALSE))
PROJ <- Sys.getenv("TABPFNSDM_PROJECT", dirname(REPO))
RUNS <- Sys.getenv("TABPFNSDM_RUNS", file.path(PROJ, "tabpfnsdm_runs"))
P <- PROJ
setwd(file.path(REPO, "analysis")); for (f in list.files("R", pattern = "[.]R$", full.names = TRUE)) source(f)
O <- RUNS; out <- file.path(O, "v16_reptiles"); dir.create(out, showWarnings = FALSE)
ho <- readRDS(file.path(O, "output/reptiles/reptile_holdout.rds")); cat(length(ho), "held-out reptile species\n")
wr <- function(x, f) { f <- file.path(out, f); write.csv(x, paste0(f, ".tmp"), row.names = FALSE); stopifnot(file.size(paste0(f, ".tmp")) > 0); file.rename(paste0(f, ".tmp"), f); cat(f, nrow(x), "rows\n") }
if (!file.exists(file.path(out, "finetuned.csv"))) {
  man <- read.csv(file.path(O, "output/corpus/finetune_manifest.csv"))
  if (!"reptile_only" %in% man$model) man <- rbind(man, data.frame(model = "reptile_only", kind = "reptile_only", sources = "reptile",
    block_cv = FALSE, weights = file.path(O, "weights/reptile_only.pt"))[, names(man)])
  stopifnot(all(file.exists(models_for_dataset(man, "reptile")$weights)))
  wr(finetuned_species_list(ho, "reptile", man, "cuda", regimes = "survey"), "finetuned.csv")
}
if (!file.exists(file.path(out, "classical.csv"))) {
  r <- parallel::mclapply(names(ho), function(s) classical_species(ho[[s]], s, "reptile", c("rf", "maxnet", "gam", "mlp"), regimes = "survey"),
                          mc.cores = 16, mc.preschedule = FALSE)
  bad <- vapply(r, inherits, logical(1), "try-error"); if (any(bad)) { print(r[bad]); quit(status = 1) }
  wr(do.call(rbind, r), "classical.csv")
}
