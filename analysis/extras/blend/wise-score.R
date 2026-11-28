## Score weight-space blends (WiSE-FT) of pretrained TabPFN and each dataset's own per-dataset finetune on that
## dataset's set-aside species, every regime. Blends are made here by wise_blend.py (once per corpus; a later task
## reuses them). alpha values come from WISE_ALPHAS (default "0.25 0.5 0.75"); model names wise025 / wise050 / ...
## Species, chunks and batches exactly as ft-score.R / ft-es.R (disdat: validation + test, from output/elith).
## Resumable: one CSV per batch, temp file + rename, finished batches skipped.
## Usage: Rscript wise-score.R <corpus> <batch>                                          2026-11-18 tabpfn-rev-orch
args <- commandArgs(TRUE); cp <- args[1]; only <- as.integer(args[2])
alphas <- as.numeric(strsplit(Sys.getenv("WISE_ALPHAS", "0.25 0.5 0.75"), " ")[[1]])
tag <- Sys.getenv("WISE_TAG", "wise")
## Paths (ported 2026-11-28 from the private repo, where they were fixed to the Vulcan project folder): PROJ is the
## folder that holds this repository as tabpfnsdm/ and the run folder tabpfnsdm_runs/ (TABPFNSDM_PROJECT; default the
## parent of this repository), REPO this repository, RUNS the run folder (TABPFNSDM_RUNS).
REPO <- Sys.getenv("TABPFNSDM_REPO", normalizePath(file.path(dirname(sub("^--file=", "", grep("^--file=", commandArgs(FALSE), value = TRUE)[1])), "..", "..", ".."), winslash = "/", mustWork = FALSE))
PROJ <- Sys.getenv("TABPFNSDM_PROJECT", dirname(REPO))
RUNS <- Sys.getenv("TABPFNSDM_RUNS", file.path(PROJ, "tabpfnsdm_runs"))
P <- PROJ
setwd(file.path(REPO, "analysis"))
for (f in list.files("R", pattern = "[.]R$", full.names = TRUE)) source(f)
O <- file.path(RUNS, "output/corpus")
ssplit <- read.csv(file.path(O, "species_split.csv"))
man <- read.csv(file.path(O, "finetune_manifest.csv"))
src <- Sys.getenv("WISE_SOURCE", "per_dataset")   # per_dataset or loo (leave-one-dataset-out finetune; Russell 2026-11-18)
pre <- if (src == "per_dataset") "" else paste0(src, "_")
ft <- man$weights[man$model == paste0(src, "_", cp) & !man$block_cv]
stopifnot(length(ft) == 1, file.exists(ft))
W <- file.path(RUNS, "v16_wise/weights")
py <- Sys.getenv("RETICULATE_PYTHON", "python")
rc <- system2(py, c(file.path(REPO, "analysis/extras/blend/wise_blend.py"), file.path(REPO, "python"), ft, W, alphas))
stopifnot(rc == 0)
stem <- tools::file_path_sans_ext(basename(ft))
bl <- file.path(W, sprintf("%s_wise%03d.pt", stem, round(alphas * 100)))
stopifnot(all(file.exists(bl)))
regimes <- c("survey", "block", "holdout_random", "holdout_spatial")
keep <- ssplit$species[ssplit$corpus == cp & ssplit$role %in% (if (cp == "disdat") c("validation", "test") else "validation")]
CH <- if (cp %in% c("disdat", "sage")) file.path(RUNS, "output", if (cp == "disdat") "elith" else cp, "chunks") else
  file.path(O, "chunks")
sp <- list()
for (f in list.files(CH, paste0("^", cp, "_chunk[0-9]+[.]rds$"), full.names = TRUE)) {
  x <- readRDS(f); k <- intersect(names(x), keep); if (length(k)) sp[k] <- x[k]
}
cat(cp, ":", length(sp), "of", length(keep), "set-aside species found\n"); stopifnot(length(sp) == length(keep))
sp <- sp[order(names(sp))]
out <- file.path(RUNS, "v16_wise", tag, cp); dir.create(out, recursive = TRUE, showWarnings = FALSE)
batches <- split(names(sp), ceiling(seq_along(sp) / 10))
for (b in intersect(only, seq_along(batches))) {
  f <- file.path(out, sprintf("batch%03d.csv", b)); if (file.exists(f)) next
  t0 <- Sys.time()
  r <- do.call(rbind, lapply(seq_along(alphas), function(i) tabpfn_species_list(sp[batches[[b]]], cp, regimes = regimes,
         device = "cuda", model = sprintf("%swise%03d", pre, round(alphas[i] * 100)), weights = bl[i], site_dir = file.path(out, "sites"))))
  write.csv(r, paste0(f, ".tmp"), row.names = FALSE); stopifnot(file.size(paste0(f, ".tmp")) > 0); file.rename(paste0(f, ".tmp"), f)
  cat(format(Sys.time(), "%H:%M:%S"), cp, "batch", b, "of", length(batches), ":", length(batches[[b]]), "species,", nrow(r), "rows,",
      round(as.numeric(difftime(Sys.time(), t0, units = "mins")), 1), "min\n")
}
