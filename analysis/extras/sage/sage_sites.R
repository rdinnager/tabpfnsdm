## Per-site survey predictions of default TabPFN and the classical models on SAGE's validation species, for the
## v16 effort-bias analysis (notes/2026-11-17_v16_effort_bias.md). The v16 SAGE corpus run scored these models but
## did not save site predictions. Uses the pipeline's own fitting code (analysis/R/scoring.R): regime_split(),
## classical_species(), tabpfn_species_list(), write_site_preds(). Resumable: a species x model whose site file
## exists is skipped. 2026-11-17, for tabpfn-rev-orch.
##
##   Rscript sage_sites.R <site_dir> <scores_csv> [n_species]      (n_species: smoke test on the first n)
suppressPackageStartupMessages(library(tabpfnsdm))
## Paths (ported 2026-11-28 from the private repo, where they were fixed to the Vulcan project folder): PROJ is the
## folder that holds this repository as tabpfnsdm/ and the run folder tabpfnsdm_runs/ (TABPFNSDM_PROJECT; default the
## parent of this repository), REPO this repository, RUNS the run folder (TABPFNSDM_RUNS).
REPO <- Sys.getenv("TABPFNSDM_REPO", normalizePath(file.path(dirname(sub("^--file=", "", grep("^--file=", commandArgs(FALSE), value = TRUE)[1])), "..", "..", ".."), winslash = "/", mustWork = FALSE))
PROJ <- Sys.getenv("TABPFNSDM_PROJECT", dirname(REPO))
RUNS <- Sys.getenv("TABPFNSDM_RUNS", file.path(PROJ, "tabpfnsdm_runs"))
P <- PROJ
source(file.path(REPO, "analysis/R/scoring.R"))
a <- commandArgs(TRUE)
SITES <- a[1]; SCORES <- a[2]; N <- if (length(a) > 2) as.integer(a[3]) else Inf
dir.create(SITES, recursive = TRUE, showWarnings = FALSE)
say <- function(...) cat(format(Sys.time(), "%H:%M:%S"), " ", ..., "\n", sep = "")
cat("tabpfnsdm", format(packageVersion("tabpfnsdm")), "from", find.package("tabpfnsdm"), "\n")

sp_split <- utils::read.csv(file.path(RUNS, "output/corpus/species_split.csv"))
val <- sp_split$species[sp_split$corpus == "sage" & sp_split$role == "validation"]
files <- sort(list.files(file.path(RUNS, "output/sage/chunks"), pattern = "^sage_chunk[0-9]+[.]rds$", full.names = TRUE))
species <- list()
for (f in files) { x <- readRDS(f); k <- intersect(names(x), val); species[k] <- x[k]; rm(x) }
species <- species[intersect(val, names(species))]
if (is.finite(N)) species <- species[seq_len(min(N, length(species)))]
say(length(species), " of ", length(val), " SAGE validation species")

site_file <- function(s, m) file.path(SITES, sprintf("%s__%s__%s.rds", "sage", gsub("[^A-Za-z0-9_.-]", "_", s), m))
append_scores <- function(d) if (!is.null(d) && nrow(d))
  utils::write.table(d, SCORES, sep = ",", row.names = FALSE, col.names = !file.exists(SCORES), append = file.exists(SCORES))

## default TabPFN (GPU), one species per call so a crash loses one species
for (s in names(species)) {
  if (file.exists(site_file(s, "default"))) next
  t0 <- Sys.time()
  r <- tabpfn_species_list(species[s], "sage", regimes = "survey", device = "cuda", site_dir = SITES)
  append_scores(r)
  say("default ", s, ": ", round(as.numeric(difftime(Sys.time(), t0, units = "secs"))), " s")
}
## classical models (CPU), one species x model at a time
models <- c("rf", "maxnet", "gam", "mlp")
todo <- expand.grid(s = names(species), m = models, stringsAsFactors = FALSE)
todo <- todo[!file.exists(mapply(site_file, todo$s, todo$m)), ]
say(nrow(todo), " classical fits to do")
res <- parallel::mclapply(seq_len(nrow(todo)), function(i) {
  t0 <- Sys.time()
  r <- classical_species(species[[todo$s[i]]], todo$s[i], "sage", todo$m[i], regimes = "survey", site_dir = SITES)
  say(todo$m[i], " ", todo$s[i], ": ", round(as.numeric(difftime(Sys.time(), t0, units = "secs"))), " s")
  r
}, mc.cores = 6, mc.preschedule = FALSE)
bad <- vapply(res, inherits, logical(1), "try-error")
if (any(bad)) say(sum(bad), " classical fits errored: ", paste(vapply(res[bad], as.character, ""), collapse = " | "))
append_scores(do.call(rbind, res[!bad]))
say("END: ", length(list.files(SITES, pattern = "^sage__")), " site files")
