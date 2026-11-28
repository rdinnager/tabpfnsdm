## Presence-absence vs presence-background contexts (2026-11-27, tabpfn-rev-orch; Russell, Doc thread ed3d206a:
## "maybe it is related to using background in general instead of true absences. Can we test this?").
## For each species, the survey sites are split in half, stratified by occurrence (seed 32639). Half B is the query
## set in every arm; the arms differ only in the context:
##   pb   the species' presence-background table (as in the paper)
##   pa   half A of the survey: true presences and true absences
##   pbm  the presence-background table with its presences subsampled to the number of presences in half A
##        (TabPFN's balanced members then hold as many rows as in pa)
## Writes .npz tasks (tabpfnsdm::write_sdm_tasks) to <out>/<arm>/<source>/. Species with fewer than MINP presences
## in either half are skipped. CPU. Resumable per species (temp-then-rename inside write_sdm_tasks).
## Usage: Rscript export_pa.R real <corpus> <out>         (the corpus's validation species, as xai/export_tasks.R)
##        Rscript export_pa.R sim <arm> <k> <out>         (the biassim arm's dataset k set-aside species)
args <- commandArgs(TRUE)
## Paths (ported 2026-11-28 from the private xai/ folder, where they were fixed to the Vulcan project folder): RUNS
## is the run folder (TABPFNSDM_RUNS; on Vulcan the original tabpfnsdm_runs/); TABPFNSDM_CORPUS_OUT (the corpus
## project's output), TABPFNSDM_XAI_OUT (this analysis's outputs) and BIASSIM_ROOT can point each input elsewhere.
RUNS <- Sys.getenv("TABPFNSDM_RUNS", file.path(Sys.getenv("TABPFNSDM_REPO", "."), "analysis/output/runs"))
CORPUS_OUT <- Sys.getenv("TABPFNSDM_CORPUS_OUT", file.path(RUNS, "output/corpus"))
XAI <- Sys.getenv("TABPFNSDM_XAI_OUT", file.path(RUNS, "xai"))
P <- RUNS
here <- dirname(normalizePath(sub("^--file=", "", grep("^--file=", commandArgs(FALSE), value = TRUE)[1]), winslash = "/"))
src <- here
source(file.path(src, "pa_lib.R"))
if (args[1] == "real") {
  cp <- args[2]; out <- args[3]; source_name <- cp
  sp <- read_real(cp, "validation")
} else {
  arm <- args[2]; k <- as.integer(args[3]); out <- args[4]
  sp <- read_sim(arm, k, "eval"); source_name <- sprintf("%s_d%02d", arm, k)
}
cat(source_name, ":", length(sp), "species\n")
safe <- function(s) gsub("[^A-Za-z0-9._-]", "_", s)
n_ok <- 0L; n_skip <- 0L
for (s in names(sp)) {
  tf <- file.path(out, "pbm", source_name, paste0(safe(paste0(source_name, "__", s)), ".npz"))
  if (file.exists(tf)) { n_ok <- n_ok + 1L; next }
  arms <- pa_arms(sp[[s]], seed = 32639L)
  if (is.null(arms)) { n_skip <- n_skip + 1L; next }
  for (a in c("pb", "pa", "pbm")) {      # pbm last: its file marks the species done
    x <- arms[[a]]; x$source <- source_name
    d <- file.path(out, a, source_name); dir.create(d, recursive = TRUE, showWarnings = FALSE)
    tabpfnsdm::write_sdm_tasks(stats::setNames(list(x), s), d)
  }
  n_ok <- n_ok + 1L
}
cat(source_name, ": written", n_ok, " skipped (too few presences in a half)", n_skip, "\n")
