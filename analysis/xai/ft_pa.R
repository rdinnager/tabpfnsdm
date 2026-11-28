## Test 2 of the vote-broadening tests, as a 2 x 2 (2026-11-27, tabpfn-rev-orch): a per-dataset finetune whose
## training tasks have context labels presence-background (pb) or presence-absence (pa), and a context/query split
## that is random or by spatial blocks (pa_lib.R ft_species()). All four cells use the same recipe, that of the
## regional-bias simulation (hpc/jobs/biassim-ft.R): tabpfnsdm::finetune_tabpfn_sdm(), per-dataset,
## EPOCHS x TPS tasks (default 20 x 1200). GPU. Resumable (<out>.state).
## Usage: Rscript ft_pa.R <cell> real <corpus> <out.pt> [epochs tps]
##        Rscript ft_pa.R <cell> sim <arm> <k> <out.pt> [epochs tps]
##   cell: pb_random, pb_spatial, pa_random, pa_spatial.  PA_MAX_STEPS: stop after that many steps (smoke test).
args <- commandArgs(TRUE)
here <- dirname(normalizePath(sub("^--file=", "", grep("^--file=", commandArgs(FALSE), value = TRUE)[1]), winslash = "/"))
source(file.path(here, "pa_lib.R"))
cell <- args[1]; args <- args[-1]
stopifnot(cell %in% c("pb_random", "pb_spatial", "pa_random", "pa_spatial"))
if (args[1] == "real") {
  sp <- read_real(args[2], "finetune"); nm <- args[2]; rest <- args[-(1:2)]
} else {
  sp <- read_sim(args[2], as.integer(args[3]), "finetune"); nm <- sprintf("%s_d%02d", args[2], as.integer(args[3]))
  rest <- args[-(1:3)]
}
for (s in names(sp)) sp[[s]]$source <- nm
out <- rest[1]
epochs <- if (length(rest) > 1) as.integer(rest[2]) else 20L
tps <- if (length(rest) > 2) as.integer(rest[3]) else 1200L
smoke <- as.integer(Sys.getenv("PA_MAX_STEPS", "0"))
if (smoke > 0) out <- sub("[.]pt$", ".smoke.pt", out)
if (file.exists(out)) { cat(out, "exists\n"); quit(save = "no") }
ft <- ft_species(sp, cell)
cat(nm, cell, ":", length(sp), "finetuning species,", length(ft), "with a valid split; context rows median",
    stats::median(vapply(ft, function(x) nrow(x$train), 0)), "query rows median",
    stats::median(vapply(ft, function(x) nrow(x$test), 0)), ";", epochs, "epochs x", tps, "tasks ->", out, "\n")
dir.create(dirname(out), recursive = TRUE, showWarnings = FALSE)
t0 <- Sys.time()
w <- tabpfnsdm::finetune_tabpfn_sdm(ft, out, epochs = epochs, target_per_source = tps, cap_sources = FALSE,
                                    device = "cuda", max_steps = if (smoke > 0) smoke else NULL)
h <- attr(w, "history"); print(h)
tmp <- sub("[.]pt$", "_history.tmp.csv", out); utils::write.csv(h, tmp, row.names = FALSE)
file.rename(tmp, sub("[.]pt$", "_history.csv", out))
cat("done in", round(as.numeric(difftime(Sys.time(), t0, units = "hours")), 2), "h\n")
