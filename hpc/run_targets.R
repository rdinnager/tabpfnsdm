## Run one targets project of the analysis pipeline in this R session (crew workers start from here).
## Called by hpc/run_project.sh with the working directory set to analysis/ and TAR_PROJECT set.
## TABPFNSDM_TARGETS (optional, comma-separated) builds only those targets and what they need, e.g. the corpus
## project's prep step for the finetune array: TABPFNSDM_TARGETS=manifest_file,species_split_file.
cat(sprintf("[tabpfnsdm] project %s, config %s, output %s, allow_slow %s, device %s, targets %s\n",
            Sys.getenv("TAR_PROJECT"), Sys.getenv("TABPFNSDM_CONFIG", "config.yaml"),
            Sys.getenv("TABPFNSDM_OUTPUT", "(config)"), Sys.getenv("TABPFNSDM_ALLOW_SLOW", "(config)"),
            Sys.getenv("TABPFNSDM_TABPFN_DEVICE", "(config)"), Sys.getenv("TABPFNSDM_TARGETS", "(all)")))
t0 <- Sys.time()
args <- list(callr_function = NULL, reporter = "timestamp")
store <- Sys.getenv("TABPFNSDM_STORE")   # optional: a store outside the repo (e.g. for a smoke run)
if (nzchar(store)) args$store <- store
tg <- Sys.getenv("TABPFNSDM_TARGETS")
if (nzchar(tg)) args$names <- trimws(strsplit(tg, ",", fixed = TRUE)[[1]])
do.call(targets::tar_make, args)
cat(sprintf("[tabpfnsdm] done in %.1f h\n", as.numeric(difftime(Sys.time(), t0, units = "hours"))))
