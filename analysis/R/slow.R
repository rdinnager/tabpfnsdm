## Slow steps (GPU work, finetuning, full-scale simulation, anything over ~10 minutes on a laptop) are
## guarded: they run only with `run: allow_slow: true` in the configuration (or TABPFNSDM_ALLOW_SLOW=true).
## Each has a reduced twin that runs in the test suite or the toy configuration, so the code is exercised even
## when the full step is not. A guarded step whose output is already built is not rerun by targets.

allow_slow <- function(cfg) {
  v <- Sys.getenv("TABPFNSDM_ALLOW_SLOW")
  if (nzchar(v)) as.logical(v) else isTRUE(cfg$run$allow_slow)
}

#' Stop unless slow steps are allowed. `what` names the step and `how` where it is normally run.
guard_slow <- function(cfg, what, how = "a GPU node (see hpc/README.md)") {
  if (!allow_slow(cfg))
    stop(sprintf(paste0("'%s' is a slow step and allow_slow is off. Run it on %s with ",
                        "TABPFNSDM_ALLOW_SLOW=true, or use the released output for it."), what, how), call. = FALSE)
  invisible(TRUE)
}
