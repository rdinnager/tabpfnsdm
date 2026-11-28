## xai prototypes: write the validation species of one corpus as .npz tasks (tabpfnsdm::write_sdm_tasks) and,
## with rf = 1, refit the paper's random forest (same recipe and seed as fit_comparators(): 1,000 trees, balanced
## sampsize, replace = TRUE) keeping in-bag counts, and save the leaf index of every training row and survey site
## for the first NT trees. A refit by the same recipe, not the pipeline's stored forest. CPU only.
## Resumable: a species whose files exist is skipped; files are written temp-then-rename.
## Usage: Rscript export_tasks.R <corpus> <rf 0|1> [k n]                                       2026-11-17 xai
args <- commandArgs(TRUE); cp <- args[1]; do_rf <- length(args) > 1 && args[2] == "1"
NT <- 250L
## Paths (ported 2026-11-28 from the private xai/ folder, where they were fixed to the Vulcan project folder): RUNS
## is the run folder (TABPFNSDM_RUNS; on Vulcan the original tabpfnsdm_runs/); TABPFNSDM_CORPUS_OUT (the corpus
## project's output), TABPFNSDM_XAI_OUT (this analysis's outputs) and BIASSIM_ROOT can point each input elsewhere.
RUNS <- Sys.getenv("TABPFNSDM_RUNS", file.path(Sys.getenv("TABPFNSDM_REPO", "."), "analysis/output/runs"))
CORPUS_OUT <- Sys.getenv("TABPFNSDM_CORPUS_OUT", file.path(RUNS, "output/corpus"))
XAI <- Sys.getenv("TABPFNSDM_XAI_OUT", file.path(RUNS, "xai"))
P <- RUNS
O <- CORPUS_OUT
ssplit <- read.csv(file.path(O, "species_split.csv"))
keep <- ssplit$species[ssplit$corpus == cp & ssplit$role == "validation"]
sp <- list()
for (f in list.files(file.path(O, "chunks"), paste0("^", cp, "_chunk[0-9]+\\.rds$"), full.names = TRUE)) {
  x <- readRDS(f); k <- intersect(names(x), keep); if (length(k)) sp[k] <- x[k]
}
cat(cp, ":", length(sp), "of", length(keep), "validation species found\n"); stopifnot(length(sp) == length(keep))
sp <- sp[order(names(sp))]
## optional piece k of n (args 3, 4): keep every n-th species, so n jobs split one corpus without overlap
if (length(args) > 3) { k <- as.integer(args[3]); n <- as.integer(args[4]); sp <- sp[(seq_along(sp) - 1L) %% n == k - 1L]; cat("piece", k, "of", n, ":", length(sp), "species
") }
tdir <- file.path(XAI, "tasks", cp); dir.create(tdir, recursive = TRUE, showWarnings = FALSE)
rdir <- file.path(XAI, "rf", cp); if (do_rf) dir.create(rdir, recursive = TRUE, showWarnings = FALSE)
safe <- function(s) gsub("[^A-Za-z0-9._-]", "_", s)
np <- reticulate::import("numpy")
for (s in names(sp)) {
  x <- sp[[s]]; x$source <- cp
  tf <- file.path(tdir, paste0(safe(paste0(cp, "__", s)), ".npz"))
  if (!file.exists(tf)) {
    stopifnot(!is.null(x$train_xy), !is.null(x$test_xy))
    p <- tabpfnsdm::write_sdm_tasks(stats::setNames(list(x), s), tdir)
    if (!identical(normalizePath(p), normalizePath(tf))) cat("NOTE task file is", p, "expected", tf, "\n")
  }
  if (!do_rf) next
  rf <- file.path(rdir, paste0(safe(paste0(cp, "__", s)), ".npz"))
  if (file.exists(rf)) next
  t0 <- Sys.time()
  tab <- tabpfnsdm:::.pb_table(x$train)
  stopifnot(all(vapply(tab$x, is.numeric, TRUE)))
  ok <- stats::complete.cases(tab$x)
  d <- data.frame(occ = factor(ifelse(tab$y[ok] == 1L, "yes", "no"), levels = c("no", "yes")), tab$x[ok, , drop = FALSE],
                  check.names = FALSE)
  n_pres <- sum(d$occ == "yes")
  te <- tabpfnsdm:::.drop_geometry(x$test)
  nd <- te[, names(tab$x), drop = FALSE]
  okte <- stats::complete.cases(nd)
  fit <- tabpfnsdm:::.with_seed(32639L, randomForest::randomForest(
    formula = occ ~ ., data = d, ntree = 1000, sampsize = c(no = n_pres, yes = n_pres), replace = TRUE,
    keep.inbag = TRUE))
  p_rf <- as.numeric(stats::predict(fit, nd[okte, , drop = FALSE], type = "prob")[, "yes"])
  ntr <- attr(stats::predict(fit, d, nodes = TRUE), "nodes")[, seq_len(NT), drop = FALSE]
  nte <- attr(stats::predict(fit, nd[okte, , drop = FALSE], nodes = TRUE), "nodes")[, seq_len(NT), drop = FALSE]
  inb <- fit$inbag[, seq_len(NT), drop = FALSE]
  storage.mode(ntr) <- "integer"; storage.mode(nte) <- "integer"; storage.mode(inb) <- "integer"
  tmp <- sub("[.]npz$", ".tmp.npz", rf)
  np$savez_compressed(tmp, ok_train = as.integer(which(ok) - 1L), ok_test = as.integer(which(okte) - 1L),
                      nodes_train = ntr, nodes_test = nte, inbag = inb, p_rf = p_rf)
  stopifnot(file.size(tmp) > 0); file.rename(tmp, rf)
  cat(format(Sys.time(), "%H:%M:%S"), s, nrow(d), "rows", n_pres, "presences", sum(okte), "sites",
      round(as.numeric(difftime(Sys.time(), t0, units = "mins")), 1), "min\n")
}
cat("tasks:", length(list.files(tdir, "[.]npz$")), " rf:", if (do_rf) length(list.files(rdir, "[.]npz$")) else NA, "\n")
