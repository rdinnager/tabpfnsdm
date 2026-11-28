## Shared helpers for the presence-absence context tests (export_pa.R, ft_pa.R). 2026-11-27, tabpfn-rev-orch.
## Paths (ported 2026-11-28 from the private xai/ folder, where they were fixed to the Vulcan project folder): RUNS
## is the run folder (TABPFNSDM_RUNS; on Vulcan the original tabpfnsdm_runs/); TABPFNSDM_CORPUS_OUT (the corpus
## project's output), TABPFNSDM_XAI_OUT (this analysis's outputs) and BIASSIM_ROOT can point each input elsewhere.
RUNS <- Sys.getenv("TABPFNSDM_RUNS", file.path(Sys.getenv("TABPFNSDM_REPO", "."), "analysis/output/runs"))
CORPUS_OUT <- Sys.getenv("TABPFNSDM_CORPUS_OUT", file.path(RUNS, "output/corpus"))
XAI <- Sys.getenv("TABPFNSDM_XAI_OUT", file.path(RUNS, "xai"))
P <- RUNS
MINP <- as.integer(Sys.getenv("PA_MINP", "5"))

## the paper's xai species (xai/export_tasks.R reads the same files): role "validation" or "finetune"
read_real <- function(cp, role) {
  O <- CORPUS_OUT
  ssplit <- read.csv(file.path(O, "species_split.csv"))
  keep <- ssplit$species[ssplit$corpus == cp & ssplit$role == role]
  sp <- list()
  for (f in list.files(file.path(O, "chunks"), paste0("^", cp, "_chunk[0-9]+\\.rds$"), full.names = TRUE)) {
    x <- readRDS(f); kk <- intersect(names(x), keep); if (length(kk)) sp[kk] <- x[kk]
  }
  sp[order(names(sp))]
}

## the regional-bias simulation's species (hpc/jobs/biassim-lib.R species_file()): role "eval" or "finetune"
read_sim <- function(arm, k, role) {
  readRDS(file.path(Sys.getenv("BIASSIM_ROOT", file.path(RUNS, "biassim")), "species", arm, sprintf("d%02d_%s.rds", k, role)))
}

## half of the survey sites, stratified by occurrence
pa_split <- function(occ01, seed) {
  set.seed(seed)
  a <- logical(length(occ01))
  for (v in c(0L, 1L)) {
    i <- which(occ01 == v)
    a[i[sample.int(length(i), floor(length(i) / 2))]] <- TRUE
  }
  a
}

## the three context arms for one species, or NULL if a half has fewer than MINP presences or absences
pa_arms <- function(x, seed = 32639L) {
  tr <- tabpfnsdm:::.drop_geometry(x$train)
  te <- tabpfnsdm:::.drop_geometry(x$test)
  pred <- setdiff(names(tr), c(tabpfnsdm:::.id_cols, "occ"))
  y <- tabpfnsdm:::.as_occ01(te$occ)
  ok <- !is.na(y) & stats::complete.cases(te[, pred, drop = FALSE])
  a <- pa_split(ifelse(ok, y, -1L), seed)
  b <- ok & !a
  a <- ok & a
  if (sum(y[a] == 1) < MINP || sum(y[b] == 1) < MINP || sum(y[a] == 0) < MINP) return(NULL)
  sub_xy <- function(z, i) if (is.null(z)) NULL else as.data.frame(z)[i, , drop = FALSE]
  q <- list(test = te[b, c("occ", pred), drop = FALSE], test_xy = sub_xy(x$test_xy, b))
  pb <- c(list(train = x$train, train_xy = x$train_xy), q)
  pa <- c(list(train = te[a, c("occ", pred), drop = FALSE], train_xy = sub_xy(x$test_xy, a)), q)
  ## pbm: presences subsampled to half A's count; background kept (members draw as many as presences)
  ytr <- tabpfnsdm:::.as_occ01(tr$occ)
  ip <- which(ytr == 1); np <- sum(y[a] == 1)
  set.seed(seed + 1L)
  keep <- sort(c(if (length(ip) > np) ip[sample.int(length(ip), np)] else ip, which(ytr == 0)))
  pbm <- c(list(train = x$train[keep, , drop = FALSE], train_xy = sub_xy(x$train_xy, keep)), q)
  list(pb = pb, pa = pa, pbm = pbm)
}

## presence-absence finetuning species: every species becomes context = half A, query = half B
pa_species <- function(sp, seed = 32639L) {
  out <- list()
  for (s in names(sp)) {
    r <- pa_arms(sp[[s]], seed)
    if (!is.null(r)) { r$pa$source <- sp[[s]]$source %||% "all"; out[[s]] <- r$pa }
  }
  out
}
## finetuning species for one cell of the 2 x 2 (context labels x context/query split), via the package's own
## tabpfnsdm::holdout_splits() with the species-name seed:
##   pb_random / pb_spatial: context = the presence-background table minus a 20% random / spatial-block hold-out,
##                           query = the held-out presence-background rows (the paper's hold-out finetune target)
##   pa_random / pa_spatial: context = half of the survey sites (true absences), query = the other half, split at
##                           random or by spatial blocks (test_frac 0.5)
ft_species <- function(sp, cell) {
  lab <- sub("_.*", "", cell); reg <- sub(".*_", "", cell)
  out <- list()
  for (s in names(sp)) {
    x <- sp[[s]]
    if (lab == "pb") {
      d <- x$train; xy <- x$train_xy; frac <- 0.2
    } else {
      tr <- tabpfnsdm:::.drop_geometry(x$train)
      pred <- setdiff(names(tr), c(tabpfnsdm:::.id_cols, "occ"))
      te <- tabpfnsdm:::.drop_geometry(x$test)
      ok <- !is.na(tabpfnsdm:::.as_occ01(te$occ)) & stats::complete.cases(te[, pred, drop = FALSE])
      d <- te[ok, c("occ", pred), drop = FALSE]; xy <- as.data.frame(x$test_xy)[ok, , drop = FALSE]; frac <- 0.5
    }
    h <- tryCatch(tabpfnsdm::holdout_splits(d, xy, reg, test_frac = frac, tol = if (lab == "pa") 0.1 else 0.05,
                                            species = s), error = function(e) NULL)
    if (is.null(h)) next
    sub_xy <- function(i) as.data.frame(xy)[i, , drop = FALSE]
    out[[s]] <- list(train = d[h$train, , drop = FALSE], train_xy = sub_xy(h$train),
                     test = tabpfnsdm:::.drop_geometry(d[h$test, , drop = FALSE]), test_xy = sub_xy(h$test),
                     source = x$source %||% "all")
  }
  out
}
`%||%` <- function(a, b) if (is.null(a)) b else a
