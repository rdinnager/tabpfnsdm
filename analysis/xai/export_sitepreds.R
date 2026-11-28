## xai bias analysis: gather the pipeline's saved per-site survey predictions for one corpus into one table, with
## site coordinates and recording effort. CPU only, reads only.
##   v16_merged/<corpus>/sites/            default TabPFN and the classical models, ALL species of the corpus
##   v16_ft_scores/standard/<corpus>/sites/ the survey finetunes, set-aside (validation/test) species only
## One row per species x site: species, role, site, lon, lat, y, effort_target_group, effort_reptile, p_<model>...
## Site i of a species is row i of its test table in the chunk file (write_site_preds() numbers them in that order);
## a species whose prediction count differs from its test table is skipped and counted.
## Output xai/sitepreds/<corpus>.csv.gz, temp-then-rename; skipped if it exists.
## Usage: Rscript export_sitepreds.R <corpus>                                                2026-11-18 xai
cp <- commandArgs(TRUE)[1]
## Paths (ported 2026-11-28 from the private xai/ folder, where they were fixed to the Vulcan project folder): RUNS
## is the run folder (TABPFNSDM_RUNS; on Vulcan the original tabpfnsdm_runs/); TABPFNSDM_CORPUS_OUT (the corpus
## project's output), TABPFNSDM_XAI_OUT (this analysis's outputs) and BIASSIM_ROOT can point each input elsewhere.
RUNS <- Sys.getenv("TABPFNSDM_RUNS", file.path(Sys.getenv("TABPFNSDM_REPO", "."), "analysis/output/runs"))
CORPUS_OUT <- Sys.getenv("TABPFNSDM_CORPUS_OUT", file.path(RUNS, "output/corpus"))
XAI <- Sys.getenv("TABPFNSDM_XAI_OUT", file.path(RUNS, "xai"))
P <- RUNS
P_RUNS <- RUNS
od <- file.path(XAI, "sitepreds"); dir.create(od, recursive = TRUE, showWarnings = FALSE)
out <- file.path(od, paste0(cp, ".csv.gz"))
if (file.exists(out)) { cat("exists\n"); quit(save = "no") }
## TABPFNSDM_SITE_DIRS (";"-separated) names the folders of per-site prediction files; the default is the v16 run's
## layout. The pipeline keeps them all in the corpus project's sites/ folder.
sd <- Sys.getenv("TABPFNSDM_SITE_DIRS")
dirs <- if (nzchar(sd)) strsplit(sd, ";", fixed = TRUE)[[1]] else
  c(file.path(P, "v16_merged", cp, "sites"), file.path(P, "v16_ft_scores/standard", cp, "sites"))
files <- unlist(lapply(dirs, list.files, pattern = paste0("^", cp, "__.*[.]rds$"), full.names = TRUE))
stopifnot(length(files) > 0)
b <- sub("[.]rds$", "", basename(files))
model <- sub(".*__", "", b); spsafe <- sub(paste0("^", cp, "__"), "", sub("__[^_]*(_[a-z]+)*$", "", b))
spsafe <- substr(b, nchar(cp) + 3L, nchar(b) - nchar(model) - 2L)
split <- utils::read.csv(file.path(CORPUS_OUT, "species_split.csv"))
split <- split[split$corpus == cp, ]
eff <- function(f) if (file.exists(f)) utils::read.csv(f) else NULL
E <- list(target_group = eff(file.path(XAI, "effort", paste0(cp, ".csv"))), reptile = eff(file.path(XAI, "effort", paste0(cp, "_reptile.csv"))))
effort_at <- function(e, xy) {
  if (is.null(e)) return(rep(NA_real_, nrow(xy)))
  log1p(tabpfnsdm::site_effort(data.frame(lon = (e$ix + 0.5) * 0.05, lat = (e$iy + 0.5) * 0.05), xy, counts = e$n))
}
safe <- function(s) gsub("[^A-Za-z0-9_.-]", "_", s)
res <- list(); skipped <- 0L
for (f in list.files(file.path(CORPUS_OUT, "chunks"), paste0("^", cp, "_chunk[0-9]+\\.rds$"), full.names = TRUE)) {
  x <- readRDS(f)
  for (s in names(x)) {
    k <- which(spsafe == safe(s)); if (!length(k) || is.null(x[[s]]$test_xy)) next
    xy <- tabpfnsdm:::.lonlat(x[[s]]$test_xy)      # by column name: some corpora carry a site id column first
    d <- NULL
    for (i in k) {
      r <- readRDS(files[i])
      if (nrow(r) != nrow(xy)) { skipped <- skipped + 1L; next }
      if (is.null(d)) d <- data.frame(species = s, role = split$role[match(s, split$species)], site = r$site, lon = xy$lon, lat = xy$lat, y = r$y)
      else if (!identical(d$y, r$y)) { skipped <- skipped + 1L; next }
      d[[paste0("p_", model[i])]] <- r$p
    }
    if (is.null(d)) next
    d$effort_target_group <- effort_at(E$target_group, xy); d$effort_reptile <- effort_at(E$reptile, xy)
    res[[length(res) + 1L]] <- d
  }
  rm(x); gc()
}
cols <- unique(unlist(lapply(res, names)))
res <- do.call(rbind, lapply(res, function(d) { for (m in setdiff(cols, names(d))) d[[m]] <- NA_real_; d[, cols] }))
tmp <- paste0(out, ".tmp")
con <- gzfile(tmp, "w"); utils::write.csv(res, con, row.names = FALSE); close(con)
stopifnot(file.size(tmp) > 0); file.rename(tmp, out)
cat(cp, ": ", length(unique(res$species)), " species, ", nrow(res), " rows, models ", paste(sub("^p_", "", grep("^p_", cols, value = TRUE)), collapse = " "),
    "; skipped files ", skipped, "\n", sep = "")
