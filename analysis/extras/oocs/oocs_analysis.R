## Out-of-corpus species (OOCS) check, step 3: do finetuned models' predictions for species they never saw follow
## recording effort less than default TabPFN's do?
## Per corpus x species x model: regress logit(p) at the survey sites on log1p(effort) (no survey labels exist for
## these species), standardised by the SD of logit(p) -> b_sd. Two effort measures at each site, both as in the paper
## (tabpfnsdm::site_effort(): 0.05-degree cells, 3 x 3 window): tg = presence records of the dataset's own species
## (target group, computed in scripts/oocs_build.R), rep = GBIF reptile records (the simulation's bias surface).
## Paired by species: diff = b_sd(finetune) - b_sd(default). Species-pooled means (Russell 2026-11-17) with
## percentile intervals from resampling species, 2,000 draws; per corpus too.
## Reference: the same measure on the paper's set-aside species (oocs_reference.R output), where it can be set beside
## the truth-controlled slope; target-group effort only there.
## 2026-11-25, tabpfn-rev-orch.   Rscript oocs_analysis.R <in_dir> <pred_dir> <reference_csv> <out_dir>
suppressPackageStartupMessages({ library(data.table); library(tabpfnsdm) })
a <- commandArgs(TRUE); IN <- a[1]; PR <- a[2]; REF <- a[3]; OUT <- a[4]
## Paths (ported 2026-11-28 from the private repo, where they were fixed to the Vulcan project folder): PROJ is the
## folder that holds this repository as tabpfnsdm/ and the run folder tabpfnsdm_runs/ (TABPFNSDM_PROJECT; default the
## parent of this repository), REPO this repository, RUNS the run folder (TABPFNSDM_RUNS).
REPO <- Sys.getenv("TABPFNSDM_REPO", normalizePath(file.path(dirname(sub("^--file=", "", grep("^--file=", commandArgs(FALSE), value = TRUE)[1])), "..", "..", ".."), winslash = "/", mustWork = FALSE))
PROJ <- Sys.getenv("TABPFNSDM_PROJECT", dirname(REPO))
RUNS <- Sys.getenv("TABPFNSDM_RUNS", file.path(PROJ, "tabpfnsdm_runs"))
P <- PROJ
dir.create(OUT, recursive = TRUE, showWarnings = FALSE)
say <- function(...) cat(format(Sys.time(), "%H:%M:%S"), ..., "\n")
wr <- function(x, f) { f <- file.path(OUT, f); fwrite(x, paste0(f, ".tmp")); stopifnot(file.size(paste0(f, ".tmp")) > 0)
  file.rename(paste0(f, ".tmp"), f); say("wrote", f, nrow(x), "rows") }
FT <- c("per_dataset", "loo", "all_datasets")

rp <- as.data.table(arrow::read_parquet(file.path(P, "data/reptile_benchmark_occurrences.parquet"),
                                        col_select = c("decimalLongitude", "decimalLatitude")))
rp <- rp[is.finite(decimalLongitude) & is.finite(decimalLatitude), .(lon = decimalLongitude, lat = decimalLatitude)]
say(nrow(rp), "reptile records")

slope <- function(lp, le) if (length(lp) > 2 && sd(le) > 0 && sd(lp) > 0) coef(lm(lp ~ le))[["le"]] / sd(lp) else NA_real_
res <- list(); meta <- list()
for (f in sort(list.files(IN, "[.]rds$", full.names = TRUE))) {
  cp <- sub("[.]rds$", "", basename(f)); x <- readRDS(f)
  st <- as.data.table(x$sites)[, .(site, lon, lat, tg = effort)]
  st[, rep := site_effort(as.data.frame(rp), as.data.frame(st[, .(lon, lat)]))]
  meta[[cp]] <- cbind(as.data.table(x$meta), n_sites = nrow(st), cor_tg_rep = cor(log1p(st$tg), log1p(st$rep), method = "spearman"))
  pf <- list.files(PR, paste0("^", cp, "__.*[.]rds$"), full.names = TRUE)
  if (!length(pf)) { say(cp, ": no predictions yet"); next }
  for (g in pf) {
    parts <- strsplit(sub("[.]rds$", "", basename(g)), "__")[[1]]
    d <- merge(as.data.table(readRDS(g)), st, by = "site")
    lp <- qlogis(pmin(pmax(d$p, 1e-4), 1 - 1e-4))
    res[[g]] <- data.table(corpus = cp, species = parts[2], model = parts[3], n_sites = nrow(d),
                           sd_logit = sd(lp), b_tg = slope(lp, log1p(d$tg)), b_rep = slope(lp, log1p(d$rep)))
  }
  say(cp, ":", length(pf), "prediction files")
}
sl <- rbindlist(res); wr(sl, "oocs_slopes_species.csv"); wr(rbindlist(meta, fill = TRUE), "oocs_species_meta.csv")

## paired differences from default, species-pooled means with species-bootstrap intervals
boot_mean <- function(v, B = 2000L) { v <- v[is.finite(v)]; if (length(v) < 3) return(c(NA, NA))
  set.seed(32639); m <- replicate(B, mean(sample(v, replace = TRUE))); unname(quantile(m, c(.025, .975))) }
summ <- function(d, eff, by) {
  w <- dcast(d, corpus + species ~ model, value.var = eff)
  out <- list()
  for (m in intersect(FT, names(w))) {
    z <- w[is.finite(default) & is.finite(get(m)), .(corpus, species, def = default, ft = get(m))]
    z[, diff := ft - def]
    grp <- if (by == "pooled") list(pooled = z) else split(z, z$corpus)
    for (k in names(grp)) {
      g <- grp[[k]]; ci <- boot_mean(g$diff)
      out[[length(out) + 1]] <- data.table(effort = sub("b_", "", eff), scope = k,
        model = m, n_species = nrow(g), mean_default = mean(g$def), mean_finetuned = mean(g$ft), mean_diff = mean(g$diff),
        lo = ci[1], hi = ci[2], rel_change = mean(g$diff) / mean(g$def), share_reduced = mean(g$diff < 0))
    }
  }
  rbindlist(out)
}
tab <- rbindlist(lapply(c("b_tg", "b_rep"), \(e) rbind(summ(sl, e, "pooled"), summ(sl, e, "corpus"))))
wr(tab, "oocs_paired_summary.csv")
print(tab[scope == "pooled"])

## reference: the paper's set-aside species, label-free vs truth-controlled (target-group effort)
if (file.exists(REF)) {
  r <- fread(REF)[, .(corpus, species, model, free = b_free / sd_logit, truth_ctl = b_effort / sd_logit)]
  rr <- rbindlist(lapply(c("free", "truth_ctl"), \(v) {
    z <- copy(r); z[, b := get(v)]; s <- summ(z[, .(corpus, species, model, b)], "b", "pooled"); s[, measure := v]; s }))
  rr[, effort := "tg"]
  wr(rr, "oocs_reference_paired.csv"); print(rr)
}
say("done")
