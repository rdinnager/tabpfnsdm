## Observed against predicted species richness per survey site (notes/2026-11-17_xai_brainstorm.md section 8.7).
## Richness from prevalence-matching thresholds (analyse_richness.py ... prev). Local, CPU, seconds. No titles.
## Reads C:/scratch/tabpfn_xai/an/richness_prev_sites.csv.gz and richness_prev_corpus.csv.
## Writes fig_xai8 (set-aside species, six corpora), fig_xai9 (all species, six corpora) and the full grids
## fig_xai8_all_corpora / fig_xai9_all_corpora.
## Usage: Rscript make_figures_scatter.R                                                      2026-11-18 xai
suppressPackageStartupMessages({library(ggplot2); library(data.table)})
S <- Sys.getenv("TABPFNSDM_XAI_OUT", "xai_out")   # the analysis tables (an/) of this folder's steps
TMP <- file.path(S, "fig"); dir.create(TMP, showWarnings = FALSE)
args <- commandArgs(FALSE); here <- dirname(sub("^--file=", "", args[grep("^--file=", args)]))
OUT <- file.path(S, "figures"); dir.create(OUT, showWarnings = FALSE)   # outputs, never written into the repository
pt <- function(x) x / .pt
theme_set(theme_classic(base_size = 8) + theme(
  axis.text = element_text(size = 7, colour = "black"), axis.title = element_text(size = 8),
  strip.text = element_text(size = 7, lineheight = 0.9, margin = margin(1, 0, 1, 0)), strip.background = element_blank(),
  legend.text = element_text(size = 7), legend.title = element_text(size = 8),
  panel.grid.major = element_line(colour = "grey92", linewidth = 0.25)))
save_fig <- function(p, name, w, h) {
  for (ext in c("png", "pdf")) {
    f <- file.path(TMP, paste0(name, ".", ext))
    if (ext == "png") ggsave(f, p, width = w, height = h, units = "cm", dpi = 300, device = ragg::agg_png, limitsize = FALSE)
    else ggsave(f, p, width = w, height = h, units = "cm", device = cairo_pdf, limitsize = FALSE)
    stopifnot(file.size(f) > 0)
    tmp <- file.path(OUT, paste0(name, ".tmp.", ext)); ok <- file.copy(f, tmp, overwrite = TRUE)
    for (i in 1:20) { if (isTRUE(file.size(tmp) == file.size(f))) break; Sys.sleep(0.5) }
    stopifnot(ok, isTRUE(file.size(tmp) == file.size(f))); file.rename(tmp, file.path(OUT, paste0(name, ".", ext)))
  }
  cat("wrote", name, "\n")
}
MOD <- c(gam = "GAM", maxnet = "MaxNet", mlp = "MLP", rf = "Random forest", default = "Default TabPFN",
         per_dataset = "TabPFN finetuned on this corpus", loo = "TabPFN finetuned on the other 16", all_datasets = "TabPFN finetuned on all 17")
D <- fread(file.path(S, "an/richness_prev_sites.csv.gz"))
C <- fread(file.path(S, "an/richness_prev_corpus.csv"))
D[, effort_rank := frank(effort_target_group, na.last = "keep") / sum(!is.na(effort_target_group)), .(corpus, species_set, model)]

scatter <- function(sset, models, corpora, name, w, h, max_pts = 3000L) {
  d <- D[species_set == sset & model %in% models & corpus %in% corpora]
  cc <- C[species_set == sset & model %in% models & corpus %in% corpora]
  nsp <- cc[, .(n_species = n_species[1]), corpus]
  lab <- function(cp, m) sprintf("%s (%d species)\n%s", cp, nsp$n_species[match(cp, nsp$corpus)], MOD[m])
  ord <- CJ(corpus = corpora, model = models, sorted = FALSE)
  lev <- lab(ord$corpus, ord$model)
  d[, panel := factor(lab(corpus, model), lev)]
  cc[, panel := factor(lab(corpus, model), lev)]
  lim <- d[, .(hi = max(pred, obs)), corpus]                      # same square axes for every model of a corpus
  blank <- merge(ord, lim, by = "corpus")[, .(panel = factor(lab(corpus, model), lev), obs = c(0, hi), pred = c(0, hi)), .(corpus, model)]
  set.seed(1)
  ds <- d[, .SD[sample.int(.N, min(.N, max_pts))], panel]
  cc[, txt := sprintf("rank correlation %.2f\n%s sites", spearman, format(n_sites, big.mark = ","))]
  p <- ggplot(ds, aes(obs, pred)) + geom_blank(data = blank) +
    geom_abline(slope = 1, intercept = 0, linewidth = 0.3, colour = "grey30") +
    geom_jitter(aes(colour = effort_rank), width = 0.25, height = 0.25, size = 0.55, alpha = 0.6, stroke = 0) +
    geom_text(data = cc, aes(x = -Inf, y = Inf, label = txt), hjust = -0.05, vjust = 1.15, size = pt(6.5), lineheight = 0.9) +
    facet_wrap(~panel, scales = "free", ncol = length(models), drop = FALSE) +
    scale_colour_viridis_c(option = "viridis", limits = c(0, 1), breaks = c(0, 0.5, 1), labels = c("least recorded", "median", "most recorded"),
                           name = "Recording effort at the site (rank within the corpus)", na.value = "grey70") +
    labs(x = "Observed number of species at a survey site (grey line: predicted = observed)",
         y = "Predicted number of species (species called present with prevalence-matching thresholds)") +
    theme(legend.position = "bottom", legend.key.width = unit(14, "mm"), legend.key.height = unit(2.5, "mm"), legend.title.position = "top",
          panel.spacing = unit(1.5, "mm"))
  save_fig(p, name, w, h)
}
SA <- c("rf", "default", "per_dataset", "all_datasets"); AL <- c("gam", "rf", "default")
SIX <- c("nwca", "ausplots", "glc2023", "neon", "taiwan", "uk")
big <- function(sset) sort(unique(C[species_set == sset & n_species >= 14]$corpus))
scatter("set-aside", SA, SIX, "fig_xai8_richness_scatter_set_aside", 18, 24)
scatter("all", AL, SIX, "fig_xai9_richness_scatter_all_species", 15, 24)
scatter("set-aside", SA, big("set-aside"), "fig_xai8_all_corpora", 18, 3.9 * length(big("set-aside")) + 2)
scatter("all", AL, big("all"), "fig_xai9_all_corpora", 15, 3.9 * length(big("all")) + 2)
