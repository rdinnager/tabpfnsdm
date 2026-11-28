## Figure 7: hold-out finetunes against survey finetunes, and richness from thresholded predictions
## (notes/2026-11-17_xai_brainstorm.md sections 8.5 and 9). Local, CPU, seconds. No titles.
## Reads C:/scratch/tabpfn_xai/an/{species_votes,community_species,richness_corpus}.csv.
## Usage: Rscript make_figures_ho.R                                                           2026-11-18 xai
suppressPackageStartupMessages({library(ggplot2); library(patchwork); library(data.table); library(ggdist)})
S <- Sys.getenv("TABPFNSDM_XAI_OUT", "xai_out")   # the analysis tables (an/) of this folder's steps
TMP <- file.path(S, "fig"); dir.create(TMP, showWarnings = FALSE)
args <- commandArgs(FALSE); here <- dirname(sub("^--file=", "", args[grep("^--file=", args)]))
OUT <- file.path(S, "figures"); dir.create(OUT, showWarnings = FALSE)   # outputs, never written into the repository
pt <- function(x) x / .pt
theme_set(theme_classic(base_size = 8) + theme(
  axis.text = element_text(size = 7, colour = "black"), axis.title = element_text(size = 8),
  strip.text = element_text(size = 8), strip.background = element_blank(),
  plot.tag = element_text(size = 10, face = "bold"), panel.grid.major = element_line(colour = "grey92", linewidth = 0.25)))
save_fig <- function(p, name, w, h) {
  for (ext in c("png", "pdf")) {
    f <- file.path(TMP, paste0(name, ".", ext))
    if (ext == "png") ggsave(f, p, width = w, height = h, units = "cm", dpi = 400, device = ragg::agg_png)
    else ggsave(f, p, width = w, height = h, units = "cm", device = cairo_pdf)
    stopifnot(file.size(f) > 0)
    tmp <- file.path(OUT, paste0(name, ".tmp.", ext)); ok <- file.copy(f, tmp, overwrite = TRUE)
    for (i in 1:20) { if (isTRUE(file.size(tmp) == file.size(f))) break; Sys.sleep(0.5) }
    stopifnot(ok, isTRUE(file.size(tmp) == file.size(f))); file.rename(tmp, file.path(OUT, paste0(name, ".", ext)))
  }
  cat("wrote", name, "\n")
}
MOD <- c(rf = "Random forest", gam = "GAM", maxnet = "MaxNet", mlp = "MLP", default = "Default TabPFN",
         per_dataset = "Survey finetune:\nthis corpus", loo = "Survey finetune:\nother 16 corpora", all_datasets = "Survey finetune:\nall 17 corpora",
         ho_per_dataset = "Hold-out finetune:\nthis corpus", ho_loo = "Hold-out finetune:\nother 16 corpora", ho_all_datasets = "Hold-out finetune:\nall 17 corpora")
COL <- c(rf = "#7F7F7F", gam = "#A6761D", maxnet = "#666666", mlp = "#B3B3B3", default = "#0072B2", per_dataset = "#D55E00", loo = "#009E73",
         all_datasets = "#CC79A7", ho_per_dataset = "#D55E00", ho_loo = "#009E73", ho_all_datasets = "#CC79A7")
M8 <- c("rf", "default", "per_dataset", "loo", "all_datasets", "ho_per_dataset", "ho_loo", "ho_all_datasets")
half <- function(D, var, lab, trans = "identity", ref = NULL, reflab = NULL, breaks = waiver(), xlim = NULL, ylab = TRUE) {
  D <- D[model %in% M8]; D[, mod := factor(MOD[model], MOD[M8])]
  D[, ho := grepl("^ho_", model)]
  p <- ggplot(D, aes(.data[[var]], mod, fill = model, colour = model))
  if (!is.null(ref)) p <- p + geom_vline(xintercept = ref, linetype = 2, linewidth = 0.3)
  p <- p + stat_halfeye(aes(slab_alpha = ho), .width = c(0.5, 0.9), point_size = 1, interval_size_range = c(0.35, 0.9), normalize = "groups", height = 0.85) +
    scale_discrete_manual("slab_alpha", values = c(`FALSE` = 0.6, `TRUE` = 0.25), guide = "none") +
    scale_fill_manual(values = COL, guide = "none") + scale_colour_manual(values = COL, guide = "none") +
    scale_x_continuous(trans = trans, breaks = breaks) + coord_cartesian(xlim = xlim) + labs(x = lab, y = NULL) +
    theme(axis.text.y = element_text(lineheight = 0.85))
  if (!is.null(ref)) p <- p + annotate("text", x = ref, y = Inf, label = reflab, size = pt(7), hjust = -0.08, vjust = 1, lineheight = 0.85)
  if (!ylab) p <- p + theme(axis.text.y = element_blank())
  p
}
V <- fread(file.path(S, "an/species_votes.csv"))
SP <- fread(file.path(S, "an/community_species.csv"))
pA <- half(V, "neff", "Effective number of training records\nthat vote on a survey site (log scale)", "log10", breaks = c(100, 300, 1000, 3000))
pB <- half(V, "sh50_w", "Share of the vote from records\nwithin 50 km of the site", "sqrt", breaks = c(0.01, 0.05, 0.2, 0.5), ylab = FALSE)
pC <- half(SP, "r_target_group", "Partial correlation of predictions with\nrecording effort, survey outcome fixed", ref = 0, reflab = "no\ndependence", ylab = FALSE)

RULE <- "prev"   # "prev" = prevalence-matching thresholds; "tss" = maximum sensitivity + specificity
R <- fread(file.path(S, if (RULE == "prev") "an/richness_prev_corpus.csv" else "an/richness_corpus.csv"))[n_species >= 14]
rich <- function(sset, v, ylab, mods, ref = NULL) {
  d <- R[species_set == sset & model %in% mods]; d[, mod := factor(MOD[model], MOD[mods])]
  md <- d[, .(y = median(get(v), na.rm = TRUE)), mod]
  p <- ggplot(d, aes(mod, .data[[v]]))
  if (!is.null(ref)) p <- p + geom_hline(yintercept = ref, linetype = 2, linewidth = 0.3)
  p + geom_line(aes(group = corpus), colour = "grey80", linewidth = 0.25) + geom_point(aes(colour = model), size = 1, alpha = 0.85) +
    geom_crossbar(data = md, aes(y = y, ymin = y, ymax = y), width = 0.55, linewidth = 0.35) +
    scale_colour_manual(values = COL, guide = "none") + labs(x = NULL, y = ylab) +
    theme(axis.text.x = element_text(angle = 40, hjust = 1, lineheight = 0.85))
}
SA <- c("gam", "maxnet", "mlp", "rf", "default", "per_dataset", "loo", "all_datasets"); AL <- c("gam", "maxnet", "mlp", "rf", "default")
pD <- rich("set-aside", "spearman", "Rank correlation, predicted vs observed\nnumber of species at a site\n(set-aside species; point = corpus; bar = median)", SA)
pE <- rich("set-aside", "effort_r_target_group", "Partial correlation of predicted richness with\nrecording effort, observed richness fixed\n(set-aside species)", SA, ref = 0)
pF <- rich("all", "spearman", "Rank correlation, predicted vs\nobserved richness\n(all species of the corpus)", AL)
pG <- rich("all", "effort_r_target_group", "Partial correlation of predicted\nrichness with effort\n(all species of the corpus)", AL, ref = 0)
f7 <- (pA + pB + pC + plot_layout(widths = c(1, 1, 1))) / (pD + pE) / (pF + pG) + plot_layout(heights = c(1.25, 1, 0.9)) +
  plot_annotation(tag_levels = "A", tag_prefix = "(", tag_suffix = ")")
save_fig(f7, "fig_xai7_holdout_and_richness", 18, 24)
