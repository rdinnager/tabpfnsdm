## Figure for the sampling-bias analysis (notes/2026-11-17_xai_brainstorm.md section 8). Local, CPU, seconds.
## Reads C:/scratch/tabpfn_xai/an/{community_species,community_corpus,bias_species,bias_probe,bias_matrix_target_group}.csv
## and writes PNG + PDF to xai/figures/ (rendered off Drive, copied in with temp-file + rename). No titles.
## Usage: Rscript make_figures_bias.R                                                         2026-11-17 xai
suppressPackageStartupMessages({library(ggplot2); library(patchwork); library(ggrepel); library(data.table); library(ggdist)})
S <- Sys.getenv("TABPFNSDM_XAI_OUT", "xai_out")   # the analysis tables (an/) of this folder's steps
TMP <- file.path(S, "fig"); dir.create(TMP, showWarnings = FALSE)
args <- commandArgs(FALSE); here <- dirname(sub("^--file=", "", args[grep("^--file=", args)]))
OUT <- file.path(S, "figures"); dir.create(OUT, showWarnings = FALSE)   # outputs, never written into the repository
pt <- function(x) x / .pt
theme_set(theme_classic(base_size = 8) + theme(
  axis.text = element_text(size = 7, colour = "black"), axis.title = element_text(size = 8),
  strip.text = element_text(size = 8), strip.background = element_blank(),
  legend.text = element_text(size = 7), legend.title = element_text(size = 8),
  plot.tag = element_text(size = 10, face = "bold"), legend.key.size = unit(3.5, "mm"),
  panel.grid.major = element_line(colour = "grey92", linewidth = 0.25)))
MOD <- c(rf = "Random forest", default = "Default TabPFN", per_dataset = "TabPFN finetuned on\nthis corpus",
         loo = "TabPFN finetuned on the\nother 16 corpora", all_datasets = "TabPFN finetuned on\nall 17 corpora")
COL <- c(rf = "#7F7F7F", default = "#0072B2", per_dataset = "#D55E00", loo = "#009E73", all_datasets = "#CC79A7", donor = "#E69F00")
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

## (A) effort dependence of the predictions, species level, full 16-member predictions
SP <- fread(file.path(S, "an/community_species.csv"))[model %in% names(MOD)]
SP[, mod := factor(MOD[model], MOD)]
pA <- ggplot(SP, aes(r_target_group, mod, fill = model, colour = model)) + geom_vline(xintercept = 0, linetype = 2, linewidth = 0.3) +
  stat_halfeye(.width = c(0.5, 0.9), point_size = 1.1, interval_size_range = c(0.35, 0.9), slab_alpha = 0.55, normalize = "groups", height = 0.85) +
  scale_fill_manual(values = COL, guide = "none") + scale_colour_manual(values = COL, guide = "none") +
  annotate("text", x = 0, y = Inf, label = "no dependence\non effort", size = pt(7), hjust = 1.08, vjust = 1, lineheight = 0.85) +
  labs(x = "Partial correlation between a species'\npredictions and recording effort at the\nsurvey sites, survey outcome held fixed", y = NULL)

## (B) vote tilt toward heavily recorded background records
B <- fread(file.path(S, "an/bias_species.csv"))[effort == "target_group"]
KM <- c(default = "Default TabPFN", own = "TabPFN finetuned on\nthis corpus", donor = "TabPFN finetuned on\nanother single corpus\n(mean of 16)",
        loo_own = "TabPFN finetuned on the\nother 16 corpora", all = "TabPFN finetuned on\nall 17 corpora")
KC <- c(default = "default", own = "per_dataset", donor = "donor", loo_own = "loo", all = "all_datasets")
Bk <- B[kind %in% names(KM), .(tilt_bg = mean(tilt_bg), v_match = mean(v_match)), .(corpus, species, kind)]
Bk[, `:=`(mod = factor(KM[kind], KM), cl = KC[kind])]
pB <- ggplot(Bk, aes(tilt_bg, mod, fill = cl, colour = cl)) + geom_vline(xintercept = 0, linetype = 2, linewidth = 0.3) +
  stat_halfeye(.width = c(0.5, 0.9), point_size = 1.1, interval_size_range = c(0.35, 0.9), slab_alpha = 0.55, normalize = "groups", height = 0.85) +
  scale_fill_manual(values = COL, guide = "none") + scale_colour_manual(values = COL, guide = "none") +
  coord_cartesian(xlim = c(-1, 4)) +
  annotate("text", x = 0, y = Inf, label = "vote ignores\neffort", size = pt(7), hjust = -0.08, vjust = 1, lineheight = 0.85) +
  labs(x = "Extra recording effort of the background\nrecords that get the vote (vote-weighted\nminus plain mean of log effort)", y = NULL)

## (C) probe: can effort be read from the row embeddings, by block
PR <- fread(file.path(S, "an/bias_probe.csv"))[effort == "target_group" & rows == "sites"]
PR[, kind := fifelse(model == "default", "default", fifelse(grepl("^per_dataset_", model), "per_dataset", fifelse(grepl("^loo_", model), "loo", "all_datasets")))]
PM <- PR[, .(r2 = median(r2, na.rm = TRUE)), .(kind, layer)]
base <- median(unique(PR[, .(corpus, species, base)])$base, na.rm = TRUE)
pC <- ggplot(PM, aes(layer, r2, colour = kind)) + geom_hline(yintercept = base, linetype = 2, linewidth = 0.3) +
  annotate("text", x = 24, y = base, label = "same probe on the raw predictors", size = pt(7), hjust = 1, vjust = -0.5) +
  geom_line(linewidth = 0.5) + geom_point(size = 0.7) +
  geom_text_repel(data = PM[layer == 24], aes(label = sub(" (this|the other|all)", "\n\\1", gsub("\n", " ", sub("^TabPFN finetuned on", "Finetuned:", MOD[kind])))),
                  direction = "y", hjust = 0, lineheight = 0.85, box.padding = 0.1,
                  nudge_x = 0.8, size = pt(7), segment.size = 0.2, segment.colour = "grey50", xlim = c(25.5, 46), min.segment.length = 0, seed = 1) +
  scale_colour_manual(values = COL, guide = "none") + scale_x_continuous(breaks = c(0, 4, 8, 12, 16, 20, 24), expand = expansion(add = c(0.5, 21))) +
  coord_cartesian(ylim = c(0.4, 0.66)) +
  labs(x = "In-context block the survey-site embedding\nis read after (0 = before block 1)",
       y = "Effort decodable from the embedding\n(cross-validated R\u00B2 of a linear probe;\nmedian of 590 species)")

## (D, E) community level: richness against observed richness and against effort, per corpus
CM <- fread(file.path(S, "an/community_corpus.csv"))[model %in% names(MOD) & n_species >= 14]
CM[, mod := factor(gsub("\n", " ", sub("^TabPFN finetuned", "Finetuned", MOD[model])), gsub("\n", " ", sub("^TabPFN finetuned", "Finetuned", MOD)))]
com <- function(v, ylab, ref = NULL) {
  md <- CM[, .(y = median(get(v), na.rm = TRUE)), mod]
  p <- ggplot(CM, aes(mod, .data[[v]]))
  if (!is.null(ref)) p <- p + geom_hline(yintercept = ref, linetype = 2, linewidth = 0.3)
  p + geom_line(aes(group = corpus), colour = "grey75", linewidth = 0.25) + geom_point(aes(colour = model), size = 1.1, alpha = 0.85) +
    geom_crossbar(data = md, aes(y = y, ymin = y, ymax = y), width = 0.55, linewidth = 0.35) +
    geom_text_repel(data = CM[model == "all_datasets"], aes(label = corpus), size = pt(6.5), direction = "y", hjust = 0, nudge_x = 0.35,
                    segment.size = 0.15, segment.colour = "grey60", xlim = c(5.3, 7.5), min.segment.length = 0, seed = 1, box.padding = 0.08) +
    scale_colour_manual(values = COL, guide = "none") + scale_x_discrete(expand = expansion(add = c(0.5, 1.7)), labels = function(x) gsub(" (on|the) ", " \\1\n", x)) +
    labs(x = NULL, y = ylab) + theme(axis.text.x = element_text(angle = 35, hjust = 1, lineheight = 0.85))
}
pD <- com("rho_richness", "Rank correlation between predicted and\nobserved richness across survey sites\n(one point per corpus; bar = median)")
pE <- com("rich_r_target_group", "Partial correlation between predicted richness\nand recording effort, observed richness held fixed\n(one point per corpus; bar = median)", ref = 0)

## (F) does removing effort dependence go with the gain? one point per corpus x one-corpus finetune
M <- fread(file.path(S, "an/bias_matrix_target_group.csv"))
M[, what := fifelse(corpus == donor, "Its own finetune", fifelse(donor == "wet_tropics", "The wet_tropics finetune", "Another corpus's finetune"))]
M[, what := factor(what, c("Another corpus's finetune", "The wet_tropics finetune", "Its own finetune"))]
pF <- ggplot(M[order(what)], aes(d_r2, gain, colour = what)) + geom_hline(yintercept = 0, linewidth = 0.25, colour = "grey60") +
  geom_vline(xintercept = 0, linewidth = 0.25, colour = "grey60") + geom_point(size = 0.9, alpha = 0.8) +
  scale_colour_manual(values = c("grey65", "#7F0000", "#D55E00"), name = "Finetune applied to the corpus") +
  labs(x = "Change in effort dependence of the predictions\nvs default TabPFN (squared partial correlation;\nnegative = less dependent on effort)",
       y = "Change in survey ROC-AUC vs default TabPFN\n(mean over the corpus's species)") +
  theme(legend.position = "bottom", legend.title.position = "top") + guides(colour = guide_legend(nrow = 2, override.aes = list(size = 1.8)))

f6 <- (pA + pB) / (pC + pF) / (pD + pE) + plot_annotation(tag_levels = "A", tag_prefix = "(", tag_suffix = ")")
save_fig(f6, "fig_xai6_sampling_bias", 18, 23)
