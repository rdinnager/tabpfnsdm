## Main-text Figures 7 and 8 (Results 3.5), and Supplement Figure S21 (= Figure 8), from this folder's analysis tables.
## Ported 2026-11-28 from the private manuscript/R/fig_effort_mechanism.R (Figure 7, drawn 2026-11-27) and
## manuscript/R/fig_auc_vs_effort.R (Figure 8, 2026-11-18, labels 2026-11-28); only the paths changed.
##   Figure 7: the attention vote (species_votes.csv from analyse_votes.py; bias_species.csv and bias_probe.csv from
##             analyse_bias.py).
##   Figure 8: change in ROC-AUC / PR-AUC from default TabPFN against how strongly each model's richness error follows
##             recording effort (richness_prev_corpus.csv from analyse_richness.py with the "prev" rule; per-species
##             survey scores from the corpus project's scores.csv).
## Usage: Rscript fig_main.R <xai_out> <corpus scores.csv> <out_dir>      (CPU, seconds; figures are temp-then-rename)
suppressPackageStartupMessages({library(ggplot2); library(patchwork); library(ggrepel); library(data.table); library(ggdist)})
a <- commandArgs(TRUE)
X <- file.path(a[1], "an"); SCORES <- a[2]; OUT <- a[3]
dir.create(OUT, recursive = TRUE, showWarnings = FALSE)
set.seed(32639)
pt <- function(x) x / .pt
theme_set(theme_classic(base_size = 8) + theme(
  axis.text = element_text(size = 7, colour = "black"), axis.title = element_text(size = 8),
  strip.text = element_text(size = 8), strip.background = element_blank(),
  plot.tag = element_text(size = 10, face = "bold"),
  panel.grid.major = element_line(colour = "grey92", linewidth = 0.25)))
save_fig <- function(p, name, w, h) for (ext in c("png", "pdf")) {
  f <- file.path(OUT, paste0(name, ".", ext)); tmp <- file.path(OUT, paste0(name, ".tmp.", ext))
  if (ext == "png") ggsave(tmp, p, width = w, height = h, units = "cm", dpi = 400)
  else ggsave(tmp, p, width = w, height = h, units = "cm", device = cairo_pdf)
  stopifnot(file.size(tmp) > 0); file.rename(tmp, f)
}
MOD <- c(rf = "Random Forest", default = "Default TabPFN", per_dataset = "Per-dataset finetune",
         all_datasets = "All-datasets finetune", loo = "Leave-one-out finetune")
COL <- c(rf = "#7F7F7F", default = "#0072B2", per_dataset = "#D55E00", all_datasets = "#CC79A7", loo = "#009E73", donor = "#E69F00")
half <- function(d, x, lab, ref = NULL, reflab = NULL, trans = "identity", breaks = waiver(), xlim = NULL) {
  p <- ggplot(d, aes(.data[[x]], mod, fill = cl, colour = cl))
  if (!is.null(ref)) p <- p + geom_vline(xintercept = ref, linetype = 2, linewidth = 0.3) +
    annotate("text", x = ref, y = Inf, label = reflab, size = pt(7), hjust = -0.06, vjust = 1, lineheight = 0.85)
  p + stat_halfeye(.width = c(0.5, 0.9), point_size = 1.1, interval_size_range = c(0.35, 0.9), slab_alpha = 0.55,
                   normalize = "groups", height = 0.85) +
    scale_fill_manual(values = COL, guide = "none") + scale_colour_manual(values = COL, guide = "none") +
    scale_x_continuous(trans = trans, breaks = breaks) + coord_cartesian(xlim = xlim) + labs(x = lab, y = NULL)
}

## ---- Figure 7: the attention vote -------------------------------------------------------------------------------
if (all(file.exists(file.path(X, c("species_votes.csv", "bias_species.csv", "bias_probe.csv"))))) {
  V <- fread(file.path(X, "species_votes.csv"))[model %in% names(MOD)]
  V[, `:=`(mod = factor(MOD[model], rev(MOD)), cl = model)]
  pA <- half(V, "neff", "Effective number of training records voting\non a survey site (median site; log scale)",
             trans = "log10", breaks = c(30, 100, 300, 1000, 3000))
  pB <- half(V, "sh50_w", "Share of the vote from training records\nwithin 50 km of the site (square-root scale)",
             trans = "sqrt", breaks = c(0, 0.05, 0.1, 0.25, 0.5, 0.75)) + theme(axis.text.y = element_blank())
  KM <- c(default = "Default TabPFN", own = "Per-dataset finetune", donor = "Another dataset's\nper-dataset finetune (mean of 16)",
          all = "All-datasets finetune", loo_own = "Leave-one-out finetune")
  KC <- c(default = "default", own = "per_dataset", donor = "donor", all = "all_datasets", loo_own = "loo")
  B <- fread(file.path(X, "bias_species.csv"))[effort == "target_group" & kind %in% names(KM)]
  B <- B[, .(tilt_bg = mean(tilt_bg)), .(corpus, species, kind)]
  B[, `:=`(mod = factor(KM[kind], rev(KM)), cl = KC[kind])]
  pC <- half(B, "tilt_bg", "Extra recording effort of the background records\nthat receive the vote (vote-weighted minus\nplain mean of log effort)",
             ref = 0, reflab = "vote ignores\neffort", xlim = c(-1, 4))
  PR <- fread(file.path(X, "bias_probe.csv"))[effort == "target_group" & rows == "sites"]
  PR[, kind := fifelse(model == "default", "default", fifelse(grepl("^per_dataset_", model), "per_dataset",
                       fifelse(grepl("^loo_", model), "loo", "all_datasets")))]
  PM <- PR[, .(r2 = median(r2, na.rm = TRUE)), .(kind, layer)]
  base <- median(unique(PR[, .(corpus, species, base)])$base, na.rm = TRUE)
  last <- max(PM$layer)
  pD <- ggplot(PM, aes(layer, r2, colour = kind)) + geom_hline(yintercept = base, linetype = 2, linewidth = 0.3) +
    annotate("text", x = 0, y = base, label = "same regression on the raw predictors", size = pt(7), hjust = 0, vjust = -0.5) +
    geom_line(linewidth = 0.5) + geom_point(size = 0.7) +
    geom_text_repel(data = PM[layer == last], aes(label = gsub(" finetune", "\nfinetune", MOD[kind])), direction = "y", hjust = 0,
                    lineheight = 0.85, nudge_x = 1, size = pt(7), segment.size = 0.2, segment.colour = "grey50",
                    xlim = c(last + 1.5, last + 16), min.segment.length = 0, seed = 1, box.padding = 0.15) +
    scale_colour_manual(values = COL, guide = "none") +
    scale_x_continuous(breaks = seq(0, last, 4), expand = expansion(add = c(0.5, 14))) +
    labs(x = "Network block after which the site's internal\nrepresentation is read (0 = before the first block)",
         y = "Recording effort predicted from the site's\ninternal representation (cross-validated R²\nof a linear regression; median over species)")
  save_fig((pA + pB) / (pC + pD) + plot_annotation(tag_levels = "A", tag_prefix = "(", tag_suffix = ")"),
           "fig_attention_vote", 18, 15)
} else message("Figure 7 skipped: the vote and bias tables are not there yet")

## ---- Figure 8 (= Figure S21): discrimination against effort bias ---------------------------------------------------
if (file.exists(file.path(X, "richness_prev_corpus.csv")) && file.exists(SCORES)) {
  rich <- read.csv(file.path(X, "richness_prev_corpus.csv"))
  rich <- rich[rich$species_set == "set-aside" & rich$n_species >= 14, ]
  cps <- sort(unique(rich$corpus))
  cols <- c("corpus", "species", "regime", "model", "metric", "value")
  sc <- read.csv(SCORES)[, cols]
  sc <- sc[sc$corpus %in% cps & sc$regime == "survey", ]
  ft <- sc[sc$model %in% c("per_dataset", "all_datasets", "loo"), ]
  sp <- unique(paste(ft$corpus, ft$species))
  d <- sc[paste(sc$corpus, sc$species) %in% sp, ]
  key <- function(x) paste(x$corpus, x$species, x$metric)
  df <- d[d$model == "default", ]; d$gain <- d$value - df$value[match(key(d), key(df))]
  lab <- c(default = "Default TabPFN", rf = "Random Forest", gam = "GAM", maxnet = "MaxNet", mlp = "MLP",
           per_dataset = "Per-dataset finetune", all_datasets = "All-datasets finetune", loo = "Leave-one-out finetune")
  grp <- ifelse(names(lab) %in% c("per_dataset", "all_datasets", "loo"), "Finetuned TabPFN", "Not finetuned"); names(grp) <- names(lab)
  boot_ci <- function(v, f, B = 4000) quantile(replicate(B, f(sample(v, replace = TRUE))), c(0.16, 0.84), na.rm = TRUE)  # 68%
  pts <- do.call(rbind, lapply(intersect(names(lab), unique(rich$model)), function(m) {
    e <- rich$error_effort_r_target_group[rich$model == m]; ex <- boot_ci(e, median)
    do.call(rbind, lapply(c("roc_auc", "pr_auc"), function(mt) {
      g <- d$gain[d$model == m & d$metric == mt]; g <- g[!is.na(g)]
      yc <- if (m == "default") c(0, 0) else boot_ci(g, mean)
      data.frame(model = m, label = lab[[m]], group = grp[[m]], metric = mt, x = median(e), x_lo = ex[1], x_hi = ex[2],
                 y = if (m == "default") 0 else mean(g), y_lo = yc[1], y_hi = yc[2], n_species = length(g), n_corpora = length(e))
    }))
  }))
  rownames(pts) <- NULL
  f <- file.path(OUT, "auc_vs_effort_points.csv"); write.csv(pts, paste0(f, ".tmp"), row.names = FALSE); file.rename(paste0(f, ".tmp"), f)
  col <- c("Not finetuned" = "#7f7f7f", "Finetuned TabPFN" = "#2166ac")
  panel <- function(mt, ylab) {
    x <- pts[pts$metric == mt, ]
    ggplot(x, aes(x, y, colour = group)) + geom_hline(yintercept = 0, colour = "grey80", linewidth = 0.3) +
      geom_smooth(data = x[x$group == "Not finetuned", ], method = "lm", formula = y ~ x, se = FALSE, fullrange = TRUE,
                  colour = "grey55", linetype = "dashed", linewidth = 0.5) +
      geom_errorbar(aes(xmin = x_lo, xmax = x_hi), width = 0, linewidth = 0.4, alpha = 0.6, orientation = "y") +
      geom_errorbar(aes(ymin = y_lo, ymax = y_hi), width = 0, linewidth = 0.4, alpha = 0.6) + geom_point(size = 2.2) +
      geom_text_repel(aes(label = label), size = 2.5, seed = 1, min.segment.length = 0.2, box.padding = 0.35, point.padding = 0.25,
                      segment.colour = "grey60", segment.size = 0.25, show.legend = FALSE) +
      scale_colour_manual(values = col, name = "Model type") + scale_x_continuous(expand = expansion(mult = c(0.05, 0.35))) +
      labs(x = "How strongly the error in predicted site richness follows recording effort\n(Pearson r, median over datasets)", y = ylab) +
      theme_minimal(base_size = 8) + theme(panel.grid.minor = element_blank(), legend.position = "bottom")
  }
  p <- (panel("roc_auc", "Change in ROC-AUC vs default TabPFN\n(survey test, mean over species)") + labs(x = NULL)) /
    panel("pr_auc", "Change in PR-AUC vs default TabPFN\n(survey test, mean over species)") +
    plot_layout(guides = "collect") + plot_annotation(tag_levels = "A", tag_prefix = "(", tag_suffix = ")") &
    theme(legend.position = "bottom", plot.tag = element_text(size = 10, face = "bold"))
  save_fig(p, "fig_auc_vs_effort", 18, 18)
} else message("Figure 8 skipped: richness_prev_corpus.csv or the scores file is not there yet")
cat("figures:", OUT, "\n")
