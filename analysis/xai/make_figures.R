## Figures for the xai prototypes (notes/2026-11-17_xai_brainstorm.md §7). Local, CPU, seconds.
## Reads the analysis tables in C:/scratch/tabpfn_xai and writes PNG + PDF to xai/figures/ (rendered off Drive,
## then copied in with temp-file + rename). No titles; captions are in figures/captions.md.
## Usage: Rscript make_figures.R                                                              2026-11-17 xai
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
COL <- c(rf = "#7F7F7F", default = "#0072B2", per_dataset = "#D55E00", loo = "#009E73", all_datasets = "#CC79A7")
save_fig <- function(p, name, w, h) {
  for (ext in c("png", "pdf")) {
    f <- file.path(TMP, paste0(name, ".", ext))
    if (ext == "png") ggsave(f, p, width = w, height = h, units = "cm", dpi = 400, device = ragg::agg_png)
    else ggsave(f, p, width = w, height = h, units = "cm", device = cairo_pdf)
    stopifnot(file.size(f) > 0)
    tmp <- file.path(OUT, paste0(name, ".tmp.", ext)); ok <- file.copy(f, tmp, overwrite = TRUE)
    for (i in 1:20) { if (isTRUE(file.size(tmp) == file.size(f))) break; Sys.sleep(0.5) }   # Drive reports size late
    stopifnot(ok, isTRUE(file.size(tmp) == file.size(f))); file.rename(tmp, file.path(OUT, paste0(name, ".", ext)))
  }
  cat("wrote", name, "\n")
}
centre <- function(x, g) x - ave(x, g)

## ---------------------------------------------------------------- Figure 1: who votes
V <- fread(file.path(S, "an/species_votes.csv"))
V[, mod := factor(MOD[model], levels = MOD)]
half <- function(var, lab, trans = "identity", xlim = NULL, ref = NULL, reflab = NULL, breaks = waiver()) {
  p <- ggplot(V, aes(.data[[var]], mod, fill = model, colour = model))
  if (!is.null(ref)) p <- p + geom_vline(xintercept = ref, linetype = 2, linewidth = 0.3)
  p <- p + stat_halfeye(.width = c(0.5, 0.9), point_size = 1.1, interval_size_range = c(0.35, 0.9), slab_alpha = 0.55,
                   normalize = "groups", height = 0.85) +
    scale_fill_manual(values = COL, guide = "none") + scale_colour_manual(values = COL, guide = "none") +
    scale_x_continuous(trans = trans, breaks = breaks) + coord_cartesian(xlim = xlim) +
    labs(x = lab, y = NULL)
  if (!is.null(ref)) p <- p + annotate("text", x = ref, y = Inf, label = reflab, size = pt(7), hjust = -0.08, vjust = 1, lineheight = 0.85)
  p
}
pA <- half("neff", "Effective number of training records that vote\non a survey site's prediction (median site; log scale)",
           "log10", breaks = c(50, 100, 300, 1000, 3000))
pB <- half("reach_geo", "Geographic reach of the vote: mean distance to\nvoting records \u00F7 mean distance to all training records",
           xlim = c(0, 1.25), ref = 1, reflab = "distance-\nblind", breaks = seq(0, 1, 0.25)) + theme(axis.text.y = element_blank())
V[, slope_w := pmin(pmax(slope, -0.5), 3.2)]   # winsorised for the density only; medians and intervals are unaffected
pC <- half("slope_w", "Calibration slope on survey data", xlim = c(0, 2.6), ref = 1, reflab = "perfectly\ncalibrated")
D <- V[model == "default"]; D[, `:=`(x = centre(dens_tilt, corpus), y = centre(auc, corpus))]
pD <- ggplot(D, aes(x, y)) + geom_hline(yintercept = 0, linewidth = 0.25, colour = "grey60") +
  geom_point(size = 0.6, alpha = 0.45, colour = COL["default"]) +
  geom_smooth(method = "lm", formula = y ~ x, colour = "black", linewidth = 0.5, fill = "grey75") +
  annotate("text", x = min(D$x), y = min(D$y), hjust = 0, vjust = 0, size = pt(7),
           label = "Default TabPFN, one point per species;\nline: least-squares fit with 95% band") +
  labs(x = "Tilt of the presence vote toward densely recorded\nareas (vote-weighted minus average log records\nwithin 25 km; difference from corpus mean)",
       y = "Survey ROC-AUC\n(difference from corpus mean)")
f1 <- (pA + pB + plot_layout(widths = c(1, 1))) / (pC + pD + plot_layout(widths = c(1, 1))) +
  plot_annotation(tag_levels = "A", tag_prefix = "(", tag_suffix = ")")
save_fig(f1, "fig_xai1_who_votes", 18, 14.5)

## ---------------------------------------------------------------- Figure 2: where finetuning acts
G <- fread(file.path(S, "an/lca_groups.csv"))[objective == "rank"]
stage <- function(g) fifelse(grepl("^icl_early", g), "In-context\nblocks 1\u20138", fifelse(grepl("^icl_mid", g), "In-context\nblocks 9\u201316",
         fifelse(grepl("^icl_late", g), "In-context\nblocks 17\u201324", fifelse(grepl("^(decoder|output_norm)", g), "Retrieval\ndecoder",
         fifelse(grepl("y_encoder", g), "Label\nencoders", "Column embedder\n+ row aggregator")))))
kind <- function(g) fifelse(grepl("[.]mlp$", g), "Feed-forward layers", fifelse(grepl("[.]vo$", g), "Attention: value and output",
        fifelse(grepl("[.]qk$", g), "Attention: query and key", fifelse(grepl("scale$", g), "Attention: context-size scaling",
        fifelse(grepl("norm", g), "Normalisation layers", "All parameters of this stage")))))
G[, `:=`(stage = stage(group), kind = kind(group))]
ST <- c("Column embedder\n+ row aggregator", "Label\nencoders", "In-context\nblocks 1\u20138", "In-context\nblocks 9\u201316",
        "In-context\nblocks 17\u201324", "Retrieval\ndecoder")
KD <- c("Feed-forward layers", "Attention: value and output", "Attention: query and key", "Attention: context-size scaling",
        "Normalisation layers", "All parameters of this stage")
A <- G[, .(lca = sum(lca)), .(model, corpus, species, stage, kind)][, .(lca = -mean(lca) * 1000), .(model, stage, kind)]
A[, `:=`(stage = factor(stage, ST), kind = factor(kind, KD), mod = factor(MOD[model], MOD[3:5]))]
p2A <- ggplot(A, aes(stage, lca, fill = kind)) + geom_col(width = 0.75, colour = "white", linewidth = 0.15) +
  geom_hline(yintercept = 0, linewidth = 0.3) + facet_wrap(~mod, nrow = 1) +
  scale_fill_manual(values = c("#D55E00", "#0072B2", "#56B4E9", "#F0E442", "#999999", "#444444"), name = "Parameter type") +
  labs(x = "Stage of the network (input \u2192 output)",
       y = "Reduction in survey ranking loss credited\nto the stage's weight change (\u00D7 1000; mean of 590 species)") +
  theme(axis.text.x = element_text(angle = 40, hjust = 1, lineheight = 0.85), legend.position = "bottom") +
  guides(fill = guide_legend(nrow = 2))
L <- fread(file.path(S, "an/lca_species.csv"))[objective == "rank"]
L[, `:=`(x = centre(first_order, corpus), y = centre(dauc, corpus)), model]
L[, mod := factor(MOD[model], MOD[3:5])]
p2B <- ggplot(L, aes(x, y)) + geom_hline(yintercept = 0, linewidth = 0.25, colour = "grey60") +
  geom_vline(xintercept = 0, linewidth = 0.25, colour = "grey60") +
  geom_point(aes(colour = model), size = 0.5, alpha = 0.4) + scale_colour_manual(values = COL, guide = "none") +
  geom_smooth(method = "lm", formula = y ~ x, colour = "black", linewidth = 0.45, fill = "grey75") + facet_wrap(~mod, nrow = 1) +
  coord_cartesian(xlim = quantile(L$x, c(0.005, 0.995)), ylim = quantile(L$y, c(0.005, 0.995))) +
  scale_x_continuous(breaks = c(-0.4, -0.2, 0, 0.2)) +
  labs(x = "Change in ranking loss predicted from one gradient of the default model (difference from corpus mean)",
       y = "Realised change in survey\nROC-AUC after finetuning\n(difference from corpus mean)")
C2 <- unique(L[, .(corpus, species, cos_two_target, cos_split_half)])
C2 <- melt(C2, id.vars = c("corpus", "species"))
C2[, what := fifelse(variable == "cos_two_target", "Survey gradient vs\nhold-out gradient", "Two halves of the\nsurvey sites")]
lab <- C2[, .(x = median(value, na.rm = TRUE)), what]
p2C <- ggplot(C2, aes(value, fill = what, colour = what)) + geom_vline(xintercept = 0, linewidth = 0.25, colour = "grey60") +
  geom_density(alpha = 0.45, linewidth = 0.4, na.rm = TRUE) +
  geom_text(data = lab, aes(x = x, y = Inf, label = what), vjust = 1.1, size = pt(7), lineheight = 0.9) +
  scale_fill_manual(values = c("#E69F00", "#0072B2"), guide = "none") + scale_colour_manual(values = c("#E69F00", "#0072B2"), guide = "none") +
  scale_y_continuous(expand = expansion(mult = c(0, 0.28))) +
  labs(x = "Cosine between two loss gradients of the default model, one value per species", y = "Density of species")
f2 <- p2A / p2B / p2C + plot_layout(heights = c(1.25, 1, 0.75)) + plot_annotation(tag_levels = "A", tag_prefix = "(", tag_suffix = ")")
save_fig(f2, "fig_xai2_where_finetuning_acts", 18, 22)

## ---------------------------------------------------------------- Figure 3: task vectors and transfer
Gm <- fread(file.path(S, "taskvec/gram_all.csv")); nm <- Gm$model; Gm <- as.matrix(Gm[, setdiff(names(Gm), "model"), with = FALSE]); rownames(Gm) <- nm
stopifnot(identical(colnames(Gm), nm))                       # columns are matched to rows by model name
Cm <- Gm / sqrt(outer(diag(Gm), diag(Gm)))
grp <- function(m) fifelse(grepl("^per_dataset_", m), "Finetuned on one corpus", fifelse(grepl("^loo_", m), "Finetuned on the other 16", "All"))
short <- function(m) fifelse(m == "all_datasets", "all 17", fifelse(m == "reptile_only", "all 17, Reptile only", sub("^(per_dataset_|loo_)", "", m)))
H <- as.data.table(as.table(Cm)); setnames(H, c("a", "b", "cos"))
GL <- c("Finetuned on one corpus", "Finetuned on the other 16", "All")
H[, `:=`(ga = factor(grp(a), GL), gb = factor(grp(b), rev(GL)), la = short(a), lb = short(b))]
H[a == b, cos := NA]
p3A <- ggplot(H, aes(la, lb, fill = cos)) + geom_tile() + facet_grid(gb ~ ga, scales = "free", space = "free", switch = "both") +
  scale_fill_viridis_c(option = "mako", direction = -1, limits = c(0, 1), na.value = "white",
                       name = "Cosine between\nweight changes\n(0 = unrelated,\n1 = identical)") +
  scale_y_discrete(limits = rev) + labs(x = "Finetune (corpus trained on, or corpus left out)", y = NULL) +
  theme(axis.text.x = element_text(angle = 90, hjust = 1, vjust = 0.5), strip.placement = "outside", panel.grid = element_blank(),
        panel.spacing = unit(0.8, "mm"), axis.line = element_blank(), axis.ticks = element_blank(), strip.text = element_text(size = 7),
        legend.position = "right", legend.key.height = unit(6, "mm"))
X <- fread(Sys.getenv("TABPFNSDM_CROSS_MATRIX", file.path(S, "an", "cross_matrix_long.csv")))[regime == "survey"]
don <- X[corpus != source, .(g = mean(gain)), source][order(g)]
X[, `:=`(source = factor(source, don$source), corpus = factor(corpus, rev(sort(unique(corpus)))), own = as.character(corpus) == as.character(source))]
lim <- max(abs(X$gain))
p3B <- ggplot(X, aes(source, corpus, fill = gain)) + geom_tile() +
  geom_tile(data = X[own == TRUE], fill = NA, colour = "black", linewidth = 0.4) +
  scale_fill_gradient2(low = "#B2182B", mid = "white", high = "#2166AC", limits = c(-lim, lim),
                       name = "Change in survey ROC-AUC\nvs default TabPFN (blue = better)") +
  labs(x = "Corpus the finetune was trained on\n(ordered worst donor \u2192 best donor)", y = "Corpus scored (black outline: its own finetune)") +
  theme(axis.text.x = element_text(angle = 90, hjust = 1, vjust = 0.5), panel.grid = element_blank(), axis.line = element_blank(),
        axis.ticks = element_blank(), legend.position = "bottom", legend.key.width = unit(9, "mm"), legend.title = element_text(vjust = 0.9))
don[, `:=`(cos_all = Cm[paste0("per_dataset_", source), "all_datasets"], norm = sqrt(diag(Gm)[paste0("per_dataset_", source)]))]
p3C <- ggplot(don, aes(cos_all, g)) + geom_hline(yintercept = 0, linewidth = 0.25, colour = "grey60") +
  geom_point(aes(size = norm), colour = "#D55E00", alpha = 0.8) + geom_text_repel(aes(label = source), size = pt(7), segment.size = 0.2, min.segment.length = 0.1) +
  scale_size_continuous(range = c(0.8, 3.6), name = "Size of the weight\nchange (L2 norm)", breaks = c(1.7, 1.9, 2.1)) +
  scale_x_continuous(breaks = c(0.07, 0.09, 0.11)) +
  labs(x = "Cosine between a one-corpus finetune's weight\nchange and the all-17-corpora finetune's",
       y = "Mean change in survey ROC-AUC when the\nfinetune is applied to the other corpora") + theme(legend.position = "bottom")
f3 <- p3A / (p3B + p3C + plot_layout(widths = c(1, 1))) + plot_layout(heights = c(1.2, 1)) +
  plot_annotation(tag_levels = "A", tag_prefix = "(", tag_suffix = ")")
save_fig(f3, "fig_xai3_task_vectors_transfer", 18, 23)

## ---------------------------------------------------------------- Figure 4: context length
K <- rbindlist(lapply(list.files(file.path(S, "ctxlen"), "[.]csv$", recursive = TRUE, full.names = TRUE), fread))
K[, n := .N, .(corpus, species)]; K <- K[n == max(n)]
cat("context-length figure:", uniqueN(K[, .(corpus, species)]), "species with all caps and models\n")
CAP <- c(`200` = "200", `500` = "500", `1500` = "1,500", `5000` = "5,000", full = "All rows")
K[, capf := factor(CAP[as.character(cap)], CAP)]
K <- merge(K, K[model == "default", .(corpus, species, cap, auc0 = roc_auc)], by = c("corpus", "species", "cap"))
se <- function(x) sd(x) / sqrt(length(x))
M <- K[, .(auc = mean(roc_auc), gain = mean(roc_auc - auc0), gse = se(roc_auc - auc0), slope = median(calibration_slope)), .(model, capf)]
M[, lab := sub("^TabPFN finetuned", "Finetuned", gsub("\n", " ", MOD[model]))]
M[, lab := sub(" on ", " on\n", lab)]
line <- function(yv, ylab, ref = NULL, err = FALSE, d = M) {
  p <- ggplot(d, aes(capf, .data[[yv]], colour = model, group = model))
  if (!is.null(ref)) p <- p + geom_hline(yintercept = ref, linetype = 2, linewidth = 0.3)
  if (err) p <- p + geom_linerange(aes(ymin = gain - gse, ymax = gain + gse), linewidth = 0.35)
  p + geom_line(linewidth = 0.5) + geom_point(size = 1.2) +
    geom_text_repel(data = d[capf == "All rows"], aes(label = lab), direction = "y", hjust = 0, nudge_x = 0.45, size = pt(7),
                    segment.size = 0.2, segment.colour = "grey50", xlim = c(5.35, 7.6), lineheight = 0.85, box.padding = 0.12,
                    min.segment.length = 0, seed = 1) +
    scale_colour_manual(values = COL, guide = "none") + scale_x_discrete(expand = expansion(add = c(0.3, 2.6))) +
    labs(x = "Training records given to each of the 16 ensemble members", y = ylab)
}
p4A <- line("auc", "Mean survey ROC-AUC")
p4B <- line("gain", "Gain in survey ROC-AUC over default TabPFN\nat the same context size (mean \u00B1 s.e.)", ref = 0, err = TRUE, d = M[model != "default"])
p4C <- line("slope", "Median calibration slope on survey data", ref = 1)
f4 <- p4A / p4B / p4C + plot_annotation(tag_levels = "A", tag_prefix = "(", tag_suffix = ")")
save_fig(f4, "fig_xai4_context_length", 11, 21)

## ---------------------------------------------------------------- Figure 5: vote map for one species
## From vote_one.py (job 2407454): species 4T4PL in the uk corpus, three survey sites chosen by rule.
suppressPackageStartupMessages(library(sf))
TR <- fread(file.path(S, "votes_one/uk__4T4PL_train.csv")); SI <- fread(file.path(S, "votes_one/uk__4T4PL_sites.csv"))
N <- nrow(TR)
hav <- function(lon0, lat0, lon, lat) { r <- pi / 180; h <- sin((lat - lat0) * r / 2)^2 + cos(lat0 * r) * cos(lat * r) * sin((lon - lon0) * r / 2)^2
  2 * 6371 * asin(sqrt(pmin(1, h))) }
MV <- c(rf = "Random forest", default = "Default TabPFN", per_dataset = "TabPFN finetuned\non this corpus", loo = "TabPFN finetuned on\nthe other 16 corpora")
SL <- c("Survey presence nearest\nthe centre of the\nsurvey presences", "Survey absence with the\nmost training presences\nwithin 25 km",
        "Survey absence farthest\nfrom any training\npresence")
WIN <- c(-11, 31, 41, 65)
LG <- rbindlist(lapply(names(MV), function(m) rbindlist(lapply(1:3, function(j) {
  w <- TR[[paste0(m, "__", j)]]; d <- hav(SI$lon[j], SI$lat[j], TR$lon, TR$lat)
  inwin <- TR$lon >= WIN[1] & TR$lon <= WIN[2] & TR$lat >= WIN[3] & TR$lat <= WIN[4]
  data.table(model = m, site = j, lon = TR$lon, lat = TR$lat, rel = w * N, inwin = inwin,
             lab = sprintf("predicted %.2f; %.0f%% of vote within 50 km\nmean distance of vote %s km\n%.0f%% of vote outside this map",
                           SI[[paste0("p_", m)]][j], 100 * sum(w[d <= 50]), format(round(sum(w * d), -1), big.mark = ","), 100 * sum(w[!inwin])))
}))))
LG[, `:=`(mod = factor(MV[model], MV), st = factor(SL[site], SL))]
PT <- LG[inwin == TRUE][order(rel)]
LB <- unique(LG[, .(mod, st, lab)])
SP <- data.table(st = factor(SL, SL), lon = SI$lon, lat = SI$lat)[rep(1:3, each = length(MV))][, mod := rep(factor(MV, MV), 3)]
land <- rnaturalearth::ne_countries(scale = 50, returnclass = "sf")
p5 <- ggplot() + geom_sf(data = land, fill = "#E8F0F4", colour = "grey60", linewidth = 0.15) +
  geom_point(data = PT, aes(lon, lat, colour = pmin(pmax(rel, 0.03), 300)), size = 0.3, stroke = 0) +
  geom_point(data = SP, aes(lon, lat), shape = 21, fill = NA, colour = "#00A0FF", size = 2.6, stroke = 0.9) +
  geom_label(data = LB, aes(x = 30.7, y = 41.2, label = lab), hjust = 1, vjust = 0, size = pt(6.5), lineheight = 0.9,
             linewidth = 0, fill = alpha("white", 0.85), label.padding = unit(0.8, "mm")) +
  facet_grid(mod ~ st, switch = "y") + scale_x_continuous(breaks = seq(-10, 30, 10)) +
  scale_colour_gradientn(colours = c("grey84", "#FEE8C8", "#FDBB84", "#EF6548", "#B30000", "black"), trans = "log10", breaks = c(0.03, 0.3, 3, 30, 300), labels = c("≤ 0.03", "0.3", "3", "30", "≥ 300"),
                         name = "Vote given to a training record, relative to an equal share for all 50,000 records\n(1 = equal share; blue circle = the survey site being predicted; land in pale blue, sea in white)") +
  coord_sf(xlim = WIN[1:2], ylim = WIN[3:4], expand = FALSE) + labs(x = "Longitude", y = "Latitude") +
  theme(legend.position = "bottom", legend.key.width = unit(16, "mm"), legend.key.height = unit(2.5, "mm"), legend.title.position = "top",
        strip.placement = "outside", panel.grid.major = element_line(colour = "grey85", linewidth = 0.15), panel.background = element_rect(fill = "white"),
        strip.text.y.left = element_text(angle = 90), strip.text.x = element_text(lineheight = 0.9), panel.spacing = unit(1.2, "mm"))
save_fig(p5, "fig_xai5_vote_map_one_species", 18, 23.5)
