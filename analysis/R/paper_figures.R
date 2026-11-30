## The paper's figures, from the analyses in paper.R. Each function returns a ggplot; save_figure() writes PDF and
## PNG at final size. Conventions (hub figure rules): no titles or subtitles; every axis titled in words; legends
## titled or replaced by direct labels; text 8 pt, nothing under 7 pt; panel tags 10 pt bold.
## Ported from TabPFN-SDM/manuscript/R: fig2_draw.R, holdout_vs_survey.R (figure), fig_npres.R,
## fig_npres_vs_rf.R, fig_species.R, figS_reliability.R, fig_overview.R, figS_tabpfn_schematic.R.

T8 <- 8 / ggplot2::.pt
T7 <- 7 / ggplot2::.pt
BLOCK_TRAINED <- c("blk_all_datasets", "blk_loo")   # scored under block CV only
SHORT <- c(default = "Default TabPFN", per_dataset = "Finetuned per dataset", all_datasets = "Finetuned on all datasets",
           blk_all_datasets = "Finetuned on all datasets,\nblock-CV training", loo = "Finetuned on other datasets",
           blk_loo = "Finetuned on other datasets,
block-CV training",
           rf = "Random Forest", maxnet = "MaxNet", gam = "GAM", mlp = "MLP")
COL_MODEL <- c(default = "#000000", per_dataset = "#D81B60", all_datasets = "#4527A0", blk_all_datasets = "#9575CD",
               loo = "#7E57C2", blk_loo = "#B39DDB", rf = "#263238", maxnet = "#78909C", gam = "#A1887F", mlp = "#26A69A")
DATASET_NAMES <- c(abmi = "Alberta mammals (ABMI)", ausplots = "Australian plants (AusPlots)", czech = "Czech birds",
                   disdat = "Elith et al. benchmark, 6 regions", fithian = "NSW eucalypts (Fithian et al.)",
                   glc2023 = "French and UK plants (GeoLifeCLEF 2023)", naamp = "US frogs and toads (NAAMP)",
                   neon = "US breeding birds (NEON)", nwca = "US wetland plants (NWCA)", sage = "Global plants (SAGE)",
                   sebms = "Swedish butterflies (SeBMS)", snapshot_usa = "US mammals (Snapshot USA)",
                   swiss = "Swiss birds (MHB)", taiwan = "Taiwan birds (BBS)", uk = "UK birds (BBS)",
                   wcbs = "UK butterflies (WCBS)", wet_tropics = "Wet Tropics vertebrates")
METRIC_LABELS <- c(roc_auc = "ROC-AUC", pr_auc = "PR-AUC")
.theme <- function() {
  ggplot2::theme_minimal(base_size = 8) +
    ggplot2::theme(strip.text = ggplot2::element_text(size = 8, face = "bold", hjust = 0),
                   panel.grid.minor = ggplot2::element_blank(), axis.text = ggplot2::element_text(size = 7),
                   legend.position = "bottom")
}
.repel <- function(...) {
  if (requireNamespace("ggrepel", quietly = TRUE)) ggrepel::geom_text_repel(..., seed = 32639, max.overlaps = Inf)
  else ggplot2::geom_text(..., vjust = -0.8)
}

#' Write a figure as PDF and PNG at its final size (temp file, then rename). Returns both paths.
save_figure <- function(p, path, width_cm, height_cm) {
  dir.create(dirname(path), recursive = TRUE, showWarnings = FALSE)
  vapply(c("pdf", "png"), function(ext) {
    f <- paste0(path, ".", ext)
    tmp <- paste0(path, "_tmp.", ext)
    ggplot2::ggsave(tmp, p, width = width_cm, height = height_cm, units = "cm", dpi = 600, bg = "white",
                    device = if (ext == "pdf" && capabilities("cairo")) grDevices::cairo_pdf else ext)
    if (!file.exists(tmp) || file.size(tmp) == 0) stop("empty figure: ", tmp)
    file.rename(tmp, f)
    f
  }, "")
}

## ---- Figure 3: ROC-AUC against PR-AUC, both tests ------------------------------------------------------------------
## Points: species-pooled means (`t1`, method "pooled"). Bars: 95% intervals from the species-intercept mixed model
## (`m68` argument: table1_joint(method = "mixed", level = 0.95)), whose fixed effects equal the pooled means; the
## bootstrap holds the species intercepts at their estimates (Russell 2026-11-27). Both tables must be on the same species.
fig_results <- function(t1, m68) {
  t1 <- t1[t1$term == "level", ]; m68 <- m68[m68$term == "level", ]
  k <- c("regime", "metric", "model")
  d <- merge(t1[, c(k, "n_species", "mean")], m68[, c(k, "n_species", "cen_lo", "cen_hi")], by = k,
             suffixes = c("", "_mixed"))
  stopifnot(nrow(d) > 0, all(d$n_species == d$n_species_mixed))
  d$lo <- d$mean + d$cen_lo
  d$hi <- d$mean + d$cen_hi
  a <- d[d$metric == "roc_auc", c("regime", "model", "mean", "lo", "hi")]
  b <- d[d$metric == "pr_auc", c("regime", "model", "mean", "lo", "hi")]
  w <- merge(a, b, by = c("regime", "model"), suffixes = c("_roc", "_pr"))
  w$group <- factor(ifelse(w$model == "default", "Default TabPFN",
                    ifelse(w$model %in% CLASSICAL, "Classical model",
                    ifelse(w$model %in% c("deepsdm", "masksdm"), "Deep-learning SDM", "Finetuned TabPFN"))),
                    levels = c("Default TabPFN", "Finetuned TabPFN", "Classical model", "Deep-learning SDM"))
  n <- tapply(d$n_species, d$regime, max)
  lab <- c(survey = sprintf("(A) Survey test, %d species", n[["survey"]]),
           block = sprintf("(B) Block cross-validation (50 km), %d species", n[["block"]]))
  w$panel <- factor(lab[w$regime], levels = lab)
  w$short <- c(SHORT, deepsdm = "DeepSDM", masksdm = "MaskSDM")[w$model]
  ## ggrepel only avoids the points of its own layer: add unlabelled points along every error bar so the labels keep
  ## clear of the bars too (Russell 2026-11-26)
  along <- function(r, n = 15) rbind(
    data.frame(mean_roc = seq(r$lo_roc, r$hi_roc, length.out = n), mean_pr = r$mean_pr),
    data.frame(mean_roc = r$mean_roc, mean_pr = seq(r$lo_pr, r$hi_pr, length.out = n)))
  bars <- do.call(rbind, lapply(seq_len(nrow(w)), \(i) cbind(along(w[i, ]), panel = w$panel[i], group = w$group[i],
                                                               short = "")))
  lab_df <- rbind(w[, c("mean_roc", "mean_pr", "panel", "group", "short")], bars)
  ggplot2::ggplot(w, ggplot2::aes(mean_roc, mean_pr, colour = group, shape = group)) +
    ggplot2::geom_errorbar(ggplot2::aes(ymin = lo_pr, ymax = hi_pr), width = 0, linewidth = 0.6, na.rm = TRUE) +
    ggplot2::geom_errorbar(ggplot2::aes(xmin = lo_roc, xmax = hi_roc), width = 0, linewidth = 0.6,
                           orientation = "y", na.rm = TRUE) +
    ggplot2::geom_point(size = 1.9) +
    .repel(data = lab_df, ggplot2::aes(label = short), size = T7, show.legend = FALSE, min.segment.length = 0.2,
           box.padding = 0.4, point.padding = 0.1) +
    ggplot2::facet_wrap(~ panel, nrow = 1, scales = "free") +
    ggplot2::scale_colour_manual(values = c("Default TabPFN" = "#000000", "Finetuned TabPFN" = "#C2185B",
                                            "Classical model" = "#455A64", "Deep-learning SDM" = "#00897B"),
                                 name = "Model type", drop = TRUE) +
    ggplot2::scale_shape_manual(values = c("Default TabPFN" = 15, "Finetuned TabPFN" = 16, "Classical model" = 16,
                                           "Deep-learning SDM" = 17), name = "Model type", drop = TRUE) +
    ggplot2::labs(x = "ROC-AUC, mean over species (bars: 95% interval)",
                  y = "PR-AUC, mean over species") +
    .theme()
}

## ---- hold-out versus survey slope graph (one per metric) -------------------------------------------------------
fig_holdout <- function(means, metric = "roc_auc") {
  w <- means[means$metric == metric & means$model %in% names(SHORT), ]
  w$panel <- c(random = "Random hold-out (20% of records)",
               spatial = "Spatial hold-out (blocks holding 20-25% of records)")[w$holdout]
  w$x <- ifelse(w$test == "holdout", 1, 2)
  ## the manuscript's standard model names (Russell 2026-11-28)
  w$lab <- c(default = "Default TabPFN", per_dataset = "Per-dataset finetune", all_datasets = "All-datasets finetune",
             loo = "Leave-one-out finetune", rf = "Random Forest", maxnet = "MaxNet", gam = "GAM", mlp = "MLP")[w$model]
  w$lw <- ifelse(w$model == "per_dataset", 1.1, 0.5)
  ends <- w[w$x == 2, ]
  ggplot2::ggplot(w, ggplot2::aes(x, est, colour = model, group = model)) +
    ggplot2::geom_line(ggplot2::aes(linewidth = lw)) + ggplot2::scale_linewidth_identity() +
    ggplot2::geom_errorbar(ggplot2::aes(ymin = lo95, ymax = hi95), width = 0.04, linewidth = 0.35) +
    ggplot2::geom_point(size = 1.4) +
    .repel(data = ends, ggplot2::aes(label = lab), size = T7, direction = "y", hjust = 0, nudge_x = 0.12,
           xlim = c(2.08, NA), segment.size = 0.2, min.segment.length = 0, show.legend = FALSE) +
    ggplot2::facet_wrap(~ panel) +
    ggplot2::scale_x_continuous(breaks = 1:2, labels = c("Presence-background\nhold-out", "Independent\npresence-absence survey"),
                                limits = c(0.85, 3.05), expand = c(0, 0)) +
    ggplot2::scale_colour_manual(values = COL_MODEL, guide = "none") +
    ggplot2::labs(x = "Test data", y = sprintf("Mean %s over species (bars: 95%% interval)", METRIC_LABELS[[metric]])) +
    .theme() + ggplot2::theme(panel.grid.major.x = ggplot2::element_blank())
}

## ---- M4: score against presence count, every model (raw scores, reference line default TabPFN) ------------------
fig_npres <- function(m4, metric = "roc_auc", measures = NULL) {
  cv <- m4$curves[m4$curves$metric == metric & !m4$curves$model %in% BLOCK_TRAINED, ]
  grp <- ifelse(cv$model %in% CLASSICAL, "Classical models", "Finetuned TabPFN")
  d <- rbind(cbind(cv[cv$model != "default", ], group = grp[cv$model != "default"]),
             cbind(cv[cv$model == "default", ], group = "Finetuned TabPFN"),
             cbind(cv[cv$model == "default", ], group = "Classical models"))
  d$group <- factor(d$group, levels = c("Finetuned TabPFN", "Classical models"))
  d$panel <- factor(REGIME_LABELS[d$regime], levels = REGIME_LABELS)
  d$lab <- gsub("\n", " ", SHORT[d$model])
  ends <- do.call(rbind, lapply(split(d, list(d$regime, d$group, d$model), drop = TRUE), \(x) x[which.max(x$value), ]))
  ggplot2::ggplot(d, ggplot2::aes(value, median, colour = model, fill = model)) +
    ggplot2::geom_ribbon(ggplot2::aes(ymin = lo68, ymax = hi68), alpha = 0.15, colour = NA) +
    ggplot2::geom_line(ggplot2::aes(linetype = model == "default"), linewidth = 0.7) +
    ggplot2::scale_linetype_manual(values = c(`TRUE` = "22", `FALSE` = "solid"), guide = "none") +
    .repel(data = ends, ggplot2::aes(label = lab), hjust = 0, direction = "y", nudge_x = 0.08, size = T7,
           segment.size = 0.2, min.segment.length = 0, xlim = c(NA, Inf)) +
    ggplot2::facet_grid(group ~ panel) +
    ggplot2::scale_x_log10(labels = scales::label_comma(), expand = ggplot2::expansion(mult = c(0.02, 0.6))) +
    ggplot2::scale_colour_manual(values = COL_MODEL, guide = "none") +
    ggplot2::scale_fill_manual(values = COL_MODEL, guide = "none") +
    ggplot2::coord_cartesian(clip = "off") +
    ggplot2::labs(x = "Presence records of the species in its dataset (log scale)",
                  y = sprintf("%s, model estimate for an average dataset\n(band: 68%% interval; dashed: default TabPFN)",
                              METRIC_LABELS[[metric]])) +
    .theme()
}

## ---- M4 Supplement: relative to random forest, along presences (A) and per tenfold presences / extent (B) --------
fig_npres_vs_rf <- function(m4, metric = "roc_auc") {
  if (!requireNamespace("patchwork", quietly = TRUE)) stop("fig_npres_vs_rf needs patchwork")
  cv <- m4$curves_vs_rf[m4$curves_vs_rf$metric == metric & !m4$curves_vs_rf$model %in% BLOCK_TRAINED, ]
  cv$grp <- factor(ifelse(cv$model %in% CLASSICAL, "Classical models", "TabPFN models"),
                   levels = c("TabPFN models", "Classical models"))
  cv$panel <- factor(REGIME_LABELS[cv$regime], levels = REGIME_LABELS)
  cv$lab <- gsub("\n", " ", SHORT[cv$model])
  ends <- do.call(rbind, lapply(split(cv, list(cv$regime, cv$model), drop = TRUE), \(x) x[which.max(x$value), ]))
  pA <- ggplot2::ggplot(cv, ggplot2::aes(value, median, colour = model, fill = model)) +
    ggplot2::geom_hline(yintercept = 0, colour = "grey30", linewidth = 0.4) +
    ggplot2::geom_ribbon(ggplot2::aes(ymin = lo68, ymax = hi68), alpha = 0.15, colour = NA) +
    ggplot2::geom_line(linewidth = 0.7) +
    .repel(data = ends, ggplot2::aes(label = lab), hjust = 0, direction = "y", nudge_x = 0.08, size = T7,
           segment.size = 0.2, min.segment.length = 0, xlim = c(NA, Inf)) +
    ggplot2::facet_grid(grp ~ panel) +
    ggplot2::scale_x_log10(labels = scales::label_comma(), expand = ggplot2::expansion(mult = c(0.02, 0.9))) +
    ggplot2::scale_colour_manual(values = COL_MODEL, guide = "none") +
    ggplot2::scale_fill_manual(values = COL_MODEL, guide = "none") +
    ggplot2::coord_cartesian(clip = "off") +
    ggplot2::labs(x = "Presence records of the species in its dataset (log scale)",
                  y = sprintf("%s minus random forest's (0 = random forest)\n(line: estimate; band: 68%% interval)",
                              METRIC_LABELS[[metric]])) + .theme()
  s <- m4$extent[m4$extent$metric == metric & m4$extent$spec == "n_pres" & m4$extent$model != "rf" &
                   !m4$extent$model %in% BLOCK_TRAINED, ]
  s$panel <- factor(c(survey = "Survey test", block = "Spatial block CV, 50 km blocks")[s$regime],
                    levels = c("Survey test", "Spatial block CV, 50 km blocks"))
  s$term_lab <- factor(c(n_pres = "Per tenfold more presences,\nsame extent",
                         extent_km2 = "Per tenfold larger extent,\nsame presences")[s$term],
                       levels = c("Per tenfold more presences,\nsame extent", "Per tenfold larger extent,\nsame presences"))
  s$lab <- factor(MODEL_LABELS[s$model], levels = rev(MODEL_LABELS))
  pB <- ggplot2::ggplot(s, ggplot2::aes(slope_diff, lab, colour = model)) +
    ggplot2::geom_vline(xintercept = 0, colour = "grey30", linewidth = 0.4) +
    ggplot2::geom_errorbar(ggplot2::aes(xmin = lo95, xmax = hi95), width = 0, linewidth = 0.3, orientation = "y") +
    ggplot2::geom_errorbar(ggplot2::aes(xmin = lo68, xmax = hi68), width = 0, linewidth = 1, orientation = "y") +
    ggplot2::geom_point(size = 1.6) +
    ggplot2::facet_grid(term_lab ~ panel) +
    ggplot2::scale_colour_manual(values = COL_MODEL, guide = "none") +
    ggplot2::labs(x = sprintf("Change in %s relative to random forest's change\n(point: estimate; thick bar: 68%%, thin bar: 95%% interval)",
                              METRIC_LABELS[[metric]]), y = "Model") + .theme()
  patchwork::wrap_elements(full = pA) / patchwork::wrap_elements(full = pB) +
    patchwork::plot_layout(heights = c(1.15, 1)) +
    patchwork::plot_annotation(tag_levels = list(c("(A)", "(B)"))) &
    ggplot2::theme(plot.tag = ggplot2::element_text(size = 10, face = "bold"))
}

## ---- by-species figure: difference from random forest against presences, one panel per dataset -------------------
fig_species <- function(species_tab, regime = "survey", metric = "roc_auc", limit = 0.25) {
  sp <- species_tab[species_tab$regime == regime & is.finite(species_tab$n_pres) & species_tab$n_pres > 0, ]
  rfc <- paste0("rf__", metric)
  mods <- intersect(c("default", "per_dataset"), sub(paste0("__", metric, "$"), "", grep(paste0("__", metric, "$"), names(sp), value = TRUE)))
  d <- do.call(rbind, lapply(mods, \(m) data.frame(corpus = sp$corpus, species = sp$species, n_pres = sp$n_pres,
                                                    model = m, diff = sp[[paste0(m, "__", metric)]] - sp[[rfc]])))
  d <- d[is.finite(d$diff), ]
  lab <- c(default = "Default TabPFN", per_dataset = "TabPFN finetuned on its own dataset")
  d$model <- factor(lab[d$model], levels = lab)
  ord <- do.call(rbind, lapply(split(d, d$corpus), \(x) data.frame(corpus = x$corpus[1], m = stats::median(x$n_pres),
                                                                   k = length(unique(x$species)))))
  ord <- ord[order(ord$m), ]
  nm <- \(c) ifelse(is.na(DATASET_NAMES[c]), c, DATASET_NAMES[c])
  plab <- \(c, k, m) sprintf("%s\n%d species, median %s presences", nm(c), k, trimws(format(round(m), big.mark = ",")))
  d <- merge(d, ord, by = "corpus")
  d$panel <- factor(plab(d$corpus, d$k, d$m), levels = plab(ord$corpus, ord$k, ord$m))
  d$out <- abs(d$diff) > limit
  d$y <- pmax(pmin(d$diff, limit), -limit)
  med <- do.call(rbind, lapply(split(d, list(d$panel, d$model), drop = TRUE), \(x) data.frame(panel = x$panel[1],
                                                                                             model = x$model[1], md = stats::median(x$diff))))
  col <- c("Default TabPFN" = "#263238", "TabPFN finetuned on its own dataset" = "#D81B60")
  ggplot2::ggplot(d, ggplot2::aes(n_pres, y, colour = model)) +
    ggplot2::geom_hline(yintercept = 0, colour = "grey40", linewidth = 0.3) +
    ggplot2::geom_point(data = d[!d$out, ], size = 0.9, alpha = 0.5, stroke = 0) +
    ggplot2::geom_point(data = d[d$out, ], ggplot2::aes(shape = diff > 0, fill = model), size = 1.3, show.legend = FALSE) +
    ggplot2::scale_fill_manual(values = col, guide = "none") +
    ggplot2::scale_shape_manual(values = c(`TRUE` = 17, `FALSE` = 25), guide = "none") +
    ggplot2::geom_hline(data = med, ggplot2::aes(yintercept = md, colour = model), linewidth = 0.6) +
    ggplot2::facet_wrap(~ panel, ncol = 3) +
    ggplot2::scale_x_log10(labels = scales::label_comma()) +
    ggplot2::scale_y_continuous(limits = c(-limit, limit)) +
    ggplot2::scale_colour_manual(values = col, name = "Model") +
    ggplot2::guides(colour = ggplot2::guide_legend(override.aes = list(size = 2, alpha = 1))) +
    ggplot2::labs(x = "Presence records of the species in its dataset (log scale)",
                  y = sprintf("%s minus random forest's %s on the same sites (one point per species;\nline: median over the dataset's species; triangles: beyond ±%.2f)",
                              METRIC_LABELS[[metric]], METRIC_LABELS[[metric]], limit)) +
    .theme() + ggplot2::theme(strip.text = ggplot2::element_text(size = 7.5, face = "bold", lineheight = 0.9))
}

## ---- reliability diagrams (Supplement) -----------------------------------------------------------------------------
fig_reliability <- function(bins) {
  lab <- c(default = "TabPFN default", per_dataset = "TabPFN, finetuned on the dataset",
           all_datasets = "TabPFN, finetuned on all datasets", rf = "Random Forest")
  col <- c(default = "#B39DDB", per_dataset = "#D81B60", all_datasets = "#4527A0", rf = "#455A64")
  bins$model <- factor(bins$model, levels = names(lab))
  br <- c(0, 0.01, 0.05, 0.1, 0.25, 0.5, 0.75, 1)
  ggplot2::ggplot(bins, ggplot2::aes(mean_pred, obs_freq, colour = model)) +
    ggplot2::geom_abline(slope = 1, intercept = 0, linetype = "dashed", colour = "grey60", linewidth = 0.3) +
    ggplot2::annotate("text", x = 0.97, y = 0.97, label = "perfectly calibrated", size = T7, hjust = 1, vjust = -0.5,
                      colour = "grey45") +
    ggplot2::geom_errorbar(ggplot2::aes(ymin = lower, ymax = upper), width = 0, linewidth = 0.4) +
    ggplot2::geom_line(linewidth = 0.4) + ggplot2::geom_point(size = 1.3) +
    ggplot2::scale_x_sqrt(breaks = br, limits = c(0, 1)) + ggplot2::scale_y_sqrt(breaks = br, limits = c(0, 1)) +
    ggplot2::scale_colour_manual(values = col, labels = lab, name = "Model") +
    ggplot2::labs(x = "Predicted probability of occurrence at a survey site,\nafter refitting each species' intercept (square-root scale)",
                  y = "Observed frequency of occurrence in the survey\n(68% interval; square-root scale)") +
    ggplot2::coord_equal() + .theme() + ggplot2::theme(legend.direction = "vertical")
}

## ---- Figure 1: design of the benchmark (static diagram) --------------------------------------------------------
## Panels: (A) test species set aside in every dataset; (B) the two test sets on one example species' map;
## (C) the models, each finetune shown by the datasets whose finetuning species fed it; (D) the comparison.
## Drawn in manuscript/R/fig_overview_v2.R and agreed with Russell 2026-11-26. Final size 18 x 9.3 cm.
fig_overview <- function(n_datasets = 17L, n_predictors = 24L, n_test = 719L) {
  pt <- ggplot2::.pt; T6 <- 7 / pt; T7 <- 7 / pt; T8 <- 8 / pt; T9 <- 9 / pt
  COL <- list(text = "#212121", ft = "#F8BBD0", test = "#00897B", pres = "#D81B60", bg = "#B0BEC5",
              cls = "#ECEFF1", def = "#FCE4EC", f1 = "#F48FB1", f2 = "#EC407A", f3 = "#AD1457", eval = "#E8F5E9",
              fold = "#FFE082", off = "#EEEEEE", net = "#FFF3E0", netline = "#E65100")
  txt <- function(x, y, s, size = T7, hjust = 0.5, vjust = 0.5, face = "plain", col = COL$text)
    ggplot2::annotate("text", x = x, y = y, label = s, size = size, hjust = hjust, vjust = vjust, fontface = face, colour = col,
             lineheight = 0.92)
  box <- function(x0, y0, x1, y1, fill, lt = "solid", col = "grey40", lw = 0.3)
    ggplot2::annotate("rect", xmin = x0, xmax = x1, ymin = y0, ymax = y1, fill = fill, colour = col, linewidth = lw, linetype = lt)
  arr <- function(x, y, xend, yend, col = "grey35", lw = 0.4)
    ggplot2::annotate("segment", x = x, y = y, xend = xend, yend = yend, colour = col, linewidth = lw,
             arrow = grid::arrow(length = grid::unit(1.3, "mm"), type = "closed"))
  seg <- function(x, y, xend, yend, col = "grey35", lw = 0.4)
    ggplot2::annotate("segment", x = x, y = y, xend = xend, yend = yend, colour = col, linewidth = lw)
  panel <- function(x, y, s) txt(x, y, s, size = T9, hjust = 0, face = "bold")
  ## a small network glyph: three columns of nodes joined by lines
  net <- function(cx, cy, col = COL$netline, w = 5, h = 4) {
    xs <- cx + c(-1, 0, 1) * w / 2; ys <- list(cy + c(-1, 0, 1) * h / 3, cy + c(-1.5, -0.5, 0.5, 1.5) * h / 4.5, cy + c(-1, 0, 1) * h / 3)
    e <- do.call(rbind, lapply(1:2, function(k) expand.grid(y0 = ys[[k]], y1 = ys[[k + 1]]) |> transform(x0 = xs[k], x1 = xs[k + 1])))
    n <- do.call(rbind, lapply(1:3, function(k) data.frame(x = xs[k], y = ys[[k]])))
    list(ggplot2::annotate("segment", x = e$x0, y = e$y0, xend = e$x1, yend = e$y1, colour = col, linewidth = 0.2, alpha = 0.6),
         ggplot2::annotate("point", x = n$x, y = n$y, colour = col, fill = "white", shape = 21, size = 0.9, stroke = 0.4))
  }
  
  p <- ggplot2::ggplot() + ggplot2::coord_fixed(xlim = c(0, 120), ylim = c(0, 62), expand = FALSE) + ggplot2::theme_void()
  
  ## ---- A: species split in every dataset --------------------------------------------------------------------------
  p <- p + panel(0.5, 60.5, "A   Test species, set aside in every dataset")
  ys <- c(53, 49.5, 46, 39.2); labs <- c("Dataset 1", "Dataset 2", "Dataset 3", paste("Dataset", n_datasets))
  for (i in seq_along(ys)) p <- p + txt(0.8, ys[i], labs[i], hjust = 0) +
    box(9, ys[i] - 1.2, 28.5, ys[i] + 1.2, COL$ft) + box(28.5, ys[i] - 1.2, 32, ys[i] + 1.2, COL$test)
  p <- p + txt(20.5, 42.9, "…", size = T9) +
    txt(18.75, 56.4, "finetuning species (85%)", size = T6, col = "#AD1457", face = "bold") +
    txt(30.25, 35.9, "test\n(15%)", size = T6, col = COL$test, face = "bold")
  for (y in ys) p <- p + seg(32, y, 34, y, COL$test)
  p <- p + seg(34, ys[1], 34, ys[4], COL$test) + arr(34, 46.75, 36, 46.75, COL$test) +
    box(36, 42.5, 46, 51, "#E0F2F1", col = COL$test) +
    txt(41, 46.75, sprintf("%s test\nspecies\nfrom all %d\ndatasets", format(n_test, big.mark = ","), n_datasets), size = T7, face = "bold", col = "#004D40")
  
  ## ---- B: two test sets for ONE example species -----------------------------------------------------------------
  p <- p + panel(49, 60.5, "B   Two tests for each test species (one example species)")
  set.seed(32639); s <- 15
  bg0 <- data.frame(x = runif(70), y = runif(70))
  pr0 <- data.frame(x = c(rnorm(14, 0.35, 0.09), rnorm(8, 0.7, 0.07)), y = c(rnorm(14, 0.62, 0.09), rnorm(8, 0.3, 0.07)))
  pr0 <- pr0[pr0$x > 0.02 & pr0$x < 0.98 & pr0$y > 0.02 & pr0$y < 0.98, ]
  sv0 <- expand.grid(i = 1:4, j = 1:4); sv0$x <- (sv0$i - 0.5) / 4 + runif(16, -0.07, 0.07); sv0$y <- (sv0$j - 0.5) / 4 + runif(16, -0.07, 0.07)
  sv0$pres <- with(sv0, (abs(x - 0.35) < 0.22 & abs(y - 0.62) < 0.22) | (abs(x - 0.7) < 0.15 & abs(y - 0.3) < 0.15))
  fold0 <- data.frame(i = c(0, 2, 1), j = c(2, 3, 0))           # blocks (column, row) of the test fold
  in_fold <- function(d, pad = 0) Reduce(`|`, lapply(seq_len(nrow(fold0)), function(k)
    d$x > fold0$i[k] / 4 - pad & d$x < (fold0$i[k] + 1) / 4 + pad & d$y > fold0$j[k] / 4 - pad & d$y < (fold0$j[k] + 1) / 4 + pad))
  draw_map <- function(p, x0, y0, block = FALSE) {
    tr <- function(d) transform(d, x = x0 + s * x, y = y0 + s * y)
    bg <- bg0; pr <- pr0; sv <- sv0
    p <- p + box(x0, y0, x0 + s, y0 + s, "white")
    if (block) {
      for (k in seq_len(nrow(fold0))) p <- p + ggplot2::annotate("rect", xmin = x0 + s * fold0$i[k] / 4, xmax = x0 + s * (fold0$i[k] + 1) / 4,
                                                         ymin = y0 + s * fold0$j[k] / 4, ymax = y0 + s * (fold0$j[k] + 1) / 4,
                                                         fill = COL$fold, colour = NA)
      for (g in 1:3) p <- p + seg(x0 + g * s / 4, y0, x0 + g * s / 4, y0 + s, "grey70", 0.3) + seg(x0, y0 + g * s / 4, x0 + s, y0 + g * s / 4, "grey70", 0.3)
      drop_bg <- in_fold(bg, 0.06); drop_pr <- in_fold(pr, 0.06)
      p <- p + ggplot2::geom_point(data = tr(bg[drop_bg, ]), ggplot2::aes(x, y), colour = COL$bg, size = 0.5, shape = 4, alpha = 0.6) +
        ggplot2::geom_point(data = tr(pr[drop_pr, ]), ggplot2::aes(x, y), colour = COL$pres, size = 0.6, shape = 4, alpha = 0.6)
      bg <- bg[!drop_bg, ]; pr <- pr[!drop_pr, ]; sv <- sv[in_fold(sv), ]
    }
    p + ggplot2::geom_point(data = tr(bg), ggplot2::aes(x, y), colour = COL$bg, size = 0.5) +
      ggplot2::geom_point(data = tr(pr), ggplot2::aes(x, y), colour = COL$pres, size = 0.7) +
      ggplot2::geom_point(data = tr(sv), ggplot2::aes(x, y, fill = I(ifelse(pres, "black", "white"))), shape = 21, size = 1.3, stroke = 0.4)
  }
  p <- draw_map(p, 51, 38) + txt(58.5, 55.5, "(i) Survey test as it stands", face = "bold") +
    txt(58.5, 35.4, "trained on all points;\nscored at all sites", size = T6)
  p <- draw_map(p, 73, 38, block = TRUE) + txt(80.5, 55.5, "(ii) Spatial block survey test", face = "bold") +
    txt(80.5, 35.4, "one fold of 50 km blocks\nscored; nearby points dropped", size = T6)
  lg_y <- c(53, 50.5, 48, 45.5, 43, 40.5)
  p <- p + ggplot2::annotate("point", x = 92, y = lg_y[1], colour = COL$pres, size = 0.9) +
    ggplot2::annotate("point", x = 92, y = lg_y[2], colour = COL$bg, size = 0.9) +
    ggplot2::annotate("point", x = 92, y = lg_y[3], shape = 21, fill = "black", size = 1.4, stroke = 0.4) +
    ggplot2::annotate("point", x = 92, y = lg_y[4], shape = 21, fill = "white", size = 1.4, stroke = 0.4) +
    ggplot2::annotate("rect", xmin = 91.2, xmax = 92.8, ymin = lg_y[5] - 0.7, ymax = lg_y[5] + 0.7, fill = COL$fold) +
    ggplot2::annotate("point", x = 92, y = lg_y[6], colour = "grey50", shape = 4, size = 1) +
    txt(94, lg_y, c("presence record", "background point", "survey site, present", "survey site, absent",
                    "test fold", "dropped from training"), size = T6, hjust = 0)
  p <- p + arr(46, 46.75, 50.5, 46.75, COL$test)
  
  ## ---- C: models -------------------------------------------------------------------------------------------------
  p <- p + panel(0.5, 31, "C   Models")
  p <- p + box(1, 12, 22, 27.5, COL$cls) + txt(11.5, 25.5, "Classical, per species", face = "bold")
  for (k in 1:4) p <- p + box(2.5 + (k - 1) %% 2 * 9.5, 19.8 - (k > 2) * 5, 11 + (k - 1) %% 2 * 9.5, 23.6 - (k > 2) * 5, "white", col = "grey55") +
    txt(6.75 + (k - 1) %% 2 * 9.5, 21.7 - (k > 2) * 5, c("MaxNet", "Random\nForest", "GAM", "MLP")[k], size = T6)
  p <- p + box(24, 12, 41, 27.5, COL$def) + txt(32.5, 25.5, "Default TabPFN", face = "bold") + net(32.5, 18.5) +
    txt(32.5, 13.7, "pretrained; no fitting", size = T6)
  ## finetunes: a column of mini dataset bars showing which datasets' finetuning species fed the network
  ftx <- c(44, 70, 96); ftn <- c("Per-dataset finetune", "All-datasets finetune", "Leave-one-out finetune"); fcol <- c(COL$f1, COL$f2, COL$f3)
  for (k in 1:3) {
    x0 <- ftx[k]
    p <- p + box(x0, 12, x0 + 23, 27.5, "#FFF0F5", col = fcol[k]) +
      ggplot2::annotate("rect", xmin = x0, xmax = x0 + 23, ymin = 25.7, ymax = 27.5, fill = fcol[k], colour = fcol[k]) +
      txt(x0 + 11.5, 26.6, ftn[k], face = "bold", col = "white")
    by <- c(22.3, 20.3, 18.3, 14.9)
    used <- switch(k, c(TRUE, FALSE, FALSE, FALSE), rep(TRUE, 4), c(FALSE, TRUE, TRUE, TRUE))
    for (j in 1:4) {
      p <- p + box(x0 + 1.5, by[j] - 0.8, x0 + 9, by[j] + 0.8, if (used[j]) COL$ft else COL$off, col = if (used[j]) "grey45" else "grey80") +
        box(x0 + 9, by[j] - 0.8, x0 + 10.3, by[j] + 0.8, if (j == 1) COL$test else "white", col = if (j == 1) COL$test else "grey80")
      if (used[j]) p <- p + seg(x0 + 10.3, by[j], x0 + 13, 18.5, fcol[k], 0.35)
    }
    p <- p + txt(x0 + 5.6, 16.85, "…", size = T7) + net(x0 + 17.5, 18.5, fcol[k]) +
      txt(x0 + 10.3, 24.35, "scored", size = T6, col = COL$test, hjust = 1, face = "bold")
  }
  p <- p + txt(107.5, 13.1, "scored dataset never seen", size = T6, col = COL$f3) +
    txt(81.5, 13.1, "one model, all datasets", size = T6, col = COL$f2) +
    txt(55.5, 13.1, "trained on scored dataset", size = T6, col = "#C2185B")
  
  ## ---- D: comparison ---------------------------------------------------------------------------------------------
  p <- p + seg(11.5, 11.8, 11.5, 9.5) + seg(32.5, 11.8, 32.5, 9.5) + seg(55.5, 11.8, 55.5, 9.5) + seg(81.5, 11.8, 81.5, 9.5) +
    seg(107.5, 11.8, 107.5, 9.5) + seg(11.5, 9.5, 107.5, 9.5) + arr(59.5, 9.5, 59.5, 7.2)
  p <- p + panel(0.5, 8.3, "D   Comparison")
  p <- p + box(22, 1, 97, 7, COL$eval) +
    txt(59.5, 4, "Same test species and survey sites for every model: ROC-AUC, PR-AUC, calibration slope", size = T7)
  p
}

## ---- how TabPFN makes an SDM (schematic; Supplement four panels, main text panel B) -----------------------------------
fig_tabpfn_schematic <- function(n_predictors = 24L) {
  if (!requireNamespace("patchwork", quietly = TRUE)) stop("fig_tabpfn_schematic needs patchwork")
  COL <- c(pres = "#D81B60", bg = "#90A4AE", survey = "#FFFFFF", pred = "#5E35B1", net = "#FFF3E0", netline = "#E65100",
           synth = "#B0BEC5", text = "#212121", grad = "#2E7D32")
  tab <- function(x0, y0, nr, nc, w = 2.2, h = 1.6, fill = "#ECEFF1", labfill = NULL) {
    d <- expand.grid(i = seq_len(nr), j = seq_len(nc))
    d$xmin <- x0 + (d$j - 1) * w; d$xmax <- d$xmin + w; d$ymax <- y0 - (d$i - 1) * h; d$ymin <- d$ymax - h
    d$fill <- if (length(fill) == nr) fill[d$i] else fill
    if (!is.null(labfill)) d$fill[d$j == nc] <- labfill[d$i[d$j == nc]]
    d
  }
  rects <- function(d) ggplot2::geom_rect(data = d, ggplot2::aes(xmin = xmin, xmax = xmax, ymin = ymin, ymax = ymax),
                                          fill = d$fill, colour = "white", linewidth = 0.25, inherit.aes = FALSE)
  arrow_seg <- function(x, y, xend, yend, col = COL[["text"]], lw = 0.45)
    ggplot2::annotate("segment", x = x, y = y, xend = xend, yend = yend, colour = col, linewidth = lw,
                      arrow = grid::arrow(length = grid::unit(1.4, "mm"), type = "closed"))
  txt <- function(x, y, s, size = T8, hjust = 0.5, vjust = 0.5, col = COL[["text"]], face = "plain")
    ggplot2::annotate("text", x = x, y = y, label = s, size = size, hjust = hjust, vjust = vjust, colour = col,
                      fontface = face, lineheight = 0.9)
  netbox <- function(x0, y0, x1, y1, s = "TabPFN\ntransformer")
    list(ggplot2::annotate("rect", xmin = x0, xmax = x1, ymin = y0, ymax = y1, fill = COL[["net"]], colour = COL[["netline"]],
                           linewidth = 0.5), txt((x0 + x1) / 2, (y0 + y1) / 2, s, face = "bold"))
  base <- function() ggplot2::ggplot() + ggplot2::coord_fixed(xlim = c(0, 100), ylim = c(0, 62), expand = FALSE, clip = "off") +
    ggplot2::theme_void() + ggplot2::theme(plot.margin = ggplot2::margin(4, 4, 4, 4))
  lab_cells <- function(nr, hidden) ifelse(seq_len(nr) %in% hidden, "#FFFFFF", "#455A64")
  A <- base() + ggplot2::annotate("rect", xmin = 0.5, xmax = 25, ymin = 20, ymax = 44, fill = "#F5F5F5", colour = "grey50", linewidth = 0.3) +
    txt(12.75, 32, "Prior over\nprocesses that\ngenerate tables\n(causal models,\nrandom networks)", size = T7) + arrow_seg(26, 32, 31, 32)
  for (k in 0:2) A <- A + rects(tab(32 + k * 3, 46 - k * 3, 7, 5, fill = COL[["synth"]], labfill = lab_cells(7, 5:7)))
  A <- A + txt(40, 51, "millions of synthetic tables;\nsome labels hidden (white)", size = T7) +
    arrow_seg(49, 32, 56, 32) + netbox(57, 24, 77, 40) + arrow_seg(78, 32, 83, 32) +
    txt(84, 32, "predict the\nhidden labels;\nupdate weights", size = T7, hjust = 0) +
    txt(50, 8, "Done once, by the model's developers; afterwards the weights are fixed.\nThe network has learned to predict a label from a table of labelled examples.", size = T7) +
    txt(50, 59, "Pretraining", face = "bold")
  lf <- c(rep(COL[["pres"]], 3), rep(COL[["bg"]], 4))
  tr <- tab(2, 48, 7, 6, labfill = lf)
  te <- tab(2, 48 - 7 * 1.6 - 1.4, 4, 6, labfill = rep(COL[["survey"]], 4))
  lc <- te[te$j == 6, ]
  B <- base() + rects(tr) + rects(te) +
    ggplot2::annotate("rect", xmin = lc$xmin, xmax = lc$xmax, ymin = lc$ymin, ymax = lc$ymax, fill = NA, colour = "grey40", linewidth = 0.25) +
    ggplot2::annotate("text", x = (lc$xmin + lc$xmax) / 2, y = (lc$ymin + lc$ymax) / 2, label = "?", size = T7) +
    txt(2, 53.5, sprintf("%d climate and terrain predictors", n_predictors), size = T7, hjust = 0) +
    txt(2 + 5.5 * 2.2, 50, "label", size = T7) +
    txt(16.5, 42.5, "training rows:\npresence (pink),\nbackground (grey)", size = T7, hjust = 0) +
    txt(16.5, 30, "survey sites:\nlabels unknown", size = T7, hjust = 0) +
    arrow_seg(36, 37, 41, 37) + netbox(42, 28, 58, 46, "TabPFN") +
    txt(49, 21, "one forward pass: each\nsurvey site attends to the\nlabelled training rows", size = T7) + arrow_seg(59, 37, 65, 37)
  pv <- c(0.82, 0.15, 0.57, 0.30)
  for (k in seq_along(pv)) B <- B + ggplot2::annotate("rect", xmin = 66, xmax = 66 + pv[k] * 16, ymin = 42 - k * 3.2,
                                                      ymax = 42 - k * 3.2 + 2.4, fill = COL[["pred"]], alpha = 0.8)
  B <- B + txt(66, 47.5, "probability at\neach survey site", size = T7, hjust = 0) +
    txt(66, 25, "scored against the\nsurvey's presences\nand absences", size = T7, hjust = 0) +
    txt(50, 7, "No parameters are fitted to the species: the training rows condition the prediction,\nas a prompt conditions a language model. Nothing from pretraining is retrieved.", size = T7)
  B_main <- B
  B <- B + txt(50, 59, "One species, default TabPFN", face = "bold")
  full <- tab(3, 49, 10, 1, w = 3, h = 1.5, fill = c(rep(COL[["pres"]], 2), rep(COL[["bg"]], 8)))
  C <- base() + rects(full) + txt(1, 32, "training table:\n2 presences,\n8 background", size = T7, hjust = 0, vjust = 1)
  for (k in 1:3) {
    y0 <- 52 - (k - 1) * 8.5
    C <- C + rects(tab(19, y0, 4, 1, w = 3, h = 1.5, fill = c(COL[["pres"]], COL[["pres"]], COL[["bg"]], COL[["bg"]]))) +
      arrow_seg(7, 47 - (k - 1) * 5, 18, y0 - 3, lw = 0.35) + arrow_seg(23, y0 - 3, 30, y0 - 3, lw = 0.35)
  }
  C <- C + txt(22, 17, "⋮ 16 members, each: all\npresences + an equal random\ndraw of background", size = T7) +
    netbox(31, 28, 48, 52, "TabPFN") + txt(39.5, 33.5, "(fixed\nweights)", size = T7) + arrow_seg(49, 40, 54, 40) +
    ggplot2::annotate("rect", xmin = 55, xmax = 72, ymin = 34, ymax = 46, fill = "#F5F5F5", colour = "grey50", linewidth = 0.3) +
    txt(63.5, 40, "average the\n16 members'\nlogits", size = T7) + arrow_seg(73, 40, 79, 40) +
    txt(80, 40, "rescale by the\ntraining class\nfrequencies\n= probability", size = T7, hjust = 0) +
    txt(50, 7, "Real presence-background tables are far more imbalanced than this sketch.\nBalancing uses the training labels only; the survey sites are passed through whole.", size = T7) +
    txt(50, 59, "The balanced ensemble", face = "bold")
  D <- base()
  for (k in 0:3) {
    y0 <- 52 - k * 7
    D <- D + rects(tab(3, y0, 3, 4, w = 1.8, h = 1.4, labfill = c(COL[["pres"]], COL[["bg"]], COL[["survey"]]))) +
      arrow_seg(11, y0 - 2, 22, 40 - k * 2, col = "grey40", lw = 0.35)
  }
  D <- D + txt(8, 22, "many species,\neach a task", size = T7) + netbox(23, 30, 43, 48) + arrow_seg(44, 39, 50, 39) +
    txt(51, 39, "predicted\nprobability", size = T7, hjust = 0) + arrow_seg(65, 39, 71, 39) +
    ggplot2::annotate("rect", xmin = 72, xmax = 97, ymin = 33, ymax = 45, fill = "#F5F5F5", colour = "grey50", linewidth = 0.3) +
    txt(84.5, 39, "loss against the\nsurvey labels\n(cross-entropy)", size = T7) +
    ggplot2::annotate("curve", x = 84.5, y = 32, xend = 33, yend = 29, curvature = -0.3, colour = COL[["grad"]], linewidth = 0.5,
                      linetype = "22", arrow = grid::arrow(length = grid::unit(1.4, "mm"), type = "closed")) +
    txt(58, 17, "gradient: update the weights", size = T7, col = COL[["grad"]]) +
    txt(50, 7, "The only stage where weights change. Three versions: species from one dataset,\nfrom all datasets, or from all but the dataset to be scored.", size = T7) +
    txt(50, 59, "Finetuning", face = "bold")
  full_fig <- (A | B) / (C | D) + patchwork::plot_annotation(tag_levels = list(c("(A)", "(B)", "(C)", "(D)"))) &
    ggplot2::theme(plot.tag = ggplot2::element_text(size = 10, face = "bold"), plot.tag.position = c(0.01, 0.98))
  list(full = full_fig, main = B_main + ggplot2::coord_fixed(xlim = c(0, 100), ylim = c(0, 56), expand = FALSE, clip = "off"))
}

## ---- main-text TabPFN figure: pretraining with its loss (A), one species with its score (B) ----------------------
## Same layout in both panels, so prediction reads as the pretrained network run without the weight update.
## Drawn in manuscript/R/fig_tabpfn_main_v2.R and agreed with Russell 2026-11-26. Final size 14 x 11.8 cm.
fig_tabpfn_main <- function(n_predictors = 24L) {
  pt <- ggplot2::.pt; T7 <- 7 / pt; T8 <- 8 / pt; T9 <- 9 / pt
  COL <- list(text = "#212121", pres = "#D81B60", bg = "#90A4AE", pred = "#E3E7EA", site = "#E1F5FE",
              net = "#FFF3E0", netline = "#E65100", out = "#5E35B1", truth = "#424242", synth = "#CFD8DC",
              synthlab = "#455A64", grad = "#2E7D32")
  txt <- function(x, y, s, size = T7, hjust = 0.5, vjust = 0.5, face = "plain", col = COL$text)
    ggplot2::annotate("text", x = x, y = y, label = s, size = size, hjust = hjust, vjust = vjust, fontface = face, colour = col,
             lineheight = 0.92)
  rect <- function(x0, y0, x1, y1, fill, col = "white", lw = 0.25, lt = "solid")
    ggplot2::annotate("rect", xmin = x0, xmax = x1, ymin = y0, ymax = y1, fill = fill, colour = col, linewidth = lw, linetype = lt)
  arr <- function(x, y, xend, yend, col = COL$text, lw = 0.45, ends = "last")
    ggplot2::annotate("segment", x = x, y = y, xend = xend, yend = yend, colour = col, linewidth = lw,
             arrow = grid::arrow(length = grid::unit(1.1, "mm"), type = "closed", ends = ends))
  panel <- function(x, y, s) txt(x, y, s, size = T9, hjust = 0, face = "bold")
  netbox <- function(x0, y0, x1, y1) list(rect(x0, y0, x1, y1, COL$net, COL$netline, 0.6),
                                          txt((x0 + x1) / 2, (y0 + y1) / 2, "TabPFN", size = T8, face = "bold"))
  cw <- 2.3; ch <- 1.8     # table cell size
  BX <- 47; BL <- 9        # predicted bars start and full length
  TX <- 64                 # true bars start
  ## a predicted-vs-true comparison: bars at rows ys, double-headed arrows between them
  compare <- function(p, ys, pred, truth) {
    for (i in seq_along(ys)) {
      p <- p + rect(BX, ys[i] - 0.8, BX + BL * pred[i], ys[i] + 0.8, COL$out, NA) +
        arr(BX + BL + 0.8, ys[i], TX - 0.8, ys[i], col = "grey45", lw = 0.35, ends = "both")
      p <- if (truth[i] > 0) p + rect(TX, ys[i] - 0.8, TX + BL * truth[i], ys[i] + 0.8, COL$truth, NA)
           else p + rect(TX, ys[i] - 0.8, TX + 0.35, ys[i] + 0.8, COL$truth, NA)
    }
    p
  }
  
  p <- ggplot2::ggplot() + ggplot2::coord_fixed(xlim = c(0, 100), ylim = c(20, 104), expand = FALSE) + ggplot2::theme_void()
  
  ## ---- A: pretraining ---------------------------------------------------------------------------------------------
  p <- p + panel(0.5, 102, "A   Pretraining (done once, by TabPFN's developers)")
  x0 <- 3; y0 <- 92
  for (k in 2:1) p <- p + rect(x0 + k * 1.2, y0 - 8 * ch + k * 1.2, x0 + k * 1.2 + 6 * cw, y0 + k * 1.2, COL$synth, "white", 0.4)
  for (i in 1:8) for (j in 1:6) {
    lab <- j == 6; hidden <- lab && i >= 6
    p <- p + rect(x0 + (j - 1) * cw, y0 - i * ch, x0 + j * cw, y0 - (i - 1) * ch,
                  if (hidden) "white" else if (lab) COL$synthlab else COL$synth, if (hidden) "grey40" else "white")
    if (hidden) p <- p + txt(x0 + 5.5 * cw, y0 - (i - 0.5) * ch, "?")
  }
  p <- p + txt(1, y0 - 8 * ch - 3.2, "millions of simulated tables,\nsome labels hidden (?)", hjust = 0) +
    arr(25, 84, 30, 84) + netbox(30, 78, 42, 90) + arr(42.5, 84, 46.5, 84)
  ysA <- c(87, 84, 81)
  p <- compare(p, ysA, c(0.85, 0.25, 0.65), c(1, 0, 1)) +
    txt(BX + BL / 2, 91.3, "predicted\nhidden labels") + txt(TX + BL / 2, 91.3, "true hidden\nlabels") +
    txt(85, 84, "loss", size = T8, face = "bold") + txt(85, 80.8, "(true labels known:\ntables are simulated)") +
    arr(74.5, 84, 81.5, 84, col = "grey45", lw = 0.35) +
    ggplot2::annotate("curve", x = 87, y = 86.3, xend = 36, yend = 90.4, curvature = 0.42, colour = COL$grad, linewidth = 0.45,
             linetype = "dashed", arrow = grid::arrow(length = grid::unit(1.2, "mm"), type = "closed")) +
    txt(60, 100, "weights updated to reduce the loss", col = COL$grad) +
    txt(58, 72, "Repeated over millions of tables; afterwards the weights are fixed.")
  
  p <- p + ggplot2::annotate("segment", x = 0.5, xend = 99.5, y = 67.5, yend = 67.5, colour = "grey80", linewidth = 0.3)
  
  ## ---- B: one species -------------------------------------------------------------------------------------------
  p <- p + panel(0.5, 64.5, "B   Predicting one species (the same network, no weight update)")
  x0 <- 3; ytop <- 56
  p <- p + txt(x0, ytop + 3.6, paste(n_predictors, "predictors"), hjust = 0) +
    ggplot2::annotate("segment", x = x0, xend = x0 + 5 * cw, y = ytop + 2.3, yend = ytop + 2.3, colour = "grey50", linewidth = 0.3) +
    txt(x0 + 5.5 * cw, ytop + 1.1, "label", face = "bold")
  labs_tr <- c(1, 1, 1, 0, 0, 0, 0)
  for (i in seq_along(labs_tr)) {
    for (j in 1:5) p <- p + rect(x0 + (j - 1) * cw, ytop - i * ch, x0 + j * cw, ytop - (i - 1) * ch, COL$pred)
    p <- p + rect(x0 + 5 * cw, ytop - i * ch, x0 + 6 * cw, ytop - (i - 1) * ch, if (labs_tr[i] == 1) COL$pres else COL$bg) +
      txt(x0 + 5.5 * cw, ytop - (i - 0.5) * ch, labs_tr[i], col = "white", face = "bold")
  }
  p <- p + txt(x0 + 6 * cw + 1, ytop - 3.5 * ch, "training rows:\npresences (1),\nbackground (0)", hjust = 0)
  ys <- ytop - 7 * ch - 3
  for (i in 1:4) {
    for (j in 1:5) p <- p + rect(x0 + (j - 1) * cw, ys - i * ch, x0 + j * cw, ys - (i - 1) * ch, COL$site)
    p <- p + rect(x0 + 5 * cw, ys - i * ch, x0 + 6 * cw, ys - (i - 1) * ch, "white", "grey60", 0.3, "dashed")
  }
  p <- p + txt(x0 + 6 * cw + 1, ys - 2 * ch, "survey sites:\npredictors\nonly, no label", hjust = 0)
  p <- p + arr(29.5, 41, 32, 41) + netbox(32.5, 35, 43.5, 47) + arr(44, 41, 46.5, 41)
  ysB <- c(45.5, 42.5, 39.5, 36.5)
  p <- compare(p, ysB, c(0.8, 0.15, 0.55, 0.3), c(1, 0, 1, 0)) +
    txt(BX + BL / 2, 50.3, "probability at\neach survey site") + txt(TX + BL / 2, 50.3, "survey outcome\n(1 present, 0 absent)") +
    txt(85, 41.5, "score", size = T8, face = "bold") + txt(85, 37.6, "ROC-AUC, PR-AUC;\nevaluation only") +
    arr(74.5, 41, 81.5, 41, col = "grey45", lw = 0.35) +
    txt(50, 30, "Survey outcomes are never shown to the model; no weights change.") +
    txt(50, 26, "The training rows condition the prediction, as a prompt conditions a language model.")
  p
}
