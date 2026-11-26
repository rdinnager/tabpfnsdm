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
           rf = "Random forest", maxnet = "MaxNet", gam = "GAM", mlp = "MLP")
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
## Points: species-pooled means (`t1`, method "pooled"). Bars: 68% intervals from the joint mixed model (`m68`, method
## "mixed", level 0.68) of each model's difference from the mean of all models in the panel, placed around the model's
## pooled mean: the species and corpus variation every model shares is removed and every model, default TabPFN
## included, gets an interval of the same kind (Russell 2026-11-26, option 2). Both tables must be on the same species.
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
    ggplot2::labs(x = "ROC-AUC, mean over species (bars: 68% interval relative to the mean of the models shown)",
                  y = "PR-AUC, mean over species") +
    .theme()
}

## ---- hold-out versus survey slope graph (one per metric) -------------------------------------------------------
fig_holdout <- function(means, metric = "roc_auc") {
  w <- means[means$metric == metric & means$model %in% names(SHORT), ]
  w$panel <- c(random = "Random hold-out (20% of records)",
               spatial = "Spatial hold-out (blocks holding 20-25% of records)")[w$holdout]
  w$x <- ifelse(w$test == "holdout", 1, 2)
  w$lab <- c(default = "TabPFN default", per_dataset = "TabPFN, this dataset", all_datasets = "TabPFN, all datasets",
             loo = "TabPFN, other datasets", rf = "Random forest", maxnet = "MaxNet", gam = "GAM", mlp = "MLP")[w$model]
  w$lw <- ifelse(w$model == "per_dataset", 1.1, 0.5)
  ends <- w[w$x == 2, ]
  ggplot2::ggplot(w, ggplot2::aes(x, est, colour = model, group = model)) +
    ggplot2::geom_line(ggplot2::aes(linewidth = lw)) + ggplot2::scale_linewidth_identity() +
    ggplot2::geom_errorbar(ggplot2::aes(ymin = lo68w, ymax = hi68w), width = 0.04, linewidth = 0.35) +
    ggplot2::geom_point(size = 1.4) +
    .repel(data = ends, ggplot2::aes(label = lab), size = T7, direction = "y", hjust = 0, nudge_x = 0.12,
           xlim = c(2.08, NA), segment.size = 0.2, min.segment.length = 0, show.legend = FALSE) +
    ggplot2::facet_wrap(~ panel) +
    ggplot2::scale_x_continuous(breaks = 1:2, labels = c("Presence-background\nhold-out", "Independent\npresence-absence survey"),
                                limits = c(0.85, 3.05), expand = c(0, 0)) +
    ggplot2::scale_colour_manual(values = COL_MODEL, guide = "none") +
    ggplot2::labs(x = "Test data", y = sprintf("Mean %s (68%% within-dataset interval)", METRIC_LABELS[[metric]])) +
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
           all_datasets = "TabPFN, finetuned on all datasets", rf = "Random forest")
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

## ---- Figure 1: overview of the benchmark (static diagram) -------------------------------------------------------------
fig_overview <- function(n_datasets = 17L, n_predictors = 24L) {
  b <- function(x, y, w, h, label, fill, face = "plain") data.frame(x = x, y = y, w = w, h = h, label = label, fill = fill, face = face)
  C_DATA <- "#E3F2FD"; C_TASK <- "#FFF8E1"; C_CLS <- "#ECEFF1"; C_TAB <- "#FCE4EC"; C_EVAL <- "#E8F5E9"
  X1 <- 1.7; X2 <- 5.5; X3 <- 9.35; X4 <- 13.3; W <- 3.3
  boxes <- rbind(
    b(X1, 8.7, W, 0.8, sprintf("%d survey datasets:\nbirds, butterflies, mammals,\namphibians, plants", n_datasets), C_DATA, "bold"),
    b(X1, 7.35, W, 1.0, "GBIF occurrence records,\none per 30″ cell:\nthe presences", C_DATA),
    b(X1, 6.0, W, 1.0, "Background points from land\naround the species' records\nand survey sites (250 km)", C_DATA),
    b(X1, 4.55, W, 1.1, "Presence–absence survey\nsites with true absences,\nnever used in training", C_DATA),
    b(X2, 8.7, W, 0.8, "All models: same training\ntable, same survey sites", C_TASK, "bold"),
    b(X2, 6.65, W, 1.25, sprintf("Training table for a\nspecies: presences and\nbackground, %d climate\nand terrain predictors", n_predictors), C_TASK),
    b(X2, 4.55, W, 1.1, "Test sites for that\nspecies: survey presences\nand absences", C_TASK),
    b(X3, 8.7, W, 0.8, "Classical, per species:\nMaxNet, random forest,\nGAM, MLP", C_CLS),
    b(X3, 7.45, W, 1.0, "Default TabPFN: 16 members,\neach with all presences and\nas many background points", C_TAB),
    b(X3, 6.0, W, 1.2, "Species split, TabPFN only:\nper dataset, 85% of species\nfinetune; 15% are held out\nand scored", C_TAB, "bold"),
    b(X3, 4.2, W, 1.6, "Finetuned TabPFN,\n40 epochs, three versions:\n• per dataset\n• all datasets combined\n• all datasets but one", C_TAB),
    b(X4, 8.45, W, 1.25, "(a) Survey test as it stands:\nfull training table, every\nsurvey site; sites not\nspatially separated", C_EVAL),
    b(X4, 6.8, W, 1.25, "(b) Spatial block CV:\n50 km blocks of sites held\nout; training rows outside\nand > 10 km from them", C_EVAL),
    b(X4, 5.3, W, 1.0, "(c) Unseen dataset:\nall-but-one model on the\ndataset it never saw", C_EVAL),
    b(X4, 2.85, W, 1.15, "ROC-AUC, PR-AUC per species;\nmixed model of all models'\nscores, dataset as a\nrandom effect", C_EVAL, "bold"))
  heads <- data.frame(x = c(X1, X2, X3, X4), y = 9.55, label = c("Data, per dataset", "Task, per species", "Models", "Evaluation"))
  R <- function(n) boxes$x[n] + W / 2; L <- function(n) boxes$x[n] - W / 2
  ar <- function(x, y, xend, yend, head = TRUE) data.frame(x = x, y = y, xend = xend, yend = yend, head = head)
  BUS <- 11.35
  arrows <- rbind(
    ar(R(2), 7.35, L(6), 6.95), ar(R(3), 6.0, L(6), 6.35), ar(R(4), 4.55, L(7), 4.55),
    ar(R(6), 6.65, L(8), 8.6), ar(R(6), 6.65, L(9), 7.45), ar(R(6), 6.55, L(10), 6.0), ar(X3, 5.4, X3, 5.0),
    ar(R(8), 8.7, BUS, 8.7, FALSE), ar(R(9), 7.45, BUS, 7.45, FALSE), ar(R(11), 4.2, BUS, 4.2, FALSE),
    ar(BUS, 4.2, BUS, 8.7, FALSE), ar(BUS, 8.45, L(12), 8.45), ar(BUS, 6.8, L(13), 6.8), ar(BUS, 5.3, L(14), 5.3),
    ar(X2, 4.55 - 0.55, X2, 2.85, FALSE), ar(X2, 2.85, L(15), 2.85), ar(X4, 4.8, X4, 2.85 + 0.575))
  ggplot2::ggplot() +
    ggplot2::geom_segment(data = arrows[!arrows$head, ], ggplot2::aes(x, y, xend = xend, yend = yend), colour = "grey45", linewidth = 0.35) +
    ggplot2::geom_segment(data = arrows[arrows$head, ], ggplot2::aes(x, y, xend = xend, yend = yend), colour = "grey45", linewidth = 0.35,
                          arrow = grid::arrow(length = grid::unit(1.5, "mm"), type = "closed")) +
    ggplot2::geom_rect(data = boxes, ggplot2::aes(xmin = x - w / 2, xmax = x + w / 2, ymin = y - h / 2, ymax = y + h / 2,
                                                  fill = I(fill)), colour = "grey40", linewidth = 0.3) +
    ggplot2::geom_text(data = boxes, ggplot2::aes(x, y, label = label, fontface = face), size = T7, lineheight = 0.92) +
    ggplot2::geom_text(data = heads, ggplot2::aes(x, y, label = label), size = T8, fontface = "bold") +
    ggplot2::coord_cartesian(xlim = c(-0.05, 15.05), ylim = c(2.15, 9.85), expand = FALSE) +
    ggplot2::theme_void()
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
