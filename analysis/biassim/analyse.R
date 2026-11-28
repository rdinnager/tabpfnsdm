## Regional-bias simulation, step 6 (workstation, CPU, seconds): tables and figures from the fetched result files.
##   Rscript analyse.R
## Reads scores.csv, slopes.csv, species_meta.csv, surfaces.csv, surface_cor.csv (written on Vulcan by
## slopes.R, fetched to BIASSIM_RESULTS). Writes tables to <results>/an/ and figures to BIASSIM_FIG.
## Figures follow _knowledge/methods/scientific-figure-conventions.md (no titles; words on axes; 8 / 7 / 10 pt).
suppressPackageStartupMessages({library(ggplot2)})
src <- dirname(gsub("~+~", " ", sub("^--file=", "", grep("^--file=", commandArgs(FALSE), value = TRUE)[1]), fixed = TRUE))
REPO <- Sys.getenv("BIASSIM_REPO", normalizePath(file.path(src, "..", ".."), winslash = "/", mustWork = FALSE))
R <- Sys.getenv("BIASSIM_RESULTS", Sys.getenv("BIASSIM_ROOT", file.path(REPO, "analysis/output/biassim")))
AN <- file.path(R, "an"); dir.create(AN, showWarnings = FALSE)
FIG <- Sys.getenv("BIASSIM_FIG", file.path(R, "figures"))
dir.create(FIG, recursive = TRUE, showWarnings = FALSE)
wcsv <- function(x, name) { f <- file.path(AN, name); tmp <- paste0(f, ".tmp"); write.csv(x, tmp, row.names = FALSE); file.rename(tmp, f); invisible(x) }
ci <- function(x) { x <- x[is.finite(x)]; n <- length(x); if (n < 3) return(c(mean = mean(x), lo = NA, hi = NA, p = NA, n = n))
  tt <- t.test(x); c(mean = mean(x), lo = tt$conf.int[1], hi = tt$conf.int[2], p = tt$p.value, n = n) }

ARM_WORDS <- c(A = "One region:
own bias in
each dataset", B = "One region:
same bias in
every dataset",
               C = "One region:
no bias", D = "Separate regions:
own bias in each", E = "Separate regions:
no bias")
TYPE_WORDS <- c(own = "its own dataset", cross = "another dataset", all = "all datasets", loo = "all datasets but this one")
STRENGTH <- c(C = 0, F075 = 0.75, F150 = 1.5, A = 3, F600 = 6)

sc <- read.csv(file.path(R, "scores.csv"), stringsAsFactors = FALSE)
sc <- sc[!grepl("pilot", sc$model), ]
sc$type <- ifelse(sc$model == "default", "default", ifelse(sc$model == "all", "all", ifelse(sc$model == "loo", "loo",
            ifelse(sc$model == paste0("pd_", sc$dataset), "own", "cross"))))
sc$donor <- ifelse(grepl("^pd_", sc$model), sub("^pd_", "", sc$model), NA)
key <- c("arm", "dataset", "species", "regime", "metric")
def <- sc[sc$type == "default", c(key, "value")]; names(def)[6] <- "default"
g <- merge(sc[sc$type != "default", ], def, by = key); g$gain <- g$value - g$default
cat("arms:", paste(sort(unique(sc$arm)), collapse = " "), "| species scored:", length(unique(paste(sc$arm, sc$species))), "\n")

## ---- 1. gains per species and finetune type (cross = mean over the other datasets' finetunes) ---------------------
per_sp <- aggregate(gain ~ arm + dataset + species + regime + metric + type, g, mean)
auc <- per_sp[per_sp$metric == "roc_auc", ]
summ <- do.call(rbind, lapply(split(auc, list(auc$arm, auc$regime, auc$type), drop = TRUE), function(x) {
  dm <- tapply(x$gain, x$dataset, mean)
  data.frame(arm = x$arm[1], regime = x$regime[1], type = x$type[1], t(ci(x$gain)), share_up = mean(x$gain > 0),
             mean_of_dataset_means = mean(dm), datasets_up = sum(dm > 0), n_datasets = length(dm))
}))
rownames(summ) <- NULL
dmean <- aggregate(default ~ arm + regime, def[def$metric == "roc_auc", ], mean)
summ <- merge(summ, dmean, by = c("arm", "regime"))
wcsv(summ[order(summ$regime, summ$arm, summ$type), ], "gain_by_arm_type.csv")

## own minus cross, per species (paired within species), by arm
w <- reshape(auc[, c("arm", "dataset", "species", "regime", "type", "gain")], idvar = c("arm", "dataset", "species", "regime"),
             timevar = "type", direction = "wide")
names(w) <- sub("^gain[.]", "", names(w))
for (v in c("own", "cross", "all", "loo")) if (is.null(w[[v]])) w[[v]] <- NA_real_
w$own_minus_cross <- w$own - w$cross
omc <- do.call(rbind, lapply(split(w, list(w$arm, w$regime), drop = TRUE), function(x)
  data.frame(arm = x$arm[1], regime = x$regime[1], t(ci(x$own_minus_cross)))))
wcsv(omc, "own_minus_cross.csv")
## survey gain minus biased-hold-out gain (the paper's difference-in-differences), by arm and type
did <- merge(auc[auc$regime == "survey", ], auc[auc$regime == "holdout_biased", ], by = c("arm", "dataset", "species", "type"),
             suffixes = c(".s", ".h"))
did$did <- did$gain.s - did$gain.h
wcsv(do.call(rbind, lapply(split(did, list(did$arm, did$type), drop = TRUE), function(x)
  data.frame(arm = x$arm[1], type = x$type[1], t(ci(x$did))))), "did_by_arm_type.csv")

## contrasts between arms on the same species (A, B, C share species; so do D and E)
sv <- w[w$regime == "survey", ]
contrast <- function(a, b, v) {
  m <- merge(sv[sv$arm == a, c("species", v)], sv[sv$arm == b, c("species", v)], by = "species", suffixes = c(".a", ".b"))
  if (!nrow(m)) return(NULL)
  data.frame(contrast = paste(a, "minus", b), measure = v, t(ci(m[[paste0(v, ".a")]] - m[[paste0(v, ".b")]])))
}
ct <- do.call(rbind, c(lapply(c("own", "cross", "own_minus_cross", "all", "loo"), function(v) contrast("A", "C", v)),
                       lapply(c("own", "cross", "own_minus_cross", "all", "loo"), function(v) contrast("A", "B", v)),
                       lapply(c("own", "cross", "own_minus_cross", "all", "loo"), function(v) contrast("B", "C", v)),
                       lapply(c("own", "cross", "own_minus_cross", "all", "loo"), function(v) contrast("D", "E", v))))
wcsv(ct, "arm_contrasts.csv")

## ---- 2. the cross-dataset matrix: finetuned on (rows) x scored on (columns) ---------------------------------------
gm <- g[g$metric == "roc_auc" & g$regime == "survey" & g$type %in% c("own", "cross"), ]
mat <- aggregate(gain ~ arm + dataset + donor, gm, mean)
wcsv(mat, "cross_matrix_long.csv")
rank_own <- do.call(rbind, lapply(split(mat, list(mat$arm, mat$dataset), drop = TRUE), function(x)
  data.frame(arm = x$arm[1], dataset = x$dataset[1], own_rank = rank(-x$gain)[x$donor == x$dataset[1]], n = nrow(x))))
wcsv(aggregate(cbind(own_first = own_rank == 1) ~ arm, rank_own, sum), "own_ranked_first.csv")
## arm A: does transfer follow the similarity of the two bias surfaces?
if (file.exists(file.path(R, "surface_cor.csv")) && any(mat$arm == "A")) {
  cr <- as.matrix(read.csv(file.path(R, "surface_cor.csv")))
  a <- mat[mat$arm == "A" & mat$donor != mat$dataset, ]
  a$surface_cor <- cr[cbind(as.integer(sub("d", "", a$donor)), as.integer(sub("d", "", a$dataset)))]
  wcsv(a, "armA_cross_vs_surface_cor.csv")
  if (nrow(a) > 5) { cat("arm A, cross gain against the correlation of the two surfaces:\n")
    print(cor.test(a$gain, a$surface_cor, method = "spearman", exact = FALSE)) }
}

## ---- 3. effort slopes: how far predictions follow a bias surface with the survey outcome held fixed ------------------
if (file.exists(file.path(R, "slopes.csv"))) {
  sl <- read.csv(file.path(R, "slopes.csv"), stringsAsFactors = FALSE)
  sl <- sl[!grepl("pilot", sl$model), ]
  sl$type <- ifelse(sl$model == "default", "default", ifelse(sl$model == "all", "all", ifelse(sl$model == "loo", "loo",
              ifelse(sl$model == paste0("pd_", sl$dataset), "own", "cross"))))
  k <- as.integer(sub("d", "", sl$dataset))
  ## the surface that thinned the dataset's own records (arm C and E had none: the placebo is the same surface)
  sl$target_surface <- ifelse(sl$arm %in% c("D", "E"), "kde", ifelse(sl$arm == "B", "s1", paste0("s", k)))
  sl$donor_surface <- ifelse(grepl("^pd_", sl$model) & !sl$arm %in% c("D", "E"),
                             ifelse(sl$arm == "B", "s1", paste0("s", as.integer(sub("pd_d", "", sl$model)))), NA)
  tg <- sl[sl$surface == sl$target_surface, ]
  tgs <- aggregate(b_effort_sd ~ arm + dataset + species + type, tg, mean)
  tw <- reshape(tgs, idvar = c("arm", "dataset", "species"), timevar = "type", direction = "wide")
  names(tw) <- sub("^b_effort_sd[.]", "", names(tw))
  slope_tab <- do.call(rbind, lapply(split(tw, tw$arm), function(x) do.call(rbind, lapply(Filter(function(v) any(is.finite(x[[v]])), intersect(c("default", "own", "cross", "all", "loo"), names(x))), function(v)
    data.frame(arm = x$arm[1], type = v, slope = mean(x[[v]], na.rm = TRUE),
               change_from_default = if (v == "default") NA else mean(x[[v]] - x$default, na.rm = TRUE),
               p = if (v == "default") NA else tryCatch(t.test(x[[v]] - x$default)$p.value, error = function(e) NA))))))
  wcsv(slope_tab, "slope_on_target_surface.csv")
  ## one-region arms: a model finetuned on dataset j, scored on dataset k: its slope on surface j (the donor's), against
  ## default's slope on the same surface for the same species
  cx <- sl[sl$type == "cross" & !is.na(sl$donor_surface) & sl$surface == sl$donor_surface, c("arm", "dataset", "species", "model", "surface", "b_effort_sd")]
  dfl <- sl[sl$type == "default", c("arm", "dataset", "species", "surface", "b_effort_sd")]; names(dfl)[5] <- "default"
  cx <- merge(cx, dfl, by = c("arm", "dataset", "species", "surface")); cx$tilt <- cx$b_effort_sd - cx$default
  if (nrow(cx)) wcsv(do.call(rbind, lapply(split(cx, cx$arm), function(x) data.frame(arm = x$arm[1], t(ci(tapply(x$tilt, x$species, mean)))))),
                     "tilt_on_donor_surface.csv")
}

## ---- 4. dose: own-dataset gain against bias strength (datasets 1-3) -------------------------------------------------
ds <- w[w$regime == "survey" & w$arm %in% names(STRENGTH) & w$dataset %in% c("d01", "d02", "d03"), ]
if (length(unique(ds$arm)) > 2) {
  ds$strength <- STRENGTH[ds$arm]
  dose <- do.call(rbind, lapply(split(ds, ds$arm), function(x) data.frame(arm = x$arm[1], strength = x$strength[1], t(ci(x$own)))))
  dd <- merge(ds, aggregate(default ~ arm + dataset + species, def[def$metric == "roc_auc" & def$regime == "survey", ], mean))
  dose$default <- tapply(dd$default, dd$arm, mean)[as.character(dose$arm)]
  wcsv(dose[order(dose$strength), ], "dose.csv")
  print(summary(lm(own ~ strength, ds))$coefficients)
}

## ---- 5. calibration: median |slope - 1| on the survey ----------------------------------------------------------------
cal <- sc[sc$metric == "calibration_slope" & sc$regime == "survey", ]
wcsv(aggregate(cbind(median_abs_slope_minus_1 = abs(value - 1), median_slope = value) ~ arm + type, cal, median), "calibration.csv")

## ---- figures ---------------------------------------------------------------------------------------------------------
th <- theme_bw(base_size = 8) + theme(axis.text = element_text(size = 7, colour = "black"), strip.text = element_text(size = 8),
        legend.text = element_text(size = 7), legend.title = element_text(size = 8), panel.grid.minor = element_blank(),
        strip.background = element_rect(fill = "grey92", colour = NA), plot.tag = element_text(size = 10, face = "bold"))
save_fig <- function(p, name, w, h) {
  ggsave(file.path(FIG, paste0(name, ".png")), p, width = w, height = h, units = "cm", dpi = 600)
  ggsave(file.path(FIG, paste0(name, ".pdf")), p, width = w, height = h, units = "cm")
}
s1 <- summ[summ$regime == "survey" & summ$arm %in% names(ARM_WORDS), ]
if (nrow(s1)) {
  s1$arm_w <- factor(ARM_WORDS[s1$arm], levels = ARM_WORDS); s1$type_w <- factor(TYPE_WORDS[s1$type], levels = TYPE_WORDS)
  p1 <- ggplot(s1, aes(type_w, mean)) + geom_hline(yintercept = 0, linetype = 2, colour = "grey40") +
    geom_pointrange(aes(ymin = lo, ymax = hi), size = 0.3, linewidth = 0.5) + facet_wrap(~arm_w, nrow = 1) +
    scale_x_discrete(limits = rev) + coord_flip() +
    labs(x = "TabPFN finetuned on ...", y = "Change in ROC-AUC on the unbiased survey (finetuned minus default TabPFN; mean, 95% CI)") +
    th + theme(axis.text.x = element_text(size = 7, angle = 45, hjust = 1))
  save_fig(p1, "fig_biassim1_gain_by_arm", 18, 6.5)
}
m2 <- mat[mat$arm %in% names(ARM_WORDS), ]
if (nrow(m2)) {
  m2$arm_w <- factor(ARM_WORDS[m2$arm], levels = ARM_WORDS)
  m2$own <- m2$donor == m2$dataset
  lim <- max(abs(m2$gain))
  p2 <- ggplot(m2, aes(sub("d0", "", dataset), sub("d0", "", donor), fill = gain)) + geom_tile() +
    geom_tile(data = m2[m2$own, ], fill = NA, colour = "black", linewidth = 0.6) +
    geom_text(aes(label = sprintf("%+.3f", gain)), size = 7 / .pt) + facet_wrap(~arm_w, ncol = 3) +
    scale_fill_gradient2(low = "#b2182b", mid = "white", high = "#2166ac", limits = c(-lim, lim),
                         name = "Change in survey ROC-AUC\nover default TabPFN\n(black outline: scored on\nthe finetuning dataset)") +
    scale_y_discrete(limits = rev) + coord_equal() +
    labs(x = "Dataset whose set-aside species are scored", y = "Dataset the model was finetuned on") + th +
    theme(legend.position = "bottom", legend.key.width = unit(1.2, "cm"), panel.grid = element_blank())
  save_fig(p2, "fig_biassim2_cross_matrix", 18, 17)
}
if (exists("slope_tab") && nrow(slope_tab)) {
  s3 <- slope_tab[slope_tab$arm %in% names(ARM_WORDS), ]
  s3 <- s3[is.finite(s3$slope), ]
  tw3 <- c(default = "nothing (default TabPFN)", TYPE_WORDS)
  s3$arm_w <- factor(ARM_WORDS[s3$arm], levels = ARM_WORDS); s3$type_w <- factor(tw3[s3$type], levels = tw3)
  p3 <- ggplot(s3, aes(type_w, slope)) + geom_hline(yintercept = 0, linetype = 2, colour = "grey40") + geom_col(width = 0.6, fill = "grey45") +
    facet_wrap(~arm_w, nrow = 1) +
    scale_x_discrete(limits = rev) + coord_flip() +
    labs(x = "TabPFN finetuned on ...",
         y = "How far survey predictions follow the dataset's bias surface, survey outcome held fixed\n(SD of logit prediction per SD of the surface; in the no-bias arms, the surface the dataset would have had)") +
    th + theme(axis.text.x = element_text(size = 7, angle = 45, hjust = 1))
  save_fig(p3, "fig_biassim3_effort_slope", 18, 7)
}
if (exists("dose")) {
  p4 <- ggplot(dose, aes(strength, mean)) + geom_hline(yintercept = 0, linetype = 2, colour = "grey40") + geom_line(colour = "grey50") +
    geom_pointrange(aes(ymin = lo, ymax = hi), size = 0.3) +
    labs(x = "Strength of the sampling bias in the dataset (0 = none)",
         y = "Change in survey ROC-AUC from finetuning\non the dataset itself (mean, 95% CI)") + th
  save_fig(p4, "fig_biassim4_dose", 9, 7)
}
cat("\n== gain by arm and type, survey ROC-AUC ==\n"); print(summ[summ$regime == "survey", c("arm", "type", "n", "default", "mean", "lo", "hi", "share_up", "mean_of_dataset_means", "datasets_up")], digits = 3, row.names = FALSE)
cat("\n== own minus cross ==\n"); print(omc, digits = 3, row.names = FALSE)
cat("\n== arm contrasts (same species) ==\n"); print(ct, digits = 3, row.names = FALSE)
if (exists("slope_tab")) { cat("\n== slope on the dataset's own surface ==\n"); print(slope_tab, digits = 3, row.names = FALSE) }
cat("\ntables:", AN, "\nfigures:", FIG, "\n")

## ---- main-text Figure 6 (the bias simulation), as drawn for the paper by manuscript/R/fig_effort_mechanism.R of the
## private repo (2026-11-27), from the tables above: (A) change in survey ROC-AUC by finetune and arm, (B) slope of the
## prediction on the dataset's own bias surface, (C) the per-dataset gain against bias strength. Arm D is boxed.
if (requireNamespace("patchwork", quietly = TRUE) && exists("slope_tab")) {   # panel C needs the dose arms
  library(patchwork)
  ARM6 <- c(A = "One region,\nits own bias\nin each dataset", B = "One region,\nthe same bias\nin every dataset",
            C = "One region,\nno bias", D = "Separate regions,\neach with its\nown real bias", E = "Separate regions,\nno bias")
  TY6 <- c(default = "Default TabPFN", own = "Per-dataset finetune\n(the dataset's own)", cross = "Another dataset's\nper-dataset finetune",
           all = "All-datasets finetune", loo = "Leave-one-out finetune")
  COL6 <- c(default = "#0072B2", own = "#D55E00", cross = "#E69F00", all = "#CC79A7", loo = "#009E73")
  G6 <- summ[summ$regime == "survey" & summ$arm %in% names(ARM6) & summ$type %in% names(TY6), ]
  G6$arm6 <- factor(ARM6[G6$arm], ARM6); G6$ty <- factor(TY6[G6$type], rev(TY6))
  box <- geom_rect(data = data.frame(arm6 = factor(ARM6[["D"]], ARM6)), aes(xmin = -Inf, xmax = Inf, ymin = -Inf, ymax = Inf),
                   inherit.aes = FALSE, fill = NA, colour = "grey20", linewidth = 0.6)
  sA <- ggplot(G6, aes(mean, ty, colour = type)) + geom_vline(xintercept = 0, linetype = 2, linewidth = 0.3) +
    geom_errorbarh(aes(xmin = lo, xmax = hi), height = 0, linewidth = 0.5) + geom_point(size = 1.6) +
    facet_wrap(~ arm6, nrow = 1) + box + scale_colour_manual(values = COL6, guide = "none") +
    labs(x = "Change in survey ROC-AUC from default TabPFN (mean over test species; bars: 95% interval)", y = NULL) + th
  S6 <- slope_tab[slope_tab$arm %in% names(ARM6) & slope_tab$type %in% names(TY6), ]
  S6$arm6 <- factor(ARM6[S6$arm], ARM6); S6$ty <- factor(TY6[S6$type], rev(TY6))
  sB <- ggplot(S6, aes(slope, ty, fill = type)) + geom_vline(xintercept = 0, linetype = 2, linewidth = 0.3) +
    geom_col(width = 0.6) + facet_wrap(~ arm6, nrow = 1) + box + scale_fill_manual(values = COL6, guide = "none") +
    labs(x = "How far predictions follow the dataset's own bias surface, survey outcome held fixed\n(SD of logit prediction per SD of the surface; in the no-bias arms, the surface the dataset would have had)",
         y = NULL) + th
  sC <- if (!exists("dose")) plot_spacer() else ggplot(dose, aes(strength, mean)) + geom_hline(yintercept = 0, linetype = 2, linewidth = 0.3) +
    geom_line(colour = "grey55", linewidth = 0.4) + geom_errorbar(aes(ymin = lo, ymax = hi), width = 0, linewidth = 0.5, colour = COL6[["own"]]) +
    geom_point(size = 1.6, colour = COL6[["own"]]) +
    labs(x = "Strength of the sampling bias (0 = none)",
         y = "Change in survey ROC-AUC,\nper-dataset finetune against\ndefault TabPFN (mean; 95% interval)") + th
  f6 <- sA / sB / (sC + plot_spacer() + plot_layout(widths = c(1, 1.4))) + plot_layout(heights = c(1, 1.1, 1.1)) +
    plot_annotation(tag_levels = "A", tag_prefix = "(", tag_suffix = ")")
  save_fig(f6, "fig_bias_simulation", 18, 19)
}
