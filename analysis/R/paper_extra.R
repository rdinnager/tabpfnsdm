## Paper results that the v16 rerun computed outside the pipeline (summary scripts and figure scripts in the private
## repo: scripts/v16_summaries/{cross,ft2,ft4,prauc}.R, hpc/jobs/v16/ft-*.R, manuscript/R/figS20_cross_dataset_transfer.R,
## manuscript/R/fig_benchmark_map.R), ported 2026-11-28 so the `paper_extra` project computes them from the corpus
## and elith projects' outputs. Each function names the result it gives (by name, not by Supplement section number:
## the Supplement is being renumbered).

.mean_ci <- function(x, B = 2000L, seed = 32639L) {
  x <- x[is.finite(x)]
  if (length(x) < 2) return(c(mean = mean(x), lo = NA, hi = NA))
  set.seed(seed)
  b <- replicate(B, mean(sample(x, replace = TRUE)))
  c(mean = mean(x), lo = unname(stats::quantile(b, 0.025)), hi = unname(stats::quantile(b, 0.975)))
}

#' Paired difference of `model` from default TabPFN, per species, for one metric and regime.
paired_gain <- function(scores, model, metric = "roc_auc", regime = "survey", base = "default") {
  s <- scores[scores$metric == metric & scores$regime == regime, ]
  a <- s[s$model == model, c("corpus", "species", "value")]
  b <- s[s$model == base, c("corpus", "species", "value")]
  m <- merge(a, b, by = c("corpus", "species"), suffixes = c("", "_base"))
  m$gain <- m$value - m$value_base
  m[is.finite(m$gain), ]
}

#' "Transfer between datasets" (Supplement Figure and Table of the cross matrix; main text: "every one of the 17
#' per-dataset finetunes was below default TabPFN on average, by 0.034 ROC-AUC overall"): the mean paired change
#' from default TabPFN of each dataset's per-dataset finetune on each dataset's test species. `cross` holds the
#' off-diagonal scores (models per_dataset_<source>, corpus project cross_scores.csv); the diagonal is the dataset's
#' own per-dataset finetune (model per_dataset in `scores`).
cross_matrix <- function(scores, cross, metrics = c("roc_auc", "pr_auc"), regimes = c("survey", "block")) {
  if (is.null(cross) || !nrow(cross)) return(NULL)
  cross$source <- sub("^per_dataset_", "", cross$model)
  own <- scores[scores$model == "per_dataset", ]; own$source <- own$corpus
  x <- rbind(cross[, c("corpus", "species", "regime", "metric", "value", "source")],
             own[, c("corpus", "species", "regime", "metric", "value", "source")])
  d <- scores[scores$model == "default", c("corpus", "species", "regime", "metric", "value")]
  m <- merge(x, d, by = c("corpus", "species", "regime", "metric"), suffixes = c("", "_default"))
  m <- m[m$metric %in% metrics & m$regime %in% regimes & is.finite(m$value - m$value_default), ]
  m$gain <- m$value - m$value_default
  out <- stats::aggregate(gain ~ corpus + source + regime + metric, m, mean)
  out$n <- stats::aggregate(gain ~ corpus + source + regime + metric, m, length)$gain
  out$own <- out$corpus == out$source
  out[order(out$regime, out$metric, out$corpus, out$source), ]
}

#' The per-source summary of the cross matrix (Table "mean paired ROC-AUC difference of each per-dataset finetune
#' over the test species of the other datasets") and the overall off-diagonal mean, from species-level gains.
cross_summary <- function(scores, cross, metric = "roc_auc") {
  if (is.null(cross) || !nrow(cross)) return(NULL)
  cols <- c("corpus", "species", "regime", "model", "metric", "value")
  x <- rbind(cross[, cols], scores[scores$model == "default", cols])
  srcs <- sort(unique(sub("^per_dataset_", "", cross$model)))
  do.call(rbind, lapply(intersect(c("survey", "block"), unique(cross$regime)), function(rg) {
    ps <- lapply(srcs, function(src) { p <- paired_gain(x, paste0("per_dataset_", src), metric, rg); p[p$corpus != src, ] })
    names(ps) <- srcs
    g <- do.call(rbind, lapply(srcs, \(src) if (nrow(ps[[src]])) data.frame(regime = rg, source = src, t(.mean_ci(ps[[src]]$gain)),
                                                                          n_species = nrow(ps[[src]]), share_up = mean(ps[[src]]$gain > 0))))
    all <- do.call(rbind, ps)
    rbind(g, data.frame(regime = rg, source = "all (off-diagonal, species-pooled)", t(.mean_ci(all$gain)),
                        n_species = nrow(all), share_up = mean(all$gain > 0)))
  }))
}

#' "Finetuning gain and the number of finetuning species" (its Table; main text: "Spearman rho = 0.53, p = 0.027"):
#' each dataset's mean paired gain of the per-dataset finetune over default TabPFN on its test species, against the
#' number of species the dataset supplied for finetuning.
gain_vs_finetuning_species <- function(scores, split, metric = "roc_auc", regime = "survey") {
  p <- paired_gain(scores, "per_dataset", metric, regime)
  if (!nrow(p) || is.null(split)) return(NULL)
  g <- stats::aggregate(gain ~ corpus, p, mean)
  g$n_test <- stats::aggregate(gain ~ corpus, p, length)$gain
  nf <- table(split$corpus[split$role == "finetune"])
  g$n_finetune <- as.integer(nf[g$corpus])
  g <- g[order(g$n_finetune), ]
  ct <- if (nrow(g) >= 3) suppressWarnings(stats::cor.test(g$gain, g$n_finetune, method = "spearman", exact = FALSE)) else NULL
  attr(g, "test") <- data.frame(regime = regime, metric = metric, n_datasets = nrow(g),
                                rho = if (is.null(ct)) NA else unname(ct$estimate), p = if (is.null(ct)) NA else ct$p.value)
  g
}

#' Leave-one-out finetunes on the finetuning species of the dataset each never saw (main text: "it gained the same
#' 0.009 ROC-AUC on the 3,747 finetuning species of the datasets withheld from it"): paired change from default
#' TabPFN per regime, pooled over species and per dataset. `loo_all` is the corpus project's loo_all_scores.csv;
#' `scores_all` must hold default TabPFN on those species (the unrestricted scores).
loo_all_summary <- function(loo_all, scores_all, metrics = c("roc_auc", "pr_auc")) {
  if (is.null(loo_all) || !nrow(loo_all)) return(NULL)
  x <- rbind(loo_all[, c("corpus", "species", "regime", "model", "metric", "value")],
             scores_all[scores_all$model == "default", c("corpus", "species", "regime", "model", "metric", "value")])
  do.call(rbind, lapply(intersect(c("survey", "block", "holdout_random", "holdout_spatial"), unique(loo_all$regime)), \(rg)
    do.call(rbind, lapply(metrics, function(mt) {
      p <- paired_gain(x, "loo", mt, rg)
      if (!nrow(p)) return(NULL)
      dm <- tapply(p$gain, p$corpus, mean)
      data.frame(regime = rg, metric = mt, t(.mean_ci(p$gain)), n_species = nrow(p), share_up = mean(p$gain > 0),
                 n_datasets = length(dm), datasets_up = sum(dm > 0))
    }))))
}

#' The hold-out finetunes (Section 3.4; "finetuned ... on presence-background hold-outs, the per-dataset finetune
#' gained 0.009 ROC-AUC on the spatial hold-out and lost 0.022 on the surveys"): paired change from default TabPFN
#' of each ho_* model, by regime, on the test species.
holdout_finetune_summary <- function(scores, metrics = c("roc_auc", "pr_auc")) {
  ms <- intersect(c("ho_per_dataset", "ho_all_datasets", "ho_loo"), unique(scores$model))
  if (!length(ms)) return(NULL)
  do.call(rbind, lapply(ms, \(m) do.call(rbind, lapply(c("survey", "block", "holdout_random", "holdout_spatial"), \(rg)
    do.call(rbind, lapply(metrics, function(mt) {
      p <- paired_gain(scores, m, mt, rg)
      if (!nrow(p)) return(NULL)
      data.frame(model = m, regime = rg, metric = mt, t(.mean_ci(p$gain)), n_species = nrow(p), share_up = mean(p$gain > 0))
    }))))))
}

#' Random Forest tuned per species on its own spatial hold-out ("the tuned forest was no better than the standard
#' one"): paired change of rf_tuned_species (and the per-dataset tuned rf_tuned) from the standard forest.
rf_tuning_summary <- function(scores, metrics = c("roc_auc", "pr_auc")) {
  ms <- intersect(c("rf_tuned_species", "rf_tuned"), unique(scores$model))
  if (!length(ms)) return(NULL)
  do.call(rbind, lapply(ms, \(m) do.call(rbind, lapply(c("survey", "block"), \(rg) do.call(rbind, lapply(metrics, function(mt) {
    p <- paired_gain(scores, m, mt, rg, base = "rf")
    if (!nrow(p)) return(NULL)
    data.frame(model = m, against = "rf", regime = rg, metric = mt, t(.mean_ci(p$gain)), n_species = nrow(p),
               share_up = mean(p$gain > 0))
  }))))))
}

#' The Elith et al. dataset by region (its Table: "ROC-AUC of default TabPFN on the survey test and the mean paired
#' change from it for each finetune, over the test species of each region"). Region from the species name prefix.
elith_regions <- function(scores, metric = "roc_auc", regime = "survey") {
  s <- scores[scores$corpus == "disdat", ]
  if (!nrow(s)) return(NULL)
  s$region <- toupper(sub("[0-9]+$", "", s$species))
  do.call(rbind, lapply(sort(unique(s$region)), function(r) {
    x <- s[s$region == r, ]
    d <- x[x$model == "default" & x$metric == metric & x$regime == regime, ]
    rows <- lapply(intersect(c("per_dataset", "all_datasets", "loo"), unique(x$model)), function(m) {
      p <- paired_gain(x, m, metric, regime)
      data.frame(region = r, model = m, t(.mean_ci(p$gain)), n_species = nrow(p))
    })
    cbind(default_mean = mean(d$value, na.rm = TRUE), do.call(rbind, rows))
  }))
}

#' Per-dataset counts for the benchmark table (species, test species, survey sites, presence cells, background rows),
#' from the chunk files and the species split. Site selection design and licences are hand-entered in the
#' Supplement from the sources' documentation and are not computed here.
dataset_counts <- function(chunk_files, split) {
  d <- do.call(rbind, lapply(chunk_files, function(f) {
    sp <- readRDS(f)
    do.call(rbind, lapply(names(sp), function(s) {
      x <- sp[[s]]; y <- as.character(x$train$occ) %in% c("1", "yes")
      site <- if (!is.null(x$test_xy)) paste(round(tabpfnsdm:::.lonlat(x$test_xy)[, 1], 5), round(tabpfnsdm:::.lonlat(x$test_xy)[, 2], 5)) else NA
      data.frame(corpus = x$source %||% NA, species = s, n_pres = sum(y), n_bg = sum(!y), sites = I(list(unique(site))))
    }))
  }))
  out <- do.call(rbind, lapply(split(d, d$corpus), function(x)
    data.frame(corpus = x$corpus[1], species = nrow(x), survey_sites = length(unique(unlist(x$sites))),
               median_presences = stats::median(x$n_pres), median_background = stats::median(x$n_bg))))
  if (!is.null(split)) {
    tt <- table(split$corpus[split$role %in% c("validation", "test")])
    out$test_species <- as.integer(tt[out$corpus])
  }
  rownames(out) <- NULL
  out
}

#' Supplement figure of the cross matrix (ported from figS20_cross_dataset_transfer.R): rows scored datasets, columns
#' finetune sources, both in the order of a hierarchical clustering of the survey-test matrix; own finetune outlined.
fig_cross_matrix <- function(cm, metric = "roc_auc", lim = 0.15) {
  d <- cm[cm$metric == metric, ]
  lab <- function(x) ifelse(x == "disdat", "Elith et al.", ifelse(x == "sage", "SAGE", x))
  m <- stats::xtabs(gain ~ corpus + source, d[d$regime == "survey", ])
  ro <- if (nrow(m) > 2) rownames(m)[stats::hclust(stats::dist(m), "average")$order] else rownames(m)
  co <- c(ro, setdiff(colnames(m), ro))
  d$source_l <- factor(lab(d$source), levels = lab(co))
  d$target_l <- factor(lab(d$corpus), levels = rev(lab(ro)))
  strip <- c(survey = "Survey test", block = "Spatial block survey test")
  panel <- function(r) {
    x <- d[d$regime == r, ]; x$strip <- strip[[r]]
    ggplot2::ggplot(x, ggplot2::aes(source_l, target_l, fill = pmax(pmin(gain, lim), -lim))) +
      ggplot2::geom_tile(colour = "white", linewidth = 0.3) +
      ggplot2::geom_tile(data = x[x$own, ], fill = NA, colour = "black", linewidth = 0.7) +
      ggplot2::scale_fill_gradient2(low = "#b2182b", mid = "#f7f7f7", high = "#2166ac", midpoint = 0, limits = c(-lim, lim),
                                    name = "Change in ROC-AUC\nvs default TabPFN\n(mean over test species)") +
      ggplot2::labs(x = "Dataset the per-dataset finetune was trained on", y = "Dataset whose test species were scored") +
      ggplot2::facet_wrap(~ strip) + ggplot2::coord_equal() + ggplot2::theme_minimal(base_size = 8) +
      ggplot2::theme(axis.text.x = ggplot2::element_text(angle = 45, hjust = 1, size = 7), axis.text.y = ggplot2::element_text(size = 7),
                     strip.text = ggplot2::element_text(size = 8, face = "bold"), panel.grid = ggplot2::element_blank())
  }
  ps <- lapply(intersect(c("survey", "block"), unique(d$regime)), panel)
  patchwork::wrap_plots(ps, ncol = 1, guides = "collect") +
    patchwork::plot_annotation(tag_levels = "A", tag_prefix = "(", tag_suffix = ")") &
    ggplot2::theme(plot.tag = ggplot2::element_text(size = 10, face = "bold"))
}

#' Main-text Figure 2 and the Supplement's per-dataset maps (ported from fig_benchmark_map.R): presence-only training
#' records per cell and survey sites, from the chunk files of the corpus and elith projects; optionally SAGE's
#' sPlotOpen plots (`sage_plots`: a data frame lon, lat, from SAGE's eval_location.h5). Returns list(global, by_dataset).
fig_benchmark_maps <- function(chunk_files, sage_plots = NULL) {
  pts <- lapply(chunk_files, function(f) {
    sp <- readRDS(f)
    lapply(sp, function(x) {
      if (is.null(x$train_xy) || is.null(x$test_xy)) return(NULL)
      tr <- tabpfnsdm:::.lonlat(x$train_xy); te <- tabpfnsdm:::.lonlat(x$test_xy)
      y <- as.character(x$train$occ) %in% c("1", "yes")
      lab <- if (identical(x$source, "disdat")) paste0("Elith et al., ", toupper(sub("[0-9]+$", "", x$species %||% ""))) else x$source
      list(pres = data.frame(lon = tr[y, 1], lat = tr[y, 2], label = lab), sites = data.frame(lon = te[, 1], lat = te[, 2], label = lab))
    })
  })
  pts <- unlist(pts, recursive = FALSE); pts <- pts[!vapply(pts, is.null, TRUE)]
  pres <- do.call(rbind, lapply(pts, `[[`, "pres")); sites <- unique(do.call(rbind, lapply(pts, `[[`, "sites")))
  world <- if (requireNamespace("rnaturalearth", quietly = TRUE)) rnaturalearth::ne_countries(scale = 110, returnclass = "sf") else NULL
  dens <- stats::aggregate(n ~ lon + lat, transform(data.frame(lon = floor(pres$lon) + 0.5, lat = floor(pres$lat) + 0.5), n = 1), sum)
  base <- list(if (!is.null(world)) ggplot2::geom_sf(data = world, fill = "grey96", colour = "grey75", linewidth = 0.15, inherit.aes = FALSE),
               ggplot2::coord_sf(ylim = c(-56, 80), expand = FALSE), ggplot2::theme_void(base_size = 9),
               ggplot2::theme(legend.position = "bottom", plot.tag = ggplot2::element_text(face = "bold")))
  pA <- ggplot2::ggplot() + base + ggplot2::geom_tile(data = dens, ggplot2::aes(lon, lat, fill = n), width = 1, height = 1) +
    ggplot2::scale_fill_gradient(low = "#dbe6f2", high = "#08306b", trans = "log10",
                                 name = "Presence-only records per 1° cell\n(training presences, all species)") +
    ggplot2::geom_point(data = sites, ggplot2::aes(lon, lat), colour = "#d7301f", size = 0.15, alpha = 0.5) +
    ggplot2::labs(tag = "A")
  glob <- if (is.null(sage_plots)) pA else pA / (ggplot2::ggplot() + base +
    ggplot2::geom_point(data = sage_plots, ggplot2::aes(lon, lat), colour = "#238443", size = 0.1, alpha = 0.4) + ggplot2::labs(tag = "B"))
  dens2 <- stats::aggregate(n ~ label + lon + lat, transform(data.frame(label = pres$label, lon = floor(pres$lon * 10) / 10 + 0.05,
                                                                       lat = floor(pres$lat * 10) / 10 + 0.05), n = 1), sum)
  panel <- function(d) {
    s <- sites[sites$label == d, ]; p <- dens2[dens2$label == d, ]
    cx <- mean(range(s$lon)); cy <- mean(range(s$lat)); k <- 1 / cos(cy * pi / 180)
    h <- max(3, 0.65 * diff(range(s$lat)), 0.65 * diff(range(s$lon)) / k)
    xl <- cx + c(-1, 1) * h * k; yl <- cy + c(-1, 1) * h
    ggplot2::ggplot() + (if (!is.null(world)) ggplot2::geom_sf(data = world, fill = "grey96", colour = "grey70", linewidth = 0.15)) +
      ggplot2::geom_tile(data = p, ggplot2::aes(lon, lat, fill = n), width = 0.1, height = 0.1) +
      ggplot2::geom_point(data = s, ggplot2::aes(lon, lat), colour = "#d7301f", size = 0.12, alpha = 0.6) +
      ggplot2::scale_fill_gradient(low = "#dbe6f2", high = "#08306b", trans = "log10", limits = range(dens2$n),
                                   name = "Presence-only records\nper 0.1° cell") +
      ggplot2::coord_sf(xlim = xl, ylim = yl, expand = FALSE) +
      ggplot2::annotate("label", x = -Inf, y = Inf, hjust = 0, vjust = 1, label = d, size = 2.3, label.size = 0, fill = "white") +
      ggplot2::theme_void(base_size = 8)
  }
  list(global = glob, by_dataset = patchwork::wrap_plots(lapply(sort(unique(sites$label)), panel), ncol = 4, guides = "collect") &
         ggplot2::theme(legend.position = "bottom"))
}
