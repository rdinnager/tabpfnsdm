## The paper's analyses, tables and numbers, each from the per-species score tables the other projects write.
## Ported from TabPFN-SDM/manuscript/R (the revision's scripts of 2026-11-10/11) and the scratch analyses behind
## the revision's text (calibration summary, hardness, blanketing, recording effort, timing, deep SDMs).
## Figures are in paper_figures.R.

## ---- models -------------------------------------------------------------------------------------------
MODEL_LABELS <- c(default = "TabPFN, default", per_dataset = "TabPFN, finetuned per dataset",
                  all_datasets = "TabPFN, finetuned on all datasets",
                  blk_all_datasets = "TabPFN, finetuned on all datasets (block-CV training)",
                  loo = "TabPFN, finetuned on the other datasets",
                  blk_loo = "TabPFN, finetuned on the other datasets (block-CV training)", rf = "Random Forest", maxnet = "MaxNet",
                  gam = "GAM", mlp = "MLP", unbalanced = "TabPFN, unbalanced", rf_tuned = "Random forest, tuned per dataset",
                  deepsdm = "DeepSDM", masksdm = "MaskSDM")
TABLE1_MODELS <- c("default", "per_dataset", "all_datasets", "blk_all_datasets", "loo", "blk_loo", "rf", "maxnet",
                   "gam", "mlp")
HOLDOUT_MODELS <- c("default", "per_dataset", "all_datasets", "loo", "rf", "maxnet", "gam", "mlp")
CLASSICAL <- c("rf", "maxnet", "gam", "mlp")
REGIME_LABELS <- c(survey = "Survey test, sites not spatially separated", block = "Spatial block cross-validation, 50 km blocks")

## One metric of one regime, as compare_models() wants it.
.slice <- function(scores, regime, metric, models = NULL) {
  d <- scores[scores$regime == regime & scores$metric == metric & is.finite(scores$value), , drop = FALSE]
  if (!is.null(models)) d <- d[d$model %in% models, , drop = FALSE]
  d
}
## Table 1's species and models: survey test and block CV, the complete-species rule per regime and metric.
table1_scores <- function(scores, metrics = c("roc_auc", "pr_auc", "calibration_slope")) {
  d <- scores[scores$regime %in% c("survey", "block") & scores$model %in% TABLE1_MODELS &
                scores$metric %in% metrics, , drop = FALSE]
  ## species decided on ROC-AUC, then every metric of those species (as the per-species file)
  keep <- tabpfnsdm::complete_species(d[d$metric == "roc_auc", ])
  key <- unique(paste(keep$regime, keep$corpus, keep$species))
  d[paste(d$regime, d$corpus, d$species) %in% key, , drop = FALSE]
}
.wide <- function(d) {
  w <- stats::reshape(d[, c("corpus", "species", "model", "value")], idvar = c("corpus", "species"),
                      timevar = "model", direction = "wide")
  names(w) <- sub("^value[.]", "", names(w))
  rownames(w) <- NULL
  w
}

## ---- Table 1 and Figure 2 ------------------------------------------------------------------------------
#' Table 1: species-pooled means and paired differences from default TabPFN per regime x metric (compare_models,
#' method "mixed" with a species random intercept and a conditional bootstrap since 2026-11-27; "pooled" before). Only the survey tests (as-is and block CV); the
#' hold-outs are a separate analysis. 68% intervals of the differences are the figure's bars.
## `method = "mixed"`, `level = 0.95` gives Figure 4's bars: a mixed model with a species random intercept only,
## bootstrapped with the intercepts held at their estimates; its fixed effects equal the pooled means (Russell 2026-11-27).
table1_joint <- function(scores, nsim = 1000L, ncpus = 1L, metrics = c("roc_auc", "pr_auc"),
                         regimes = c("survey", "block"), models = TABLE1_MODELS, optional = "maxnet",
                         method = "pooled", level = 0.95) {
  out <- list()
  for (rg in regimes) for (mt in metrics) {
    g <- .slice(scores, rg, mt, models)[, c("corpus", "species", "model", "value")]
    if (length(unique(g$model)) < 2 || !"default" %in% g$model) next
    cmp <- if (method == "mixed")
      tabpfnsdm::compare_models(g, reference = "default", optional = optional, nsim = nsim, method = "mixed",
                                level = level, ncpus = ncpus, random = "species", use_u = TRUE)
    else tabpfnsdm::compare_models(g, reference = "default", optional = optional, nsim = nsim, method = method,
                                   level = level, ncpus = ncpus)
    r <- as.data.frame(unclass(cmp))
    if (method == "mixed") {
      ## Figure 4's bars (Russell 2026-11-27): a species random intercept only, bootstrapped with the intercepts held
      ## at their estimates. With every species scored by every model, each fixed effect is the model's pooled mean, so
      ## the interval of the fixed effect sits around Table 1's mean. cen_lo / cen_hi are offsets from that estimate.
      r$cen_lo <- ifelse(r$term == "level", r$mean_lo - r$mean, NA_real_)
      r$cen_hi <- ifelse(r$term == "level", r$mean_hi - r$mean, NA_real_)
      ## Table 1 uses this model too (Russell 2026-11-27): 68% intervals of the differences, as the pooled method gives
      B <- attr(cmp, "boot")
      d68 <- \(m, p) if (m == "default" || !m %in% colnames(B)) NA_real_ else
        unname(stats::quantile(B[, m] - B[, "default"], p, na.rm = TRUE))
      r$diff_lo68 <- vapply(seq_len(nrow(r)), \(i) if (r$term[i] == "level") d68(r$model[i], 0.16) else NA_real_, 0)
      r$diff_hi68 <- vapply(seq_len(nrow(r)), \(i) if (r$term[i] == "level") d68(r$model[i], 0.84) else NA_real_, 0)
    }
    r$regime <- rg; r$metric <- mt; r$reference <- "default"
    out[[length(out) + 1L]] <- r
  }
  do.call(rbind, out)
}

#' Table S21: the means of per-dataset means beside Table 1's pooled means (same species, same models).
table_s21 <- function(scores, metrics = c("roc_auc", "pr_auc"), regimes = c("survey", "block")) {
  out <- list()
  for (rg in regimes) for (mt in metrics) {
    g <- .slice(scores, rg, mt, TABLE1_MODELS)
    if (!"default" %in% g$model) next
    g <- tabpfnsdm::complete_species(g)
    out[[length(out) + 1L]] <- cbind(regime = rg, metric = mt, tabpfnsdm::dataset_means(g, "default"))
  }
  do.call(rbind, out)
}

#' Table 1 as Markdown: the paper's layout, one block per test.
table1_markdown <- function(t1, ranks = NULL) {
  t1 <- t1[t1$term == "level", ]
  rk <- \(rg, mt, m) { if (is.null(ranks)) return(rep("", length(m)))
    r <- ranks[ranks$regime == rg & ranks$metric == mt, ]; v <- r$mean_rank[match(m, r$model)]
    ifelse(is.na(v), "—", sprintf("%.2f", v)) }
  fmt <- \(e, l, h) ifelse(is.na(l), sprintf("%.3f", e), sprintf("%.3f [%.3f, %.3f]", e, l, h))
  ## No contrasts with default TabPFN (Russell 2026-11-27: a single reference model is arbitrary); the means and their
  ## intervals only. The differences stay in table1.csv for the text.
  md <- character(0)
  for (rg in intersect(c("survey", "block"), t1$regime)) {
    a <- t1[t1$regime == rg & t1$metric == "roc_auc", ]
    b <- t1[t1$regime == rg & t1$metric == "pr_auc", ]
    a <- a[order(match(a$model, TABLE1_MODELS)), ]
    if (!is.null(ranks)) {  # rows by mean rank on ROC-AUC, best first (Russell 2026-11-27)
      r <- ranks[ranks$regime == rg & ranks$metric == "roc_auc", ]
      a <- a[order(r$mean_rank[match(a$model, r$model)]), ]
    }
    b <- b[match(a$model, b$model), ]
    lab <- ifelse(a$n_species < a$n_species[1], sprintf("%s (%d species, %d datasets)", MODEL_LABELS[a$model],
                                                        a$n_species, a$n_corpora), MODEL_LABELS[a$model])
    md <- c(md, sprintf("**%s** (%d datasets, %d species)", REGIME_LABELS[[rg]], a$n_corpora[1], a$n_species[1]), "",
            "| Model | ROC-AUC | PR-AUC | Mean rank, ROC-AUC | Mean rank, PR-AUC |",
            "| --- | --- | --- | --- | --- |",
            sprintf("| %s | %s | %s | %s | %s |", lab, fmt(a$mean, a$mean_lo, a$mean_hi), fmt(b$mean, b$mean_lo, b$mean_hi),
                    rk(rg, "roc_auc", a$model), rk(rg, "pr_auc", a$model)), "")
  }
  md
}

## ---- the per-species table (Table S) ------------------------------------------------------------------
species_table <- function(scores, measures) {
  d <- table1_scores(scores)
  d$col <- paste0(d$model, "__", d$metric)
  w <- stats::reshape(d[, c("regime", "corpus", "species", "col", "value")], idvar = c("regime", "corpus", "species"),
                      timevar = "col", direction = "wide")
  names(w) <- sub("^value[.]", "", names(w))
  m <- measures[, intersect(c("corpus", "species", "n_pres", "occ10", "extent_km2"), names(measures))]
  w <- merge(w, m, by = c("corpus", "species"), all.x = TRUE)
  w[order(w$regime, w$corpus, w$species), ]
}

## ---- hold-out versus survey (R1.7) -------------------------------------------------------------------------
holdout_analysis <- function(scores, nsim = 1000L, ncpus = 1L) {
  gaps <- list(); means <- list(); fig <- list()
  for (h in c("random", "spatial")) for (mt in c("roc_auc", "pr_auc")) {
    ho <- .slice(scores, paste0("holdout_", h), mt, HOLDOUT_MODELS)
    sv <- .slice(scores, "survey", mt, HOLDOUT_MODELS)
    if (!nrow(ho) || !all(c("default", "rf") %in% ho$model)) next
    r <- tabpfnsdm::holdout_vs_survey(ho, sv, nsim = nsim, ncpus = ncpus)
    gaps[[length(gaps) + 1L]] <- cbind(holdout = h, metric = mt, r$gaps)
    means[[length(means) + 1L]] <- cbind(holdout = h, metric = mt, r$means)
    ## Figure 5's bars: species-intercept mixed model, conditional bootstrap, 95% (Russell 2026-11-27)
    rf <- tabpfnsdm::holdout_vs_survey(ho, sv, nsim = nsim, ncpus = ncpus, method = "mixed", random = "species",
                                       use_u = TRUE)
    fig[[length(fig) + 1L]] <- cbind(holdout = h, metric = mt, rf$means)
  }
  list(gaps = do.call(rbind, gaps), means = do.call(rbind, means), fig_means = do.call(rbind, fig))
}

## ---- block-CV cost (M6) --------------------------------------------------------------------------------------
block_cost_analysis <- function(scores, nsim = 1000L, ncpus = 1L) {
  d <- tabpfnsdm::complete_species(scores[scores$regime %in% c("survey", "block") & scores$model %in% TABLE1_MODELS &
                                            scores$metric %in% c("roc_auc", "pr_auc"), ])
  out <- lapply(c("roc_auc", "pr_auc"), function(mt) {
    g <- d[d$metric == mt, ]
    if (length(unique(g$regime)) < 2) return(NULL)
    cbind(metric = mt, tabpfnsdm::block_cost(g, nsim = nsim, ncpus = ncpus))
  })
  do.call(rbind, out)
}

## ---- sample size and range extent (M4, R2.3) ------------------------------------------------------------------
m4_analysis <- function(scores, measures, nsim = 1000L, ncpus = 1L, at = c(30, 300, 3000)) {
  d <- table1_scores(scores, c("roc_auc", "pr_auc"))
  d <- merge(d, measures[, c("corpus", "species", "n_pres", "occ10", "extent_km2")], by = c("corpus", "species"))
  d <- d[is.finite(d$n_pres) & d$n_pres > 0, ]
  slopes <- list(); at_rows <- list(); vs_rf <- list(); ext <- list(); curves <- list(); curves_rf <- list()
  for (rg in intersect(c("survey", "block"), unique(d$regime))) for (mt in c("roc_auc", "pr_auc")) {
    g <- d[d$regime == rg & d$metric == mt, ]
    if (!all(c("default", "rf") %in% g$model)) next
    ## (1) presences only, reference default TabPFN
    f1 <- tabpfnsdm::compare_models(g, reference = "default", optional = "maxnet", slopes = "n_pres", nsim = nsim,
                                    ncpus = ncpus)
    tag <- \(x) cbind(regime = rg, metric = mt, x)
    slopes[[length(slopes) + 1L]] <- tag(tabpfnsdm::slope_contrasts(f1, "default"))
    vs_rf[[length(vs_rf) + 1L]] <- tag(tabpfnsdm::slope_contrasts(f1, "rf"))
    at_rows[[length(at_rows) + 1L]] <- tag(tabpfnsdm::covariate_curve(f1, at, relative_to = "default"))
    grid <- 10^seq(stats::quantile(log10(g$n_pres), 0.02), stats::quantile(log10(g$n_pres), 0.98), length.out = 60)
    curves[[length(curves) + 1L]] <- tag(tabpfnsdm::covariate_curve(f1, grid))
    curves_rf[[length(curves_rf) + 1L]] <- tag(tabpfnsdm::covariate_curve(f1, grid, relative_to = "rf"))
    ## (2) presences (or occupied 10 km cells) and extent together, reference random forest
    for (spec in c("n_pres", "occ10")) {
      gg <- g[is.finite(g[[spec]]) & g[[spec]] > 0 & is.finite(g$extent_km2), ]
      f2 <- tabpfnsdm::compare_models(gg, reference = "rf", optional = "maxnet", slopes = c(spec, "extent_km2"),
                                      nsim = nsim, ncpus = ncpus)
      ext[[length(ext) + 1L]] <- tag(cbind(spec = spec, tabpfnsdm::slope_contrasts(f2, "rf")))
    }
  }
  b <- \(x) { y <- do.call(rbind, x); rownames(y) <- NULL; y }
  list(slopes = b(slopes), slopes_vs_rf = b(vs_rf), diff_at = b(at_rows), extent = b(ext),
       curves = b(curves), curves_vs_rf = b(curves_rf))
}

## ---- calibration (R1.5) -------------------------------------------------------------------------------------------
calibration_analysis <- function(scores) {
  d <- table1_scores(scores, c("roc_auc", "calibration_slope"))
  tabpfnsdm::calibration_summary(d[d$metric == "calibration_slope", ])
}

## ---- where finetuning helps (R2.6) and blanketing (R2.3) --------------------------------------------------------
hardness_analysis <- function(scores) {
  d <- table1_scores(scores, "roc_auc")
  out <- lapply(intersect(c("survey", "block"), unique(d$regime)), function(rg) {
    w <- .wide(d[d$regime == rg, ])
    if (!all(c("per_dataset", "default", "rf") %in% names(w))) return(NULL)
    h <- tabpfnsdm::hardness_correlations(w)
    list(cor = cbind(regime = rg, h), by_dataset = cbind(regime = rg, attr(h, "by_dataset")))
  })
  out <- Filter(Negate(is.null), out)
  list(cor = do.call(rbind, lapply(out, `[[`, "cor")), by_dataset = do.call(rbind, lapply(out, `[[`, "by_dataset")))
}

blanketing_analysis <- function(scores, measures) {
  d <- table1_scores(scores, "roc_auc")
  out <- lapply(intersect(c("survey", "block"), unique(d$regime)), function(rg) {
    w <- .wide(d[d$regime == rg, ])
    if (!all(c("per_dataset", "default") %in% names(w))) return(NULL)
    w$gain <- w$per_dataset - w$default
    x <- merge(w[, c("corpus", "species", "gain", "default")], measures, by = c("corpus", "species"))
    x <- x[is.finite(x$near10) & is.finite(x$fill) & is.finite(x$survey_prev) & x$n_pres > 0, ]
    if (length(unique(x$corpus)) < 2) return(NULL)
    b <- tabpfnsdm::blanketing_check(x)
    list(within = cbind(regime = rg, b$within), between = cbind(regime = rg, b$between),
         by_dataset = cbind(regime = rg, b$by_dataset))
  })
  out <- Filter(Negate(is.null), out)
  lapply(c(within = "within", between = "between", by_dataset = "by_dataset"),
         \(k) do.call(rbind, lapply(out, `[[`, k)))
}

## ---- recording effort and reliability (per-site predictions) --------------------------------------------------
effort_analysis <- function(sites, effort, scores) {
  if (is.null(sites) || is.null(effort)) return(NULL)
  sp <- unique(table1_scores(scores, "roc_auc")[, c("corpus", "species", "regime")])
  sp <- sp[sp$regime == "survey", c("corpus", "species")]
  x <- merge(sites, effort, by = c("corpus", "species", "site"))
  x <- x[paste(x$corpus, x$species) %in% paste(sp$corpus, sp$species), ]
  sl <- tabpfnsdm::effort_slopes(x)
  list(slopes = sl, comparison = tabpfnsdm::effort_comparison(sl, "default"))
}

#' Reliability diagrams (Supplement): the same species and the same sites for every model; per species the
#' intercept is refitted, sites pooled per model into 12 equal-count bins, 68% Jeffreys intervals.
reliability_analysis <- function(sites, scores, models = c("default", "per_dataset", "all_datasets", "rf")) {
  if (is.null(sites)) return(NULL)
  sp <- unique(table1_scores(scores, "roc_auc")[, c("corpus", "species", "regime")])
  sp <- sp[sp$regime == "survey", ]
  s <- sites[sites$model %in% models & paste(sites$corpus, sites$species) %in% paste(sp$corpus, sp$species), ]
  ms <- intersect(models, unique(s$model))
  k <- paste(s$corpus, s$species, s$site)
  n <- tapply(s$model, k, \(m) length(unique(m)))
  s <- s[k %in% names(n)[n == length(ms)], ]
  out <- lapply(ms, function(m) {
    x <- s[s$model == m, ]
    cbind(model = m, tabpfnsdm::reliability_bins(x$y, x$p, group = paste(x$corpus, x$species), n_bins = 12L, level = 0.68))
  })
  r <- do.call(rbind, out)
  attr(r, "n_species") <- length(unique(paste(s$corpus, s$species)))
  r
}

## ---- R1.4 tuned random forest, M5 unbalanced TabPFN, deep SDMs --------------------------------------------------
rf_tuned_analysis <- function(scores, nsim = 1000L, ncpus = 1L) {
  M <- c("default", "per_dataset", "rf", "rf_tuned")
  if (!all(M %in% scores$model)) return(NULL)
  con <- list(rf_tuned_vs_rf = c("rf_tuned", "rf"), rf_tuned_vs_default = c("rf_tuned", "default"),
              per_dataset_vs_rf_tuned = c("per_dataset", "rf_tuned"), per_dataset_vs_default = c("per_dataset", "default"))
  res <- lapply(c("roc_auc", "pr_auc"), function(mt) {
    g <- .slice(scores, "survey", mt, M)
    r <- as.data.frame(unclass(tabpfnsdm::compare_models(g, contrasts = con, nsim = nsim, ncpus = ncpus)))
    w <- .wide(tabpfnsdm::complete_species(g, optional = NULL))
    r$share_a_better <- NA_real_
    for (nm in names(con)) r$share_a_better[r$contrast == nm & !is.na(r$contrast)] <-
      mean(w[[con[[nm]][1]]] > w[[con[[nm]][2]]])
    cbind(metric = mt, r[!is.na(r$contrast) & r$contrast %in% names(con), ])
  })
  g <- tabpfnsdm::complete_species(.slice(scores, "survey", "roc_auc", M), optional = NULL)
  w <- .wide(g)
  by_corpus <- do.call(rbind, lapply(split(w, w$corpus), \(x) data.frame(
    corpus = x$corpus[1], n = nrow(x), tuned_minus_rf = mean(x$rf_tuned - x$rf),
    per_dataset_minus_tuned = mean(x$per_dataset - x$rf_tuned))))
  cal <- .slice(scores, "survey", "calibration_slope", M)
  cal <- cal[paste(cal$corpus, cal$species) %in% paste(g$corpus, g$species), ]
  list(contrasts = do.call(rbind, res), by_corpus = by_corpus, calibration = tabpfnsdm::calibration_summary(cal))
}

unbalanced_analysis <- function(scores, nsim = 1000L, ncpus = 1L) {
  if (!"unbalanced" %in% scores$model) return(NULL)
  t1 <- table1_scores(scores)
  key <- unique(paste(t1$regime, t1$corpus, t1$species))
  d <- scores[scores$model %in% c("default", "unbalanced") & paste(scores$regime, scores$corpus, scores$species) %in% key, ]
  res <- list()
  for (rg in c("survey", "block")) for (mt in c("roc_auc", "pr_auc")) {
    g <- .slice(d, rg, mt)
    if (length(unique(g$model)) < 2) next
    r <- as.data.frame(unclass(tabpfnsdm::compare_models(g, nsim = nsim, ncpus = ncpus)))
    w <- .wide(tabpfnsdm::complete_species(g, optional = NULL))
    r <- r[r$model == "unbalanced", ]
    r$share_unbalanced_better <- mean(w$unbalanced > w$default)
    res[[length(res) + 1L]] <- cbind(regime = rg, metric = mt, r)
  }
  cal <- d[d$metric == "calibration_slope" & is.finite(d$value), ]
  list(contrasts = do.call(rbind, res), calibration = tabpfnsdm::calibration_summary(cal))
}

deep_analysis <- function(scores) {
  deep <- intersect(c("deepsdm", "masksdm"), scores$model)
  if (!length(deep)) return(NULL)
  out <- list()
  for (rg in c("survey", "block")) for (mt in c("roc_auc", "pr_auc", "calibration_slope")) for (m in deep) for (b in c("default", "rf")) {
    g <- .slice(scores, rg, mt, c(m, b))
    if (mt == "calibration_slope") g$value <- abs(g$value - 1)
    if (length(unique(g$model)) < 2) next
    out[[length(out) + 1L]] <- cbind(regime = rg, metric = if (mt == "calibration_slope") "calib_dev" else mt,
                                     tabpfnsdm::paired_summary(g, m, b, lower_better = mt == "calibration_slope"))
  }
  do.call(rbind, out)
}

## ---- SAGE, reptiles, simulations: those projects compute their own comparisons (sage_comparisons(),
## reptile_summary(), sim_did()); the paper reads their summary files into the numbers table.
#' Numbers from another project's summary table: character columns are the key, numeric columns the values.
numbers_generic <- function(x, prefix, source) {
  if (is.null(x) || !nrow(x)) return(NULL)
  ch <- names(x)[!vapply(x, is.numeric, TRUE)]
  if (!length(ch) || anyDuplicated(x[, ch, drop = FALSE])) { x$row <- as.character(seq_len(nrow(x))); ch <- c(ch, "row") }
  as_numbers(x, prefix, ch, names(x)[vapply(x, is.numeric, TRUE)], source)
}

timing_analysis <- function(scores) {
  d <- scores[scores$regime == "survey" & scores$metric == "roc_auc" & is.finite(scores$secs), ]
  if (!nrow(d)) return(NULL)
  tabpfnsdm::timing_summary(d)
}

## ---- numbers: every number the text quotes, one row each ---------------------------------------------------------
#' One numbers row per value column of each row of `x`: id = prefix.key1.key2.column.
as_numbers <- function(x, prefix, keys, values, source, describe = NULL) {
  if (is.null(x) || !nrow(x)) return(NULL)
  x <- as.data.frame(x)
  values <- intersect(values, names(x))
  rows <- lapply(seq_len(nrow(x)), function(i) {
    k <- paste(vapply(keys, \(c) as.character(x[[c]][i]), ""), collapse = ".")
    data.frame(id = paste(prefix, k, values, sep = "."), value = vapply(values, \(c) as.numeric(x[[c]][i]), 0),
               description = if (is.null(describe)) paste(prefix, k) else describe(x[i, ]), source = source)
  })
  out <- do.call(rbind, rows)
  rownames(out) <- NULL
  out
}

numbers_table1 <- function(t1) {
  t1 <- t1[t1$term == "level" & !is.na(t1$model), ]
  as_numbers(t1, "table1", c("regime", "metric", "model"),
             c("mean", "mean_lo", "mean_hi", "diff", "diff_lo", "diff_hi", "diff_lo68", "diff_hi68", "diff_p",
               "n_species", "n_corpora", "corpora_above_reference"), "table1",
             \(r) sprintf("%s, %s test, %s; difference from %s", r$model, r$regime, r$metric, r$reference))
}

write_numbers <- function(parts, path) {
  x <- do.call(rbind, Filter(Negate(is.null), parts))
  if (anyDuplicated(x$id)) stop("duplicate number ids: ", paste(unique(x$id[duplicated(x$id)]), collapse = ", "))
  write_csv_atomic(x, path)
}

## ---- Rank-based tests (as Valavi et al. 2022, Ecol. Monogr.) ------------------------------------------------------
## Friedman's aligned-rank test over the complete species of one regime and metric (each species a block), then
## pairwise post-hoc z tests on mean aligned ranks (García et al. 2010), p-values Holm-adjusted (Valavi et al. used
## Shaffer's refinement of Holm; Holm is never less conservative). Also each model's mean rank across species
## (1 = best; ties averaged), Valavi et al.'s Figure 7. Russell 2026-11-26.
#' @return list(omnibus, pairs, ranks), one row per regime x metric (x pair / x model).
rank_tests <- function(scores, models = TABLE1_MODELS, metrics = c("roc_auc", "pr_auc"), regimes = c("survey", "block")) {
  om <- list(); pr <- list(); rk <- list()
  for (rg in regimes) for (mt in metrics) {
    g <- .slice(scores, rg, mt, models)[, c("corpus", "species", "model", "value")]
    if (length(unique(g$model)) < 3) next
    g <- tabpfnsdm::complete_species(g)
    g$cs <- paste(g$corpus, g$species, sep = "\r")
    w <- stats::reshape(g[, c("cs", "model", "value")], idvar = "cs", timevar = "model", direction = "wide")
    names(w) <- sub("^value[.]", "", names(w))
    ms <- intersect(models, names(w)); X <- as.matrix(w[, ms, drop = FALSE])
    X <- X[stats::complete.cases(X), , drop = FALSE]
    n <- nrow(X); k <- ncol(X)
    A <- X - rowMeans(X)                                   # aligned observations
    R <- matrix(rank(-A), n, k, dimnames = dimnames(X))     # rank 1 = largest aligned value (best)
    Rj <- colSums(R); Ri <- rowSums(R); kn <- k * n
    T <- (k - 1) * (sum(Rj^2) - (k * n^2 / 4) * (kn + 1)^2) /
      ((kn * (kn + 1) * (2 * kn + 1) / 6) - sum(Ri^2) / k)
    om[[length(om) + 1]] <- data.frame(regime = rg, metric = mt, n_species = n, n_models = k, statistic = T,
                                       df = k - 1, p = stats::pchisq(T, k - 1, lower.tail = FALSE))
    mr <- Rj / n; se <- sqrt(k * (n + 1) / 6)
    pp <- utils::combn(ms, 2, simplify = FALSE)
    z <- vapply(pp, \(p) (mr[[p[2]]] - mr[[p[1]]]) / se, 0)   # positive: first model ranks better
    pv <- 2 * stats::pnorm(-abs(z))
    pr[[length(pr) + 1]] <- data.frame(regime = rg, metric = mt, a = vapply(pp, `[`, "", 1), b = vapply(pp, `[`, "", 2),
                                       mean_aligned_rank_a = mr[vapply(pp, `[`, "", 1)],
                                       mean_aligned_rank_b = mr[vapply(pp, `[`, "", 2)],
                                       z = z, p = pv, p_holm = stats::p.adjust(pv, "holm"), row.names = NULL)
    sr <- t(apply(-X, 1, rank))                             # per-species ranks, 1 = best
    rk[[length(rk) + 1]] <- data.frame(regime = rg, metric = mt, model = ms, n_species = n,
                                       mean_rank = colMeans(sr), share_top1 = colMeans(sr <= 1),
                                       share_top3 = colMeans(sr <= 3), row.names = NULL)
  }
  list(omnibus = do.call(rbind, om), pairs = do.call(rbind, pr), ranks = do.call(rbind, rk))
}

DEEP_FIG_MODELS <- c("default", "per_dataset", "all_datasets", "blk_all_datasets", "loo", "blk_loo", "rf", "maxnet",
                     "gam", "mlp", "deepsdm", "masksdm")
