## The paper's analyses beyond Table 1, each a function of per-species score tables.
## Ported from TabPFN-SDM/manuscript/R (holdout_vs_survey.R, m6_block_cost.R, m4_*.R, m5_unbalanced.R,
## r14_rf_tuned.R) and claude_notes_and_utils (calibration summary, hardness, deep-SDM pairing).

#' Species scored by every model, per regime and metric
#'
#' Table 1's rule: within each regime and metric, keep the species that every model scored,
#' except the models in `optional`, whose rows are kept where they exist (the paper exempts
#' MaxNet, which was not run on the largest corpora).
#'
#' @param scores Long per-species scores with columns `corpus`, `species`, `model`, `value`,
#'   and optionally `regime` and `metric`.
#' @param optional Models that do not decide which species are kept.
#' @return `scores` restricted to the complete species, with non-finite values dropped first.
#' @export
#' @examples
#' d <- data.frame(regime = "survey", metric = "roc_auc", corpus = "a",
#'                 species = c("s1", "s1", "s2"), model = c("default", "rf", "default"),
#'                 value = c(0.8, 0.7, 0.9))
#' complete_species(d)
complete_species <- function(scores, optional = "maxnet") {
  d <- as.data.frame(scores)
  d <- d[is.finite(d$value), , drop = FALSE]
  grp <- interaction(d$regime %||% "all", d$metric %||% "all", drop = TRUE)
  keep <- unlist(lapply(split(seq_len(nrow(d)), grp), function(i) {
    g <- d[i, , drop = FALSE]
    core <- setdiff(unique(g$model), optional)
    gc <- g[g$model %in% core, , drop = FALSE]
    key <- paste(gc$corpus, gc$species, sep = "\r")
    n <- tapply(gc$model, key, \(m) length(unique(m)))
    full <- names(n)[n == length(core)]
    i[paste(g$corpus, g$species, sep = "\r") %in% full]
  }), use.names = FALSE)
  d <- d[sort(keep), , drop = FALSE]
  rownames(d) <- NULL
  d
}

## Parametric bootstrap of the fixed effects, the paper's way (bootMer, use.u = FALSE, seed first).
.boot_fixef <- function(fit, nsim, seed, ncpus, use_u = FALSE) {
  bt <- .boot_mer(fit, nsim, seed, ncpus, use_u = use_u)
  B <- bt$t
  colnames(B) <- names(lme4::fixef(fit))
  B
}
.q <- function(v, p) unname(stats::quantile(v, p, na.rm = TRUE))

## bootMer() with its refits spread over `ncpus` workers. Forked workers on Unix inherit the loaded packages;
## on Windows a socket cluster is started with lme4 loaded and this session's library paths. (parallel = "snow"
## without a cluster left lme4 unloaded on the workers: "object 'mkGlmerDevfun' not found", 2026-11-18.)
## bootMer simulates every bootstrap response in the main process first, so the result does not depend on the backend.
.boot_mer <- function(fit, nsim, seed, ncpus, use_u = FALSE) {
  f <- \(m) lme4::fixef(m)
  if (ncpus <= 1) return(.with_seed(seed, lme4::bootMer(fit, f, nsim = nsim, type = "parametric", use.u = use_u)))
  if (.Platform$OS.type == "unix")
    return(.with_seed(seed, lme4::bootMer(fit, f, nsim = nsim, type = "parametric", use.u = use_u,
                                          parallel = "multicore", ncpus = ncpus)))
  cl <- parallel::makePSOCKcluster(ncpus)
  on.exit(parallel::stopCluster(cl), add = TRUE)
  parallel::clusterCall(cl, function(p) { .libPaths(p); loadNamespace("lme4"); NULL }, .libPaths())
  .with_seed(seed, lme4::bootMer(fit, f, nsim = nsim, type = "parametric", use.u = use_u,
                                 parallel = "snow", ncpus = ncpus, cl = cl))
}
.pboot <- function(v) 2 * min(mean(v <= 0), mean(v >= 0))
.lmer <- function(form, d) {
  ctrl <- lme4::lmerControl(optimizer = "bobyqa", calc.derivs = FALSE)
  ## data and control go into the call itself: bootMer refits from the stored call, after this frame is gone
  eval(bquote(lme4::lmer(.(form), data = .(d), REML = TRUE, control = .(ctrl))))
}

#' Presence-background hold-out against the survey test
#'
#' The paper's hold-out-versus-survey comparison (R1.7). For one metric, the per-species
#' scores of every model on a presence-background hold-out and on the survey enter one joint
#' model,
#'
#' `value ~ 0 + model:test + (1 | corpus:test) + (1 | corpus:species:test) + (1 | corpus:model:test)`,
#'
#' on the species that every model except those in `optional` scored on both tests. From its
#' parametric bootstrap come each model's mean on each test, its gap (hold-out minus survey),
#' the gap's difference from `baseline`'s, and the difference in differences against
#' `reference`: (model minus reference on the survey) minus (model minus reference on the
#' hold-out), positive when a model gains on the survey what it loses on the hold-out.
#'
#' The figure's within-dataset intervals (`lo68w`, `hi68w`) centre each model's draws on the
#' mean of all models in the same draw and test, so variation every model shares (dataset and
#' species effects) drops out.
#'
#' @param holdout,survey Per-species scores (columns `corpus`, `species`, `model`, `value`)
#'   for one metric on the hold-out and on the survey test.
#' @param reference Model the difference in differences is taken against.
#' @param baseline Model whose gap every other gap is compared with.
#' @param optional Models exempt from the complete-species rule.
#' @param nsim,seed,ncpus Bootstrap draws, seed and cores (cores for `"mixed"` only).
#' @param method `"pooled"` (the paper's headline: means over species pooled across datasets,
#'   intervals from resampling species) or `"mixed"` (the joint mixed model above, parametric
#'   bootstrap).
#' @param random,use_u As in [compare_models()]: `random = "species"` keeps only a random intercept
#'   per species and test, `value ~ 0 + model:test + (1 | corpus:species:test)`, whose fixed effects
#'   equal the species-pooled means; `use_u = TRUE` holds that intercept at its estimates in the
#'   bootstrap (the paper's Figure 5, Russell 2026-11-27).
#' @return A list: `gaps` (one row per model) and `means` (one row per model and test), and
#'   the bootstrap draws as `boot`.
#' @export
holdout_vs_survey <- function(holdout, survey, reference = "default", baseline = "rf", optional = "maxnet",
                              nsim = 1000L, seed = 32639L, ncpus = 1L, method = c("pooled", "mixed"),
                              random = c("corpus", "species"), use_u = FALSE) {
  method <- match.arg(method)
  random <- match.arg(random)
  if (method == "mixed") .need("lme4", "hold-out comparison")
  cols <- c("corpus", "species", "model", "value")
  d <- rbind(cbind(as.data.frame(holdout)[, cols], test = "holdout"),
             cbind(as.data.frame(survey)[, cols], test = "survey"))
  d <- d[is.finite(d$value), , drop = FALSE]
  d <- d[!duplicated(d[, c("corpus", "species", "model", "test")]), , drop = FALSE]
  core <- setdiff(unique(d$model), optional)
  dc <- d[d$model %in% core, , drop = FALSE]
  key <- paste(dc$corpus, dc$species, sep = "\r")
  n <- tapply(paste(dc$model, dc$test), key, \(x) length(unique(x)))
  full <- names(n)[n == 2 * length(core)]
  d <- d[paste(d$corpus, d$species, sep = "\r") %in% full, , drop = FALSE]
  if (!nrow(d)) stop("No species is scored by every model on both tests.", call. = FALSE)
  ms <- c(intersect(c(reference, baseline), unique(d$model)), setdiff(unique(d$model), c(reference, baseline)))
  for (m in c(reference, baseline)) if (!m %in% ms) stop("Model \"", m, "\" is not in the scores.", call. = FALSE)
  if (method == "pooled") return(.holdout_pooled(d, ms, reference, baseline, nsim, seed))
  d$model <- factor(d$model, levels = ms)
  d$test <- factor(d$test, levels = c("holdout", "survey"))
  d$ct <- interaction(d$corpus, d$test, drop = TRUE)
  d$cst <- interaction(d$corpus, d$species, d$test, drop = TRUE)
  d$cmt <- interaction(d$corpus, d$model, d$test, drop = TRUE)
  fit <- if (random == "species") .lmer(value ~ 0 + model:test + (1 | cst), d) else
    .lmer(value ~ 0 + model:test + (1 | ct) + (1 | cst) + (1 | cmt), d)
  fe <- lme4::fixef(fit)
  B <- .boot_fixef(fit, nsim, seed, ncpus, use_u = use_u)
  nm <- \(m, t) paste0("model", m, ":test", t)
  means <- do.call(rbind, lapply(ms, \(m) do.call(rbind, lapply(c("holdout", "survey"), \(t) {
    v <- B[, nm(m, t)]
    cols <- vapply(ms, \(k) nm(k, t), "")
    w <- (v - rowMeans(B[, cols, drop = FALSE])) - (fe[[nm(m, t)]] - mean(fe[cols]))
    data.frame(model = m, test = t, est = fe[[nm(m, t)]], lo68 = .q(v, 0.16), hi68 = .q(v, 0.84),
               lo95 = .q(v, 0.025), hi95 = .q(v, 0.975),
               lo68w = fe[[nm(m, t)]] + .q(w, 0.16), hi68w = fe[[nm(m, t)]] + .q(w, 0.84))
  }))))
  gapB <- \(m) B[, nm(m, "holdout")] - B[, nm(m, "survey")]
  gapF <- \(m) fe[[nm(m, "holdout")]] - fe[[nm(m, "survey")]]
  gaps <- do.call(rbind, lapply(ms, function(m) {
    gv <- gapB(m); dv <- gv - gapB(baseline)
    hd <- B[, nm(m, "holdout")] - B[, nm(reference, "holdout")]
    sd_ <- B[, nm(m, "survey")] - B[, nm(reference, "survey")]
    dd <- sd_ - hd
    data.frame(model = m, n_species = length(unique(d$cst[d$model == m])) / 2,
               gap = gapF(m), gap_lo68 = .q(gv, 0.16), gap_hi68 = .q(gv, 0.84),
               gap_lo95 = .q(gv, 0.025), gap_hi95 = .q(gv, 0.975),
               gap_vs_baseline = gapF(m) - gapF(baseline),
               vs_baseline_lo68 = .q(dv, 0.16), vs_baseline_hi68 = .q(dv, 0.84),
               vs_baseline_lo95 = .q(dv, 0.025), vs_baseline_hi95 = .q(dv, 0.975),
               vs_baseline_p = if (m == baseline) NA_real_ else .pboot(dv),
               holdout_vs_reference = fe[[nm(m, "holdout")]] - fe[[nm(reference, "holdout")]],
               holdout_vs_reference_lo95 = .q(hd, 0.025), holdout_vs_reference_hi95 = .q(hd, 0.975),
               survey_vs_reference = fe[[nm(m, "survey")]] - fe[[nm(reference, "survey")]],
               survey_vs_reference_lo95 = .q(sd_, 0.025), survey_vs_reference_hi95 = .q(sd_, 0.975),
               did = (fe[[nm(m, "survey")]] - fe[[nm(reference, "survey")]]) -
                 (fe[[nm(m, "holdout")]] - fe[[nm(reference, "holdout")]]),
               did_lo95 = .q(dd, 0.025), did_hi95 = .q(dd, 0.975),
               did_p = if (m == reference) NA_real_ else .pboot(dd))
  }))
  rownames(gaps) <- rownames(means) <- NULL
  list(gaps = gaps, means = means, boot = B)
}

#' The cost of spatial block cross-validation, per model
#'
#' The paper's M6 analysis: one joint model over both tests for one metric,
#'
#' `value ~ 0 + model:regime + (1 | corpus) + (1 | corpus:regime) + (1 | corpus:species)
#'  + (1 | corpus:species:regime) + (1 | corpus:model) + (1 | corpus:model:regime)`,
#'
#' on the species scored under both tests by the models present in both. Each model's drop
#' (block minus survey) and its difference from `baseline`'s drop come from the parametric
#' bootstrap.
#'
#' @param scores Per-species scores for one metric with a `regime` column holding `"survey"` and
#'   `"block"`, already restricted to Table 1's complete species within each regime (see
#'   [complete_species()]).
#' @param baseline Model every drop is compared with.
#' @param optional Models that do not decide which species are scored under both tests.
#' @inheritParams holdout_vs_survey
#' @return A data frame, one row per model, with the bootstrap draws as attribute `boot`.
#' @export
block_cost <- function(scores, baseline = "rf", optional = "maxnet", nsim = 1000L, seed = 32639L, ncpus = 1L,
                       method = c("pooled", "mixed")) {
  method <- match.arg(method)
  if (method == "mixed") .need("lme4", "block-CV cost")
  d <- as.data.frame(scores)[, c("regime", "corpus", "species", "model", "value")]
  d <- d[is.finite(d$value) & d$regime %in% c("survey", "block"), , drop = FALSE]
  both_models <- names(which(tapply(d$regime, d$model, \(r) length(unique(r))) == 2))
  ds <- d[!d$model %in% optional, , drop = FALSE]
  sp <- tapply(ds$regime, paste(ds$corpus, ds$species, sep = "\r"), \(r) length(unique(r)))
  both_sp <- names(sp)[sp == 2]
  d <- d[d$model %in% both_models & paste(d$corpus, d$species, sep = "\r") %in% both_sp, , drop = FALSE]
  if (!baseline %in% d$model) stop("Model \"", baseline, "\" is not scored under both tests.", call. = FALSE)
  ms <- c(baseline, setdiff(unique(d$model), baseline))
  if (method == "pooled") return(.block_cost_pooled(d, ms, baseline, nsim, seed))
  d$model <- factor(d$model, levels = ms)
  d$regime <- factor(d$regime, levels = c("survey", "block"))
  d$corpus <- factor(d$corpus)
  d$cr <- interaction(d$corpus, d$regime, drop = TRUE)
  d$cs <- interaction(d$corpus, d$species, drop = TRUE)
  d$csr <- interaction(d$cs, d$regime, drop = TRUE)
  d$cm <- interaction(d$corpus, d$model, drop = TRUE)
  d$cmr <- interaction(d$cm, d$regime, drop = TRUE)
  fit <- .lmer(value ~ 0 + model:regime + (1 | corpus) + (1 | cr) + (1 | cs) + (1 | csr) + (1 | cm) + (1 | cmr), d)
  fe <- lme4::fixef(fit)
  B <- .boot_fixef(fit, nsim, seed, ncpus)
  k <- \(m, r) paste0("model", m, ":regime", r)
  dropB <- \(m) B[, k(m, "block")] - B[, k(m, "survey")]
  dropF <- \(m) fe[[k(m, "block")]] - fe[[k(m, "survey")]]
  out <- do.call(rbind, lapply(ms, function(m) {
    v <- dropB(m); w <- v - dropB(baseline); isb <- m == baseline
    data.frame(model = m, n_species = length(unique(d$cs[d$model == m])),
               survey = fe[[k(m, "survey")]], block = fe[[k(m, "block")]],
               drop = dropF(m), drop_lo68 = .q(v, 0.16), drop_hi68 = .q(v, 0.84),
               drop_lo95 = .q(v, 0.025), drop_hi95 = .q(v, 0.975),
               drop_vs_baseline = if (isb) NA_real_ else dropF(m) - dropF(baseline),
               vs_baseline_lo68 = if (isb) NA_real_ else .q(w, 0.16),
               vs_baseline_hi68 = if (isb) NA_real_ else .q(w, 0.84),
               vs_baseline_lo95 = if (isb) NA_real_ else .q(w, 0.025),
               vs_baseline_hi95 = if (isb) NA_real_ else .q(w, 0.975),
               vs_baseline_p = if (isb) NA_real_ else .pboot(w))
  }))
  rownames(out) <- NULL
  attr(out, "boot") <- B
  out
}

#' Model estimates along a species covariate, from a joint model with slopes
#'
#' For a [compare_models()] fit with `slopes`, each model's predicted score (or its difference
#' from `relative_to`) at given covariate values, for an average dataset (random effects at
#' zero), from the bootstrap draws: the fixed-effect estimate, the draws' median and their 68%
#' and 95% percentile intervals. The paper's M4 figure draws these curves, and its table quotes
#' the difference from default TabPFN at 30, 300 and 3,000 presences.
#'
#' @param comparison A [compare_models()] result fitted with `slopes`.
#' @param values Covariate values on the original scale (e.g. presence counts).
#' @param term Which covariate (one of the `slopes` the model was fitted with).
#' @param relative_to Optional model to subtract, giving differences.
#' @return A data frame with `model`, `value`, `est`, `median`, `lo68`, `hi68`, `lo95`, `hi95`.
#' @export
covariate_curve <- function(comparison, values, term = NULL, relative_to = NULL) {
  centre <- attr(comparison, "centre")
  if (!length(centre)) stop("`comparison` was fitted without slopes.", call. = FALSE)
  term <- term %||% names(centre)[1]
  k <- match(term, names(centre))
  if (is.na(k)) stop("No slope on \"", term, "\" in `comparison`.", call. = FALSE)
  B <- attr(comparison, "boot")
  fit <- attr(comparison, "fit")
  fe <- lme4::fixef(fit)
  names(fe) <- sub("^model", "", names(fe))
  sv <- paste0("x", k)
  ms <- unique(as.character(comparison$model[comparison$term == "level"]))
  ms <- ms[!is.na(ms)]
  if (!is.null(relative_to) && !relative_to %in% ms) stop("Model \"", relative_to, "\" is not in `comparison`.", call. = FALSE)
  log10s <- isTRUE(attr(comparison, "log10_slopes") %||% TRUE)
  xs <- (if (log10s) log10(values) else values) - centre[[term]]
  out <- lapply(ms, function(m) do.call(rbind, lapply(seq_along(xs), function(i) {
    x <- xs[i]
    draw <- B[, m] + x * B[, paste0(m, ":", sv)]
    est <- fe[[m]] + x * fe[[paste0(m, ":", sv)]]
    if (!is.null(relative_to)) {
      draw <- draw - (B[, relative_to] + x * B[, paste0(relative_to, ":", sv)])
      est <- est - (fe[[relative_to]] + x * fe[[paste0(relative_to, ":", sv)]])
    }
    data.frame(model = m, value = values[i], est = est, median = stats::median(draw),
               lo68 = .q(draw, 0.16), hi68 = .q(draw, 0.84), lo95 = .q(draw, 0.025), hi95 = .q(draw, 0.975))
  })))
  out <- do.call(rbind, out)
  if (!is.null(relative_to)) out <- out[out$model != relative_to, , drop = FALSE]
  rownames(out) <- NULL
  out
}

#' Slopes of a joint model, against a chosen reference model
#'
#' Re-expresses the slope rows of a [compare_models()] fit against any model, from the same
#' bootstrap draws (no refit): each model's slope minus the reference's, with 68% and 95%
#' intervals and the bootstrap p-value. The paper fitted its presence-count model with default
#' TabPFN as reference and also reports the slopes against random forest.
#'
#' @inheritParams covariate_curve
#' @param reference Model to compare slopes with.
#' @return A data frame with `term`, `model`, `slope`, `slope_diff`, and the intervals.
#' @export
slope_contrasts <- function(comparison, reference = attr(comparison, "reference")) {
  centre <- attr(comparison, "centre")
  if (!length(centre)) stop("`comparison` was fitted without slopes.", call. = FALSE)
  B <- attr(comparison, "boot")
  fe <- lme4::fixef(attr(comparison, "fit"))
  names(fe) <- sub("^model", "", names(fe))
  ms <- unique(as.character(comparison$model[comparison$term == "level"]))
  if (!reference %in% ms) stop("Model \"", reference, "\" is not in `comparison`.", call. = FALSE)
  out <- lapply(seq_along(centre), function(k) {
    s <- \(m) paste0(m, ":x", k)
    do.call(rbind, lapply(ms, function(m) {
      v <- B[, s(m)] - B[, s(reference)]; isr <- m == reference
      data.frame(term = names(centre)[k], model = m, slope = fe[[s(m)]],
                 slope_lo68 = .q(B[, s(m)], 0.16), slope_hi68 = .q(B[, s(m)], 0.84),
                 slope_diff = fe[[s(m)]] - fe[[s(reference)]],
                 lo68 = if (isr) NA_real_ else .q(v, 0.16), hi68 = if (isr) NA_real_ else .q(v, 0.84),
                 lo95 = if (isr) NA_real_ else .q(v, 0.025), hi95 = if (isr) NA_real_ else .q(v, 0.975),
                 p = if (isr) NA_real_ else .pboot(v), reference = reference)
    }))
  })
  out <- do.call(rbind, out)
  rownames(out) <- NULL
  out
}

#' Calibration slopes summarised by model
#'
#' The paper's calibration summary (R1.5): per model (and regime, if present), the number of
#' species, the median calibration slope, the median distance from 1 (`|slope - 1|`) with its
#' quartiles, and the share of slopes below 1 (predictions too extreme). Medians, because the
#' slope is heavy-tailed: near-separation gives extreme values.
#'
#' @param scores Per-species calibration slopes: columns `model`, `value`, and optionally
#'   `regime` (any other columns are ignored).
#' @return A data frame sorted by regime and median `|slope - 1|`.
#' @export
#' @examples
#' calibration_summary(data.frame(model = rep(c("a", "b"), each = 4),
#'                                value = c(0.8, 1.1, 0.9, 1.3, 0.4, 2.2, 0.6, 1.9)))
calibration_summary <- function(scores) {
  d <- as.data.frame(scores)
  d <- d[is.finite(d$value), , drop = FALSE]
  d$regime <- d$regime %||% "all"
  g <- split(d$value, list(d$regime, d$model), drop = TRUE, sep = "\r")
  out <- do.call(rbind, lapply(names(g), function(k) {
    v <- g[[k]]; a <- abs(v - 1); p <- strsplit(k, "\r", fixed = TRUE)[[1]]
    data.frame(regime = p[1], model = p[2], n = length(v), median_slope = stats::median(v),
               median_abs_dev = stats::median(a), abs_dev_q25 = .q(a, 0.25), abs_dev_q75 = .q(a, 0.75),
               share_below_1 = mean(v < 1))
  }))
  out <- out[order(out$regime, out$median_abs_dev), , drop = FALSE]
  rownames(out) <- NULL
  out
}

#' Paired comparison of two models on the same species
#'
#' Per-species differences `a - b` on the species both models scored: mean, median, share of
#' species where `a` is better (lower is better for `lower_better` metrics, e.g. `|slope - 1|`),
#' share tied, and a two-sided paired Wilcoxon signed-rank test. Used for the deep-SDM, SAGE and
#' leave-one-dataset-out comparisons.
#'
#' @param scores Per-species scores with `species`, `model`, `value` and any key columns in `by`.
#' @param a,b The two models.
#' @param by Columns that, with `species`, identify a species (e.g. `corpus`).
#' @param group Optional columns to summarise within (e.g. `corpus`, or a record-count bin).
#' @param lower_better Whether a lower value is better.
#' @return A data frame, one row per group.
#' @export
#' @examples
#' d <- data.frame(species = rep(1:20, 2), model = rep(c("a", "b"), each = 20),
#'                 value = c(runif(20, 0.7, 0.9), runif(20, 0.6, 0.8)))
#' paired_summary(d, "a", "b", by = NULL)
paired_summary <- function(scores, a, b, by = "corpus", group = NULL, lower_better = FALSE) {
  d <- as.data.frame(scores)
  id <- c(by, "species")
  A <- d[d$model == a & is.finite(d$value), c(id, group[!group %in% id], "value"), drop = FALSE]
  Bm <- d[d$model == b & is.finite(d$value), c(id, "value"), drop = FALSE]
  A <- A[!duplicated(A[, id, drop = FALSE]), , drop = FALSE]
  Bm <- Bm[!duplicated(Bm[, id, drop = FALSE]), , drop = FALSE]
  J <- merge(A, Bm, by = id, suffixes = c("_a", "_b"))
  J$diff <- J$value_a - J$value_b
  grp <- if (length(group)) interaction(J[, group, drop = FALSE], drop = TRUE, sep = "\r") else factor(rep("all", nrow(J)))
  out <- do.call(rbind, lapply(split(seq_len(nrow(J)), grp), function(i) {
    x <- J$diff[i]
    r <- data.frame(a = a, b = b, n_species = length(x), mean_a = mean(J$value_a[i]), mean_b = mean(J$value_b[i]),
                    mean_diff = mean(x), median_diff = stats::median(x),
                    share_a_better = if (lower_better) mean(x < 0) else mean(x > 0), share_tied = mean(x == 0),
                    wilcox_p = if (length(x) >= 6 && any(x != 0))
                      suppressWarnings(stats::wilcox.test(x)$p.value) else NA_real_)
    if (length(group)) r <- cbind(J[i[1], group, drop = FALSE], r)
    r
  }))
  rownames(out) <- NULL
  out
}

#' Where finetuning helps: rank correlations with how hard a species is
#'
#' The paper's "where finetuning helps" analysis (R2.6). A species' hardness is the mean
#' score of independent classical models (`hard_models`; by default random forest, MaxNet and
#' GAM); the gain of finetuning is `finetuned - default`. Within each dataset, every quantity is
#' turned into its rank divided by the number of species, and the pooled Spearman correlations
#' are:
#'
#' * `gain_vs_hardness`: hardness against the gain over default TabPFN;
#' * `gain_vs_baseline_hardness`: hardness without the baseline model (MaxNet and GAM) against
#'   the finetune's gain over the baseline (random forest);
#' * `default_vs_baseline_hardness`: the same hardness against default TabPFN's margin over the
#'   baseline (the control: no pattern expected);
#' * `between_datasets`: the dataset means of hardness against those of the gain.
#'
#' @param wide One row per species: columns `corpus`, `species` and one column per model.
#' @param finetuned,default,baseline Model columns.
#' @param hard_models Models whose mean score measures hardness.
#' @return A data frame of correlations (`rho`, `p`, `n`) and, as attribute `by_dataset`, the
#'   per-dataset means.
#' @export
hardness_correlations <- function(wide, finetuned = "per_dataset", default = "default", baseline = "rf",
                                  hard_models = c("rf", "maxnet", "gam")) {
  w <- as.data.frame(wide)
  hm <- intersect(hard_models, names(w))
  hn <- setdiff(hm, baseline)
  w$hard <- rowMeans(w[, hm, drop = FALSE], na.rm = TRUE)
  w$hard_nonbase <- if (length(hn)) rowMeans(w[, hn, drop = FALSE], na.rm = TRUE) else NA_real_
  w$gain <- w[[finetuned]] - w[[default]]
  w$gain_base <- w[[finetuned]] - w[[baseline]]
  w$def_base <- w[[default]] - w[[baseline]]
  w <- w[is.finite(w$gain) & is.finite(w$hard), , drop = FALSE]
  rk <- \(v, g) stats::ave(v, g, FUN = \(z) rank(z) / length(z))
  for (v in c("hard", "hard_nonbase", "gain", "gain_base", "def_base")) w[[paste0("r_", v)]] <- rk(w[[v]], w$corpus)
  ct <- function(x, y, what) {
    ok <- is.finite(x) & is.finite(y)
    if (sum(ok) < 4) return(data.frame(test = what, rho = NA_real_, p = NA_real_, n = sum(ok)))
    t <- suppressWarnings(stats::cor.test(x[ok], y[ok], method = "spearman", exact = FALSE))
    data.frame(test = what, rho = unname(t$estimate), p = t$p.value, n = sum(ok))
  }
  pc <- do.call(rbind, lapply(split(w, w$corpus), \(g) data.frame(
    corpus = g$corpus[1], n = nrow(g), hard = mean(g$hard), gain = mean(g$gain), gain_base = mean(g$gain_base))))
  out <- rbind(ct(w$r_hard, w$r_gain, "gain_vs_hardness"),
               ct(w$r_hard_nonbase, w$r_gain_base, "gain_vs_baseline_hardness"),
               ct(w$r_hard_nonbase, w$r_def_base, "default_vs_baseline_hardness"),
               ct(pc$hard, pc$gain, "between_datasets"))
  out$n_datasets <- c(rep(length(unique(w$corpus)), 3), nrow(pc))
  rownames(pc) <- NULL
  attr(out, "by_dataset") <- pc
  out
}

#' Timing of fits by model
#'
#' Median and 90th percentile of the seconds to fit a species and predict its survey sites,
#' with the median numbers of training rows and survey sites, per model.
#'
#' @param scores Per-species rows with `model`, `secs`, `n_train`, `n_sites` (one row per
#'   species and model; extra metric rows are dropped by `distinct` keys).
#' @return A data frame, one row per model.
#' @export
timing_summary <- function(scores) {
  d <- as.data.frame(scores)
  key <- intersect(c("corpus", "species", "regime", "model"), names(d))
  d <- d[!duplicated(d[, key]) & is.finite(d$secs), , drop = FALSE]
  out <- do.call(rbind, lapply(split(d, d$model), \(g) data.frame(
    model = g$model[1], n = nrow(g), median_secs = stats::median(g$secs), q90_secs = .q(g$secs, 0.9),
    median_train_rows = stats::median(g$n_train), median_sites = stats::median(g$n_sites))))
  rownames(out) <- NULL
  out[order(out$median_secs), , drop = FALSE]
}
