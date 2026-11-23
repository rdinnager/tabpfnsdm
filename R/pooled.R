## Species-pooled statistics with a species bootstrap: the paper's headline summaries (Russell, 2026-11-17 and
## 2026-11-23: means over species pooled across datasets, intervals from resampling species). The joint mixed models
## in compare.R and paper_stats.R remain available as `method = "mixed"`.   2026-11-23 tabpfn-rev-orch

## Means over species of each column of `X` (one row per species; NA where a species has no value), and the same
## means over `nsim` resamples of the species with replacement. Each resample is a multinomial count vector, so the
## bootstrap means are weighted column means. Returns list(est = named vector, B = nsim x ncol matrix).
.species_boot <- function(X, nsim, seed) {
  X <- as.matrix(X)
  ok <- !is.na(X)
  X0 <- X
  X0[!ok] <- 0
  est <- colSums(X0) / colSums(ok)
  n <- nrow(X)
  W <- .with_seed(seed, t(stats::rmultinom(nsim, n, rep(1, n))))
  B <- (W %*% X0) / (W %*% (ok + 0))
  colnames(B) <- colnames(X)
  list(est = est, B = B)
}

## Per-species columns from long scores: one row per corpus and species, one column per `key` value.
.species_wide <- function(d, key) {
  d$cs <- paste(d$corpus, d$species, sep = "\r")
  d$k <- key
  w <- stats::reshape(d[, c("cs", "corpus", "k", "value")], idvar = c("cs", "corpus"), timevar = "k",
                      direction = "wide")
  names(w) <- sub("^value[.]", "", names(w))
  rownames(w) <- NULL
  w
}

## holdout_vs_survey(method = "pooled"): `d` holds the complete species, `ms` the models (reference and baseline first).
.holdout_pooled <- function(d, ms, reference, baseline, nsim, seed) {
  d$model <- as.character(d$model)
  w <- .species_wide(d, paste0(d$model, "|", d$test))
  nm <- \(m, t) paste0(m, "|", t)
  col <- \(k) if (k %in% names(w)) w[[k]] else rep(NA_real_, nrow(w))
  means_k <- unlist(lapply(ms, \(m) c(nm(m, "holdout"), nm(m, "survey"))))
  gap <- \(m) col(nm(m, "holdout")) - col(nm(m, "survey"))
  ## each model's means over the species it scored on both tests, so gap = hold-out mean - survey mean
  both <- \(k) { m <- sub("[|].*$", "", k); v <- col(k); v[is.na(gap(m))] <- NA; v }
  hd <- \(m) col(nm(m, "holdout")) - col(nm(reference, "holdout"))
  sd_ <- \(m) col(nm(m, "survey")) - col(nm(reference, "survey"))
  X <- cbind(sapply(means_k, both),
             sapply(ms, gap),
             sapply(ms, \(m) gap(m) - gap(baseline)),
             sapply(ms, hd), sapply(ms, sd_),
             sapply(ms, \(m) sd_(m) - hd(m)))
  blocks <- c("gap", "gapvb", "hd", "sd", "did")
  colnames(X) <- c(means_k, unlist(lapply(blocks, \(b) paste0(b, ":", ms))))
  bt <- .species_boot(X, nsim, seed)
  est <- bt$est
  B <- bt$B
  means <- do.call(rbind, lapply(ms, \(m) do.call(rbind, lapply(c("holdout", "survey"), \(t) {
    v <- B[, nm(m, t)]
    cols <- vapply(ms, \(k) nm(k, t), "")
    ## within-dataset bars: each draw centred on the mean of all models in that draw and test
    wv <- (v - rowMeans(B[, cols, drop = FALSE])) - (est[[nm(m, t)]] - mean(est[cols]))
    data.frame(model = m, test = t, est = est[[nm(m, t)]], lo68 = .q(v, 0.16), hi68 = .q(v, 0.84),
               lo95 = .q(v, 0.025), hi95 = .q(v, 0.975),
               lo68w = est[[nm(m, t)]] + .q(wv, 0.16), hi68w = est[[nm(m, t)]] + .q(wv, 0.84))
  }))))
  gaps <- do.call(rbind, lapply(ms, function(m) {
    k <- \(b) paste0(b, ":", m)
    gv <- B[, k("gap")]; dv <- B[, k("gapvb")]; hv <- B[, k("hd")]; sv <- B[, k("sd")]; dd <- B[, k("did")]
    data.frame(model = m, n_species = sum(!is.na(col(nm(m, "holdout"))) & !is.na(col(nm(m, "survey")))),
               gap = est[[k("gap")]], gap_lo68 = .q(gv, 0.16), gap_hi68 = .q(gv, 0.84),
               gap_lo95 = .q(gv, 0.025), gap_hi95 = .q(gv, 0.975),
               gap_vs_baseline = est[[k("gapvb")]],
               vs_baseline_lo68 = .q(dv, 0.16), vs_baseline_hi68 = .q(dv, 0.84),
               vs_baseline_lo95 = .q(dv, 0.025), vs_baseline_hi95 = .q(dv, 0.975),
               vs_baseline_p = if (m == baseline) NA_real_ else .pboot(dv),
               holdout_vs_reference = est[[k("hd")]],
               holdout_vs_reference_lo95 = .q(hv, 0.025), holdout_vs_reference_hi95 = .q(hv, 0.975),
               survey_vs_reference = est[[k("sd")]],
               survey_vs_reference_lo95 = .q(sv, 0.025), survey_vs_reference_hi95 = .q(sv, 0.975),
               did = est[[k("did")]], did_lo95 = .q(dd, 0.025), did_hi95 = .q(dd, 0.975),
               did_p = if (m == reference) NA_real_ else .pboot(dd))
  }))
  rownames(gaps) <- rownames(means) <- NULL
  list(gaps = gaps, means = means, boot = B[, means_k, drop = FALSE], method = "pooled")
}

## block_cost(method = "pooled"): `d` holds the species scored under both tests, `ms` the models (baseline first).
.block_cost_pooled <- function(d, ms, baseline, nsim, seed) {
  d$model <- as.character(d$model)
  w <- .species_wide(d, paste0(d$model, "|", d$regime))
  col <- \(k) if (k %in% names(w)) w[[k]] else rep(NA_real_, nrow(w))
  drop_ <- \(m) col(paste0(m, "|block")) - col(paste0(m, "|survey"))
  ## each model's survey and block means over the species it scored under both, so drop = block - survey
  both <- \(m, r) { v <- col(paste0(m, "|", r)); v[is.na(drop_(m))] <- NA; v }
  X <- cbind(sapply(ms, \(m) both(m, "survey")), sapply(ms, \(m) both(m, "block")),
             sapply(ms, drop_), sapply(ms, \(m) drop_(m) - drop_(baseline)))
  colnames(X) <- unlist(lapply(c("survey", "block", "drop", "vsb"), \(b) paste0(b, ":", ms)))
  bt <- .species_boot(X, nsim, seed)
  est <- bt$est
  B <- bt$B
  out <- do.call(rbind, lapply(ms, function(m) {
    k <- \(b) paste0(b, ":", m)
    v <- B[, k("drop")]; wv <- B[, k("vsb")]; isb <- m == baseline
    data.frame(model = m, n_species = sum(!is.na(drop_(m))),
               survey = est[[k("survey")]], block = est[[k("block")]],
               drop = est[[k("drop")]], drop_lo68 = .q(v, 0.16), drop_hi68 = .q(v, 0.84),
               drop_lo95 = .q(v, 0.025), drop_hi95 = .q(v, 0.975),
               drop_vs_baseline = if (isb) NA_real_ else est[[k("vsb")]],
               vs_baseline_lo68 = if (isb) NA_real_ else .q(wv, 0.16),
               vs_baseline_hi68 = if (isb) NA_real_ else .q(wv, 0.84),
               vs_baseline_lo95 = if (isb) NA_real_ else .q(wv, 0.025),
               vs_baseline_hi95 = if (isb) NA_real_ else .q(wv, 0.975),
               vs_baseline_p = if (isb) NA_real_ else .pboot(wv))
  }))
  rownames(out) <- NULL
  attr(out, "boot") <- B
  attr(out, "method") <- "pooled"
  out
}

#' Means of per-dataset means (the paper's Supplement Table S21)
#'
#' The secondary summary beside the species-pooled headline: for each model, its mean score in
#' each dataset, then the mean of those dataset means, and likewise for its paired difference
#' from `reference`. Every dataset counts once, however many species it has.
#'
#' @param scores Per-species scores for one metric: columns `corpus`, `species`, `model`, `value`
#'   (already restricted to the complete species).
#' @param reference Model the differences are taken from.
#' @return A data frame, one row per model: `n_corpora`, `mean`, `diff`, `corpora_above_reference`.
#' @export
dataset_means <- function(scores, reference = "default") {
  d <- as.data.frame(scores)[, c("corpus", "species", "model", "value")]
  d <- d[is.finite(d$value), , drop = FALSE]
  w <- .species_wide(d, d$model)
  ms <- c(reference, setdiff(unique(d$model), reference))
  out <- do.call(rbind, lapply(ms, function(m) {
    ok <- !is.na(w[[m]])
    pm <- tapply(w[[m]][ok], w$corpus[ok], mean)
    both <- ok & !is.na(w[[reference]])
    pd <- tapply(w[[m]][both] - w[[reference]][both], w$corpus[both], mean)
    data.frame(model = m, n_corpora = length(pm), mean = mean(pm), diff = if (m == reference) 0 else mean(pd),
               corpora_above_reference = if (m == reference) NA_integer_ else sum(pd > 0))
  }))
  rownames(out) <- NULL
  out
}
