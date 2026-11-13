## Toy score tables with the shape of the pipeline's outputs, for the tests and the paper project's smoke run.
## Internal: the numbers mean nothing, they only exercise every analysis and figure. Models, regimes and
## metrics are the pipeline's names; finetuned models get a small built-in gain so the analyses have
## something to find.

.toy_scores <- function(n_corpora = 4L, n_species = 12L, seed = 32639L,
                        models = c("default", "per_dataset", "all_datasets", "loo", "blk_all_datasets",
                                   "rf", "maxnet", "gam", "mlp", "unbalanced", "rf_tuned"),
                        regimes = c("survey", "block", "holdout_random", "holdout_spatial")) {
  .with_seed(seed, {
    gain <- c(default = 0, per_dataset = 0.02, all_datasets = 0.005, loo = -0.003, blk_all_datasets = 0.004,
              rf = 0, maxnet = -0.02, gam = -0.03, mlp = -0.012, unbalanced = -0.006, rf_tuned = 0.004)
    corpora <- paste0("toy", seq_len(n_corpora))
    sp <- expand.grid(i = seq_len(n_species), corpus = corpora, stringsAsFactors = FALSE)
    sp$species <- paste0(sp$corpus, "_sp", sp$i)
    sp$base <- stats::rnorm(nrow(sp), 0.8, 0.06) + stats::ave(stats::rnorm(nrow(sp), 0, 0.03), sp$corpus)
    sp$n_pres <- round(10^stats::runif(nrow(sp), 1.3, 3.7))
    out <- list()
    for (rg in regimes) {
      ms <- if (rg == "survey") setdiff(models, "blk_all_datasets") else
        if (rg == "block") setdiff(models, c("rf_tuned")) else setdiff(models, c("blk_all_datasets", "unbalanced", "rf_tuned"))
      shift <- switch(rg, survey = 0, block = -0.04, holdout_random = 0.12, holdout_spatial = 0.06)
      for (m in ms) {
        g <- gain[[m]] * if (startsWith(rg, "holdout") && m %in% c("per_dataset", "all_datasets")) -1.5 else 1
        roc <- pmin(0.995, sp$base + shift + g + stats::rnorm(nrow(sp), 0, 0.02))
        pr <- pmin(0.99, pmax(0.01, roc - 0.5 + stats::rnorm(nrow(sp), 0, 0.03)))
        cal <- exp(stats::rnorm(nrow(sp), if (m == "rf") 0 else 0.08, 0.5))
        n_sites <- round(stats::runif(nrow(sp), 80, 400))
        out[[length(out) + 1L]] <- data.frame(
          corpus = sp$corpus, species = sp$species, regime = rg, model = m,
          metric = rep(c("roc_auc", "pr_auc", "calibration_slope"), each = nrow(sp)),
          value = c(roc, pr, cal), n_sites = n_sites,
          secs = stats::rlnorm(nrow(sp), log(if (m == "mlp") 100 else 10), 0.5), n_train = sp$n_pres * 5)
      }
    }
    s <- do.call(rbind, out)
    if (!"maxnet" %in% models) return(s)
    ## MaxNet missing on part of one corpus, as on the largest real corpora
    drop <- s$model == "maxnet" & s$corpus == corpora[n_corpora] & s$species %in% sp$species[seq_len(n_species %/% 2)]
    s[!drop, ]
  })
}

## Species-level presence counts and coordinates-free measures that match .toy_scores().
.toy_measures <- function(n_corpora = 4L, n_species = 12L, seed = 32639L) {
  .with_seed(seed + 1L, {
    corpora <- paste0("toy", seq_len(n_corpora))
    sp <- expand.grid(i = seq_len(n_species), corpus = corpora, stringsAsFactors = FALSE)
    data.frame(corpus = sp$corpus, species = paste0(sp$corpus, "_sp", sp$i),
               n_pres = round(10^stats::runif(nrow(sp), 1.3, 3.7)),
               occ10 = round(10^stats::runif(nrow(sp), 1, 2.5)),
               extent_km2 = 2500 * round(10^stats::runif(nrow(sp), 0.5, 2.5)),
               fill = stats::runif(nrow(sp), 0.05, 0.6), near10 = stats::runif(nrow(sp)),
               survey_prev = stats::runif(nrow(sp), 0.02, 0.4))
  })
}

## Per-site predictions with a survey label and recording effort, for the reliability and effort analyses.
.toy_sites <- function(n_corpora = 3L, n_species = 6L, n_sites = 120L, seed = 32639L,
                       models = c("default", "per_dataset", "all_datasets", "rf")) {
  .with_seed(seed + 2L, {
    out <- list()
    for (c in paste0("toy", seq_len(n_corpora))) for (s in seq_len(n_species)) {
      x <- stats::rnorm(n_sites)
      effort <- stats::rpois(n_sites, exp(1 + 0.8 * x))
      y <- stats::rbinom(n_sites, 1, stats::plogis(-1.5 + 1.2 * x))
      for (m in models) {
        bias <- if (m == "default") 0.3 else 0.1
        lp <- -1 + 1.1 * x + bias * log1p(effort) + stats::rnorm(n_sites, 0, 0.6)
        out[[length(out) + 1L]] <- data.frame(corpus = c, species = paste0(c, "_sp", s), model = m,
                                              site = seq_len(n_sites), y = y, p = stats::plogis(lp), effort = effort)
      }
    }
    do.call(rbind, out)
  })
}
