#' The random-forest settings grid of the paper's tuning control
#'
#' 27 settings: `mtry` in 2, 4, 8 by `nodesize` in 1, 10, 50 by `maxnodes` in 50, 500 and
#' unlimited (`NA`), labelled as in the paper's runs (`m4_n1_xinf` = mtry 4, nodesize 1,
#' unlimited). With 23 predictors, `m4_n1_xinf` is the default random forest of Table 1.
#'
#' @return A data frame with columns `mtry`, `nodesize`, `maxnodes` and `setting`.
#' @seealso [tune_rf()], [fit_comparators()]
#' @export
#' @examples
#' head(rf_grid())
rf_grid <- function() {
  g <- expand.grid(mtry = c(2, 4, 8), nodesize = c(1, 10, 50), maxnodes = c(50, 500, NA))
  g$setting <- sprintf("m%d_n%d_x%s", g$mtry, g$nodesize, ifelse(is.na(g$maxnodes), "inf", g$maxnodes))
  g
}

#' Tune random forest for one dataset, as the paper's per-dataset control
#'
#' The fair counterpart of finetuning TabPFN on one dataset (reviewer point R1.4): every
#' setting of [rf_grid()] is fitted to up to `n_select` selection species (the dataset's
#' finetuning species, never the species it will be scored on) and scored on their survey
#' sites; the setting with the highest mean survey ROC-AUC is chosen. Apply it to the scored
#' species with `fit_comparators(models = "rf", rf_setting = result$chosen)`.
#'
#' As in the paper's runs: species are eligible when their survey has both classes and their
#' training data has presences; with more eligible species than `n_select`, a sample of
#' `n_select` is drawn after `set.seed(seed)` from the sorted species names; rows with a
#' missing predictor are dropped; each fit is 1,000 trees, class-balanced as in
#' [fit_comparators()], seed `seed`.
#'
#' @param species A named list of selection species, each `list(train, test)` with `occ`
#'   columns, as for [finetune_tabpfn_sdm()].
#' @param n_select Number of selection species used (the paper: 20).
#' @param grid Settings to try; default [rf_grid()].
#' @param seed Seed for the species sample and every fit.
#' @return A list: `chosen` (the winning row of `grid`), `summary` (mean and number of
#'   species per setting, best first) and `scores` (one row per species and setting, with
#'   `roc_auc`, `pr_auc` and `calibration_slope`).
#' @seealso [rf_grid()], [fit_comparators()]
#' @export
tune_rf <- function(species, n_select = 20L, grid = rf_grid(), seed = 32639L) {
  .need("randomForest", "rf")
  if (!is.list(species) || is.null(names(species))) stop("`species` must be a named list.", call. = FALSE)
  ok <- vapply(species, function(s) {
    length(unique(.as_occ01(s$test$occ))) == 2 && sum(.as_occ01(s$train$occ) == 1L) > 0
  }, logical(1))
  pool <- sort(names(species)[ok])
  if (!length(pool)) stop("No species has both classes in its survey and presences in training.", call. = FALSE)
  pick <- if (length(pool) > n_select) .with_seed(seed, sort(sample(pool, n_select)), default_kind = TRUE) else pool
  rows <- list()
  for (sp in pick) {
    s <- species[[sp]]
    for (i in seq_len(nrow(grid))) {
      st <- grid[i, , drop = FALSE]
      fit <- fit_comparators(s$train, models = "rf", rf_setting = st, seed = seed)
      p <- predict(fit, s$test)$rf
      sc <- score_sdm(s$test$occ, p)
      rows[[length(rows) + 1L]] <- data.frame(species = sp, setting = st$setting,
                                              roc_auc = sc$.estimate[1], pr_auc = sc$.estimate[2],
                                              calibration_slope = sc$.estimate[3])
    }
  }
  scores <- do.call(rbind, rows)
  m <- tapply(scores$roc_auc, scores$setting, mean, na.rm = TRUE)
  n <- tapply(!is.na(scores$roc_auc), scores$setting, sum)
  summary <- data.frame(setting = names(m), mean_roc_auc = as.numeric(m), n_species = as.integer(n[names(m)]))
  summary <- summary[order(-summary$mean_roc_auc), , drop = FALSE]
  rownames(summary) <- NULL
  chosen <- grid[grid$setting == summary$setting[1], , drop = FALSE]
  rownames(chosen) <- NULL
  list(chosen = chosen, summary = summary, scores = scores)
}

#' Tune random forest for one species on its own spatial hold-out
#'
#' The per-species counterpart of [tune_rf()] (Russell 2026-11-17). The species' presence-background
#' rows are split by [holdout_splits()] (`"spatial"`, seeded on the species name, as the paper's
#' spatial hold-out regime); every setting of `grid` is fitted to the rows outside the hold-out and
#' scored by ROC-AUC on the held-out rows; the best setting is chosen (ties: the first in `grid`
#' order). Survey labels are never used, so the chosen setting can be scored on the survey without
#' leakage. Apply it with `fit_comparators(models = "rf", rf_setting = result$chosen)`.
#'
#' @param train The species' presence-background table with `occ`.
#' @param train_xy Longitude and latitude of each row of `train`.
#' @param species Species name (seeds the hold-out).
#' @param grid Settings to try; default [rf_grid()].
#' @param seed Seed for every fit.
#' @return A list: `chosen` (the winning row of `grid`, or `NULL` when the species has no valid
#'   spatial hold-out) and `scores` (hold-out ROC-AUC of every setting).
#' @export
#' @examples
#' \donttest{
#' sp <- simulate_sdm_corpus()$species$sp1
#' if (requireNamespace("randomForest", quietly = TRUE)) {
#'   r <- tune_rf_species(sp$train, sp$train_xy, "sp1", grid = rf_grid()[1:3, ])
#'   r$chosen
#' }
#' }
tune_rf_species <- function(train, train_xy, species, grid = rf_grid(), seed = 32639L) {
  .need("randomForest", "rf")
  h <- holdout_splits(train, train_xy, "spatial", species = species)
  if (is.null(h)) return(list(chosen = NULL, scores = NULL))
  tr <- train[h$train, , drop = FALSE]; te <- train[h$test, , drop = FALSE]
  auc <- vapply(seq_len(nrow(grid)), function(i) {
    fit <- tryCatch(fit_comparators(tr, models = "rf", rf_setting = grid[i, , drop = FALSE], seed = seed),
                    error = function(e) NULL)
    if (is.null(fit)) return(NA_real_)
    score_sdm(te$occ, predict(fit, te)$rf)$.estimate[1]
  }, numeric(1))
  scores <- data.frame(setting = grid$setting, holdout_roc_auc = auc)
  if (all(is.na(auc))) return(list(chosen = NULL, scores = scores))
  chosen <- grid[which.max(auc), , drop = FALSE]
  rownames(chosen) <- NULL
  list(chosen = chosen, scores = scores)
}
