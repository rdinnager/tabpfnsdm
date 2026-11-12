#' Score predictions against presence-absence survey data
#'
#' The paper's three statistics for a model's predictions at survey sites:
#'
#' * **`roc_auc`**: area under the ROC curve, the probability that a random presence site
#'   scores above a random absence site (ties count one half).
#' * **`pr_auc`**: area under the precision-recall curve, computed as yardstick's
#'   `pr_auc_vec()` does: precision and recall at every distinct predicted value, starting
#'   from recall 0 and precision 1, integrated by the trapezoidal rule.
#' * **`calibration_slope`**: the slope \eqn{\beta} of the logistic regression
#'   \eqn{\mathrm{logit}\,P(y = 1) = \alpha + \beta\,\mathrm{logit}(p)} of the survey outcome
#'   on the logit of the prediction, with a free intercept (Miller et al. 1991). 1 means the
#'   relative differences between predictions are right, below 1 too extreme, above 1 too
#'   flat. Predictions are clamped to \eqn{[10^{-7}, 1 - 10^{-7}]} first. The intercept is
#'   not returned: for a presence-background model it reflects the number of background
#'   points, not prevalence.
#'
#' Sites with a missing truth or prediction are dropped.
#'
#' @param truth Survey outcome at each site: 1/0, `TRUE`/`FALSE`, or a factor or character
#'   with levels `"yes"`/`"no"`.
#' @param pred Predicted suitability or probability at each site.
#' @return A data frame with columns `.metric` and `.estimate`, one row per statistic. All
#'   values are `NA` when fewer than two sites remain or only one class is present.
#' @references Miller, M. E., Hui, S. L. and Tierney, W. M. (1991) Validation techniques for
#'   logistic regression models. *Statistics in Medicine* 10, 1213-1226.
#' @export
#' @examples
#' truth <- c(0, 0, 1, 0, 1, 1)
#' pred <- c(0.1, 0.3, 0.35, 0.4, 0.8, 0.9)
#' score_sdm(truth, pred)
score_sdm <- function(truth, pred) {
  y <- .as_occ01(truth)
  pred <- as.numeric(pred)
  if (length(y) != length(pred)) stop("`truth` and `pred` differ in length.", call. = FALSE)
  ok <- !is.na(y) & !is.na(pred)
  y <- y[ok]
  pred <- pred[ok]
  na <- data.frame(.metric = c("roc_auc", "pr_auc", "calibration_slope"), .estimate = NA_real_)
  if (length(y) < 2 || length(unique(y)) < 2) return(na)
  data.frame(.metric = na$.metric,
             .estimate = c(.roc_auc(y, pred), .pr_auc(y, pred), .calibration_slope(y, pred)))
}

#' ROC-AUC by the rank (Mann-Whitney) formula, ties counted one half
#' @noRd
.roc_auc <- function(y, p) {
  n1 <- sum(y == 1)
  n0 <- sum(y == 0)
  r <- rank(p)
  (sum(r[y == 1]) - n1 * (n1 + 1) / 2) / (n1 * n0)
}

#' PR-AUC as yardstick computes it
#' @noRd
.pr_auc <- function(y, p) {
  o <- order(p, decreasing = TRUE)
  p <- p[o]
  y <- y[o]
  last <- c(p[-1] != p[-length(p)], TRUE)   # last row of each run of tied predictions
  tp <- cumsum(y == 1)[last]
  fp <- cumsum(y == 0)[last]
  recall <- c(0, tp / sum(y == 1))
  precision <- c(1, tp / (tp + fp))
  sum(diff(recall) * (precision[-1] + precision[-length(precision)]) / 2)
}

#' Calibration (Miller) slope: survey outcome on logit(prediction), free intercept
#' @noRd
.calibration_slope <- function(y, p) {
  eps <- 1e-7
  lp <- stats::qlogis(pmax(pmin(p, 1 - eps), eps))
  fit <- tryCatch(suppressWarnings(stats::glm.fit(cbind(1, lp), y, family = stats::binomial())),
                  error = function(e) NULL)
  if (is.null(fit)) return(NA_real_)
  unname(fit$coefficients[2])
}
