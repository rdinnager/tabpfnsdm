#' Compare models across species and datasets
#'
#' The paper's statistics for Table 1. With `method = "pooled"` (the paper's headline, and the
#' default without `slopes`), each model's score is its mean over species, pooled across
#' datasets, and its difference from `reference` is the mean paired difference over the species
#' both scored. Intervals come from a bootstrap that resamples species with replacement
#' (percentile intervals, seed set first); the p-value is as below. The 68% intervals of the
#' differences (`diff_lo68`, `diff_hi68`) are returned too. Datasets enter only through
#' `corpora_above_reference`.
#'
#' With `method = "mixed"` (and always with `slopes`), one linear mixed model is fitted to the
#' per-species scores of every model,
#'
#' `value ~ 0 + model + (1 | corpus) + (1 | corpus:species) + (1 | corpus:model)`,
#'
#' by REML (lme4, `bobyqa`). The fixed effect of a model is its corpus-balanced mean score,
#' and every contrast is a difference of fixed effects, so all contrasts come from the same
#' fit and no pairwise models are fitted. Intervals come from a parametric bootstrap of the
#' fixed effects (`lme4::bootMer`, `use.u = FALSE`, percentile intervals), with the seed set
#' before the bootstrap. The two-sided p-value of a contrast is
#' `2 * min(P(d <= 0), P(d >= 0))` over the bootstrap draws `d`, so its smallest value is 0
#' (read it as below `1 / nsim`).
#'
#' Fit one call per metric and evaluation regime, as the paper does.
#'
#' @section Slopes on species covariates (the paper's M4 analyses):
#' With `slopes`, each named species-level covariate (e.g. presence count, range extent) enters
#' as a per-model slope with dataset-level and dataset-by-model random slopes,
#'
#' `value ~ 0 + model + model:x + (1 | corpus) + (0 + x | corpus) + (1 | corpus:species)
#'  + (1 | corpus:model) + (0 + x | corpus:model)`
#'
#' (one `x` term per covariate), with every covariate `log10`-transformed (if `log10_slopes`)
#' and centred at its mean over species. The `term = "level"` rows then give each model's
#' score at the centre, and one block of rows per covariate gives each model's slope (`mean`)
#' and its difference from the reference model's slope (`diff`), per unit of the transformed
#' covariate (per tenfold change on the log scale). Random slopes are uncorrelated with the
#' intercepts, as in the paper. The paper's first M4 fit used `slopes = "n_pres"` with default
#' TabPFN as reference; the second used `c("n_pres", "extent_km2")` with random forest.
#'
#' @param scores A data frame with one row per corpus, species and model, and columns
#'   `corpus`, `species`, `model` and `value` (one metric, e.g. ROC-AUC).
#' @param reference The model every other model is compared with (default TabPFN in the paper).
#' @param contrasts Optional list of extra contrasts, each a length-2 character vector
#'   `c(a, b)` estimating `a - b`. Named list elements name the rows.
#' @param complete If `TRUE` (the paper's choice), keep only species scored by every model,
#'   so all models are judged on the same species.
#' @param optional Models exempt from `complete`: their rows are kept wherever they exist,
#'   but a species they did not score is not dropped. The paper's Table 1 exempts `"maxnet"`,
#'   which was not run on the largest corpora; that model's mean then rests on fewer species.
#' @param nsim Number of parametric bootstrap draws (the paper uses 1,000).
#' @param level Confidence level of the intervals.
#' @param seed Seed set before the bootstrap.
#' @param ncpus Cores for the bootstrap (uses `parallel = "snow"` when above 1).
#' @param slopes Optional names of species-level covariate columns in `scores` (see the
#'   section on slopes).
#' @param log10_slopes Take `log10` of the covariates before centring (the paper: `TRUE`);
#'   rows with a non-positive or missing covariate are dropped.
#' @param method `"pooled"` (species-pooled means, species bootstrap) or `"mixed"` (the joint
#'   mixed model, parametric bootstrap). `NULL` picks `"mixed"` when `slopes` are given and
#'   `"pooled"` otherwise. `ncpus` applies to `"mixed"` only.
#' @param random Random effects of the mixed model. `"corpus"` (the default) is the model above.
#'   `"species"` keeps only a random intercept per species, `value ~ 0 + model + (1 | corpus:species)`:
#'   with every species scored by every model its fixed effects equal the species-pooled means, so
#'   its intervals sit around the same means as `method = "pooled"` (Figures 4 and 5 of the paper,
#'   Russell 2026-11-27). Not with `slopes`.
#' @param use_u Passed to `lme4::bootMer()`: `TRUE` holds the random effects at their estimates
#'   (inference conditional on the species and datasets scored), `FALSE` draws new ones.
#' @return A data frame of class `sdm_comparison`, one row per model then one per extra
#'   contrast: `model` (or `contrast`), `n_species`, `n_corpora`, `mean` and its interval
#'   (`mean_lo`, `mean_hi`), the difference from `reference` (`diff`, `diff_lo`, `diff_hi`,
#'   `diff_p`) and `corpora_above_reference`, the number of corpora in which the model's
#'   mean paired difference from the reference is positive. The fitted model and the
#'   bootstrap draws are attached as attributes `fit` and `boot`. A `term` column says
#'   `"level"` for these rows and names the covariate for slope rows; the centring values are
#'   attribute `centre`.
#' @seealso [score_sdm()]
#' @export
#' @examples
#' if (requireNamespace("lme4", quietly = TRUE)) {
#'   set.seed(1)
#'   d <- expand.grid(corpus = paste0("c", 1:4), species = 1:15,
#'                    model = c("default", "finetuned"), stringsAsFactors = FALSE)
#'   d$species <- paste(d$corpus, d$species)
#'   d$value <- 0.75 + 0.02 * (d$model == "finetuned") + rnorm(nrow(d), sd = 0.05)
#'   compare_models(d, nsim = 50)
#' }
compare_models <- function(scores, reference = "default", contrasts = NULL, complete = TRUE,
                           optional = NULL, nsim = 1000L, level = 0.95, seed = 32639L, ncpus = 1L,
                           slopes = NULL, log10_slopes = TRUE, method = NULL,
                           random = c("corpus", "species"), use_u = FALSE) {
  method <- match.arg(method %||% if (length(slopes)) "mixed" else "pooled", c("pooled", "mixed"))
  random <- match.arg(random)
  if (method == "pooled" && length(slopes)) stop("Slopes need `method = \"mixed\"`.", call. = FALSE)
  if (random == "species" && length(slopes)) stop("Slopes need `random = \"corpus\"`.", call. = FALSE)
  if (method == "mixed") .need("lme4", "joint model")
  need <- c("corpus", "species", "model", "value", slopes)
  miss <- setdiff(need, names(scores))
  if (length(miss)) stop("`scores` lacks columns: ", paste(miss, collapse = ", "), call. = FALSE)
  d <- as.data.frame(scores)[, need]
  d <- d[is.finite(d$value), , drop = FALSE]
  ## syntactic names for the formula (paste0("x", integer(0)) would be "x", hence the guard)
  sv <- if (length(slopes)) paste0("x", seq_along(slopes)) else character(0)
  centre <- stats::setNames(numeric(0), character(0))
  if (length(slopes)) {
    for (k in seq_along(slopes)) {
      v <- as.numeric(d[[slopes[k]]])
      if (log10_slopes) v <- ifelse(is.finite(v) & v > 0, log10(v), NA_real_)
      d[[sv[k]]] <- v
    }
    d <- d[stats::complete.cases(d[, sv, drop = FALSE]), , drop = FALSE]
  }
  d$corpus <- as.character(d$corpus)
  d$species <- as.character(d$species)
  d$model <- as.character(d$model)
  if (anyDuplicated(d[, c("corpus", "species", "model")])) {
    stop("`scores` has more than one value for some corpus, species and model.", call. = FALSE)
  }
  models <- unique(d$model)
  if (!reference %in% models) stop("Reference model \"", reference, "\" is not in `scores`.", call. = FALSE)
  models <- c(reference, setdiff(models, reference))
  if (complete) {
    core <- setdiff(models, optional)
    key <- paste(d$corpus, d$species, sep = "\r")
    n_core <- tapply(d$model, key, \(m) length(intersect(unique(m), core)))
    full <- names(which(n_core == length(core)))
    d <- d[key %in% full, , drop = FALSE]
  }
  if (!nrow(d)) stop("No species is scored by every model.", call. = FALSE)
  if (method == "pooled") return(.compare_pooled(d, models, reference, contrasts, nsim, level, seed))

  d$model <- factor(d$model, levels = models)
  d$corpus <- factor(d$corpus)
  d$cs <- interaction(d$corpus, d$species, drop = TRUE)
  d$cm <- interaction(d$corpus, d$model, drop = TRUE)
  if (length(slopes)) {
    sp1 <- d[!duplicated(d$cs), sv, drop = FALSE]  # centre over species, not rows
    for (k in seq_along(sv)) {
      centre[slopes[k]] <- mean(sp1[[sv[k]]])
      d[[sv[k]]] <- d[[sv[k]]] - centre[[slopes[k]]]
    }
  }
  ## (with no slopes sv is empty, and paste0("model:", character(0)) would still give "model:")
  sl <- function(fmt) if (length(sv)) sprintf(fmt, sv) else character(0)
  rhs <- if (random == "species") c("0 + model", "(1 | cs)") else
    c("0 + model", sl("model:%s"), "(1 | corpus)", sl("(0 + %s | corpus)"), "(1 | cs)", "(1 | cm)", sl("(0 + %s | cm)"))
  form <- stats::as.formula(paste("value ~", paste(rhs, collapse = " + ")))
  ## The formula is inlined into the call: lme4 evaluates a formula passed as a variable in a frame
  ## where it may not exist ("object not found" from mkFormula).
  ctrl <- lme4::lmerControl(optimizer = "bobyqa", calc.derivs = FALSE)
  ## data and control are inlined too: bootMer() re-evaluates this call from another frame (.boot_mer())
  fit <- eval(bquote(lme4::lmer(.(form), data = .(d), REML = TRUE, control = .(ctrl))))
  fe <- lme4::fixef(fit)
  names(fe) <- sub("^model", "", names(fe))
  bt <- .boot_mer(fit, nsim, seed, ncpus, use_u = use_u)
  B <- bt$t
  colnames(B) <- names(fe)
  a <- (1 - level) / 2
  q <- \(v, p) unname(stats::quantile(v, p, na.rm = TRUE))
  pval <- \(v) 2 * min(mean(v <= 0), mean(v >= 0))

  wide <- stats::reshape(d[, c("cs", "corpus", "model", "value")], idvar = c("cs", "corpus"),
                         timevar = "model", direction = "wide")
  names(wide) <- sub("^value[.]", "", names(wide))
  above <- function(m, r) {
    ok <- !is.na(wide[[m]]) & !is.na(wide[[r]])
    if (!any(ok)) return(NA_integer_)
    dm <- tapply(wide[[m]][ok] - wide[[r]][ok], droplevels(wide$corpus[ok]), mean)
    sum(dm > 0)
  }

  rows <- lapply(models, function(m) {
    dd <- B[, m] - B[, reference]
    isref <- m == reference
    data.frame(
      model = m, n_species = sum(d$model == m), n_corpora = length(unique(d$corpus[d$model == m])),
      mean = unname(fe[m]), mean_lo = q(B[, m], a), mean_hi = q(B[, m], 1 - a),
      diff = unname(fe[m] - fe[reference]),
      diff_lo = if (isref) NA_real_ else q(dd, a), diff_hi = if (isref) NA_real_ else q(dd, 1 - a),
      diff_p = if (isref) NA_real_ else pval(dd),
      corpora_above_reference = if (isref) NA_integer_ else above(m, reference)
    )
  })
  out <- do.call(rbind, rows)
  out$contrast <- ifelse(out$model == reference, NA_character_, paste(out$model, "-", reference))
  out$term <- "level"

  if (length(contrasts)) {
    nms <- names(contrasts) %||% rep("", length(contrasts))
    extra <- lapply(seq_along(contrasts), function(i) {
      cc <- contrasts[[i]]
      if (length(cc) != 2 || !all(cc %in% models)) {
        stop("Each contrast must name two models in `scores`.", call. = FALSE)
      }
      dv <- B[, cc[1]] - B[, cc[2]]
      data.frame(model = cc[1], n_species = sum(d$model == cc[1]),
                 n_corpora = length(unique(d$corpus[d$model == cc[1]])),
                 mean = unname(fe[cc[1]]), mean_lo = q(B[, cc[1]], a), mean_hi = q(B[, cc[1]], 1 - a),
                 diff = unname(fe[cc[1]] - fe[cc[2]]), diff_lo = q(dv, a), diff_hi = q(dv, 1 - a),
                 diff_p = pval(dv), corpora_above_reference = above(cc[1], cc[2]),
                 contrast = if (nzchar(nms[i])) nms[i] else paste(cc[1], "-", cc[2]))
    })
    extra <- do.call(rbind, extra)
    extra$term <- "level"
    out <- rbind(out, extra)
  }
  for (k in seq_along(slopes)) {
    nm <- function(m) paste0(m, ":", sv[k])
    srows <- lapply(models, function(m) {
      isref <- m == reference
      dv <- B[, nm(m)] - B[, nm(reference)]
      data.frame(model = m, n_species = sum(d$model == m), n_corpora = length(unique(d$corpus[d$model == m])),
                 mean = unname(fe[nm(m)]), mean_lo = q(B[, nm(m)], a), mean_hi = q(B[, nm(m)], 1 - a),
                 diff = unname(fe[nm(m)] - fe[nm(reference)]),
                 diff_lo = if (isref) NA_real_ else q(dv, a), diff_hi = if (isref) NA_real_ else q(dv, 1 - a),
                 diff_p = if (isref) NA_real_ else pval(dv), corpora_above_reference = NA_integer_,
                 contrast = if (isref) NA_character_ else paste(m, "-", reference), term = slopes[k])
    })
    out <- rbind(out, do.call(rbind, srows))
  }
  rownames(out) <- NULL
  attr(out, "centre") <- centre
  attr(out, "fit") <- fit
  attr(out, "boot") <- B
  attr(out, "reference") <- reference
  attr(out, "log10_slopes") <- log10_slopes
  attr(out, "method") <- "mixed"
  class(out) <- c("sdm_comparison", "data.frame")
  out
}

#' @export
print.sdm_comparison <- function(x, digits = 3, ...) {
  cat(sprintf("Joint mixed model, %d bootstrap draws; differences from \"%s\"\n",
              nrow(attr(x, "boot")), attr(x, "reference")))
  y <- as.data.frame(unclass(x))[, c("term", "contrast", "model", "n_species", "n_corpora", "mean", "mean_lo",
                                     "mean_hi", "diff", "diff_lo", "diff_hi", "diff_p",
                                     "corpora_above_reference")]
  num <- vapply(y, is.double, logical(1))
  y[num] <- lapply(y[num], round, digits)
  print(y, row.names = FALSE)
  invisible(x)
}

## method = "pooled": means over species, paired differences, species bootstrap. `d` is already restricted to the
## complete species. 2026-11-23 tabpfn-rev-orch (Russell: species-pooled means are the headline; species bootstrap).
.compare_pooled <- function(d, models, reference, contrasts, nsim, level, seed) {
  d$model <- as.character(d$model)
  d$cs <- paste(d$corpus, d$species, sep = "\r")
  wide <- stats::reshape(d[, c("cs", "corpus", "model", "value")], idvar = c("cs", "corpus"),
                         timevar = "model", direction = "wide")
  names(wide) <- sub("^value[.]", "", names(wide))
  nms <- names(contrasts) %||% rep("", length(contrasts))
  pairs <- c(lapply(setdiff(models, reference), \(m) c(m, reference)), contrasts)
  for (cc in contrasts) if (length(cc) != 2 || !all(cc %in% models))
    stop("Each contrast must name two models in `scores`.", call. = FALSE)
  dk <- vapply(pairs, \(cc) paste(cc[1], "-", cc[2]), "")
  X <- cbind(as.matrix(wide[, models, drop = FALSE]),
             vapply(pairs, \(cc) wide[[cc[1]]] - wide[[cc[2]]], numeric(nrow(wide))))
  colnames(X) <- c(models, dk)
  bt <- .species_boot(X, nsim, seed)
  est <- bt$est; B <- bt$B
  a <- (1 - level) / 2
  above <- function(m, r) {
    ok <- !is.na(wide[[m]]) & !is.na(wide[[r]])
    if (!any(ok)) return(NA_integer_)
    sum(tapply(wide[[m]][ok] - wide[[r]][ok], wide$corpus[ok], mean) > 0)
  }
  row <- function(m, r, contrast) {
    isref <- is.null(r)
    k <- if (isref) NA_character_ else paste(m, "-", r)
    dv <- if (isref) NULL else B[, k]
    data.frame(model = m, n_species = sum(!is.na(wide[[m]])), n_corpora = length(unique(wide$corpus[!is.na(wide[[m]])])),
               mean = unname(est[[m]]), mean_lo = .q(B[, m], a), mean_hi = .q(B[, m], 1 - a),
               diff = if (isref) 0 else unname(est[[k]]),
               diff_lo = if (isref) NA_real_ else .q(dv, a), diff_hi = if (isref) NA_real_ else .q(dv, 1 - a),
               diff_p = if (isref) NA_real_ else .pboot(dv),
               corpora_above_reference = if (isref) NA_integer_ else above(m, r),
               diff_lo68 = if (isref) NA_real_ else .q(dv, 0.16), diff_hi68 = if (isref) NA_real_ else .q(dv, 0.84),
               contrast = contrast)
  }
  out <- do.call(rbind, c(list(row(reference, NULL, NA_character_)),
                          lapply(setdiff(models, reference), \(m) row(m, reference, paste(m, "-", reference))),
                          lapply(seq_along(contrasts), \(i) row(contrasts[[i]][1], contrasts[[i]][2],
                                                               if (nzchar(nms[i])) nms[i] else dk[length(models) - 1 + i]))))
  out$term <- "level"
  rownames(out) <- NULL
  attr(out, "boot") <- B[, models, drop = FALSE]
  attr(out, "boot_diff") <- B[, dk, drop = FALSE]
  attr(out, "reference") <- reference
  attr(out, "method") <- "pooled"
  class(out) <- c("sdm_comparison", "data.frame")
  out
}
