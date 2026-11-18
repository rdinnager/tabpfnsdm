#' Fit the paper's classical comparators
#'
#' Fits random forest, MaxNet, a binomial GAM and a multilayer perceptron to one species'
#' presence-background table with the settings of the paper's revision runs
#' (`fit_family()` and the `run_*()` runners it calls). Each model is fitted under
#' `set.seed(seed)`, as `fit_family()` does.
#'
#' * **`rf`**: `randomForest::randomForest(occ ~ .)` with 1,000 trees, each grown on a
#'   stratified bootstrap of `n_presence` presences and `n_presence` background rows
#'   (`sampsize = c(n_presence, n_presence)`, `replace = TRUE`), so presences and background
#'   are balanced within every tree. Other settings are randomForest's defaults.
#' * **`maxnet`**: `maxnet::maxnet()` with the default feature classes for the number of
#'   presences (`maxnet.formula(classes = "default")`) and regularisation multiplier 1;
#'   predictions on the cloglog scale. If that fit fails (glmnet cannot complete the
#'   regularisation path), it is refitted without hinge features, then with regularisation
#'   multiplier 2, then 4; the step used is the fit's attribute `"maxnet_fallback"`.
#' * **`gam`**: `mgcv::gam()`, binomial with logit link, REML, a thin-plate smooth per
#'   numeric predictor (`s(x, k = k)`, with `k = min(max_k, max(3, n_unique - 1))` and
#'   `max_k` 5 when there are more than 12 predictors, else 10) and factors as parametric
#'   terms. Presences have weight 1 and background `n_presence / n_background`.
#'
#' For MaxNet and the automatic GAM, predictors with a single value in the training rows are dropped
#' first: they carry no information and make both fail.
#' * **`mlp`**: an R `torch` network with two hidden layers (width `w` and `w / 2`), batch
#'   normalisation, ReLU and dropout 0.3, trained by Adam (learning rate 1e-3, weight decay
#'   1e-4) on inverse-frequency class-weighted cross-entropy in mini-batches, for up to 200
#'   epochs with early stopping (patience 20) on the ROC-AUC of a stratified 20% validation
#'   split of the training rows. The width is chosen from `mlp_widths` by the same
#'   validation ROC-AUC. Predictors are one-hot encoded and standardised on the 80% fitting
#'   rows. The kept network is the one fitted on those 80%; it is not refitted on all rows.
#'
#' Rows with a missing predictor are dropped before fitting, as in the paper's runs
#' (randomForest, maxnet and the MLP cannot take them); [predict.sdm_comparators()] returns
#' `NA` for new rows with a missing predictor.
#'
#' The comparators need packages that are only suggested: randomForest, maxnet, mgcv, and
#' torch with rsample for the MLP.
#'
#' @inheritParams fit_tabpfn_sdm
#' @param models Which comparators to fit, any of `"rf"`, `"maxnet"`, `"gam"`, `"mlp"`.
#' @param gam_max_k Upper bound on the GAM smooth basis size. `NULL` gives the paper's rule.
#' @param gam_formula Optional GAM formula (a formula or a string with `occ` on the left), used
#'   instead of the automatic one, e.g. a region formula from [elith_gam_formula()]. Factor
#'   predictors it names must be factors in the data.
#' @param rf_setting Optional random-forest setting: a one-row data frame or list with `mtry`,
#'   `nodesize` and `maxnodes` (`NA` = unlimited), e.g. a row of [rf_grid()] or the `chosen`
#'   setting of [tune_rf()]. `mtry` is capped at the number of predictors. `NULL` (default)
#'   is the paper's RF: randomForest's defaults (`mtry = floor(sqrt(p))`, `nodesize = 1`,
#'   unlimited nodes).
#' @param time_limit Seconds allowed for fitting each model (default 2 hours, or the option
#'   `tabpfnsdm.fit_time_limit`; `Inf` for none). A fit that runs longer stops with an error, so a
#'   caller that records failures (as the paper's runners do) scores it as failed. Added because one
#'   GAM's REML iterations cycled without converging for 12+ hours (Russell 2026-11-17).
#' @param mlp_widths Candidate MLP hidden widths; the paper's are 32, 64 and 128.
#' @param mlp_device `"cpu"` or `"cuda"` for the MLP.
#' @return An object of class `sdm_comparators`: a list of fitted models plus the
#'   information needed to predict.
#' @seealso [predict.sdm_comparators()], [fit_tabpfn_sdm()]
#' @export
#' @examples
#' corpus <- simulate_sdm_corpus()
#' sp <- corpus$species[[1]]
#' if (requireNamespace("randomForest", quietly = TRUE) &&
#'     requireNamespace("mgcv", quietly = TRUE)) {
#'   fits <- fit_comparators(sp$train, models = c("rf", "gam"))
#'   p <- predict(fits, sp$test)
#'   head(p)
#' }
fit_comparators <- function(presences, background = NULL, predictors = NULL,
                            models = c("rf", "maxnet", "gam", "mlp"), gam_max_k = NULL,
                            mlp_widths = c(32L, 64L, 128L), mlp_device = "cpu", seed = 32639L,
                            response = "occ", rf_setting = NULL, gam_formula = NULL,
                            time_limit = getOption("tabpfnsdm.fit_time_limit", 7200)) {
  models <- unique(match.arg(models, c("rf", "maxnet", "gam", "mlp"), several.ok = TRUE))
  tab <- .pb_table(presences, background, predictors, response)
  ok <- stats::complete.cases(tab$x)
  x <- tab$x[ok, , drop = FALSE]
  y <- tab$y[ok]
  if (length(unique(y)) < 2) stop("After dropping rows with missing predictors only one class is left.",
                                  call. = FALSE)
  need <- list(rf = "randomForest", maxnet = "maxnet", gam = "mgcv", mlp = c("torch", "rsample"))
  for (m in models) for (p in need[[m]]) .need(p, m)

  d <- data.frame(occ = factor(ifelse(y == 1L, "yes", "no"), levels = c("no", "yes")), x,
                  check.names = FALSE)
  fits <- lapply(stats::setNames(models, models), function(m) {
    .with_time_limit(time_limit, m, .with_seed(seed, switch(m,
      rf = .fit_rf(d, rf_setting),
      maxnet = .fit_maxnet(d),
      gam = .fit_gam(d, max_k = gam_max_k, formula = gam_formula),
      mlp = .fit_mlp(d, widths = mlp_widths, device = mlp_device)
    )))
  })
  structure(list(fits = fits, predictors = names(x),
                 levels = lapply(x[vapply(x, is.factor, logical(1))], levels),
                 n_presence = sum(y == 1L), n_background = sum(y == 0L),
                 n_dropped_na = sum(!ok), seed = as.integer(seed)),
            class = "sdm_comparators")
}

#' Predict with the classical comparators
#'
#' @param object An `sdm_comparators` fit from [fit_comparators()].
#' @param newdata A data frame with the training predictors, or a `terra` SpatRaster.
#' @param models Which fitted models to predict with (default all).
#' @param ... Unused.
#' @return For a data frame, a data frame with one column of predicted suitability per model
#'   (`NA` where a predictor is missing): probabilities for rf, gam and mlp, the cloglog
#'   output for maxnet. For a raster, a SpatRaster with one layer per model.
#' @export
predict.sdm_comparators <- function(object, newdata, models = names(object$fits), ...) {
  models <- intersect(models, names(object$fits))
  if (inherits(newdata, "SpatRaster")) {
    layers <- lapply(models, \(m) .predict_raster(newdata, object$predictors,
                                                  \(d) predict.sdm_comparators(object, d, m)[[m]]))
    out <- terra::rast(layers)
    names(out) <- models
    return(out)
  }
  nd <- .align_newdata(newdata, object$predictors, object$levels)
  ok <- stats::complete.cases(nd)
  out <- lapply(stats::setNames(models, models), function(m) {
    p <- rep(NA_real_, nrow(nd))
    if (any(ok)) p[ok] <- .predict_one(m, object$fits[[m]], nd[ok, , drop = FALSE])
    p
  })
  as.data.frame(out)
}

#' @export
print.sdm_comparators <- function(x, ...) {
  cat(sprintf("Classical comparators: %s\n", paste(names(x$fits), collapse = ", ")))
  cat(sprintf("  %d presences, %d background, %d predictors; %d rows dropped for missing values\n",
              x$n_presence, x$n_background, length(x$predictors), x$n_dropped_na))
  invisible(x)
}

## Evaluate `expr` (a promise) under an elapsed-time limit. setTimeLimit() is checked at R-level interrupts, which
## mgcv's and maxnet's iteration loops and the MLP's training loop all reach.
.with_time_limit <- function(secs, what, expr) {
  if (is.null(secs) || !is.finite(secs)) return(expr)
  setTimeLimit(elapsed = secs, transient = TRUE)
  on.exit(setTimeLimit(elapsed = Inf), add = TRUE)
  tryCatch(expr, error = function(e) {
    if (grepl("elapsed time limit", conditionMessage(e)))
      stop(sprintf("%s fit stopped at the %g s time limit", what, secs), call. = FALSE)
    stop(e)
  })
}

.need <- function(pkg, what) {
  if (!requireNamespace(pkg, quietly = TRUE)) {
    stop(sprintf("The %s comparator needs the '%s' package: install.packages(\"%s\").", what, pkg, pkg),
         call. = FALSE)
  }
}

.predict_one <- function(m, fit, nd) {
  switch(m,
    rf = as.numeric(stats::predict(fit, nd, type = "prob")[, "yes"]),
    maxnet = as.numeric(stats::predict(fit, nd, type = "cloglog")[, 1]),
    gam = as.numeric(stats::predict(fit, nd, type = "response")),
    mlp = .predict_mlp(fit, nd)
  )
}

## ---- random forest: run_RF_downsamp() -------------------------------------------------------
.fit_rf <- function(d, setting = NULL) {
  n_pres <- sum(d$occ == "yes")
  if (is.null(setting)) {
    return(randomForest::randomForest(formula = occ ~ ., data = d, ntree = 1000,
                                      sampsize = c(no = n_pres, yes = n_pres), replace = TRUE))
  }
  ## run_rf_tune_corpus.R's one(): the grid setting, mtry capped at the predictor count
  p <- ncol(d) - 1L
  mx <- setting[["maxnodes"]]
  randomForest::randomForest(formula = occ ~ ., data = d, ntree = 1000,
                             mtry = min(as.numeric(setting[["mtry"]]), p),
                             nodesize = as.numeric(setting[["nodesize"]]),
                             maxnodes = if (is.null(mx) || is.na(mx)) NULL else as.numeric(mx),
                             sampsize = c(no = n_pres, yes = n_pres), replace = TRUE)
}

## ---- MaxNet: run_maxnet() -------------------------------------------------------------------
## Predictors with a single value in the training rows carry no information and make MaxNet ("logical subscript
## too long") and the automatic GAM formula ("fewer unique covariate combinations than ... degrees of freedom") fail.
## v16 has three such columns for warm-site species (fcf, scd, swe: snow and frost). Russell 2026-11-17: drop them
## for MaxNet and GAM. A fit without constant columns is unchanged.
.drop_constant <- function(d, response = "occ") {
  keep <- vapply(names(d), function(v) v == response || length(unique(d[[v]][!is.na(d[[v]])])) > 1L, logical(1))
  d[, keep, drop = FALSE]
}

.fit_maxnet <- function(d) {
  d <- .drop_constant(d)
  p <- as.numeric(d$occ == "yes")
  x <- d[, setdiff(names(d), "occ"), drop = FALSE]
  ## The paper's MaxNet first (maxnet's default feature classes for the number of presences, regmult 1). When that
  ## fails (glmnet "failed to complete regularization path; model may be infeasible", as for a few species), the
  ## fallback of the nicheflow project (Russell 2026-11-17): the same classes without hinge features, then the default
  ## classes with regmult 2, then 4. A fit that succeeds first time is unchanged; the step used is recorded as the
  ## fit's attribute "maxnet_fallback" ("none", "no_hinge", "regmult_2", "regmult_4").
  np <- sum(p)
  cls <- if (np < 10) "l" else if (np < 15) "lq" else if (np < 80) "lqh" else "lqph"
  steps <- list(none = list(cls, 1), no_hinge = list(gsub("h", "", cls), 1), regmult_2 = list(cls, 2),
                regmult_4 = list(cls, 4))
  if (!grepl("h", cls)) steps$no_hinge <- NULL
  err <- NULL
  for (nm in names(steps)) {
    fit <- tryCatch(maxnet::maxnet(p = p, data = x, f = maxnet::maxnet.formula(p, x, classes = steps[[nm]][[1]]),
                                   regmult = steps[[nm]][[2]]), error = function(e) { err <<- e; NULL })
    if (!is.null(fit)) {
      attr(fit, "maxnet_fallback") <- nm
      if (nm != "none") message("MaxNet fallback used: ", nm, " (default fit failed: ", conditionMessage(err), ")")
      return(fit)
    }
  }
  stop(err)
}

## ---- GAM: make_auto_gam_formula() + run_GAM() -------------------------------------------------

#' The paper's automatic GAM formula
#'
#' A thin-plate smooth per numeric predictor and a parametric term per factor. The basis
#' size is `min(max_k, max(3, n_unique - 1))`, with `max_k` 5 when there are more than 12
#' predictors and 10 otherwise (`make_auto_gam_formula()` in the paper's code). A numeric
#' predictor with fewer distinct values than that basis size (two values, say) gets a linear
#' term instead, since mgcv cannot fit the smooth.
#'
#' @param data Training data frame including `occ`.
#' @param max_k Upper bound on the basis size, or `NULL` for the rule above.
#' @return A formula.
#' @export
#' @examples
#' sdm_gam_formula(simulate_sdm_corpus()$species[[1]]$train)
sdm_gam_formula <- function(data, max_k = NULL) {
  x <- data[, setdiff(names(data), .id_cols), drop = FALSE]
  if (is.null(max_k)) max_k <- if (ncol(x) > 12) 5L else 10L
  terms <- vapply(names(x), function(v) {
    col <- x[[v]]
    if (is.factor(col) || is.character(col)) return(v)
    nu <- length(unique(col))
    k <- min(max_k, max(3, nu - 1))
    ## fewer distinct values than the basis needs: mgcv cannot fit the smooth, so a linear term (Russell
    ## 2026-11-17). A fit with no such predictor is unchanged.
    if (nu < k) return(v)
    sprintf("s(%s, k = %d)", v, k)
  }, character(1))
  stats::as.formula(paste("occ ~", paste(terms, collapse = " + ")), env = globalenv())
}

.fit_gam <- function(d, max_k = NULL, formula = NULL) {
  if (is.null(formula)) d <- .drop_constant(d)   # a fixed formula names its own terms
  f <- if (is.null(formula)) sdm_gam_formula(d, max_k = max_k) else
    stats::as.formula(if (inherits(formula, "formula")) deparse1(formula) else formula, env = globalenv())
  dd <- d
  dd$occ <- as.numeric(d$occ == "yes")
  n_pres <- sum(dd$occ == 1)
  n_bg <- sum(dd$occ == 0)
  dd$.wt <- ifelse(dd$occ == 1, 1, n_pres / n_bg)
  mgcv::gam(formula = f, data = dd, family = stats::binomial(link = "logit"),
            weights = .wt, method = "REML")
}

#' Elith et al.'s GAM formula for a region of their benchmark
#'
#' The region formulas of Elith et al. (2020, Ecological Monographs, doi:10.1002/ecm.1486,
#' Supplement), which the submitted paper used for the GAM on that benchmark
#' (`get_region_gam_forms()` in its code): a smooth with mgcv's default basis per continuous
#' covariate, and the categorical covariates as parametric terms. NZ leaves out `toxicats`;
#' NSW enters `soilfert` and `disturb` linearly.
#'
#' @param region One of `"AWT"`, `"CAN"`, `"NSW"`, `"NZ"`, `"SA"`, `"SWI"` (any case).
#' @return A formula string, `"occ ~ ..."`.
#' @export
#' @examples
#' elith_gam_formula("NZ")
elith_gam_formula <- function(region) {
  sm <- function(v) paste(sprintf("s(%s)", v), collapse = " + ")
  f <- list(
    AWT = sm(c("bc04", "bc05", "bc06", "bc12", "bc15", "slope", "topo", "tri")),
    CAN = paste(sm(c("alt", "asp2", "ontprec", "ontslp", "onttemp", "watdist")), "+ ontveg"),
    NSW = paste(sm(c("cti", "mi", "rainann", "raindq", "rugged", "soildepth", "solrad", "tempann", "topo")),
                "+ soilfert + disturb + vegsys"),
    NZ = paste(sm(c("deficit", "hillshade", "mas", "mat", "r2pet", "slope", "sseas", "tseas", "vpd")), "+ age"),
    SA = sm(c("sabio12", "sabio15", "sabio17", "sabio18", "sabio2", "sabio4", "sabio5", "sabio6")),
    SWI = paste(sm(c("bcc", "ccc", "ddeg", "nutri", "pday", "precyy", "sfroyy", "slope", "sradyy", "swb", "topo")),
                "+ calc")
  )
  r <- toupper(region)
  if (!r %in% names(f)) stop("Unknown Elith et al. region: ", region, call. = FALSE)
  paste("occ ~", f[[r]])
}

## ---- MLP: run_MLP() ---------------------------------------------------------------------------
.mlp_design <- function(x, ref = NULL) {
  mm <- stats::model.matrix(~ . - 1, data = x)
  if (is.null(ref)) {
    keep <- apply(mm, 2, \(v) stats::sd(v) > 0)
    return(mm[, keep, drop = FALSE])
  }
  miss <- setdiff(ref, colnames(mm))
  if (length(miss)) mm <- cbind(mm, matrix(0, nrow(mm), length(miss), dimnames = list(NULL, miss)))
  mm[, ref, drop = FALSE]
}

.mlp_net <- function(n_in, width, p_drop = 0.3) {
  torch::nn_sequential(
    torch::nn_linear(n_in, width), torch::nn_batch_norm1d(width), torch::nn_relu(), torch::nn_dropout(p_drop),
    torch::nn_linear(width, width %/% 2), torch::nn_batch_norm1d(width %/% 2), torch::nn_relu(),
    torch::nn_dropout(p_drop), torch::nn_linear(width %/% 2, 2)
  )
}

.mlp_train_one <- function(x_tr, y_tr, x_va, y_va, width, epochs = 200, patience = 20,
                           lr = 1e-3, weight_decay = 1e-4, device = "cpu") {
  torch::torch_manual_seed(32639)
  net <- .mlp_net(ncol(x_tr), width)$to(device = device)
  opt <- torch::optim_adam(net$parameters, lr = lr, weight_decay = weight_decay)
  cnt <- c(sum(y_tr == 0), sum(y_tr == 1))
  w <- torch::torch_tensor(as.numeric(sum(cnt) / (2 * pmax(cnt, 1))), dtype = torch::torch_float(),
                           device = device)
  lossfn <- torch::nn_cross_entropy_loss(weight = w)
  xt <- torch::torch_tensor(x_tr, dtype = torch::torch_float(), device = device)
  yt <- torch::torch_tensor(y_tr + 1L, dtype = torch::torch_long(), device = device)
  xv <- torch::torch_tensor(x_va, dtype = torch::torch_float(), device = device)
  n <- nrow(x_tr)
  bs <- max(32L, min(256L, n %/% 4L))
  best_auc <- -Inf
  best_state <- NULL
  since <- 0
  for (ep in seq_len(epochs)) {
    net$train()
    perm <- sample.int(n)
    for (st in seq(1, n, by = bs)) {
      idx <- perm[st:min(st + bs - 1, n)]
      if (length(idx) < 2) next
      opt$zero_grad()
      l <- lossfn(net(xt[idx, , drop = FALSE]), yt[idx])
      l$backward()
      opt$step()
    }
    net$eval()
    pv <- torch::with_no_grad(as.numeric(torch::nnf_softmax(net(xv), dim = 2)[, 2]$to(device = "cpu")))
    auc <- if (length(unique(y_va)) < 2) NA_real_ else .roc_auc(y_va, pv)
    if (!is.na(auc) && auc > best_auc) {
      best_auc <- auc
      best_state <- lapply(net$state_dict(), \(t) t$clone())
      since <- 0
    } else {
      since <- since + 1
      if (since >= patience) break
    }
  }
  if (!is.null(best_state)) net$load_state_dict(best_state)
  net$eval()
  list(net = net, val_auc = best_auc, width = width)
}

.fit_mlp <- function(d, widths = c(32L, 64L, 128L), device = "cpu") {
  x_df <- d[, setdiff(names(d), "occ"), drop = FALSE]
  x <- .mlp_design(x_df)
  y <- as.integer(d$occ) - 1L
  vs <- rsample::initial_split(data.frame(i = seq_along(y), y = factor(y)), prop = 0.8, strata = y)
  i_tr <- rsample::training(vs)$i
  i_va <- rsample::testing(vs)$i
  if (length(unique(y[i_tr])) < 2 || length(unique(y[i_va])) < 2) {
    stop("MLP: the validation split lacks one class.", call. = FALSE)
  }
  mu <- colMeans(x[i_tr, , drop = FALSE])
  sdv <- apply(x[i_tr, , drop = FALSE], 2, stats::sd)
  sdv[sdv == 0] <- 1
  z <- function(m) sweep(sweep(m, 2, mu, "-"), 2, sdv, "/")
  try(torch::torch_set_num_threads(1L), silent = TRUE)
  cands <- lapply(widths, \(w) .mlp_train_one(z(x[i_tr, , drop = FALSE]), y[i_tr],
                                               z(x[i_va, , drop = FALSE]), y[i_va],
                                               width = w, device = device))
  best <- cands[[which.max(vapply(cands, \(c) c$val_auc, numeric(1)))]]
  structure(list(net = best$net, width = best$width, val_auc = best$val_auc, columns = colnames(x),
                 mu = mu, sd = sdv, device = device), class = "sdm_mlp")
}

.predict_mlp <- function(fit, nd) {
  m <- .mlp_design(nd, ref = fit$columns)
  m <- sweep(sweep(m, 2, fit$mu, "-"), 2, fit$sd, "/")
  tt <- torch::torch_tensor(m, dtype = torch::torch_float(), device = fit$device)
  torch::with_no_grad(as.numeric(torch::nnf_softmax(fit$net(tt), dim = 2)[, 2]$to(device = "cpu")))
}
