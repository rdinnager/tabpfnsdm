#' Default TabPFN as a tidymodels (parsnip) model
#'
#' `tabpfn_sdm()` declares the paper's default TabPFN, the balanced subsample ensemble of
#' [fit_tabpfn_sdm()], as a parsnip classification model with the engine `"tabpfnsdm"`, so it
#' can be used anywhere a parsnip model can: in a `workflows::workflow()` with a recipe,
#' tuned with `tune`, resampled, or used as the model behind ENMTools 2.0 and tidysdm.
#'
#' The outcome must be a factor with two levels, one of which is the presence class. It is
#' found by name: a level called `"present"`, `"presence"`, `"yes"`, `"1"` or `"TRUE"`
#' (tidysdm's `sdm_data` uses `"absent"`/`"present"`, so presence is its second level).
#' For any other coding, name it with the engine argument `presence_level`, e.g.
#' `set_engine("tabpfnsdm", presence_level = "pres")`. The package never guesses the
#' presence class from level order.
#'
#' Probability predictions (`type = "prob"`) give the ensemble's presence probability and its
#' complement, in columns named `.pred_<level>`; class predictions (`type = "class"`) call
#' presence where that probability is at least 0.5.
#'
#' **ENMTools 2.0** (`enmtools.tidy(species, env, model = tabpfn_sdm())`) codes its outcome
#' `presence` as levels `"0"`/`"1"` and reads suitability from `.pred_1`; that works as is.
#' The engine takes no case weights (TabPFN has no loss to weight at inference, and the
#' balanced ensemble does the balancing), so ENMTools switches its default weights off for it.
#' The fitted classifier is built on the first prediction and reused, which matters because
#' ENMTools predicts many times per fit (raster blocks, evaluation, marginal plots).
#'
#' Engine arguments (passed through `parsnip::set_engine()`) are those of
#' [fit_tabpfn_sdm()]: `n_background`, `checkpoint` (default `"v3_default"`), `categorical`,
#' `device`, `seed`, `weights` (finetuned weights), plus `presence_level`.
#'
#' @param mode Only `"classification"`.
#' @param engine Only `"tabpfnsdm"`.
#' @param n_estimators Number of ensemble members (balanced subsamples); the paper uses 16.
#'   Tunable (`dials::trees()`).
#' @return A parsnip model specification of class `tabpfn_sdm`.
#' @export
#' @examples
#' if (requireNamespace("parsnip", quietly = TRUE)) {
#'   spec <- tabpfn_sdm(n_estimators = 16)
#'   spec
#'   \dontrun{
#'   # Needs Python with tabpfn and the TabPFN-3 weights:
#'   sp <- simulate_sdm_corpus()$species[[1]]
#'   train <- sp$train
#'   train$occ <- factor(ifelse(train$occ == 1, "present", "absent"))
#'   fit <- parsnip::fit(spec, occ ~ ., data = train)
#'   predict(fit, sp$test, type = "prob")
#'   }
#' }
tabpfn_sdm <- function(mode = "classification", engine = "tabpfnsdm", n_estimators = NULL) {
  if (!identical(mode, "classification")) stop("`mode` must be \"classification\".", call. = FALSE)
  .register_tabpfn_sdm()
  args <- list(n_estimators = rlang::enquo(n_estimators))
  parsnip::new_model_spec("tabpfn_sdm", args = args, eng_args = NULL, mode = mode,
                          user_specified_mode = !missing(mode), method = NULL, engine = engine,
                          user_specified_engine = !missing(engine))
}

#' @rdname tabpfn_sdm
#' @param object A `tabpfn_sdm` model specification.
#' @param parameters A one-row tibble of parameter values, or `NULL`.
#' @param fresh Replace all arguments rather than updating the given ones.
#' @param ... Not used.
#' @export
update.tabpfn_sdm <- function(object, parameters = NULL, n_estimators = NULL, fresh = FALSE, ...) {
  args <- list(n_estimators = rlang::enquo(n_estimators))
  parsnip::update_spec(object = object, parameters = parameters, args_enquo_list = args,
                       fresh = fresh, cls = "tabpfn_sdm", ...)
}

#' parsnip's fit and predict hooks for the "tabpfnsdm" engine
#'
#' Called by parsnip; use [tabpfn_sdm()] instead. `tabpfn_sdm_fit_xy()` fits from a predictor
#' data frame `x` and a two-level factor `y`; the predict functions return what parsnip
#' expects for `type = "prob"` (a data frame with one column per level) and
#' `type = "class"` (a factor).
#'
#' @param x Predictor data frame.
#' @param y Two-level factor outcome.
#' @param n_estimators,n_background,checkpoint,categorical,device,seed,weights See [fit_tabpfn_sdm()].
#' @param presence_level The level of `y` that means presence, when it is not one of the
#'   names recognised by [tabpfn_sdm()].
#' @param object A fit returned by `tabpfn_sdm_fit_xy()`.
#' @param new_data Predictor data frame.
#' @return `tabpfn_sdm_fit_xy()`: a `tabpfn_sdm_fit`. The predict functions: see above.
#' @keywords internal
#' @export
tabpfn_sdm_fit_xy <- function(x, y, n_estimators = 16L, n_background = NULL,
                              checkpoint = "v3_default", categorical = NULL, device = "auto",
                              seed = 32639L, presence_level = NULL, weights = NULL) {
  if (is.data.frame(y)) y <- y[[1]]   # parsnip's data.frame interface can pass y this way
  if (!is.factor(y)) y <- factor(y)
  lv <- levels(y)
  if (length(lv) != 2L) stop("tabpfn_sdm needs a two-level outcome (presence and background).", call. = FALSE)
  pres <- presence_level %||% .presence_level(lv)
  if (!pres %in% lv) stop("`presence_level` \"", pres, "\" is not a level of the outcome (",
                          paste(lv, collapse = ", "), ").", call. = FALSE)
  d <- .drop_geometry(x)
  if (".occ" %in% names(d)) stop("A predictor is called `.occ`; rename it.", call. = FALSE)
  d$.occ <- as.integer(y == pres)
  fit <- fit_tabpfn_sdm(d, predictors = setdiff(names(d), ".occ"), checkpoint = checkpoint,
                        n_estimators = n_estimators %||% 16L, n_background = n_background,
                        categorical = categorical, device = device, seed = seed, response = ".occ",
                        weights = weights)
  fit$outcome_levels <- lv
  fit$presence_level <- pres
  fit
}

#' @rdname tabpfn_sdm_fit_xy
#' @export
tabpfn_sdm_predict_prob <- function(object, new_data) {
  p <- predict.tabpfn_sdm_fit(object, .drop_geometry(new_data))
  lv <- object$outcome_levels
  cols <- lapply(lv, \(l) if (l == object$presence_level) p else 1 - p)
  out <- as.data.frame(stats::setNames(cols, lv), check.names = FALSE)
  names(out) <- lv
  out
}

#' @rdname tabpfn_sdm_fit_xy
#' @export
tabpfn_sdm_predict_class <- function(object, new_data) {
  p <- predict.tabpfn_sdm_fit(object, .drop_geometry(new_data))
  lv <- object$outcome_levels
  factor(ifelse(p >= 0.5, object$presence_level, setdiff(lv, object$presence_level)), levels = lv)
}

.presence_level <- function(lv) {
  hit <- lv[tolower(lv) %in% c("present", "presence", "yes", "1", "true")]
  if (length(hit) != 1L) {
    stop("Cannot tell which outcome level is presence (levels: ", paste(lv, collapse = ", "),
         "). Name it: set_engine(\"tabpfnsdm\", presence_level = \"...\").", call. = FALSE)
  }
  hit
}

#' Register the parsnip model and the "tabpfnsdm" engine
#'
#' Registration is lazy (on the first call to [tabpfn_sdm()]) and additive, not done in `.onLoad`. The
#' development branch of ENMTools registers a parsnip model with the same name, `tabpfn_sdm`, when it loads
#' and fails if one already exists. Registering lazily lets the two packages load in either order; if
#' ENMTools' model is already there, only this package's engine is added to it.
#' @noRd
.register_tabpfn_sdm <- function() {
  m <- "tabpfn_sdm"
  e <- "tabpfnsdm"
  env <- parsnip::get_model_env()
  if (!m %in% env$models) {
    parsnip::set_new_model(m)
  }
  modes <- env[[paste0(m, "_modes")]]
  if (!"classification" %in% modes) parsnip::set_model_mode(m, "classification")
  engines <- env[[m]]
  if (!is.null(engines) && any(engines$engine == e & engines$mode == "classification")) {
    return(invisible(FALSE))
  }
  parsnip::set_model_engine(m, "classification", e)
  parsnip::set_dependency(m, e, pkg = "tabpfnsdm", mode = "classification")
  parsnip::set_model_arg(model = m, eng = e, parsnip = "n_estimators", original = "n_estimators",
                         func = list(pkg = "dials", fun = "trees"), has_submodel = FALSE)
  parsnip::set_fit(model = m, eng = e, mode = "classification",
                   value = list(interface = "data.frame", protect = c("x", "y"),
                                func = c(pkg = "tabpfnsdm", fun = "tabpfn_sdm_fit_xy"),
                                defaults = list()))
  parsnip::set_encoding(model = m, eng = e, mode = "classification",
                        options = list(predictor_indicators = "none", compute_intercept = FALSE,
                                       remove_intercept = FALSE, allow_sparse_x = FALSE))
  parsnip::set_pred(model = m, eng = e, mode = "classification", type = "class",
                    value = list(pre = NULL, post = NULL,
                                 func = c(pkg = "tabpfnsdm", fun = "tabpfn_sdm_predict_class"),
                                 args = list(object = quote(object$fit), new_data = quote(new_data))))
  parsnip::set_pred(model = m, eng = e, mode = "classification", type = "prob",
                    value = list(pre = NULL, post = NULL,
                                 func = c(pkg = "tabpfnsdm", fun = "tabpfn_sdm_predict_prob"),
                                 args = list(object = quote(object$fit), new_data = quote(new_data))))
  invisible(TRUE)
}

.onLoad <- function(libname, pkgname) {
  invisible(NULL)  # the parsnip model is registered lazily by tabpfn_sdm(); see .register_tabpfn_sdm()
}
