#' tabpfnsdm: species distribution modelling with TabPFN
#'
#' Default TabPFN for presence-background data as a balanced subsample ensemble
#' ([fit_tabpfn_sdm()], or the parsnip model [tabpfn_sdm()] for tidymodels), the classical
#' comparators with the paper's settings ([fit_comparators()]), scoring against
#' presence-absence surveys ([score_sdm()]), spatial block cross-validation over survey
#' sites ([block_cv_folds()]) and the joint mixed model used to compare models across
#' datasets ([compare_models()]).
#'
#' Python (for TabPFN) is set up on first use, never when the package loads.
#'
#' @keywords internal
"_PACKAGE"

#' @importFrom stats predict update
#' @importFrom utils globalVariables
NULL

utils::globalVariables(".wt")   # a column name in .fit_gam()'s weights argument
