#' Split a dataset's species into finetuning and set-aside species
#'
#' The paper's species split, drawn once per dataset before any finetuning: the set-aside
#' species touch the weights of no finetuned model, and every comparison with finetuned TabPFN
#' is made on them. Two rules:
#'
#' * **`"random"`** (the survey corpora and SAGE): after `set.seed(seed)`,
#'   `sample.int(n, max(2, round(frac * n)))` of the `n` species (in the order given) are set
#'   aside as `"validation"`; the rest are `"finetune"`.
#' * **`"stratified"`** (the Elith et al. benchmark; `TabPFN-SDM/R/make_species_split.R`):
#'   a three-way split, `ceiling(0.625 n)` finetune, `ceiling(0.075 n)` validation and the rest
#'   test, stratified by `region` and by presence-count tercile within region. Species are
#'   ordered by region, presence count and name, given terciles within region and a uniform
#'   draw; within each stratum they are laid out at evenly spaced positions
#'   `(j - 0.5) / n_stratum` in the order of the draw, and all species, ranked by position, are cut
#'   into the three groups, so every stratum is split within half a species of proportionally.
#'
#' Draws use R's default generator whatever the caller has set.
#'
#' @param species Species names, in the order the draw uses.
#' @param method `"random"` or `"stratified"`.
#' @param frac Share set aside under `"random"`.
#' @param n_pres,region Presence count and region of each species (for `"stratified"`).
#' @param finetune_frac,val_frac Shares of the `"stratified"` split.
#' @param n_terciles Size classes within region.
#' @param seed Seed of the draw.
#' @return A data frame with `species` and `role` (`"finetune"`, `"validation"`, and for the
#'   stratified split `"test"`), plus `region`, `n_pres`, `tercile` and `stratum` for the
#'   stratified split, in the order of `species`.
#' @export
#' @examples
#' table(species_split(paste0("sp", 1:40))$role)
#' s <- species_split(paste0("sp", 1:60), "stratified", n_pres = rpois(60, 50),
#'                    region = rep(c("A", "B", "C"), 20))
#' table(s$region, s$role)
species_split <- function(species, method = c("random", "stratified"), frac = 0.15, n_pres = NULL, region = NULL,
                          finetune_frac = 0.625, val_frac = 0.075, n_terciles = 3L, seed = 32639L) {
  method <- match.arg(method)
  species <- as.character(species)
  n <- length(species)
  if (anyDuplicated(species)) stop("`species` has duplicated names.", call. = FALSE)
  if (method == "random") {
    if (n < 3) stop("Too few species to set any aside.", call. = FALSE)
    vi <- .with_seed(seed, sample.int(n, max(2L, round(frac * n))), default_kind = TRUE)
    role <- rep("finetune", n)
    role[vi] <- "validation"
    return(data.frame(species = species, role = role))
  }
  if (is.null(n_pres) || is.null(region) || length(n_pres) != n || length(region) != n) {
    stop("The stratified split needs `n_pres` and `region` for every species.", call. = FALSE)
  }
  n_ft <- ceiling(n * finetune_frac)
  n_val <- ceiling(n * val_frac)
  n_test <- n - n_ft - n_val
  if (n_test < 1) stop("No species left for the test group.", call. = FALSE)
  d <- data.frame(idx = seq_len(n), species = species, region = as.character(region), n_pres = as.numeric(n_pres))
  d <- d[order(d$region, d$n_pres, d$species), ]
  d$tercile <- stats::ave(d$n_pres, d$region, FUN = \(x) .ntile(x, n_terciles))
  d$stratum <- paste0(d$region, "_t", d$tercile)
  d$u <- .with_seed(seed, stats::runif(n), default_kind = TRUE)
  d <- d[order(d$stratum, d$u), ]
  d$p <- stats::ave(seq_len(n), d$stratum, FUN = \(i) (seq_along(i) - 0.5) / length(i))
  d <- d[order(d$p, d$u), ]
  d$role <- rep(c("finetune", "validation", "test"), times = c(n_ft, n_val, n_test))
  d <- d[order(d$idx), c("species", "role", "region", "n_pres", "tercile", "stratum")]
  rownames(d) <- NULL
  d
}
