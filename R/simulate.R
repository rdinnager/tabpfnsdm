#' Simulate a small presence-background corpus with survey test data
#'
#' A toy corpus in the shape of the paper's benchmark, for examples and tests: each species
#' has presence-only records with background points for training, and an independent
#' presence-absence survey for testing, all with coordinates for block cross-validation.
#'
#' Points fall in a 4 by 3 degree box in central Europe (about 300 by 330 km, so many 50 km
#' blocks). Five predictors (`bio1` to `bio5`) are smooth functions of position plus noise.
#' Each species has a Gaussian niche on two of them; its survey sites are present with
#' probability equal to its suitability, and its presence records are drawn in proportion
#' to suitability times a sampling bias that favours the west of the box, as presence-only
#' data typically are.
#'
#' @param n_species Number of species.
#' @param n_presence Presence records per species.
#' @param n_background Background points per species.
#' @param n_sites Survey sites per species.
#' @param seed Random seed.
#' @return A list with `species`, a named list with one element per species, each holding
#'   `train` (data frame: `occ` 1/0 and `bio1`-`bio5`), `test` (the same, at survey sites),
#'   and `train_xy` and `test_xy` (data frames of `lon` and `lat`, row-aligned with `train`
#'   and `test`).
#' @export
#' @examples
#' corpus <- simulate_sdm_corpus()
#' str(corpus$species$sp1$train)
#' table(corpus$species$sp1$test$occ)
simulate_sdm_corpus <- function(n_species = 3L, n_presence = 60L, n_background = 300L,
                                n_sites = 200L, seed = 32639L) {
  .with_seed(seed, {
    env <- function(lon, lat) {
      n <- length(lon)
      u <- (lon - 10) / 4
      v <- (lat - 45) / 3
      data.frame(bio1 = 12 - 6 * v + 2 * sin(3 * u) + stats::rnorm(n, sd = 0.3),
                 bio2 = 8 + 4 * u + stats::rnorm(n, sd = 0.3),
                 bio3 = 600 + 300 * u * v + 150 * cos(4 * v) + stats::rnorm(n, sd = 20),
                 bio4 = stats::rnorm(n, 0, 1) + 2 * u,
                 bio5 = 100 * (1 - v)^2 + stats::rnorm(n, sd = 5))
    }
    species <- lapply(seq_len(n_species), function(s) {
      mu <- c(stats::runif(1, 7, 15), stats::runif(1, 6, 10))
      sdv <- c(stats::runif(1, 1.5, 3), stats::runif(1, 1, 2))
      suit <- function(e) exp(-0.5 * (((e$bio1 - mu[1]) / sdv[1])^2 + ((e$bio2 - mu[2]) / sdv[2])^2))
      ## candidate cells for presence records, drawn by suitability x westward sampling bias
      cand_lon <- stats::runif(5000, 10, 14)
      cand_lat <- stats::runif(5000, 45, 48)
      ce <- env(cand_lon, cand_lat)
      w <- suit(ce) * exp(-0.6 * (cand_lon - 10))
      pick <- sample.int(5000, n_presence, prob = w)
      bg_lon <- stats::runif(n_background, 10, 14)
      bg_lat <- stats::runif(n_background, 45, 48)
      be <- env(bg_lon, bg_lat)
      site_lon <- stats::runif(n_sites, 10, 14)
      site_lat <- stats::runif(n_sites, 45, 48)
      se <- env(site_lon, site_lat)
      occ_site <- stats::rbinom(n_sites, 1, pmin(0.95, suit(se)))
      if (length(unique(occ_site)) < 2) occ_site[1:2] <- c(0L, 1L)
      list(
        train = data.frame(occ = c(rep(1L, n_presence), rep(0L, n_background)),
                           rbind(ce[pick, ], be), row.names = NULL),
        test = data.frame(occ = as.integer(occ_site), se, row.names = NULL),
        train_xy = data.frame(lon = c(cand_lon[pick], bg_lon), lat = c(cand_lat[pick], bg_lat)),
        test_xy = data.frame(lon = site_lon, lat = site_lat)
      )
    })
    names(species) <- paste0("sp", seq_len(n_species))
    list(species = species)
  }, default_kind = TRUE)
}
