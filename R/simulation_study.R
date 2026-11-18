#' Build the land mask the simulator needs on the CHELSA grid
#'
#' CHELSA's bioclimatic layers cover the oceans with sea-surface climate and declare no usable missing value,
#' so land has to come from elsewhere. Land is a cell where CHELSA's own elevation model is non-zero (which on
#' its own drops low coastal land such as the Netherlands) or WorldClim has data (a true land mask, but on a
#' 5-arc-minute grid), resampled by nearest neighbour onto the CHELSA grid.
#'
#' @param dem CHELSA's elevation model on the bioclim grid (`dem_latlong.sdat`).
#' @param worldclim Any WorldClim 2.1 5-arc-minute layer (e.g. `wc2.1_5m_bio_1.tif`).
#' @param out Output GeoTIFF (1 = land).
#' @return `out`, invisibly.
#' @export
sim_land_mask <- function(dem, worldclim, out) {
  d <- terra::rast(dem); wc <- terra::rast(worldclim)
  wc_on <- terra::resample(!is.na(wc), d, method = "near")
  land <- (d != 0) | (wc_on == 1)
  names(land) <- "land"
  tmp <- sub("[.]tif$", ".tmp.tif", out)
  terra::writeRaster(land, tmp, overwrite = TRUE, datatype = "INT1U", gdal = c("COMPRESS=DEFLATE", "TILED=YES"))
  if (!file.exists(tmp) || file.size(tmp) == 0) stop("empty write: ", tmp)
  file.rename(tmp, out)
  invisible(out)
}

#' Simulated species in the form the benchmark functions take
#'
#' @param sims Species from [simulate_species_set()].
#' @param source Label for the set (e.g. `"sim_hub"`).
#' @return A named list of species, each with `train` (biased presences and background), `test` (the survey),
#'   `holdout` (the biased hold-out), `train_xy`, `test_xy`, `holdout_xy`, `source`, `bias_strength`.
#' @export
sim_study_species <- function(sims, source) {
  strip <- function(d) { attr(d, "coords") <- NULL; d }
  out <- lapply(sims, function(s) list(
    train = strip(s$train), test = strip(s$test_independent), holdout = strip(s$test_holdout),
    train_xy = attr(s$train, "coords"), test_xy = attr(s$test_independent, "coords"),
    holdout_xy = attr(s$test_holdout, "coords"), source = source, bias_strength = s$meta$bias_strength))
  names(out) <- vapply(sims, `[[`, character(1), "id")
  out
}

#' The simulated-bias difference-in-differences
#'
#' For each simulated species, the change in ROC-AUC from default to finetuned TabPFN on the independent survey
#' minus the change on the biased hold-out. Positive when finetuning moves the model toward the truth and away
#' from the bias. Summarised overall and by bias strength, with normal 95% intervals across species, and the
#' slope of the difference on bias strength.
#'
#' @param scores Long scores (`species`, `regime`, `model`, `metric`, `value`) with regimes `"survey"` and
#'   `"holdout_biased"` and models `reference` and `finetuned`.
#' @param bias A data frame of `species`, `bias_strength` and optionally `arm`.
#' @param metric Metric to use.
#' @param reference,finetuned Model labels.
#' @return A list: `species` (one row per species: the two changes and their difference), `by_level`,
#'   `overall`, `slope` (by arm when `arm` is given).
#' @export
sim_did <- function(scores, bias, metric = "roc_auc", reference = "default", finetuned = "sim_finetuned") {
  s <- scores[scores$metric == metric & scores$model %in% c(reference, finetuned) &
                scores$regime %in% c("survey", "holdout_biased"), ]
  key <- paste(s$species, s$regime, sep = "|")
  wide <- tapply(s$value, list(key, s$model), mean)
  ch <- wide[, finetuned] - wide[, reference]
  sp <- sub("[|].*", "", names(ch)); rg <- sub(".*[|]", "", names(ch))
  d <- data.frame(species = unique(sp))
  d$survey <- ch[match(paste(d$species, "survey", sep = "|"), names(ch))]
  d$holdout <- ch[match(paste(d$species, "holdout_biased", sep = "|"), names(ch))]
  d <- d[is.finite(d$survey) & is.finite(d$holdout), ]
  d$did <- d$survey - d$holdout
  d <- merge(d, bias, by = "species")
  if (is.null(d$arm)) d$arm <- "all"
  summ <- function(x) {
    n <- length(x); m <- mean(x); se <- stats::sd(x) / sqrt(n)
    c(n = n, mean = m, lo = m - 1.96 * se, hi = m + 1.96 * se)
  }
  grp <- function(by) {
    g <- split(d, d[by], drop = TRUE)
    do.call(rbind, lapply(names(g), function(k) {
      x <- g[[k]]
      cbind(x[1, by, drop = FALSE],
            stats::setNames(as.data.frame(t(summ(x$survey))), c("n", "survey", "survey_lo", "survey_hi")),
            stats::setNames(as.data.frame(t(summ(x$holdout))[, c("mean", "lo", "hi"), drop = FALSE]), c("holdout", "holdout_lo", "holdout_hi")),
            stats::setNames(as.data.frame(t(summ(x$did))[, c("mean", "lo", "hi"), drop = FALSE]), c("did", "did_lo", "did_hi")))
    }))
  }
  slope <- do.call(rbind, lapply(split(d, d$arm), function(x) {
    f <- stats::lm(did ~ bias_strength, x)
    cf <- summary(f)$coefficients
    data.frame(arm = x$arm[1], slope = cf[2, 1], slope_lo = stats::confint(f)[2, 1],
               slope_hi = stats::confint(f)[2, 2], p = cf[2, 4], n = nrow(x))
  }))
  list(species = d, by_level = grp(c("arm", "bias_strength")), overall = grp("arm"), slope = slope)
}
