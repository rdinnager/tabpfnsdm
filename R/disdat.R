#' Predictors of the Elith et al. (2020) benchmark, by region
#'
#' The predictor set used for each region of the `disdat` benchmark, as in the
#' submitted paper and in Valavi et al. (2022).
#'
#' @return A named list of character vectors, one per region.
#' @export
#' @examples
#' disdat_covariates()$NZ
disdat_covariates <- function() {
  list(
    AWT = c("bc04", "bc05", "bc06", "bc12", "bc15", "slope", "topo", "tri"),
    CAN = c("alt", "asp2", "ontprec", "ontslp", "onttemp", "ontveg", "watdist"),
    NSW = c("cti", "disturb", "mi", "rainann", "raindq", "rugged", "soildepth", "soilfert", "solrad",
            "tempann", "topo", "vegsys"),
    NZ = c("age", "deficit", "hillshade", "mas", "mat", "r2pet", "slope", "sseas", "toxicats", "tseas", "vpd"),
    SA = c("sabio12", "sabio15", "sabio17", "sabio18", "sabio2", "sabio4", "sabio5", "sabio6"),
    SWI = c("bcc", "calc", "ccc", "ddeg", "nutri", "pday", "precyy", "sfroyy", "slope", "sradyy", "swb", "topo")
  )
}

#' Categorical predictors of the Elith et al. (2020) benchmark
#' @return A character vector.
#' @export
disdat_categoricals <- function() c("ontveg", "vegsys", "toxicats", "age", "calc")

## The presence-absence survey of one region, long (one row per site x species), with its predictors.
.disdat_pa <- function(region) {
  groups <- switch(region, NSW = c("ba", "db", "nb", "ot", "ou", "rt", "ru", "sr"),
                   AWT = c("bird", "plant"), list(NULL))
  one <- function(g) {
    pa <- disdat::disPa(region, g)
    spp <- grep(paste0("^", tolower(region)), names(pa), value = TRUE)
    long <- data.frame(siteid = rep(pa$siteid, times = length(spp)),
                       x = rep(pa$x, times = length(spp)), y = rep(pa$y, times = length(spp)),
                       spid = rep(spp, each = nrow(pa)),
                       pa = unlist(pa[spp], use.names = FALSE))
    ## pivot_longer() orders rows by site, then species; keep that order
    long <- long[order(match(long$siteid, pa$siteid), match(long$spid, spp)), ]
    env <- disdat::disEnv(region, g)
    env <- env[, setdiff(names(env), c("x", "y", "group")), drop = FALSE]
    out <- merge(long, env, by = "siteid", all.x = TRUE, sort = FALSE)
    out[order(match(out$siteid, pa$siteid), match(out$spid, spp)), ]
  }
  do.call(rbind, lapply(groups, one))
}

#' Build the Elith et al. (2020) benchmark from the `disdat` package
#'
#' Reproduces, from the raw data in the `disdat` package, the per-species training and test
#' tables the paper uses: for each species, its presence records with the region's background
#' points as training data, and the region's presence-absence survey as test data, on the
#' region's predictors. Categorical predictors are factors; the numeric predictors are
#' transformed as in the submitted paper (zero-variance columns dropped, Yeo-Johnson, then
#' centred and scaled), with the transformation estimated on the training table alone and
#' applied unchanged to the survey.
#'
#' @param regions Regions to build; the default is all six.
#' @return A list with `species` (species ids), `train` and `test` (lists of data frames, one per
#'   species: `occ`, a factor with levels `no`/`yes`, then the predictors), `train_xy` and
#'   `test_xy` (lists of data frames of `lon`/`lat`, plus `site` for the survey, row-aligned with
#'   `train` and `test`; WGS84), and `region` (one per species).
#' @export
build_disdat_benchmark <- function(regions = c("AWT", "NSW", "CAN", "NZ", "SA", "SWI")) {
  for (p in c("disdat", "recipes", "sf")) {
    if (!requireNamespace(p, quietly = TRUE)) stop("build_disdat_benchmark() needs the '", p, "' package")
  }
  cv <- disdat_covariates(); cats <- disdat_categoricals()
  out <- list(species = character(), train = list(), test = list(), train_xy = list(), test_xy = list(),
              region = character())
  for (r in regions) {
    border <- disdat::disBorder(r)
    crs <- sf::st_crs(border)
    shift <- c(0, 0)
    if (r == "SWI") {
      ## disdat: "Transverse, spheroid Bessel (EPSG:21781) (note all SWI data has a constant shift applied)".
      ## The shift is not published, and the CRS attached to the data is LV03 without it, which puts the sites
      ## in the Balkans (about 13 degrees east of the projection's origin, where distances are stretched about
      ## 1% and north is rotated about 9 degrees). A constant shift does not change distances, so we undo it
      ## by moving the centre of the region's border to the centre of Switzerland's LV03 extent
      ## (E 485,000-834,000, N 75,000-296,000). Coordinates are used only for distances and spatial blocks.
      bb <- sf::st_bbox(border)
      shift <- c((485000 + 834000) / 2 - (bb[["xmin"]] + bb[["xmax"]]) / 2,
                 (75000 + 296000) / 2 - (bb[["ymin"]] + bb[["ymax"]]) / 2)
      crs <- sf::st_crs(21781)
    }
    po <- disdat::disPo(r); bg <- disdat::disBg(r)
    dat <- rbind(po[, intersect(names(po), names(bg))], bg[, intersect(names(po), names(bg))])
    pa <- .disdat_pa(r)
    vars <- cv[[r]]
    lonlat <- function(d) {
      d <- data.frame(x = d$x + shift[1], y = d$y + shift[2])
      p <- sf::st_as_sf(d, coords = c("x", "y"), crs = crs)
      m <- sf::st_coordinates(sf::st_transform(p, 4326))
      data.frame(lon = m[, "X"], lat = m[, "Y"])   # sf::st_coordinates() names its columns X and Y
    }
    for (sp in setdiff(unique(dat$spid), "pseudo1")) {
      tr <- dat[dat$spid %in% c(sp, "pseudo1"), ]
      te <- pa[pa$spid == sp, ]
      both <- rbind(data.frame(occ = tr$occ, tr[, vars, drop = FALSE]),
                    data.frame(occ = te$pa, te[, vars, drop = FALSE]))
      both$occ <- factor(ifelse(both$occ == 0, "no", "yes"), levels = c("no", "yes"))
      for (v in intersect(cats, vars)) both[[v]] <- as.factor(both[[v]])
      ntr <- nrow(tr)
      trn <- both[seq_len(ntr), , drop = FALSE]; tst <- both[-seq_len(ntr), , drop = FALSE]
      rec <- recipes::recipe(trn, vars = c("occ", vars), roles = c("outcome", rep("predictor", length(vars))))
      rec <- recipes::step_zv(rec, recipes::all_numeric_predictors())
      rec <- recipes::step_YeoJohnson(rec, recipes::all_numeric_predictors())
      rec <- recipes::step_normalize(rec, recipes::all_numeric_predictors())
      rec <- recipes::prep(rec, trn)
      b_tr <- as.data.frame(recipes::bake(rec, NULL)); b_te <- as.data.frame(recipes::bake(rec, tst))
      ord <- c("occ", setdiff(names(b_tr), "occ"))
      out$species <- c(out$species, sp); out$region <- c(out$region, r)
      out$train[[sp]] <- b_tr[, ord]; out$test[[sp]] <- b_te[, ord]
      out$train_xy[[sp]] <- lonlat(tr)
      out$test_xy[[sp]] <- cbind(site = te$siteid, lonlat(te))
    }
  }
  out
}
