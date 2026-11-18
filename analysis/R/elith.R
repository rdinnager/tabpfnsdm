## The Elith et al. (2020) benchmark ("disdat"): reading the bundle and the regression check against the
## scores the revision reported.

#' The benchmark built from the raw disdat package (tabpfnsdm::build_disdat_benchmark()) as species lists:
#' list(train, test, train_xy, test_xy, source, region, gam_formula).
disdat_species <- function(built) {
  sp <- lapply(seq_along(built$species), function(i) {
    s <- built$species[i]
    list(train = built$train[[s]], test = built$test[[s]], train_xy = built$train_xy[[s]],
         test_xy = built$test_xy[[s]], source = "disdat", region = built$region[i],
         gam_formula = tabpfnsdm::elith_gam_formula(built$region[i]))
  })
  names(sp) <- built$species
  sp
}

#' Check the raw-data build against the bundle the revision used (its recipe-baked tables and coordinate
#' sidecar). Returns one row per species; every column TRUE when the two agree to 1e-10.
disdat_check_bundle <- function(built, bundle, coords) {
  B <- readRDS(bundle); C <- readRDS(coords)
  f <- function(a, b) isTRUE(all.equal(as.data.frame(a), as.data.frame(b), tolerance = 1e-10,
                                       check.attributes = FALSE))
  res <- lapply(seq_along(B$all_spec_names), function(i) {
    s <- B$all_spec_names[[i]]
    data.frame(species = s, built = s %in% built$species,
               train = s %in% built$species && f(B$all_spec_train[[i]], built$train[[s]]),
               test = s %in% built$species && f(B$all_spec_test[[i]], built$test[[s]]),
               coords = s %in% built$species && !is.null(C[[s]]) && f(C[[s]]$train, built$train_xy[[s]]) &&
                 f(C[[s]]$test[, c("lon", "lat")], built$test_xy[[s]][, c("lon", "lat")]))
  })
  res <- do.call(rbind, res)
  chk <- c("built", "train", "test", "coords")
  if (!all(unlist(res[, chk]))) warning("the raw-data disdat build differs from the bundle for ",
                                       sum(!apply(res[, chk], 1, all)), " species")
  res
}

#' The disdat bundle as species lists: list(train, test, train_xy, test_xy, source, region, gam_formula).
#' Factors kept. `coords` is the coordinates sidecar (by species: train = lon/lat per training row,
#' test = site/lon/lat per survey site, in the bundle's row order); coordinates are used only to cut the
#' spatial hold-out and the block-CV folds, never as predictors. Without it, train_xy/test_xy are NULL.
load_disdat <- function(bundle, coords = NULL) {
  B <- readRDS(bundle)
  C <- if (!is.null(coords) && nzchar(coords)) readRDS(coords) else NULL
  keep <- which(!vapply(B$all_spec_train, is.null, logical(1)) & !vapply(B$all_spec_test, is.null, logical(1)))
  sp <- lapply(keep, function(i) {
    tr <- as.data.frame(B$all_spec_train[[i]]); te <- as.data.frame(B$all_spec_test[[i]])
    drop <- intersect(c("siteid", "spid", "geometry", "geom"), names(tr))
    tr <- tr[, setdiff(names(tr), drop), drop = FALSE]
    te <- te[, setdiff(names(te), intersect(c("siteid", "spid", "geometry", "geom"), names(te))), drop = FALSE]
    ## The bundle's categoricals are factors with the submitted pipeline's levels; keep those levels
    ## (TabPFN sees their 0-based codes, so relevelling would change its input).
    for (v in intersect(B$categoricalvars, names(tr))) {
      if (!is.factor(tr[[v]])) {
        lv <- sort(unique(c(as.character(tr[[v]]), as.character(te[[v]]))))
        tr[[v]] <- factor(as.character(tr[[v]]), levels = lv)
      }
      te[[v]] <- factor(as.character(te[[v]]), levels = levels(tr[[v]]))
    }
    region <- toupper(sub("[0-9]+$", "", B$all_spec_names[i]))
    xy <- C[[B$all_spec_names[i]]]
    if (!is.null(xy) && (nrow(xy$train) != nrow(tr) || nrow(xy$test) != nrow(te)))
      stop("coordinates do not align with the bundle for ", B$all_spec_names[i])
    ## GAM uses Elith et al.'s region formulas, as the submission did (Russell, 2026-11-12)
    list(train = tr, test = te,
         train_xy = if (is.null(xy)) NULL else as.data.frame(xy$train[, c("lon", "lat")]),
         test_xy = if (is.null(xy)) NULL else as.data.frame(xy$test),
         source = "disdat", region = region,
         gam_formula = tabpfnsdm::elith_gam_formula(region))
  })
  names(sp) <- B$all_spec_names[keep]
  sp
}

#' Compare new per-species scores with the reported ones and say which species differ.
#'
#' `current` is long: species, model, metric, value. Regions with factor predictors (NSW, CAN, NZ,
#' SWI) are expected to change for the classical models: the revision's classical runner dropped the factors and this
#' pipeline keeps them, as the submission did (Russell, 2026-11-12). Default TabPFN saw the factors in the revision too
#' (it reproduces to 1e-9 on Vulcan, 2026-11-16), so it, and everything else, should match to `tol`.
elith_regression <- function(new, current, factor_regions = c("NSW", "CAN", "NZ", "SWI"), tol = 1e-6) {
  new <- new[new$regime == "survey", c("species", "model", "metric", "value")]
  names(new)[4] <- "new"
  names(current)[names(current) == "value"] <- "current"
  m <- merge(current[, c("species", "model", "metric", "current")], new, by = c("species", "model", "metric"),
             all = TRUE)
  m$region <- toupper(sub("[0-9]+$", "", m$species))
  m$diff <- m$new - m$current
  ## only the classical runner dropped the factors; default TabPFN kept them (exact match on Vulcan, 2026-11-16)
  m$factors_restored <- m$region %in% factor_regions & m$model %in% c("rf", "maxnet", "gam", "mlp")
  m$status <- ifelse(is.na(m$new) & is.na(m$current), "both_missing",
              ifelse(is.na(m$new), "missing_new",
              ifelse(is.na(m$current), "missing_current",
              ifelse(abs(m$diff) <= tol, "same",
              ifelse(m$factors_restored, "changed_expected", "CHANGED")))))
  m[order(m$status != "CHANGED", m$model, m$species, m$metric), ]
}

#' The reported disdat scores, long: from the revision's per-species result files.
current_disdat_scores <- function(classical_file, tabpfn_file) {
  rd <- function(f, model_from_family = TRUE) {
    x <- readRDS(f)
    x <- x[x$ok & x$.metric %in% c("roc_auc", "pr_auc", "miller_slope"), ]
    data.frame(species = x$species, model = sub("^tabpfn_default$", "default", x$family),
               metric = sub("^miller_slope$", "calibration_slope", x$.metric), value = x$.estimate)
  }
  rbind(rd(classical_file), rd(tabpfn_file))
}

summarise_regression <- function(reg) {
  t <- as.data.frame(table(model = reg$model, status = reg$status))
  t[t$Freq > 0, ]
}
