## SAGE (Arens et al. 2026; Zenodo 21297133), from the user's own download of the benchmark data.
##
## Two uses in the paper, each built here from the raw HDF5 files:
## 1. A corpus like the survey corpora (build_sage_corpus()): 300 species, GBIF presences on SAGE's 1 km grid,
##    background from SAGE's background pool within the presences' bounding box + 5 degrees, the sPlotOpen test plots
##    in the species' range as the survey. Predictors 19 CHELSA + 8 SoilGrids + 16 SAGE topography = 43; human
##    footprint and coordinates are excluded (Russell, 2026-09-02: a sampling-effort proxy, and memorisable
##    geography). A port of TabPFN-SDM/scripts/build_sage_corpus.R that draws the same random numbers in the same
##    order, so its output matches the revision's corpus row for row.
## 2. SAGE's own benchmark (sage_benchmark_*()): every one of its 5,771 species, trained the way SAGE trains its
##    single-species models (sklearn_train.py / maxent_train.py::get_data of github.com/earens/sage-sdm-benchmark,
##    MIT, commit ce4a70e): presences capped at 10,000 after SAGE's 10,000-per-species subsample, target-group
##    background (other species' training cells inside the species' range) cut to as many points as presences
##    (SAGE's rule for any model outside its own classical five, which get 10,000), all 52 predictors
##    (human footprint included: Russell's 2026-10-15 ruling R4b, so the numbers sit beside SAGE's published
##    ones), z-scored with SAGE's constants; scored on the in-range sPlotOpen test plots with SAGE's evaluator
##    (sage_evaluate(): AUROC and AUPRG, ported to R and checked against the authors' Python).
##
## SAGE draws its presence cap with Python's `random.sample` (global state, seeded once per job of 50 species) and
## orders the background pool by iterating a Python `set`, then cuts it with `torch.randperm`. Neither can be
## reproduced from R, so sage_benchmark_draws(draw = "sage") runs exactly those few lines in Python through
## reticulate; draw = "r" makes equivalent draws with R's generator (not the revision's draws).

## ---- constants -------------------------------------------------------------------------------------------------
## SAGE's predictor groups in the order its DataModule concatenates them (location is never a predictor here).
.sage_groups <- c(chelsa = 19L, soilgrids = 8L, topography = 16L, human_footprint = 9L)
.sage_corpus_groups <- c(chelsa = 19L, soilgrids = 8L, topography = 16L)

## Normalisation constants of SAGE's DataModule (src/data_modules/datamodule.py, "computed on the background dataset").
.sage_means <- list(
  chelsa = c(2824.0169542731446, 93.38653362671955, 391.2680259137375, 6968.906313157404, 2971.6945167055223,
             2682.7656807675507, 288.92883593797154, 2866.8668306478808, 2792.1953059226576, 2912.935608133659,
             2735.6805789842847, 865.9032954120382, 1455.134938569275, 239.87797431199667, 641.8433599201815,
             3850.686253880019, 851.851895195238, 2417.160027285874, 1796.1783381804803),
  soilgrids = c(4365.917522129043, 1318.5694785458047, 21.60208549182663, 22.137968624481488, 38.07227636875869,
                63.5544675237916, 27.229620989358864, 50.630357692095515),
  topography = c(619.7443285141475, 33.419758832701994, 10.66458030919444, -0.22247168348931837,
                 0.0016219606847754395, -940.2019371102409, -940.1974591823076, 2.858178995864766,
                 0.004146200120381549, 0.002062762382972026, -1.944424205694818e-05, 1.2468076533129604e-05,
                 6.905668068741409e-05, -6.801284902712589e-05, -3.8055759944752435e-06, -3.836312194598671e-06),
  human_footprint = c(5.88157229010372, 0.1890322464145157, 0.9554335298746456, 0.3633100255057543,
                      0.09480501586825876, 0.4733537750346771, 2.325746700922552, 0.15359821763160428,
                      1.3263011024553293))
.sage_stds <- list(
  chelsa = c(185.76626062980648, 30.475922579370433, 199.41701842581662, 4613.91750357326, 160.23486229363832,
             212.62921235532806, 123.9651045288516, 184.82280599979944, 209.4990281806562, 153.44182091108402,
             219.27971319854768, 870.2433206280394, 1385.6865630004456, 401.4742898034511, 365.0283367532856,
             3708.401092847289, 1345.1983027972492, 2517.8318510730605, 2822.73873675296),
  soilgrids = c(4605.537702178613, 188.49874670745467, 13.880032870389766, 9.289732980643576, 55.21526320108318,
                11.943800427536448, 13.273330468616372, 17.226076443858194),
  topography = c(844.59493693205, 56.927531736831405, 18.027133262178456, 4.499406585489329, 0.005019668385351001,
                 2918.414795726486, 2918.4162215742977, 4.932460451408292, 0.2642792560404825, 0.3090120110426653,
                 0.0001487962791438103, 0.0001297414559412208, 0.07354855190604426, 0.06830419931792198,
                 0.00018091755108364197, 0.00013801311133432398),
  human_footprint = c(6.86166205071386, 1.3618330564755063, 2.4031607268193547, 1.53128114639278,
                      0.5068428958710283, 0.9439213486312761, 2.5339118418699798, 1.0978129752383377,
                      2.2378756433529485))

#' SAGE's predictor names
#'
#' `"corpus"`: the 43 predictors of the SAGE corpus (`bio01`-`bio19`, `soil01`-`soil08`, `sagetopo01`-`sagetopo16`;
#' the CHELSA names match the survey corpora). `"benchmark"`: the 52 predictors of SAGE's own benchmark, the same
#' plus `hfp01`-`hfp09` (human footprint).
#' @param set `"corpus"` or `"benchmark"`.
#' @return A character vector.
#' @export
#' @examples
#' sage_predictors("benchmark")
sage_predictors <- function(set = c("corpus", "benchmark")) {
  set <- match.arg(set)
  p <- c(sprintf("bio%02d", 1:19), sprintf("soil%02d", 1:8), sprintf("sagetopo%02d", 1:16))
  if (set == "benchmark") c(p, sprintf("hfp%02d", 1:9)) else p
}

.need_rhdf5 <- function() {
  if (!requireNamespace("rhdf5", quietly = TRUE))
    stop("Reading SAGE needs the Bioconductor package 'rhdf5' (BiocManager::install('rhdf5')).", call. = FALSE)
  if (requireNamespace("rhdf5filters", quietly = TRUE)) invisible(TRUE) else
    warning("'rhdf5filters' is not installed; SAGE's Blosc-compressed files may not read.", call. = FALSE)
}

.h5 <- function(dir, file, name, index = NULL) {
  rhdf5::h5read(file.path(dir, file), name, index = index, bit64conversion = "double")
}

#' Check a SAGE download
#'
#' Checks that a folder holds the parts of the SAGE data (Zenodo 21297133) the paper uses.
#' @param dir The SAGE data folder (the one holding `predictors/`, `targets/`, `range_masks_1km/`).
#' @param benchmark Also check the files SAGE's own benchmark needs (range-mask index, subsample indices).
#' @return `dir`, invisibly; an error naming the missing files otherwise.
#' @export
sage_check_dir <- function(dir, benchmark = FALSE) {
  f <- c("targets/species_properties_1km.csv", "targets/species_names.csv", "targets/train_targets_1km.h5",
         "targets/eval_test_targets.h5", "test_indices.npy",
         sprintf("predictors/train_%s_1km.h5", c(names(.sage_corpus_groups), "location")),
         sprintf("predictors/background_%s.h5", c(names(.sage_corpus_groups), "location")),
         sprintf("predictors/eval_%s.h5", c(names(.sage_corpus_groups), "location")))
  if (benchmark) f <- c(f, "range_masks_1km/train_species_index.h5", "targets/subsample_indices/train_indices_10000_1km.npy",
                        "predictors/train_human_footprint_1km.h5", "predictors/eval_human_footprint.h5")
  miss <- f[!file.exists(file.path(dir, f))]
  if (length(miss)) stop("Not a complete SAGE download (", dir, "); missing: ", paste(miss, collapse = ", "), call. = FALSE)
  invisible(dir)
}

## Predictor columns for a set of 0-based row indices, one call per group, stacked in `groups` order. The index is
## passed as given (unsorted, possibly repeated), exactly as the revision's builder did.
## With `cache` (an environment), whole matrices are read once and indexed in memory: identical values, and ~30x
## faster than rhdf5's scattered-column reads.
.sage_read_pred <- function(dir, prefix, idx0, groups, cache = NULL) {
  sfx <- if (prefix == "train_") "_1km" else ""
  i1 <- as.integer(idx0) + 1L
  m <- do.call(rbind, lapply(names(groups), function(g) {
    f <- paste0("predictors/", prefix, g, sfx, ".h5")
    if (is.null(cache)) return(.h5(dir, f, "predictor_data", index = list(NULL, i1)))
    if (is.null(cache[[f]])) cache[[f]] <- .h5(dir, f, "predictor_data")
    cache[[f]][, i1, drop = FALSE]
  }))
  out <- as.data.frame(t(m))
  names(out) <- sage_predictors(if (length(groups) == 4L) "benchmark" else "corpus")
  out
}

.sage_read_loc <- function(dir, prefix, idx0, cache = NULL) {
  sfx <- if (prefix == "train_") "_1km" else ""
  f <- paste0("predictors/", prefix, "location", sfx, ".h5")
  i1 <- as.integer(idx0) + 1L
  m <- if (is.null(cache)) .h5(dir, f, "predictor_data", index = list(NULL, i1)) else {
    if (is.null(cache[[f]])) cache[[f]] <- .h5(dir, f, "predictor_data")
    cache[[f]][, i1, drop = FALSE]
  }
  data.frame(lon = m[1, ], lat = m[2, ])
}

.sage_test_row <- function(dir, sid) as.integer(.h5(dir, "targets/eval_test_targets.h5", "targets", index = list(sid + 1L, NULL)))

#' Build the SAGE corpus from the raw SAGE download
#'
#' A port of the revision's `build_sage_corpus.R`: the same eligibility rule, species draw, background rule and
#' random-number stream, so with the defaults it rebuilds the revision's 300-species corpus row for row. Steps:
#'
#' 1. Eligible species: at least `min_pres` training cells, at least `min_test` in-range test plots, and a test
#'    prevalence strictly between 0.5% and 99.5% (from SAGE's `species_properties_1km.csv`). `n_species` are drawn
#'    with `set.seed(seed)`.
#' 2. Per species (in species-id order, after a second `set.seed(seed)`): all its training cells are presences;
#'    background is `bg_ratio` times as many, at least `n_bg` and at most `bg_max`; presences beyond
#'    `bg_max / bg_ratio` are subsampled. Background is drawn from SAGE's background pool inside the presences'
#'    bounding box widened by `buffer` degrees (a species with fewer than 200 candidates is skipped).
#' 3. The survey test is the species' row of SAGE's test targets: every test plot in its range (target -1 means out
#'    of range), present or absent. A species with fewer than `min_test` such plots, or one class, is skipped.
#'
#' The revision's builder also drew a random 20% hold-out of the presence-background rows; those draws are made
#' here too (and discarded) to keep the random-number stream identical. Coordinates are kept only for spatial
#' splits, never as predictors.
#'
#' @param dir The SAGE data folder ([sage_check_dir()]).
#' @param n_species,n_bg,bg_max,bg_ratio,min_pres,min_test,buffer,seed The builder's settings (defaults as in
#'   the revision).
#' @param species Optional SAGE species ids (0-based) to build instead of drawing `n_species`; for tests and
#'   partial rebuilds. The random-number stream then differs from the full build.
#' @param progress Print progress every 25 species.
#' @param in_memory Read SAGE's predictor matrices whole (about 3.5 GB in R) instead of reading scattered columns
#'   per species; identical values, about 30 times faster.
#' @return A named list of species, each `list(train, test, train_xy, test_xy, source = "sage", meta)`; `train`
#'   and `test` have `occ` ("no"/"yes") and the 43 predictors of [sage_predictors()], `train_xy` lon/lat per
#'   training row, `test_xy` site (SAGE's 0-based evaluation-plot index), lon and lat per test plot. Attribute
#'   `skipped` counts the species skipped for each reason.
#' @export
build_sage_corpus <- function(dir, n_species = 300L, n_bg = 10000L, bg_max = 40000L, bg_ratio = 4,
                              min_pres = 20L, min_test = 50L, buffer = 5, seed = 32639L, species = NULL,
                              progress = TRUE, in_memory = TRUE) {
  .need_rhdf5(); sage_check_dir(dir)
  props <- utils::read.csv(file.path(dir, "targets/species_properties_1km.csv"))
  lk <- .h5(dir, "targets/train_targets_1km.h5", "target_location_indices_lookup")
  if (length(lk) - 1L != nrow(props)) stop("species table and target lookup disagree")
  props$n_train <- diff(lk)
  if (is.null(species)) {
    elig <- props[props$n_train >= min_pres & props$num_plots_in_range >= min_test &
                    props$test_prevalence > 0.5 & props$test_prevalence < 99.5, , drop = FALSE]
    set.seed(seed)
    sel <- elig[sample.int(nrow(elig), min(n_species, nrow(elig))), , drop = FALSE]
  } else sel <- props[match(species, props$species_id), , drop = FALSE]
  sel <- sel[order(sel$species_id), , drop = FALSE]

  cache <- if (in_memory) new.env() else NULL
  bg_xy <- .h5(dir, "predictors/background_location.h5", "predictor_data")
  bg_lon <- bg_xy[1, ]; bg_lat <- bg_xy[2, ]
  tr_xy <- .h5(dir, "predictors/train_location_1km.h5", "predictor_data")
  tr_lon <- tr_xy[1, ]; tr_lat <- tr_xy[2, ]
  if (in_memory) {
    cache[["predictors/background_location.h5"]] <- bg_xy; cache[["predictors/train_location_1km.h5"]] <- tr_xy
  }
  rm(bg_xy, tr_xy)
  rp <- function(prefix, idx0) .sage_read_pred(dir, prefix, idx0, .sage_corpus_groups, cache)
  rl <- function(prefix, idx0) .sage_read_loc(dir, prefix, idx0, cache)
  TT <- if (in_memory) .h5(dir, "targets/eval_test_targets.h5", "targets") else NULL   # species x test plots
  test_idx0 <- read_npy(file.path(dir, "test_indices.npy"))
  TLI <- .h5(dir, "targets/train_targets_1km.h5", "target_location_indices")
  invisible(gc())

  as_dat <- function(x, y) cbind(occ = factor(rep(if (y) "yes" else "no", nrow(x)), levels = c("no", "yes")), x)
  set.seed(seed)
  out <- list(); skipped <- c(no_background = 0L, test_unusable = 0L)
  t0 <- Sys.time()
  for (k in seq_len(nrow(sel))) {
    sid <- sel$species_id[k]; nm <- sel$species_name[k]
    loc0 <- TLI[(lk[sid + 1] + 1):lk[sid + 2]]
    n_bg_i <- min(bg_max, max(n_bg, as.integer(round(bg_ratio * length(loc0)))))
    if (length(loc0) > n_bg_i / bg_ratio) loc0 <- sample(loc0, as.integer(n_bg_i / bg_ratio))
    P <- as_dat(rp("train_", loc0), TRUE)
    plon <- tr_lon[loc0 + 1]; plat <- tr_lat[loc0 + 1]
    cand <- which(bg_lon >= min(plon) - buffer & bg_lon <= max(plon) + buffer &
                    bg_lat >= min(plat) - buffer & bg_lat <= max(plat) + buffer)
    if (length(cand) < 200) { skipped[1] <- skipped[1] + 1L; next }
    bg0 <- cand[sample.int(length(cand), min(n_bg_i, length(cand)))] - 1L
    B <- as_dat(rp("background_", bg0), FALSE)
    tv <- if (in_memory) as.integer(TT[sid + 1L, ]) else .sage_test_row(dir, sid)
    keep <- which(tv >= 0)
    if (length(keep) < min_test || length(unique(tv[keep])) < 2) { skipped[2] <- skipped[2] + 1L; next }
    S <- rp("eval_", test_idx0[keep])
    S <- cbind(occ = factor(ifelse(tv[keep] == 1, "yes", "no"), levels = c("no", "yes")), S)
    ## the revision's random hold-out draws, discarded (keeps the random-number stream identical)
    sample(c(TRUE, FALSE), nrow(P), TRUE, c(0.2, 0.8)); sample(c(TRUE, FALSE), nrow(B), TRUE, c(0.2, 0.8))
    te <- rl("eval_", test_idx0[keep])
    tr <- rbind(P, B); rownames(tr) <- NULL
    out[[nm]] <- list(
      train = tr, test = S,
      train_xy = rbind(rl("train_", loc0), rl("background_", bg0)),
      test_xy = data.frame(site = test_idx0[keep], lon = te$lon, lat = te$lat),
      source = "sage",
      meta = data.frame(species = nm, species_id = sid, n_pres = nrow(P), n_bg = nrow(B), n_survey_sites = nrow(S),
                        survey_prevalence = mean(S$occ == "yes"), growth_form = sel$growth_form[k],
                        family = sel$family[k], n_train_total = sel$n_train[k]))
    if (progress && k %% 25 == 0) message(sprintf("[sage] %d/%d species, %.1f min", k, nrow(sel),
                                                  as.numeric(difftime(Sys.time(), t0, units = "mins"))))
  }
  attr(out, "skipped") <- skipped
  out
}

## ---- SAGE's own benchmark ----------------------------------------------------------------------------------------

#' Set up SAGE's own benchmark
#'
#' Reads the small parts of a SAGE download that every species of the benchmark needs: the species table, the
#' training-cell lookup, SAGE's 10,000-per-species subsample of training cells, and the test plots. The predictor
#' matrices are read separately ([sage_benchmark_predictors()]) because they are large.
#' @param dir The SAGE data folder.
#' @param subsample The subsample file under `targets/subsample_indices/` that SAGE's data module uses
#'   (`configs/data/datamodule.yaml`).
#' @return An object of class `sage_benchmark`.
#' @export
sage_benchmark_setup <- function(dir, subsample = "train_indices_10000_1km.npy") {
  .need_rhdf5(); sage_check_dir(dir, benchmark = TRUE)
  props <- utils::read.csv(file.path(dir, "targets/species_properties_1km.csv"))
  lk <- .h5(dir, "targets/train_targets_1km.h5", "target_location_indices_lookup")
  structure(list(dir = normalizePath(dir, winslash = "/"), species = props, lookup = lk,
                 n_records = diff(lk), subsample = read_npy(file.path(dir, "targets/subsample_indices", subsample)),
                 test_idx0 = read_npy(file.path(dir, "test_indices.npy")),
                 tgb_lookup = .h5(dir, "range_masks_1km/train_species_index.h5", "target_location_indices_lookup")),
            class = "sage_benchmark")
}

#' @export
print.sage_benchmark <- function(x, ...) {
  cat(sprintf("SAGE benchmark at %s: %d species, %d test plots, %s training cells in the subsample\n", x$dir,
              nrow(x$species), length(x$test_idx0), format(length(x$subsample), big.mark = ",")))
  invisible(x)
}

## A species' training cells (0-based) after SAGE's subsample, in SAGE's order.
.sage_bench_presences <- function(setup, sid) {
  lk <- setup$lookup
  loc <- if (lk[sid + 2] > lk[sid + 1])
    .h5(setup$dir, "targets/train_targets_1km.h5", "target_location_indices", index = list((lk[sid + 1] + 1):lk[sid + 2])) else numeric()
  loc[loc %in% setup$subsample]
}

.sage_bench_tgb <- function(setup, sid) {
  lk <- setup$tgb_lookup
  if (lk[sid + 2] <= lk[sid + 1]) return(numeric())
  .h5(setup$dir, "range_masks_1km/train_species_index.h5", "target_location_indices",
      index = list((lk[sid + 1] + 1):lk[sid + 2]))
}

## SAGE's draws, in Python, line for line from maxent_train.py::get_data and sklearn_train.py::main.
.sage_py_code <- "
def sage_bench_draw(loc, tgb, sub, cap, seed, species_id, replay, ten_k):
    import random as _sage_random
    import torch
    rng = _sage_random.Random(seed)              # set_global_seed(seed) at the start of each job
    for n in replay:                             # the capped species earlier in the same job
        rng.sample(range(int(n)), int(cap))
    loc = [int(i) for i in loc]
    if cap is not None and len(loc) > cap:
        loc = rng.sample(loc, int(cap))
    bg_cutoff = 10000 if ten_k else len(loc)
    bg = list(set(int(i) for i in tgb) - set(loc))
    subset = set(int(i) for i in sub)
    bg = [i for i in bg if i in subset]
    if len(bg) >= len(loc):
        g = torch.Generator().manual_seed(int(seed) * 1000003 + int(species_id))
        bg = torch.tensor(bg, dtype=torch.int64)[torch.randperm(len(bg), generator=g)[:bg_cutoff]].tolist()
    n = len(loc) + len(bg)
    perm = torch.randperm(n, generator=torch.Generator().manual_seed(int(seed))).tolist()
    return {'pres': loc, 'bg': bg, 'perm': perm}
"

.sage_py <- function() {
  if (is.null(.pkgenv$sage_py)) {
    if (!reticulate::py_module_available("torch"))
      stop("draw = 'sage' needs Python with 'torch' (the TabPFN environment has it); or use draw = 'r'.", call. = FALSE)
    m <- reticulate::py_run_string(.sage_py_code, local = TRUE, convert = FALSE)
    .pkgenv$sage_py <- m$sage_bench_draw
  }
  .pkgenv$sage_py
}

## A numeric vector as a 1-d numpy array. A bare vector will not do: reticulate turns a length-1 vector into a Python
## scalar, which the draw cannot iterate (SAGE species 516 has one presence; job 2325340 died on it).
.py_vec <- function(x) reticulate::r_to_py(array(as.numeric(x)))

#' Draw the training rows of SAGE benchmark species
#'
#' For each species, the training cells SAGE's single-species pipeline gives it (`get_data()` in
#' `scripts/traditional_sdms/maxent_train.py`): its training cells in SAGE's 10,000-per-species subsample, capped at
#' `cap`; target-group background = the subsampled training cells (of any species) inside the species' range,
#' less its own capped presences, cut to `bg_cutoff` when there are at least as many as presences (all of them
#' otherwise); then the rows are shuffled. `bg_cutoff` is SAGE's: 10,000 for its MaxEnt, GLM, GAM, RF and BRT, and
#' the number of presences for any other model, which is what the paper's TabPFN runs got.
#'
#' With `draw = "sage"` the draws are SAGE's own, reproduced exactly: Python's `random.sample` for the cap (one
#' generator per job of `job_size` species, seeded with `seed` at the job's start, so the capped species before this
#' one in its job are replayed), Python's `set` order for the background pool and `torch.randperm` for the cut and
#' the shuffle. This needs Python with `torch` (reticulate). With `draw = "r"` the same rule uses R's generator
#' (`set.seed(seed * 1000003 + species_id)`); that is not the revision's draw.
#'
#' @param setup From [sage_benchmark_setup()].
#' @param species_ids SAGE species ids (0-based).
#' @param cap Presence cap (`train_cap` in SAGE's configs).
#' @param seed SAGE's run seed (0 for the paper).
#' @param draw `"sage"` or `"r"`.
#' @param job_size Species per job in the runs being reproduced (50).
#' @param bg_cutoff `"presences"` (TabPFN, as the paper ran it) or `"ten_k"` (SAGE's classical models).
#' @return A list, one element per species: `species_id`, `pres` and `bg` (0-based training-cell indices, in order)
#'   and `perm` (1-based row order of `rbind(presences, background)`).
#' @export
sage_benchmark_draws <- function(setup, species_ids, cap = 10000L, seed = 0L, draw = c("sage", "r"), job_size = 50L,
                                 bg_cutoff = c("presences", "ten_k")) {
  draw <- match.arg(draw); bg_cutoff <- match.arg(bg_cutoff)
  ten_k <- bg_cutoff == "ten_k"
  lapply(as.integer(species_ids), function(sid) {
    loc <- .sage_bench_presences(setup, sid)
    tgb <- .sage_bench_tgb(setup, sid)
    if (draw == "sage") {
      start <- (sid %/% job_size) * job_size
      before <- if (sid > start) seq(start, sid - 1) else integer()
      ## presence counts after the subsample of the species before this one in its job; only capped ones draw
      replay <- vapply(before, function(s) length(.sage_bench_presences(setup, s)), numeric(1))
      replay <- replay[replay > cap]
      r <- reticulate::py_to_r(.sage_py()(.py_vec(loc), .py_vec(tgb), .py_vec(setup$subsample), as.integer(cap),
                                          as.integer(seed), as.integer(sid), reticulate::r_to_py(as.list(replay)), ten_k))
      list(species_id = sid, pres = as.numeric(unlist(r$pres)), bg = as.numeric(unlist(r$bg)),
           perm = as.integer(unlist(r$perm)) + 1L)
    } else {
      set.seed(seed * 1000003 + sid)
      if (length(loc) > cap) loc <- loc[sort(sample.int(length(loc), cap))]
      bg <- sort(setdiff(tgb, loc)); bg <- bg[bg %in% setup$subsample]
      if (length(bg) >= length(loc)) bg <- bg[sample.int(length(bg), min(if (ten_k) 10000L else length(loc), length(bg)))]
      list(species_id = sid, pres = loc, bg = bg, perm = sample.int(length(loc) + length(bg)))
    }
  })
}

## Round to single precision (SAGE computes in float32).
.f32 <- function(x) readBin(writeBin(as.numeric(x), raw(), size = 4), "double", size = 4, n = length(x))

## SAGE's NormalizeTabular in float32: NaN -> mean, then (x - mean) / std.
.sage_normalise <- function(X) {
  mu <- .f32(unlist(.sage_means, use.names = FALSE)); sd <- .f32(unlist(.sage_stds, use.names = FALSE))
  X <- as.matrix(X)
  for (j in seq_len(ncol(X))) {
    x <- X[, j]; x[is.na(x)] <- mu[j]
    X[, j] <- .f32(.f32(x - mu[j]) / sd[j])
  }
  X
}

#' Read SAGE's predictor matrices for the benchmark
#'
#' The 52 predictors of every training cell (SAGE's data module holds them in memory too; about 1.7 GB in R) and of
#' every test plot, both normalised as SAGE does.
#' @param setup From [sage_benchmark_setup()].
#' @param which `"train"`, `"test"` or both.
#' @return A list with `train` (cells x 52, row i = training cell i - 1) and/or `test` (SAGE's test plots in
#'   `test_indices.npy` order x 52).
#' @export
sage_benchmark_predictors <- function(setup, which = c("train", "test")) {
  rd <- function(prefix, sfx, cols = NULL) {
    m <- do.call(rbind, lapply(names(.sage_groups), function(g)
      .h5(setup$dir, paste0("predictors/", prefix, g, sfx, ".h5"), "predictor_data")))
    X <- .sage_normalise(t(if (is.null(cols)) m else m[, cols, drop = FALSE]))
    colnames(X) <- sage_predictors("benchmark")
    X
  }
  out <- list()
  if ("train" %in% which) out$train <- rd("train_", "_1km")
  if ("test" %in% which) out$test <- rd("eval_", "", setup$test_idx0 + 1L)
  out
}

#' Training and test data of one SAGE benchmark species
#'
#' @param setup From [sage_benchmark_setup()].
#' @param draw One element of [sage_benchmark_draws()].
#' @param X From [sage_benchmark_predictors()].
#' @param in_range_only Keep only the test plots in the species' range (SAGE's range mask, equal to its test target
#'   not being -1), as the paper's TabPFN runs predicted.
#' @return `list(train, test, test_rows, species_id)`: `train` and `test` data frames with `occ` (0/1) and the 52
#'   predictors, `train` in SAGE's shuffled order; `test_rows` the 1-based test-plot positions of `test`.
#' @export
sage_benchmark_data <- function(setup, draw, X, in_range_only = TRUE) {
  rows <- c(draw$pres, draw$bg) + 1
  y <- c(rep(1L, length(draw$pres)), rep(0L, length(draw$bg)))
  tr <- data.frame(occ = y[draw$perm], X$train[rows[draw$perm], , drop = FALSE], check.names = FALSE)
  tv <- .sage_test_row(setup$dir, draw$species_id)
  keep <- if (in_range_only) which(tv >= 0) else seq_along(tv)
  te <- data.frame(occ = pmax(tv[keep], 0L), X$test[keep, , drop = FALSE], check.names = FALSE)
  rownames(tr) <- rownames(te) <- NULL
  list(train = tr, test = te, test_rows = keep, species_id = draw$species_id)
}

#' SAGE's test targets
#'
#' @param setup From [sage_benchmark_setup()].
#' @param species_ids Species ids (0-based); `NULL` for all.
#' @return An integer matrix, test plots x species: 1 present, 0 absent, -1 out of the species' range.
#' @export
sage_test_targets <- function(setup, species_ids = NULL) {
  m <- if (is.null(species_ids)) .h5(setup$dir, "targets/eval_test_targets.h5", "targets") else
    .h5(setup$dir, "targets/eval_test_targets.h5", "targets", index = list(as.integer(species_ids) + 1L, NULL))
  m <- t(m); storage.mode(m) <- "integer"
  m
}

#' Read predictions in SAGE's format
#'
#' SAGE's predictions file (`test_predictions.h5`, as written by its training script and read by its
#' `evaluate_predictions.py`) holds `probabilities`, test plots x species.
#' @param path The HDF5 file.
#' @param species_ids Optional species ids (0-based) to read.
#' @param name Dataset name.
#' @return A numeric matrix, test plots x species.
#' @export
sage_read_predictions <- function(path, species_ids = NULL, name = "probabilities") {
  .need_rhdf5()
  m <- if (is.null(species_ids)) rhdf5::h5read(path, name) else
    rhdf5::h5read(path, name, index = list(as.integer(species_ids) + 1L, NULL))
  t(m)
}

## ---- SAGE's evaluator --------------------------------------------------------------------------------------------

#' AUROC as SAGE's evaluator computes it
#'
#' The area under the ROC curve over the plots whose target is 0 or 1 (-1, out of range, is ignored), with tied
#' predictions counting half (torchmetrics' `MultilabelAUROC`, the Mann-Whitney statistic).
#' @param y Targets: 1, 0 or -1.
#' @param p Predicted probabilities.
#' @return The AUROC, or `NA` without both classes.
#' @export
#' @examples
#' sage_auroc(c(1, 0, 1, 0, -1), c(0.9, 0.2, 0.4, 0.4, 0.99))
sage_auroc <- function(y, p) {
  ok <- y >= 0 & !is.na(y) & !is.na(p)
  y <- y[ok]; p <- .f32(p[ok])          # SAGE scores float32 predictions
  n1 <- sum(y == 1); n0 <- sum(y == 0)
  if (n1 == 0 || n0 == 0) return(NA_real_)
  r <- rank(p)
  (sum(r[y == 1]) - n1 * (n1 + 1) / 2) / (n1 * n0)
}

.prg_pg <- function(tp, fn, fp, tn) {
  pg <- 1 - ((tp + fn) / (fp + tn)) * (fp / tp)
  pg[(tn + fn) == 0] <- 0
  pg
}
.prg_rg <- function(tp, fn, fp, tn) {
  rg <- 1 - ((tp + fn) / (fp + tn)) * (fn / tp)
  rg[(tn + fn) == 0] <- 1
  rg
}

#' AUPRG as SAGE's evaluator computes it
#'
#' The area under the precision-recall-gain curve (Flach & Kull 2015), ported line for line from SAGE's
#' `src/metrics/precision_recall_gain.py` (itself after the reference implementation): operating points at each
#' distinct prediction, interpolated points where the curve crosses recall gain 0 and precision gain 0, and the
#' trapezoidal area over recall gain >= 0. Plots with target -1 or a non-finite prediction are ignored.
#' @inheritParams sage_auroc
#' @return The AUPRG, or `NA` without both classes.
#' @export
#' @examples
#' sage_auprg(c(1, 0, 1, 0, 1, 0), c(0.9, 0.8, 0.7, 0.4, 0.3, 0.1))
sage_auprg <- function(y, p) {
  ok <- y >= 0 & !is.na(y) & is.finite(p)
  y <- y[ok]; p <- .f32(p[ok])          # SAGE stores predictions as float32
  n_pos <- sum(y == 1); n_neg <- length(y) - n_pos
  if (n_pos == 0 || n_neg == 0) return(NA_real_)
  ## segments: groups of equal score, by decreasing score
  o <- order(-p, method = "radix")
  s <- p[o]; lab <- as.numeric(y[o] == 1)
  g <- cumsum(c(TRUE, s[-1] != s[-length(s)]))
  seg_pos <- as.numeric(tapply(lab, g, sum)); seg_n <- as.numeric(tabulate(g))
  seg_score <- s[!duplicated(g)]
  P <- list(ps = c(Inf, seg_score), ns = c(-Inf, -seg_score), tp = c(0, cumsum(seg_pos)),
            fp = c(0, cumsum(seg_n - seg_pos)))
  P$fn <- n_pos - P$tp; P$tn <- n_neg - P$fp
  P$pg <- .prg_pg(P$tp, P$fn, P$fp, P$tn); P$rg <- .prg_rg(P$tp, P$fn, P$fp, P$tn)
  keys <- c("ps", "ns", "tp", "fp", "fn", "tn", "pg", "rg")
  ## python indexing helper (0-based, negative wraps)
  at <- function(v, i) v[if (i < 0) length(v) + i + 1 else i + 1]
  insert <- function(P, pt) {
    for (k in keys) P[[k]] <- c(pt[[k]], P[[k]])
    o <- order(P$rg, -P$pg, method = "radix")      # np.lexsort((-prec_gain, rec_gain)), NaN last
    for (k in keys) P[[k]] <- P[[k]][o]
    P
  }
  interp <- function(P, i1, i2, alpha) {
    pt <- lapply(keys, function(k) at(P[[k]], i2) + alpha * (at(P[[k]], i1) - at(P[[k]], i2)))
    stats::setNames(pt, keys)
  }
  n <- n_pos + n_neg
  ## 1. crossing of the y axis (recall gain 0)
  j <- min(which(P$rg >= 0)) - 1
  if (at(P$rg, j) > 0) {
    dtp <- at(P$tp, j) - at(P$tp, j - 1)
    alpha <- if (dtp > 0) (n_pos * n_pos / n - at(P$tp, j - 1)) / dtp else 0.5
    pt <- interp(P, j, j - 1, alpha)
    pt$pg <- .prg_pg(pt$tp, pt$fn, pt$fp, pt$tn); pt$rg <- 0
    P <- insert(P, pt)
  }
  ## 2. crossings of precision gain 0 where recall gain >= 0 (the indices shift by one per insertion, as the
  ## in-place `indices += 1` of the Python does)
  x <- P$rg; yv <- P$pg
  idx <- which((c(yv, 0) * c(0, yv) < 0) & (c(1, x) >= 0)) - 1
  for (k in seq_along(idx)) {
    i <- idx[k] + (k - 1)
    x <- P$rg; yv <- P$pg
    cross_x <- at(x, i - 1) + (-at(yv, i - 1)) / (at(yv, i) - at(yv, i - 1)) * (at(x, i) - at(x, i - 1))
    dtp <- at(P$tp, i) - at(P$tp, i - 1); dfp <- at(P$fp, i) - at(P$fp, i - 1)
    alpha <- if (dtp > 0) (n_pos * n_pos / (n - n_neg * cross_x) - at(P$tp, i - 1)) / dtp else
      (n_neg / n_pos * at(P$tp, i - 1) - at(P$fp, i - 1)) / dfp
    pt <- interp(P, i, i - 1, alpha)
    pt$rg <- .prg_rg(pt$tp, pt$fn, pt$fp, pt$tn); pt$pg <- 0
    P <- insert(P, pt)
  }
  rg <- P$rg; pg <- P$pg
  i <- seq_len(length(rg) - 1) + 1
  use <- !is.na(rg[i - 1]) & rg[i - 1] >= 0
  sum(((rg[i] - rg[i - 1]) * (pg[i] + pg[i - 1]) / 2)[use])
}

#' Score predictions with SAGE's evaluator
#'
#' Per-species AUROC and AUPRG over each species' in-range test plots, as SAGE's `evaluate_predictions.py`.
#' @param pred Predictions: a matrix (test plots x species) or a list of vectors, one per species.
#' @param target Targets in the same shape: 1, 0, or -1 (out of range).
#' @param metrics Any of `"auroc"`, `"auprg"`.
#' @return A data frame, one row per species (column `species` = column index or list name) and one column per metric.
#' @export
sage_evaluate <- function(pred, target, metrics = c("auroc", "auprg")) {
  if (is.matrix(pred)) {
    if (!identical(dim(pred), dim(target))) stop("pred and target differ in shape")
    nm <- colnames(pred) %||% seq_len(ncol(pred))
    pred <- lapply(seq_len(ncol(pred)), function(j) pred[, j]); target <- lapply(seq_len(ncol(target)), function(j) target[, j])
  } else nm <- names(pred) %||% seq_along(pred)
  f <- list(auroc = sage_auroc, auprg = sage_auprg)[metrics]
  out <- data.frame(species = nm)
  for (m in metrics) out[[m]] <- mapply(f[[m]], target, pred)
  out
}

#' SAGE's macro summary
#'
#' Mean over species with a finite score, in percent, as SAGE reports; for AUPRG also the median (SAGE's robust
#' summary).
#' @param scores From [sage_evaluate()].
#' @return A one-row data frame.
#' @export
sage_macro <- function(scores) {
  out <- data.frame(n_species = sum(is.finite(scores$auroc %||% scores$auprg)))
  for (m in intersect(c("auroc", "auprg"), names(scores))) {
    v <- scores[[m]][is.finite(scores[[m]])]
    out[[m]] <- 100 * mean(v)
    if (m == "auprg") out$auprg_median <- 100 * stats::median(v)
  }
  out
}

## ---- the paper's SAGE comparisons ---------------------------------------------------------------------------------

#' Record-count classes of SAGE species
#'
#' The four classes the paper uses for the SAGE comparisons, by the species' SAGE training records (1 km cells,
#' before any cap).
#' @param n Training records.
#' @return A factor.
#' @export
sage_records_bin <- function(n) cut(n, c(0, 100, 1000, 10000, Inf), right = FALSE,
                                    labels = c("<100", "100-1,000", "1,000-10,000", ">=10,000"))

#' Compare two models on SAGE, paired by species
#'
#' Mean and median of the per-species difference `a - b` (in points, x100), the share of species where `a` is
#' better, and a paired Wilcoxon signed-rank test, over all species and within record-count classes
#' ([sage_records_bin()]); as `sage_compare_species.py` and `sage_by_data_size.py`.
#' @param scores Long per-species scores: `species`, `model`, `metric`, `value`, `n_records`.
#' @param a,b Models.
#' @param metric `"auroc"` or `"auprg"`.
#' @param species Optional subset of species (e.g. those outside the SAGE corpus).
#' @return A data frame, one row for all species then one per class.
#' @export
sage_paired <- function(scores, a, b, metric = "auroc", species = NULL) {
  s <- scores[scores$metric == metric & is.finite(scores$value), ]
  if (!is.null(species)) s <- s[s$species %in% species, ]
  A <- s[s$model == a, c("species", "value", "n_records")]; B <- s[s$model == b, c("species", "value")]
  J <- merge(A, B, by = "species", suffixes = c("_a", "_b"))
  J$diff <- 100 * (J$value_a - J$value_b)
  J$bin <- as.character(sage_records_bin(J$n_records))
  one <- function(d, bin) data.frame(
    contrast = paste(a, "-", b), metric = metric, bin = bin, n = nrow(d),
    a_mean = 100 * mean(d$value_a), b_mean = 100 * mean(d$value_b), mean_diff = mean(d$diff),
    median_diff = stats::median(d$diff), pct_a_better = 100 * mean(d$diff > 0),
    wilcoxon_p = if (nrow(d) >= 6 && any(d$diff != 0)) suppressWarnings(stats::wilcox.test(d$diff, exact = FALSE)$p.value) else NA_real_)
  bins <- levels(sage_records_bin(1))
  rbind(one(J, "all"), do.call(rbind, lapply(bins[bins %in% J$bin], \(b) one(J[J$bin == b, ], b))))
}

#' Theil-Sen slope with its confidence interval, as scipy.stats.theilslopes
#' @param y,x Numeric vectors.
#' @param conf Confidence level.
#' @return `c(slope, low, high)`.
#' @export
theil_sen <- function(y, x, conf = 0.95) {
  ok <- is.finite(x) & is.finite(y); x <- x[ok]; y <- y[ok]
  n <- length(x)
  ij <- utils::combn(n, 2)
  dx <- x[ij[2, ]] - x[ij[1, ]]; dy <- y[ij[2, ]] - y[ij[1, ]]
  ## scipy uses pairs with x[j] > x[i] after its own ordering; with dx < 0 the pair is flipped
  keep <- dx != 0
  sl <- sort(dy[keep] / dx[keep])
  med <- stats::median(sl)
  a <- 1 - conf; z <- stats::qnorm(a / 2)
  reps <- function(v) { t <- table(v); as.numeric(t[t > 1]) }
  kx <- reps(x); ky <- reps(y)
  sig2 <- (n * (n - 1) * (2 * n + 5) - sum(kx * (kx - 1) * (2 * kx + 5)) - sum(ky * (ky - 1) * (2 * ky + 5))) / 18
  nt <- length(sl); s <- sqrt(sig2)
  ru <- min(as.integer(round((nt - z * s) / 2)), nt - 1)
  rl <- max(as.integer(round((nt + z * s) / 2)) - 1L, 0L)
  c(slope = med, low = sl[rl + 1], high = sl[ru + 1])
}

#' Per-species score against training records on SAGE
#'
#' `metric ~ log10(n_records)` for each model, and for each pair of models on the paired per-species difference (so
#' the slope of a difference is exactly the difference of slopes, with its own standard error); OLS and Theil-Sen,
#' in points per tenfold more records, as `sage_slopes.py`.
#' @inheritParams sage_paired
#' @param models Models.
#' @param pairs List of `c(a, b)` pairs.
#' @param theil Also fit Theil-Sen slopes (slow for thousands of species: all pairs are formed).
#' @return A data frame.
#' @export
sage_slopes <- function(scores, models, pairs = list(), metric = "auroc", theil = TRUE) {
  s <- scores[scores$metric == metric, ]
  W <- stats::reshape(s[s$model %in% models, c("species", "model", "value", "n_records")], idvar = c("species", "n_records"),
                      timevar = "model", direction = "wide")
  W <- W[stats::complete.cases(W), ]
  lx <- log10(W$n_records)
  fit <- function(y, term) {
    m <- summary(stats::lm(y ~ lx))$coefficients
    ts <- if (theil) theil_sen(y, lx) else c(NA, NA, NA)
    data.frame(metric = metric, term = term, ols_slope = m[2, 1], ols_se = m[2, 2], ols_p = m[2, 4],
               ols_intercept = m[1, 1], ts_slope = ts[1], ts_lo = ts[2], ts_hi = ts[3])
  }
  out <- lapply(models, \(m) fit(100 * W[[paste0("value.", m)]], m))
  out <- c(out, lapply(pairs, \(p) fit(100 * (W[[paste0("value.", p[1])]] - W[[paste0("value.", p[2])]]),
                                      paste(p[1], "-", p[2]))))
  r <- do.call(rbind, out); rownames(r) <- NULL
  r
}

## ---- a small synthetic SAGE download, for tests and the toy pipeline ---------------------------------------------

#' Write a small synthetic SAGE download
#'
#' Writes the files of [sage_check_dir()] (with `benchmark = TRUE`) for a made-up benchmark of `n_species` species,
#' in SAGE's layout and orientation, so the corpus builder, the benchmark and the evaluator can be tested without
#' the 4 GB of real data. Values are random; the structure (ids, lookups, -1 out of range) is SAGE's.
#' @param dir Folder to write (created).
#' @param n_species,n_train,n_bg,n_eval Species, training cells, background points and evaluation plots.
#' @param seed Seed.
#' @return `dir`, invisibly.
#' @export
write_toy_sage <- function(dir, n_species = 6L, n_train = 3000L, n_bg = 4000L, n_eval = 600L, seed = 1L) {
  .need_rhdf5()
  set.seed(seed)
  if (dir.exists(dir)) unlink(list.files(dir, full.names = TRUE, recursive = TRUE))   # fresh files every time
  for (d in c("predictors", "targets/subsample_indices", "range_masks_1km")) dir.create(file.path(dir, d), recursive = TRUE, showWarnings = FALSE)
  wr <- function(file, name, x) {
    f <- file.path(dir, file)
    if (!file.exists(f)) rhdf5::h5createFile(f)
    rhdf5::h5write(x, f, name)
  }
  pts <- function(n) rbind(stats::runif(n, -10, 30), stats::runif(n, 35, 65))
  xy <- list(train_ = pts(n_train), background_ = pts(n_bg), eval_ = pts(n_eval))
  nsfx <- c(train_ = "_1km", background_ = "", eval_ = "")
  for (pr in names(xy)) {
    n <- ncol(xy[[pr]])
    wr(paste0("predictors/", pr, "location", nsfx[pr], ".h5"), "predictor_data", xy[[pr]])
    for (g in names(.sage_groups)) {
      mu <- .sage_means[[g]]; sd <- .sage_stds[[g]]
      m <- matrix(stats::rnorm(n * length(mu)), length(mu)) * sd + mu
      m[1, ] <- mu[1] + sd[1] * (xy[[pr]][2, ] - 50) / 8       # a latitude gradient in bio01
      if (g == "chelsa" && n > 5) m[2, sample.int(n, 3)] <- NA  # a few missing values, imputed by SAGE's rule
      wr(paste0("predictors/", pr, g, nsfx[pr], ".h5"), "predictor_data", m)
    }
  }
  ## training cells per species: a latitude band each
  lat <- xy$train_[2, ]
  cells <- lapply(seq_len(n_species), function(s) {
    c0 <- 35 + 30 * (s - 0.5) / n_species
    sort(which(abs(lat - c0) < 3 + s %% 3) - 1L)
  })
  cells[[1]] <- cells[[1]][seq_len(min(15L, length(cells[[1]])))]   # a rare species
  tli <- unlist(cells); lk <- c(0, cumsum(lengths(cells)))
  wr("targets/train_targets_1km.h5", "target_location_indices", as.integer(tli))
  wr("targets/train_targets_1km.h5", "target_location_indices_lookup", as.integer(lk))
  ## range: a wider band; target-group background = training cells of any species in it
  rng <- lapply(seq_len(n_species), function(s) { c0 <- 35 + 30 * (s - 0.5) / n_species; c(c0 - 8, c0 + 8) })
  tgb <- lapply(rng, function(r) which(lat >= r[1] & lat <= r[2] & (seq_along(lat) - 1) %in% tli) - 1L)
  wr("range_masks_1km/train_species_index.h5", "target_location_indices", as.integer(unlist(tgb)))
  wr("range_masks_1km/train_species_index.h5", "target_location_indices_lookup", as.integer(c(0, cumsum(lengths(tgb)))))
  ## test plots: the last two thirds of the evaluation plots; targets -1 out of range
  test_idx <- seq(as.integer(n_eval / 3), n_eval - 1L)
  write_npy_int(test_idx, file.path(dir, "test_indices.npy"))
  write_npy_int(seq_len(as.integer(n_eval / 3)) - 1L, file.path(dir, "val_indices.npy"))
  elat <- xy$eval_[2, test_idx + 1]
  tt <- t(vapply(seq_len(n_species), function(s) {
    r <- rng[[s]]; c0 <- mean(r)
    v <- as.integer(stats::runif(length(elat)) < stats::plogis(2 - abs(elat - c0)))
    v[elat < r[1] | elat > r[2]] <- -1L
    v
  }, integer(length(elat))))
  wr("targets/eval_test_targets.h5", "targets", tt)           # species x plots, as R reads SAGE's file
  ## a stand-in for a multi-species model's predictions, in SAGE's predictions format
  pr <- stats::plogis(stats::qlogis(pmin(pmax(tt, 0.05), 0.95)) * 0.6 + matrix(stats::rnorm(length(tt)), nrow(tt)))
  storage.mode(pr) <- "double"
  wr("toy_deepsdm_predictions.h5", "probabilities", pr)
  sub <- sort(unique(unlist(lapply(cells, \(c) c[seq_len(min(length(c), 400L))]))))
  write_npy_int(sub, file.path(dir, "targets/subsample_indices/train_indices_10000_1km.npy"))
  inr <- rowSums(tt >= 0)
  props <- data.frame(species_name = sprintf("Toyus species%02d", seq_len(n_species)), species_id = seq_len(n_species) - 1L,
                      test_prevalence = 100 * rowSums(tt == 1) / pmax(inr, 1), num_plots_in_range = inr,
                      family = "Toyaceae", growth_form = rep(c("herb", "tree"), length.out = n_species),
                      sampling_effort = stats::runif(n_species), relative_prevalence = stats::runif(n_species))
  utils::write.csv(props, file.path(dir, "targets/species_properties_1km.csv"), row.names = FALSE)
  utils::write.csv(data.frame(`Species Name` = props$species_name, Index = props$species_id, check.names = FALSE),
                   file.path(dir, "targets/species_names.csv"), row.names = FALSE)
  rhdf5::h5closeAll()
  invisible(dir)
}
