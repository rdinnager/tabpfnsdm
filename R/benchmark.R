#' Predictors of the survey benchmark
#'
#' `"v16"`: the 20 CHELSA V2.1 (1981-2010) variables and 4 EarthEnv topographic layers every
#' corpus of the rebuilt benchmark carries, as decided for `sdm-survey-benchmark`.
#' `"legacy"`: the 19 bioclimatic variables and the same 4 topographic layers of the corpora the
#' paper's revision used. The data-contract check compares a corpus against one of these lists;
#' pass your own to [check_benchmark()] if a release names them differently.
#' @param release `"v16"` (the rebuilt benchmark) or `"legacy"` (the revision's corpora).
#' @return A character vector of predictor names (24 for `"v16"`, 23 for `"legacy"`).
#' @export
benchmark_predictors <- function(release = c("v16", "legacy")) {
  release <- match.arg(release)
  topo <- c("elevation", "slope", "roughness", "tpi")
  if (release == "legacy") return(c(sprintf("bio%02d", 1:19), topo))
  c("bio01", "bio02", "bio04", "bio05", "bio06", sprintf("bio%02d", 10:17),
    "fcf", "gsl", "gsp", "scd", "swe", "dtp", "fhalf_logit", topo)
}

## Columns of the release tables that are not predictors. The season columns (bird presences only)
## describe the records and are never used to fit a model.
.v16_train_ids <- c("species_key", "pa", "lon", "lat", "row", "col", "season_cls", "in_survey_season")
.v16_test_ids <- c("species_key", "site", "occ", "lon", "lat", "survey_months")

#' Read one corpus of the survey benchmark
#'
#' Reads the `sdm-survey-benchmark` release (v16 onwards): one directory per corpus,
#' `<dir>/<corpus>/`, holding
#' * `train_env.parquet`: `species_key`, `pa` (1 presence, 0 background), `lon`, `lat` (the
#'   centre of the 30-arc-second cell), `row`, `col` (that cell on the release grid),
#'   `season_cls`, `in_survey_season` and the predictors;
#' * `test_env.parquet`: `species_key`, `site`, `occ` (survey 1 / 0), `lon`, `lat` (the site),
#'   the predictors and `survey_months`;
#' * `species.csv`: one row per species built, with `scored` (`True` / `False`).
#'
#' Only species with `scored == True` are read, keyed by `species_key`. The season columns and
#' `survey_months` are kept out of the predictors. Survey rows with a missing `occ` (a site not
#' scored for that species) are dropped. Each survey site is placed on the release's own grid
#' (recovered from the training rows' `lon`, `lat`, `row`, `col`, or given as `grid`), so the
#' survey-site cell check of [check_benchmark()] uses the release's cells rather than a
#' re-gridding.
#'
#' The legacy format, the corpora the paper's revision used (`<dir>/<corpus>.rds`: per species
#' a `survey` element `list(train, test)`, with an optional `<dir>/<corpus>_coords.rds` holding
#' per species `train` and `test` coordinates in the same row order), is read when no
#' `<corpus>/train_env.parquet` exists, or when `format = "legacy"`. It has no cells, so
#' `train_cell`, `test_cell` and `grid` are absent, and `train_xy`, `test_xy` are `NULL` without a
#' coordinates file. Check it with `check_benchmark(..., release = "legacy")`.
#'
#' @param dir Release directory (the one holding the corpus directories).
#' @param corpus Corpus name.
#' @param species Optional species to read: `species_key`s (a subset of the scored species), or
#'   species names in the legacy format.
#' @param grid Optional release grid, `list(xmin, ymax, res)` in degrees; by default it is
#'   recovered from the training rows.
#' @param format `"auto"` (the release format when `<dir>/<corpus>/train_env.parquet` exists,
#'   the legacy format otherwise), `"v16"` or `"legacy"`.
#' @return A named list of species (names are `species_key`), each
#'   `list(train, test, train_xy, test_xy, train_cell, test_cell, grid, source)`: `train` and
#'   `test` hold `occ` (factor `no` / `yes`) and the predictors, `train_xy` holds `lon`, `lat`,
#'   `test_xy` holds `site`, `lon`, `lat`, and `train_cell` / `test_cell` hold `row`, `col` on
#'   the release grid. This is the form [fit_tabpfn_sdm()], [fit_comparators()],
#'   [block_cv_folds()] and [finetune_tabpfn_sdm()] take.
#' @seealso [check_benchmark()], [benchmark_corpora()], [benchmark_species()]
#' @export
read_benchmark <- function(dir, corpus, species = NULL, grid = NULL, format = c("auto", "v16", "legacy")) {
  format <- match.arg(format)
  if (format == "auto") format <- benchmark_format(dir, corpus)
  if (format == "v16") return(.read_benchmark_v16(dir, corpus, species, grid))
  f <- file.path(dir, paste0(corpus, ".rds"))
  fc <- file.path(dir, paste0(corpus, "_coords.rds"))
  if (!file.exists(f)) stop("No corpus ", corpus, " in ", dir, call. = FALSE)
  cc <- readRDS(f)
  co <- if (file.exists(fc)) readRDS(fc) else NULL
  cc <- cc[vapply(cc, \(x) is.list(x) && !is.null(x$survey), logical(1))]
  if (!is.null(species)) cc <- cc[intersect(names(cc), species)]
  lapply(stats::setNames(names(cc), names(cc)), function(s) {
    x <- cc[[s]]
    list(train = as.data.frame(x$survey$train), test = as.data.frame(x$survey$test),
         train_xy = if (!is.null(co[[s]])) as.data.frame(co[[s]]$train) else NULL,
         test_xy = if (!is.null(co[[s]])) as.data.frame(co[[s]]$test) else NULL,
         source = corpus)
  })
}

#' The species table of one benchmark corpus
#'
#' `species.csv` of a corpus, with `scored` as a logical.
#' @inheritParams read_benchmark
#' @return A data frame, one row per species built.
#' @export
benchmark_species <- function(dir, corpus) {
  f <- file.path(dir, corpus, "species.csv")
  if (!file.exists(f)) stop("No species table ", f, call. = FALSE)
  sp <- utils::read.csv(f, colClasses = c(species_key = "character", scored = "character"))
  sp$scored <- toupper(sp$scored) %in% c("TRUE", "T", "1")
  sp
}

.read_benchmark_v16 <- function(dir, corpus, species = NULL, grid = NULL) {
  if (!requireNamespace("arrow", quietly = TRUE)) stop("Reading the benchmark needs the arrow package.", call. = FALSE)
  d <- file.path(dir, corpus)
  info <- benchmark_species(dir, corpus)
  keep <- sort(info$species_key[info$scored])
  if (!is.null(species)) {
    unknown <- setdiff(species, info$species_key)
    if (length(unknown)) stop("Not in ", corpus, ": ", paste(unknown, collapse = ", "), call. = FALSE)
    unscored <- setdiff(species, keep)
    if (length(unscored)) warning("Not scored in ", corpus, ", left out: ", paste(unscored, collapse = ", "), call. = FALSE)
    keep <- intersect(keep, species)
  }
  tr <- .read_parquet_keys(file.path(d, "train_env.parquet"), keep)
  te <- .read_parquet_keys(file.path(d, "test_env.parquet"), keep)
  te <- te[!is.na(te$occ), , drop = FALSE]
  grid <- grid %||% benchmark_grid(dir, corpus)
  pred_tr <- setdiff(names(tr), .v16_train_ids)
  pred_te <- setdiff(names(te), .v16_test_ids)
  itr <- split(seq_len(nrow(tr)), factor(tr$species_key, levels = keep))
  ite <- split(seq_len(nrow(te)), factor(te$species_key, levels = keep))
  rows <- function(df, i, cols) { x <- df[i, cols, drop = FALSE]; rownames(x) <- NULL; x }
  lapply(stats::setNames(keep, keep), function(s) {
    a <- itr[[s]]; b <- ite[[s]]
    txy <- rows(te, b, c("site", "lon", "lat"))
    list(train = data.frame(occ = .as_occ_factor(tr$pa[a]), rows(tr, a, pred_tr)),
         test = data.frame(occ = .as_occ_factor(te$occ[b]), rows(te, b, pred_te)),
         train_xy = rows(tr, a, c("lon", "lat")),
         test_xy = txy,
         train_cell = rows(tr, a, c("row", "col")),
         test_cell = .cell_rc(txy$lon, txy$lat, grid),
         grid = grid, source = corpus)
  })
}

## Rows of a parquet file whose species_key is in `keys`, in file order. The filter runs in a dataset scan, so only
## the matching rows are ever held (row groups of other species are skipped on their statistics); one thread keeps the
## row order of the file.
.read_parquet_keys <- function(f, keys, cols = NULL) {
  ds <- arrow::open_dataset(f, format = "parquet")
  flt <- arrow::Expression$create("is_in", arrow::Expression$field_ref("species_key"),
                                  options = list(value_set = arrow::Array$create(as.character(keys)), skip_nulls = FALSE))
  sc <- arrow::Scanner$create(ds, projection = cols, filter = flt, use_threads = FALSE)
  as.data.frame(sc$ToTable())
}

#' The grid of a benchmark corpus
#'
#' The release's 30-arc-second grid, recovered from the training rows (cell centres `lon`, `lat`
#' of cells `row`, `col`) of the corpus's first scored species, so every read of the corpus,
#' whole or in batches of species, places survey sites on exactly the same grid.
#' @inheritParams read_benchmark
#' @return `list(xmin, ymax, res)`, in degrees.
#' @export
benchmark_grid <- function(dir, corpus) {
  if (!requireNamespace("arrow", quietly = TRUE)) stop("Reading the benchmark needs the arrow package.", call. = FALSE)
  info <- benchmark_species(dir, corpus)
  k <- sort(info$species_key[info$scored])[1]
  .infer_grid(.read_parquet_keys(file.path(dir, corpus, "train_env.parquet"), k, c("lon", "lat", "row", "col")))
}

#' The survey-site cells of a benchmark corpus
#'
#' Every survey site of the corpus's scored species, as a cell `"row col"` on the release grid:
#' what [check_benchmark()] compares training rows against when a corpus is checked in batches
#' of species (`site_keys`).
#' @inheritParams read_benchmark
#' @param grid The corpus grid; default [benchmark_grid()].
#' @return A character vector of unique cell keys.
#' @export
benchmark_site_cells <- function(dir, corpus, grid = NULL) {
  grid <- grid %||% benchmark_grid(dir, corpus)
  info <- benchmark_species(dir, corpus)
  te <- .read_parquet_keys(file.path(dir, corpus, "test_env.parquet"), info$species_key[info$scored],
                           c("lon", "lat", "occ"))
  te <- te[!is.na(te$occ), ]
  rc <- .cell_rc(te$lon, te$lat, grid)
  unique(paste(rc$row, rc$col))
}

## The release grid from training rows (lon, lat are cell centres of row, col): the cell size from
## the widest pair of columns, the origin from every row.
.infer_grid <- function(tr) {
  if (!nrow(tr)) stop("No training rows to recover the grid from; pass `grid`.", call. = FALSE)
  res <- 1 / 120
  i <- which.min(tr$col); j <- which.max(tr$col)
  if (tr$col[j] > tr$col[i]) res <- (tr$lon[j] - tr$lon[i]) / (tr$col[j] - tr$col[i])
  list(xmin = stats::median(tr$lon - (tr$col + 0.5) * res),
       ymax = stats::median(tr$lat + (tr$row + 0.5) * res), res = res)
}

## Cell (row from the top, column from the left, 0-based) of points on a grid.
.cell_rc <- function(lon, lat, grid) {
  data.frame(row = as.integer(floor((grid$ymax - lat) / grid$res)),
             col = as.integer(floor((lon - grid$xmin) / grid$res)))
}

## The CHELSA V2.1 30-arc-second grid the release uses (ref/land30.json).
.chelsa_grid <- function() list(xmin = -180.00013888885, ymax = 83.99986041515, res = 0.0083333333)

#' The format of a benchmark corpus
#' @inheritParams read_benchmark
#' @return `"v16"` when `<dir>/<corpus>/train_env.parquet` exists, otherwise `"legacy"`.
#' @export
benchmark_format <- function(dir, corpus) {
  if (file.exists(file.path(dir, corpus, "train_env.parquet"))) "v16" else "legacy"
}

#' The corpora in a release directory
#' @param dir Release directory.
#' @return Corpus names: subdirectories holding `train_env.parquet`, and files `<corpus>.rds`
#'   of the older format.
#' @export
benchmark_corpora <- function(dir) {
  sub <- list.dirs(dir, full.names = FALSE, recursive = FALSE)
  v16 <- sub[file.exists(file.path(dir, sub, "train_env.parquet"))]
  f <- list.files(dir, pattern = "[.]rds$")
  old <- sub("[.]rds$", "", f[!grepl("_coords[.]rds$", f)])
  sort(unique(c(v16, old)))
}

#' Check a benchmark corpus against its data contract
#'
#' Before any model runs on a corpus, every species must pass:
#' * `columns`: the training and survey tables have exactly `occ` plus `predictors`;
#' * `labels`: `occ` is binary, training rows include presences and background, the survey has
#'   presences and absences;
#' * `complete_survey`: no survey site has a missing predictor;
#' * `coordinates`: longitude and latitude for every training row and survey site, row-aligned,
#'   finite and in range;
#' * `cell_ids` (release format only): every training row's `row`, `col` is the cell its
#'   coordinates fall in on the release grid;
#' * `no_site_cells`: no presence or background row lies in the same 30-arc-second cell as any
#'   survey site of the corpus (the leakage rule of the rebuild). With the release format the
#'   cells are the release's own (`train_cell`, `test_cell`); otherwise coordinates are put on a
#'   grid of `cell_deg` from (-180, 90).
#'
#' `release = "legacy"` checks a corpus the paper's revision used: its 23 predictors, no
#' `no_site_cells` check (the old builds do not satisfy it in every corpus), and coordinates that
#' may be absent (they are checked when present).
#'
#' @param species A corpus as returned by [read_benchmark()].
#' @param predictors Expected predictor names; default `benchmark_predictors(release)`.
#' @param cell_deg Grid cell size for `no_site_cells` when the corpus carries no cells, in
#'   degrees (30 arc seconds).
#' @param release `"auto"` (`"v16"` when every species carries release cells, as
#'   [read_benchmark()] gives for the release format, `"legacy"` otherwise), `"v16"` or
#'   `"legacy"`.
#' @param site_cells Run the `no_site_cells` check; default `TRUE` for `"v16"`, `FALSE` for
#'   `"legacy"`.
#' @param require_coordinates Fail species without coordinates; default `TRUE` for `"v16"`,
#'   `FALSE` for `"legacy"`.
#' @param site_keys The corpus's survey-site cells as `"row col"` keys ([benchmark_site_cells()]),
#'   for checking a corpus in batches of species; by default they are taken from `species`, which
#'   must then be the whole corpus.
#' @return A data frame with one row per species and check: `species`, `check`, `ok`, `detail`.
#'   `attr(, "ok")` is `TRUE` when every row passes; `attr(, "release")` is the contract used.
#' @export
#' @examplesIf requireNamespace("arrow", quietly = TRUE)
#' d <- tempfile()
#' write_toy_benchmark(d)
#' chk <- check_benchmark(read_benchmark(d, "toyA"))
#' attr(chk, "ok")
check_benchmark <- function(species, predictors = NULL, cell_deg = 1 / 120, release = c("auto", "v16", "legacy"),
                            site_cells = NULL, require_coordinates = NULL, site_keys = NULL) {
  key <- function(rc) paste(rc$row, rc$col)
  regrid <- function(xy) {
    m <- .lonlat(xy)
    data.frame(row = floor((90 - m$lat) / cell_deg), col = floor((m$lon + 180) / cell_deg))
  }
  has_cells <- length(species) > 0 &&
    all(vapply(species, \(s) !is.null(s$train_cell) && !is.null(s$test_cell), logical(1)))
  release <- match.arg(release)
  if (release == "auto") release <- if (has_cells) "v16" else "legacy"
  predictors <- predictors %||% benchmark_predictors(release)
  site_cells <- site_cells %||% (release == "v16")
  require_coordinates <- require_coordinates %||% (release == "v16")
  sites <- if (!is.null(site_keys)) site_keys else if (site_cells) unique(unlist(lapply(species, function(s) {
    if (has_cells) key(s$test_cell) else if (!is.null(s$test_xy)) key(regrid(s$test_xy))
  })))
  rows <- list()
  add <- function(sp, check, ok, detail = "") {
    rows[[length(rows) + 1L]] <<- data.frame(species = sp, check = check, ok = isTRUE(ok), detail = detail)
  }
  for (s in names(species)) {
    x <- species[[s]]
    want <- c("occ", predictors)
    for (part in c("train", "test")) {
      got <- names(x[[part]])
      extra <- setdiff(got, want); miss <- setdiff(want, got)
      add(s, paste0("columns_", part), !length(extra) && !length(miss),
          paste(c(if (length(miss)) paste("missing:", paste(miss, collapse = ",")),
                  if (length(extra)) paste("extra:", paste(extra, collapse = ","))), collapse = "; "))
    }
    ytr <- .as_occ01(x$train$occ); yte <- .as_occ01(x$test$occ)
    add(s, "labels", !anyNA(ytr) && !anyNA(yte) && length(unique(ytr)) == 2 && length(unique(yte)) == 2,
        sprintf("training %d/%d, survey %d/%d presences", sum(ytr == 1, na.rm = TRUE), length(ytr),
                sum(yte == 1, na.rm = TRUE), length(yte)))
    pv <- intersect(predictors, names(x$test))
    na_sites <- sum(!stats::complete.cases(x$test[, pv, drop = FALSE]))
    add(s, "complete_survey", na_sites == 0, if (na_sites) sprintf("%d sites with a missing predictor", na_sites) else "")
    okxy <- function(xy, n) {
      if (is.null(xy)) return("absent")
      m <- as.matrix(.lonlat(xy))
      if (nrow(m) != n) return(sprintf("%d rows for %d", nrow(m), n))
      if (any(!is.finite(m))) return("non-finite")
      if (any(abs(m[, "lon"]) > 180 | abs(m[, "lat"]) > 90)) return("out of range")
      ""
    }
    msg <- c(train = okxy(x$train_xy, nrow(x$train)), test = okxy(x$test_xy, nrow(x$test)))
    okc <- all(msg == "" | (!require_coordinates & msg == "absent"))
    add(s, "coordinates", okc, paste(sprintf("%s: %s", names(msg)[msg != ""], msg[msg != ""]), collapse = "; "))
    if (has_cells) {
      det <- if (nrow(x$train_cell) != nrow(x$train) || nrow(x$test_cell) != nrow(x$test)) {
        "cell rows not aligned with the tables"
      } else if (!is.null(x$grid) && msg[["train"]] == "") {
        m <- .lonlat(x$train_xy)
        bad <- sum(key(.cell_rc(m$lon, m$lat, x$grid)) != key(x$train_cell))
        if (bad) sprintf("%d training rows whose row, col is not the cell of their coordinates", bad) else ""
      } else ""
      add(s, "cell_ids", det == "", det)
    }
    if (!site_cells) next
    if (has_cells) {
      hit <- sum(key(x$train_cell) %in% sites)
      add(s, "no_site_cells", hit == 0, if (hit) sprintf("%d training rows in survey-site cells", hit) else "")
    } else if (msg[["train"]] == "") {
      hit <- sum(key(regrid(x$train_xy)) %in% sites)
      add(s, "no_site_cells", hit == 0, if (hit) sprintf("%d training rows in survey-site cells", hit) else "")
    } else {
      add(s, "no_site_cells", FALSE, "no training coordinates")
    }
  }
  out <- do.call(rbind, rows)
  attr(out, "ok") <- all(out$ok)
  attr(out, "release") <- release
  out
}

#' Write a small toy release in the benchmark's format
#'
#' Two corpora (`toyA`, `toyB`) in the release layout [read_benchmark()] reads:
#' `<dir>/<corpus>/train_env.parquet`, `test_env.parquet` and `species.csv`. Species are
#' simulated ([simulate_sdm_corpus()]) and carry the 24 contract predictors (the five simulated
#' ones plus smooth functions of position and noise under the remaining names). Training rows
#' sit at the centres of 30-arc-second cells of the CHELSA grid, with that cell's `row`, `col`;
#' none lies in a survey-site cell. The tables carry the season columns and `survey_months`, as
#' the release does. One extra species per corpus is marked `scored = False` in `species.csv`
#' but kept in the tables, so the scored-only filter is exercised. For testing pipelines end to
#' end without the real release; needs the arrow package.
#'
#' @param dir Directory to write into.
#' @param n_species Scored species per corpus.
#' @param seed Random seed.
#' @return The corpus directories, invisibly.
#' @export
write_toy_benchmark <- function(dir, n_species = 3L, seed = 32639L) {
  if (!requireNamespace("arrow", quietly = TRUE)) stop("Writing the toy benchmark needs the arrow package.", call. = FALSE)
  dir.create(dir, recursive = TRUE, showWarnings = FALSE)
  pn <- benchmark_predictors()
  sim_env <- paste0("bio", 1:5)   # simulate_sdm_corpus() predictor names, mapped by name onto pn[1:5]
  g <- .chelsa_grid()
  key <- function(rc) paste(rc$row, rc$col)
  paths <- character()
  for (k in 1:2) {
    nm <- c("toyA", "toyB")[k]
    sim <- simulate_sdm_corpus(n_species = n_species + 1L, seed = seed + k)
    tabs <- .with_seed(seed + 100L + k, {
      extra <- function(lon, lat) {
        u <- (lon - 10) / 4; v <- (lat - 45) / 3
        m <- sapply(seq_len(19), \(j) sin(j * u) + cos(j * v / 2) + stats::rnorm(length(u), sd = 0.2))
        m <- matrix(m, ncol = 19, dimnames = list(NULL, pn[6:24]))
        as.data.frame(m)
      }
      sites <- unique(unlist(lapply(sim$species, \(s) key(.cell_rc(s$test_xy$lon, s$test_xy$lat, g)))))
      tr <- list(); te <- list(); info <- list()
      spn <- names(sim$species)
      for (j in seq_along(spn)) {
        s <- spn[j]; x <- sim$species[[s]]
        rc <- .cell_rc(x$train_xy$lon, x$train_xy$lat, g)
        keep <- !key(rc) %in% sites
        rc <- rc[keep, ]
        lon <- g$xmin + (rc$col + 0.5) * g$res; lat <- g$ymax - (rc$row + 0.5) * g$res
        p <- x$train[keep, sim_env]; names(p) <- pn[1:5]
        tr[[s]] <- data.frame(species_key = s, pa = as.integer(x$train$occ[keep] == 1), lon = lon, lat = lat,
                              row = rc$row, col = rc$col, season_cls = NA_character_, in_survey_season = NA,
                              p, extra(lon, lat))
        q <- x$test[, sim_env]; names(q) <- pn[1:5]
        te[[s]] <- data.frame(species_key = s, site = sprintf("%s-%s-%d", nm, s, seq_len(nrow(x$test))),
                              occ = as.integer(x$test$occ == 1), lon = x$test_xy$lon, lat = x$test_xy$lat,
                              q, extra(x$test_xy$lon, x$test_xy$lat), survey_months = "5;6")
        scored <- j <= n_species
        info[[s]] <- data.frame(species_key = s, corpus = nm, test_sites = nrow(x$test),
                                test_presences = sum(x$test$occ == 1), presences_used = sum(tr[[s]]$pa),
                                background = sum(tr[[s]]$pa == 0), scored = if (scored) "True" else "False",
                                score_why = if (scored) "" else "toy: left out of scoring")
      }
      lapply(list(train = tr, test = te, species = info), \(l) { d <- do.call(rbind, l); rownames(d) <- NULL; d })
    }, default_kind = TRUE)
    od <- file.path(dir, nm)
    dir.create(od, showWarnings = FALSE)
    .write_parquet_atomic(tabs$train, file.path(od, "train_env.parquet"))
    .write_parquet_atomic(tabs$test, file.path(od, "test_env.parquet"))
    .write_csv_atomic(tabs$species, file.path(od, "species.csv"))
    paths <- c(paths, od)
  }
  invisible(paths)
}

.write_parquet_atomic <- function(df, path) {
  tmp <- paste0(path, ".tmp")
  arrow::write_parquet(df, tmp)
  if (!file.exists(tmp) || file.size(tmp) == 0) stop("empty write: ", tmp, call. = FALSE)
  file.rename(tmp, path)
}

.write_csv_atomic <- function(df, path) {
  tmp <- paste0(path, ".tmp")
  utils::write.csv(df, tmp, row.names = FALSE)
  if (!file.exists(tmp) || file.size(tmp) == 0) stop("empty write: ", tmp, call. = FALSE)
  file.rename(tmp, path)
}
