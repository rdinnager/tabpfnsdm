## Inputs of the paper project: the other projects' score files, their species data (chunk files) and per-site
## predictions. Everything is computed from these; nothing here reads a released result.

#' Where a project writes its per-site survey predictions; NULL when the run does not save them.
sites_dir <- function(cfg, project) {
  if (isFALSE(cfg$run$save_sites)) NULL else out_path(cfg, project, "sites")
}

#' Score files the paper reads, by project: the corpus project's, and the elith project's own and finetuned scores.
paper_score_files <- function(cfg) {
  f <- c(corpus = if (project_mode(cfg, "corpus") == "load") released_path(cfg, "corpus", "scores.csv") else
           out_path(cfg, "corpus", "scores.csv"),
         elith = if (project_mode(cfg, "elith") == "load") released_path(cfg, "elith", "scores.csv") else
           out_path(cfg, "elith", "scores.csv"),
         elith_finetuned = out_path(cfg, "elith", "finetuned_scores.csv"),
         sage = out_path(cfg, "sage", "scores.csv"))
  f[file.exists(f)]
}

#' All per-species scores in one long table: corpus, species, regime, model, metric, value, n_sites, secs, n_train.
read_paper_scores <- function(files) {
  cols <- c("corpus", "species", "regime", "model", "metric", "value", "n_sites", "secs", "n_train")
  x <- lapply(files, function(f) {
    d <- read_csv_plain(f)
    for (k in setdiff(cols, names(d))) d[[k]] <- NA
    d[, cols]
  })
  d <- do.call(rbind, x)
  d <- d[!duplicated(d[, c("corpus", "species", "regime", "model", "metric")]), , drop = FALSE]
  rownames(d) <- NULL
  d
}

#' Restrict to the species no finetuned model was trained on, when the species split is available.
#' The split file has columns corpus, species, role ("finetune" or "validation"). Classical models and
#' default TabPFN have no cross-species stage, but the paper compares every model on the same species, so
#' all models are restricted alike. `roles_by_corpus` overrides `roles` for named corpora (disdat is scored on all its
#' set-aside species, validation and test: Russell, 2026-11-16).
restrict_to_validation <- function(scores, split_file, roles = "validation", roles_by_corpus = list()) {
  if (is.null(split_file) || !length(split_file) || !file.exists(split_file)) {
    attr(scores, "split") <- "none: every scored species kept (no species split file)"
    return(scores)
  }
  sp <- read_csv_plain(split_file)
  keep <- sp$role %in% roles
  for (cp in names(roles_by_corpus)) keep[sp$corpus == cp] <- sp$role[sp$corpus == cp] %in% roles_by_corpus[[cp]]
  v <- sp[keep, c("corpus", "species")]
  out <- scores[paste(scores$corpus, scores$species) %in% paste(v$corpus, v$species), , drop = FALSE]
  attr(out, "split") <- split_file
  out
}

#' The chunk files (species data) the corpus and elith projects wrote.
paper_chunk_files <- function(cfg) {
  dirs <- c(out_path(cfg, "corpus", "chunks"), out_path(cfg, "elith", "chunks"))
  sort(unlist(lapply(dirs, \(d) list.files(d, pattern = "_chunk[0-9]+[.]rds$", full.names = TRUE))))
}

#' Spatial measures of every species, from the chunk files (presence count, occupied cells, extent, fill,
#' how close the survey sites sit to the species' own records).
species_measures_from_chunks <- function(files) {
  out <- lapply(files, function(f) {
    sp <- readRDS(f)
    do.call(rbind, lapply(names(sp), function(s) {
      x <- sp[[s]]
      if (is.null(x$train_xy)) {
        m <- data.frame(n_pres = sum(as.character(x$train$occ) %in% c("1", "yes")), occ10 = NA, occ50 = NA,
                        extent_km2 = NA, density = NA, pres50 = NA, bg50 = NA, fill = NA, near10 = NA,
                        n_sites = nrow(x$test), survey_prev = NA)
      } else {
        m <- tabpfnsdm::species_spatial_measures(x$train$occ, x$train_xy, x$test_xy, x$test$occ)
      }
      cbind(data.frame(corpus = x$source %||% NA_character_, species = s), m)
    }))
  })
  d <- do.call(rbind, out)
  d[!duplicated(d[, c("corpus", "species")]), , drop = FALSE]
}

#' GBIF recording effort at every survey site of every species: presence cells of all the corpus's species within
#' the 3 x 3 window of 0.05-degree cells around the site (about 15 km). The release thins records to one per
#' 30 arc-second cell and species, so this counts species-cells rather than raw records.
site_effort_from_chunks <- function(files, cell_deg = 0.05, half_width = 1L) {
  ## One corpus's chunk files at a time (reading every chunk at once took 44 GB), and the corpus's presence records
  ## counted into cells ONCE, then looked up for each species (it used to re-count every record for every species).
  ## Same values: site_effort() keys records by floor(coord / cell_deg), and a cell's centre falls in that cell.
  ## 2026-11-18 tabpfn-rev-orch.
  grp <- sub("_chunk[0-9]+[.]rds$", "", basename(files))
  out <- lapply(split(files, grp), function(ff) {
    sp <- do.call(c, lapply(ff, readRDS))
    by_corpus <- split(names(sp), vapply(sp, \(x) x$source %||% NA_character_, ""))
    do.call(rbind, lapply(names(by_corpus), function(cp) {
      nm <- by_corpus[[cp]]
      pres <- do.call(rbind, lapply(nm, function(s) {
        x <- sp[[s]]
        if (is.null(x$train_xy)) return(NULL)
        p <- as.character(x$train$occ) %in% c("1", "yes")
        tabpfnsdm:::.lonlat(x$train_xy)[p, c("lon", "lat"), drop = FALSE]   # by name, never position (Russell 2026-11-18)
      }))
      if (is.null(pres)) return(NULL)
      cells <- effort_cells(pres$lon, pres$lat, cell_deg)
      do.call(rbind, lapply(nm, function(s) {
        x <- sp[[s]]
        if (is.null(x$test_xy)) return(NULL)
        data.frame(corpus = cp, species = s, site = seq_len(nrow(x$test_xy)),
                   effort = tabpfnsdm::site_effort(cells[, c("lon", "lat")], x$test_xy, counts = cells$n,
                                                   cell_deg = cell_deg, half_width = half_width))
      }))
    }))
  })
  do.call(rbind, unname(out))
}

#' Records counted into cell_deg cells: one row per occupied cell, at the cell centre, with its record count `n`.
effort_cells <- function(lon, lat, cell_deg) {
  ok <- is.finite(lon) & is.finite(lat)
  cx <- floor(lon[ok] / cell_deg); cy <- floor(lat[ok] / cell_deg)
  key <- paste(cx, cy); u <- !duplicated(key)
  data.frame(lon = (cx[u] + 0.5) * cell_deg, lat = (cy[u] + 0.5) * cell_deg, n = tabulate(match(key, key[u])))
}

#' The per-site survey predictions the corpus project saved (write_site_preds()).
paper_site_files <- function(cfg) {
  d <- sites_dir(cfg, "corpus")
  if (is.null(d)) return(character(0))
  sort(list.files(d, pattern = "[.]rds$", full.names = TRUE))
}
read_site_preds <- function(files) {
  if (!length(files)) return(NULL)
  do.call(rbind, lapply(files, readRDS))
}

#' Smoke runs only (config `run: paper_standins: true`): a toy release has no finetuned, tuned or unbalanced
#' models, so each missing model is stood in for by a copy of default TabPFN's scores (and site predictions)
#' with a small jitter, purely so that every paper target runs. Never used on real data.
paper_standins <- function(scores, sites = NULL, seed = 32639L) {
  need <- c(per_dataset = "default", all_datasets = "default", loo = "default", blk_all_datasets = "default", blk_loo = "default",
            unbalanced = "default", rf_tuned = "rf")
  need <- need[!names(need) %in% scores$model]
  set.seed(seed)
  add <- lapply(names(need), function(m) {
    d <- scores[scores$model == need[[m]], , drop = FALSE]
    if (m %in% c("blk_all_datasets", "blk_loo")) d <- d[d$regime == "block", , drop = FALSE]
    if (m == "rf_tuned") d <- d[d$regime == "survey", , drop = FALSE]
    if (m == "unbalanced") d <- d[d$regime %in% c("survey", "block"), , drop = FALSE]
    d$model <- m
    jit <- stats::rnorm(nrow(d), if (m == "per_dataset") 0.01 else 0, 0.01)
    d$value <- ifelse(d$metric == "calibration_slope", d$value * exp(jit), pmin(1, pmax(0, d$value + jit)))
    d
  })
  s <- rbind(scores, do.call(rbind, add))
  if (!is.null(sites)) {
    sa <- lapply(intersect(c("per_dataset", "all_datasets"), names(need)), function(m) {
      d <- sites[sites$model == "default", , drop = FALSE]
      d$model <- m
      d$p <- stats::plogis(stats::qlogis(pmin(pmax(d$p, 1e-6), 1 - 1e-6)) + stats::rnorm(nrow(d), 0, 0.2))
      d
    })
    sites <- rbind(sites, do.call(rbind, sa))
  }
  attr(s, "sites") <- sites
  attr(s, "standins") <- names(need)
  s
}

#' Optional inputs from the projects other sessions own: read when present, NULL otherwise.
read_if_exists <- function(path) if (length(path) && file.exists(path)) read_csv_plain(path) else NULL
