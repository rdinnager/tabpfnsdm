## Regional-bias simulation, step 1: choose the windows, write the finetune manifest, and check that reading a
## window by cropping CHELSA reproduces a species of the paper simulation (job 2325103) exactly.
##   Rscript prep.R            (CPU; a minute or two)
## Outputs: biassim/windows.rds, windows.csv, manifest.csv, prep_parity.txt. Resumable: an existing windows.rds is kept.
src <- dirname(gsub("~+~", " ", sub("^--file=", "", grep("^--file=", commandArgs(FALSE), value = TRUE)[1]), fixed = TRUE))
source(file.path(src, "lib.R"))

f_win <- path("windows.rds")
if (!file.exists(f_win)) {
  pool <- window_pool()
  ord <- ns$.sim_seed(D$seed, sample.int(length(pool)))
  stamp("pool of", length(pool), "windows")
  describe <- function(i) {
    pw <- pool[[i]]
    dr <- ns$.window_draws(list(r0 = pw$r0, c0 = pw$c0))
    win <- get_window(pw)
    if (is.null(win)) return(NULL)
    eff <- ns$.effort_weights(win, pw$kde)
    if (is.null(eff)) return(NULL)
    data.frame(pool = i, r0 = pw$r0, c0 = pw$c0, n_cell = pw$n_cell, lon = mean(win$xy[, 1]), lat = mean(win$xy[, 2]),
               frac_na = win$frac_na, truncated = dr$truncated, n_sites_target = dr$n_sites,
               n_sites = length(ns$.survey_sites(win, dr)),
               intensity_z = (dr$a_window - ns$.SIM$n_pres_a_mean) / ns$.SIM$n_pres_a_sd, kde_pts = pw$kde$n_pts)
  }
  overlaps <- function(a, b) abs(a$r0 - b$r0) < max(a$n_cell, b$n_cell) && abs(a$c0 - b$c0) < max(a$n_cell, b$n_cell)
  ## The base window of the one-region arms: mostly land, a whole (untruncated) region, a large survey and a typical
  ## sampling intensity. The separate-region windows: the next six in the same seeded order that do not overlap it or
  ## each other, with a usable survey; region truncation as drawn.
  lim <- if (TOY) list(na0 = 0.5, s0 = 100, z0 = 3, na1 = 0.5, s1 = 60, z1 = 3) else
    list(na0 = 0.10, s0 = 1500, z0 = 1, na1 = 0.40, s1 = 500, z1 = 1.5)
  base <- NULL; sep <- list(); tab <- list()
  for (i in ord) {
    d <- describe(i); if (is.null(d)) next
    taken <- c(if (!is.null(base)) list(base), sep)
    if (!TOY && any(vapply(taken, overlaps, TRUE, b = d))) next      # the toy landscape is too small for disjoint windows
    if (is.null(base) && !d$truncated && d$n_sites >= lim$s0 && d$frac_na <= lim$na0 && abs(d$intensity_z) <= lim$z0) {
      base <- d; d$role <- "base"
    } else if (length(sep) < D$n_datasets && d$n_sites >= lim$s1 && d$frac_na <= lim$na1 && abs(d$intensity_z) <= lim$z1) {
      sep[[length(sep) + 1L]] <- d; d$role <- sprintf("sep%d", length(sep))
    } else next
    tab[[length(tab) + 1L]] <- d
    stamp("picked", d$role, "pool", d$pool, sprintf("(%.1f, %.1f) land %.2f sites %d truncated %s", d$lon, d$lat, 1 - d$frac_na, d$n_sites, d$truncated))
    if (!is.null(base) && length(sep) == D$n_datasets) break
  }
  if (is.null(base) || length(sep) < D$n_datasets) stop("not enough windows met the rules")
  tab <- do.call(rbind, tab)
  write_csv_atomic(tab, path("windows.csv"))
  save_rds_atomic(list(base = pool[[base$pool]], sep = lapply(sep, function(d) pool[[d$pool]]), table = tab), f_win)
} else stamp("windows.rds exists, kept")

write_csv_atomic(manifest(), path("manifest.csv"))
stamp("manifest:", nrow(manifest()), "finetunes")

## ---- parity of the cropped window with the paper simulation -------------------------------------------------
if (!TOY) {
  store <- file.path(REPO, "analysis/_targets/simulation/objects")
  ev <- readRDS(file.path(store, "eval_effort")); pool <- window_pool()
  res <- character(0)
  for (j in unique(round(seq(1, length(ev), length.out = 12)))) {
    ref <- ev[[j]]
    hit <- which(vapply(pool, function(p) p$r0 == ref$window[["r0"]] && p$c0 == ref$window[["c0"]] &&
                                          p$n_cell == ref$window[["n_cell"]], TRUE))
    win <- get_window(pool[[hit[1]]])
    s <- as.numeric(sub("^.*_", "", ref$id))
    new <- tabpfnsdm::simulate_landscape_species(win, s + ns$.SIM$seed_offset, bias_strength = ref$meta$bias_strength,
                                                 effort = ns$.effort_weights(win, pool[[hit[1]]]$kde))
    cmp <- if (is.null(new)) "regenerated species is NULL" else
      c(train = all.equal(new$train, ref$train), survey = all.equal(new$test_independent, ref$test_independent),
        holdout = all.equal(new$test_holdout, ref$test_holdout))
    same <- !is.null(new) && all(cmp == "TRUE")
    res <- c(res, sprintf("%s: %s (window %d %d %d, %d pool match(es), train %d rows, survey %d sites)%s", ref$id,
                          if (same) "IDENTICAL" else "DIFFERENT", ref$window[["r0"]], ref$window[["c0"]], ref$window[["n_cell"]],
                          length(hit), nrow(ref$train), nrow(ref$test_independent),
                          if (same) "" else paste0(" :: ", paste(utils::head(cmp[cmp != "TRUE"], 4), collapse = " | "))))
  }
  writeLines(res, path("prep_parity.txt")); cat(res, sep = "\n")
  if (any(grepl("DIFFERENT", res))) stop("the cropped window does not reproduce the paper simulation's species")
}
stamp("prep done")
