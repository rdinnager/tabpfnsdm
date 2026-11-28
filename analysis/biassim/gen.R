## Regional-bias simulation, step 2: simulate the species of one dataset under every arm of its group.
##   Rscript gen.R <one|sep> <dataset 1-6> [workers]          (CPU; minutes)
## A candidate species (one seed) is simulated under every arm of the group: same niche, same true range, same
## detection; only the thinning of the records differs. It is kept only if every arm accepts it, so the arms hold the
## same species. The first n_ft kept candidates are the finetuning species, the next n_eval the set-aside species.
## Every species shows all 19 predictors (n_obs_range = 19, no hidden causal predictor): see the design note.
## Outputs per arm: species/<arm>/dNN_finetune.rds, dNN_eval.rds (the form tabpfnsdm::sim_study_species() gives),
## dNN_meta.csv, dNN.done; per group: sites/<group>_dNN.rds (survey sites with every surface's bias covariate) and
## surfaces/<group>_dNN.csv. Resumable: a dataset whose arms all have their .done file is skipped.
src <- dirname(gsub("~+~", " ", sub("^--file=", "", grep("^--file=", commandArgs(FALSE), value = TRUE)[1]), fixed = TRUE))
source(file.path(src, "lib.R"))
args <- commandArgs(TRUE)
group <- args[1]; k <- as.integer(args[2]); workers <- if (length(args) > 2) as.integer(args[3]) else 1L
stopifnot(group %in% c("one", "sep"), k %in% seq_len(D$n_datasets))
arms <- arms_of(group, k)
if (all(file.exists(vapply(arms$arm, done_file, "", k = k)))) { stamp(group, k, ": done already"); quit(save = "no") }

S <- dataset_setup(group, k)
win <- S$win
stamp(group, dname(k), ": window", S$pw$r0, S$pw$c0, S$pw$n_cell, "| land cells", nrow(win$env), "| survey sites", length(S$sites),
      "| arms", paste(arms$arm, collapse = " "))
print(S$info)

seed0 <- 910000000 + (if (group == "one") k else 10L + k) * 100000L
candidate <- function(i) {
  out <- lapply(seq_len(nrow(arms)), function(a)
    tabpfnsdm::simulate_landscape_species(win, seed0 + i, bias_strength = arms$strength[a], effort = S$effort[[arms$surface[a]]],
                                          n_obs_range = c(19L, 19L), p_drop_causal = 0))
  if (any(vapply(out, is.null, TRUE))) return(NULL)
  lapply(out, function(s) { s$train_unbiased <- NULL; s })
}
run <- function(idx) if (workers > 1L && .Platform$OS.type != "windows") parallel::mclapply(idx, candidate, mc.cores = workers) else lapply(idx, candidate)

want <- D$n_ft + D$n_eval
kept <- list(); kept_i <- integer(0); i0 <- 0L
while (length(kept) < want && i0 < 20L * want) {
  idx <- seq.int(i0 + 1L, i0 + max(workers * 2L, ceiling((want - length(kept)) * 1.2))); i0 <- max(idx)
  r <- run(idx)
  bad <- vapply(r, inherits, TRUE, what = "try-error")
  if (any(bad)) stop("simulation error: ", as.character(r[[which(bad)[1]]]))
  ok <- !vapply(r, is.null, TRUE)
  kept <- c(kept, r[ok]); kept_i <- c(kept_i, idx[ok])
  stamp("candidates to", i0, ":", length(kept), "kept")
}
if (length(kept) < want) stop("only ", length(kept), " of ", want, " species accepted")
kept <- kept[seq_len(want)]; kept_i <- kept_i[seq_len(want)]       # in candidate order, whatever the worker count
ids <- sprintf("bs_%s_%s_c%04d", group, dname(k), kept_i)
role <- rep(c("finetune", "eval"), c(D$n_ft, D$n_eval))

## the survey sites are the same cells for every species on the window
xy1 <- attr(kept[[1]][[1]]$test_independent, "coords")
stopifnot(nrow(xy1) == length(S$sites), isTRUE(all.equal(unname(as.matrix(xy1)), unname(win$xy[S$sites, , drop = FALSE]))))
save_rds_atomic(data.frame(site = seq_along(S$sites), lon = win$xy[S$sites, 1], lat = win$xy[S$sites, 2],
                           S$z[S$sites, , drop = FALSE], check.names = FALSE), path("sites", sprintf("%s_%s.rds", group, dname(k))))
cz <- stats::cor(S$z); S$info$mean_cor_other <- if (ncol(cz) > 1) (rowSums(cz) - 1) / (ncol(cz) - 1) else NA_real_
write_csv_atomic(S$info, path("surfaces", sprintf("%s_%s.csv", group, dname(k))))

keep_meta <- c("bias_strength", "n_pres", "n_pres_distinct", "n_bg", "prevalence", "prevalence_survey", "bias_realised",
               "bias_realised_holdout", "n_causal", "survey_n_sites", "region_truncated", "frac_window_accessible")
for (a in seq_len(nrow(arms))) {
  arm <- arms$arm[a]
  sims <- lapply(seq_along(kept), function(j) { s <- kept[[j]][[a]]; s$id <- ids[j]; s })
  sp <- tabpfnsdm::sim_study_species(sims, dname(k))
  meta <- do.call(rbind, lapply(seq_along(sims), function(j)
    data.frame(arm = arm, dataset = dname(k), species = ids[j], candidate = kept_i[j], role = role[j],
               as.data.frame(sims[[j]]$meta[keep_meta]))))
  save_rds_atomic(sp[role == "finetune"], species_file(arm, k, "finetune"))
  save_rds_atomic(sp[role == "eval"], species_file(arm, k, "eval"))
  write_csv_atomic(meta, path("species", arm, sprintf("%s_meta.csv", dname(k))))
  writeLines(format(Sys.time()), done_file(arm, k))
  stamp("arm", arm, ": written; median presences", stats::median(meta$n_pres), "| realised bias", round(mean(meta$bias_realised), 3))
}
stamp("gen done", group, dname(k))
