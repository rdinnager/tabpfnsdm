## Project "corpus", M3: the multi-species deep SDMs (DeepSDM, MaskSDM), one network per model x regime x seed
## trained jointly on every corpus (tabpfnsdm::fit_deep_sdm(); REANALYSIS_LOG §CX in the revision).
##
## Slow-step policy (R/slow.R): a full fit is a GPU job (about 1 h per DeepSDM and 2 h per MaskSDM fit on 15
## corpora), and building the joint table from the full release takes tens of minutes and tens of GB. Both are
## guarded by guard_slow() unless their output is already in place (a finished run directory is reused without
## training). `deep_sdm: reduced: true` (the toy configuration and the tests) is the reduced twin: the same
## functions with tiny networks for two epochs, on CPU, one seed.

deep_settings <- function(cfg) {
  d <- cfg$deep_sdm %||% list()
  reduced <- isTRUE(d$reduced)
  list(
    run = isTRUE(d$run %||% TRUE),
    models = unlist(d$models %||% c("deepsdm", "masksdm")),
    regimes = unlist(d$regimes %||% c("survey", "block")),
    seeds = as.integer(unlist(d$seeds %||% c(32639L, 32640L, 32641L))),
    device = d$device %||% if (reduced) "cpu" else "cuda",
    reduced = reduced,
    validation = d$validation %||% cfg$paths$validation_species,
    val_share = d$val_share %||% 0.15,
    fit_args = if (reduced) list(max_epochs = 2L, batch_size = 64L, warmup = 5L, collapse_check = FALSE,
                                 arch = NULL, threads = 2L)
               else list(max_epochs = as.integer(d$max_epochs %||% 250L)))
}

deep_reduced_arch <- function(model) if (model == "deepsdm") list(width = 16L, n_blocks = 1L) else
  list(d = 8L, n_blocks = 1L, h = 2L)

deep_dir <- function(cfg) {
  d <- file.path(cfg$paths$output, "corpus", "deep")
  dir.create(d, recursive = TRUE, showWarnings = FALSE)
  d
}

#' The validation species of the deep fits: never used for epoch selection, and the species the M3 comparison
#' scores. In the corpus project they are the species split's set-aside species (`split`: the `species_split`
#' target, roles in `roles` = `scored_roles`), the same species the finetuned, tuned and unbalanced models are
#' scored on, as the revision used its frozen finetuning split. Without a split: a CSV (columns corpus, species)
#' when configured (`deep_sdm: validation` or `paths: validation_species`), else a seeded draw of `val_share` of
#' each corpus's species.
deep_validation_species <- function(cfg, corpora, split = NULL, roles = "validation") {
  s <- deep_settings(cfg)
  if (!is.null(split)) {
    v <- split[split$role %in% roles, c("corpus", "species")]
    return(v[v$corpus %in% vapply(corpora, \(cc) cc[[1]]$source, ""), ])
  }
  if (!is.null(s$validation) && file.exists(s$validation)) {
    v <- read_csv_plain(s$validation)
    return(v[c("corpus", "species")])
  }
  out <- lapply(corpora, function(cc) {
    sp <- sort(names(cc)); n <- max(1L, round(s$val_share * length(sp)))
    pick <- tabpfnsdm:::.with_seed(32639L, sample(sp, n), default_kind = TRUE)
    data.frame(corpus = cc[[1]]$source, species = sort(pick))
  })
  do.call(rbind, out)
}

#' Build and save the joint table of one regime; returns the file path.
deep_data_file <- function(cfg, corpora, regime, validation) {
  f <- file.path(deep_dir(cfg), paste0("data_", regime, ".rds"))
  s <- deep_settings(cfg)
  if (!file.exists(f)) {
    if (!s$reduced) guard_slow(cfg, paste0("joint deep-SDM table, ", regime, " (tens of minutes, tens of GB); or put it at ", f),
                               "a large-memory CPU node")
    names(corpora) <- vapply(corpora, \(cc) cc[[1]]$source, "")
    d <- tabpfnsdm::deep_sdm_data(corpora, regime, validation = validation)
    tmp <- paste0(f, ".tmp")
    saveRDS(d, tmp, compress = FALSE)
    if (!file.exists(tmp) || file.size(tmp) == 0) stop("empty write: ", tmp)
    file.rename(tmp, f)
  }
  f
}

#' Fit one model x seed on one regime's table, in a fresh R process (R torch and the TabPFN process's PyTorch
#' cannot share one), and score it. A finished run directory is reused without training.
deep_fit_scores <- function(cfg, data_file, model, seed) {
  s <- deep_settings(cfg)
  regime <- sub("^data_(.*)[.]rds$", "\\1", basename(data_file))
  run_dir <- file.path(deep_dir(cfg), sprintf("%s_%s_s%d", model, regime, seed))
  if (!file.exists(file.path(run_dir, "done.rds")) && !s$reduced)
    guard_slow(cfg, sprintf("%s fit, regime %s, seed %d (1-2 h on a GPU); or put the finished run directory at %s",
                            model, regime, seed, run_dir))
  args <- s$fit_args
  if (s$reduced) args$arch <- deep_reduced_arch(model)
  res <- callr::r(function(data_file, model, seed, run_dir, device, args) {
    d <- readRDS(data_file)
    fit <- do.call(tabpfnsdm::fit_deep_sdm, c(list(data = d, model = model, seed = seed, run_dir = run_dir,
                                                   device = device, verbose = FALSE), args))
    sc <- tabpfnsdm::score_deep_sdm(d, fit)
    sc$seed <- seed; sc$attempt <- fit$attempt; sc$best_epoch <- fit$best_epoch
    sc
  }, args = list(data_file = data_file, model = model, seed = seed, run_dir = run_dir, device = s$device, args = args),
  env = c(callr::rcmd_safe_env(), R_LIBS = Sys.getenv("R_LIBS")), timeout = 7 * 24 * 3600)
  res
}

#' Per-species scores averaged over seeds (as the revision's paired comparison did).
deep_seed_means <- function(scores) {
  if (is.null(scores) || !nrow(scores)) return(scores)
  k <- c("corpus", "species", "regime", "model", "metric", "is_val")
  a <- stats::aggregate(scores["value"], scores[k], mean, na.rm = TRUE)
  n <- stats::aggregate(list(n_seeds = scores$seed), scores[k], \(x) length(unique(x)))
  merge(a, n, by = k)
}

## a constant as a target command (`!!` would resolve in the global environment, not here)
deep_const <- function(v) as.call(c(list(as.name("c")), as.list(v)))

#' The M3 targets of the corpus project; empty when `deep_sdm: run: false`.
deep_sdm_targets <- function(cfg) {
  s <- deep_settings(cfg)
  if (!s$run) return(list())
  list(
    ## species_split and scored_roles are the corpus project's (corpus.R, R/corpus_finetune.R)
    targets::tar_target(deep_validation, { contract; deep_validation_species(cfg, corpus_data, species_split, scored_roles) }),
    targets::tar_target_raw("deep_regime", deep_const(s$regimes)),
    targets::tar_target(deep_data, deep_data_file(cfg, corpus_data, deep_regime, deep_validation),
                        pattern = map(deep_regime), format = "file"),
    targets::tar_target_raw("deep_model", deep_const(s$models)),
    targets::tar_target_raw("deep_seed", deep_const(s$seeds)),
    targets::tar_target(deep_scores, deep_fit_scores(cfg, deep_data, deep_model, deep_seed),
                        pattern = cross(deep_data, deep_model, deep_seed), deployment = "main"),
    targets::tar_target(deep_scores_file, write_csv_atomic(deep_scores, out_path(cfg, "corpus", "deep_scores.csv")),
                        format = "file"),
    targets::tar_target(deep_scores_mean_file,
                        write_csv_atomic(deep_seed_means(deep_scores), out_path(cfg, "corpus", "deep_scores_mean.csv")),
                        format = "file")
  )
}
