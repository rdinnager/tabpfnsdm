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
    fit_args = if (reduced) list(max_epochs = 2L, batch_size = 64L, warmup = 5L, arch = NULL, threads = 2L)
               else list(max_epochs = as.integer(d$max_epochs %||% 250L)))
}

deep_reduced_arch <- function(model) if (model == "deepsdm") list(width = 16L, n_blocks = 1L) else
  list(d = 8L, n_blocks = 1L, h = 2L)

deep_dir <- function(cfg) {
  d <- file.path(cfg$paths$output, "corpus", "deep")
  dir.create(d, recursive = TRUE, showWarnings = FALSE)
  d
}

#' Where the deep targets get their corpora: the corpus project's chunk files (`chunk_files`, a character vector,
#' grouped by corpus in their order), or a list of corpora already in memory (tests). Returns the corpus names and a
#' reader of one corpus, so the joint table is built one corpus at a time (deep_sdm_data(read = )) and no step holds
#' every corpus at once (the v16 benchmark is tens of GB in R; Vulcan's CPU nodes have about 125 GB).
deep_corpus_source <- function(x) {
  if (is.character(x)) {
    ## unname: targets hands a pattern's files over named by branch, and lapply() + c() would prefix every species
    ## name with it ("chunk_files_<hash>_1.3HLZN"), which breaks the validation match and the block-fold seed
    x <- unname(x)
    corpus <- sub("_chunk[0-9]+[.]rds$", "", basename(x))
    groups <- split(x, factor(corpus, levels = unique(corpus)))
    list(names = names(groups), read = function(k) do.call(c, lapply(groups[[k]], readRDS)))
  } else {
    nm <- vapply(x, \(cc) cc[[1]]$source, "")
    list(names = nm, read = function(k) x[[match(k, nm)]])
  }
}

#' The validation species of the deep fits: never used for epoch selection, and the species the M3 comparison
#' scores. In the corpus project they are the species split's set-aside species (`split`: the `species_split`
#' target, roles in `roles` = `scored_roles`), the same species the finetuned, tuned and unbalanced models are
#' scored on, as the revision used its frozen finetuning split. Without a split: a CSV (columns corpus, species)
#' when configured (`deep_sdm: validation` or `paths: validation_species`), else a seeded draw of `val_share` of
#' each corpus's species. `corpora`: chunk files or corpora, as deep_corpus_source() takes.
deep_validation_species <- function(cfg, corpora, split = NULL, roles = "validation") {
  s <- deep_settings(cfg)
  src <- deep_corpus_source(corpora)
  ## the reduced twin uses the seeded draw: the toy configuration scores every species, which would leave none to
  ## select epochs on
  if (!is.null(split) && !s$reduced) {
    v <- split[split$role %in% roles, c("corpus", "species")]
    return(v[v$corpus %in% src$names, ])
  }
  if (!is.null(s$validation) && file.exists(s$validation)) {
    v <- read_csv_plain(s$validation)
    return(v[c("corpus", "species")])
  }
  out <- lapply(src$names, function(k) {
    sp <- sort(names(src$read(k))); n <- max(1L, round(s$val_share * length(sp)))
    pick <- tabpfnsdm:::.with_seed(32639L, sample(sp, n), default_kind = TRUE)
    data.frame(corpus = k, species = sort(pick))
  })
  do.call(rbind, out)
}

#' Build and save the joint table of one regime, one corpus at a time; returns the file path.
deep_data_file <- function(cfg, corpora, regime, validation) {
  f <- file.path(deep_dir(cfg), paste0("data_", regime, ".rds"))
  s <- deep_settings(cfg)
  if (!file.exists(f)) {
    if (!s$reduced) guard_slow(cfg, paste0("joint deep-SDM table, ", regime, " (tens of minutes, tens of GB); or put it at ", f),
                               "a CPU node with about 64 GB")
    src <- deep_corpus_source(corpora)
    d <- tabpfnsdm::deep_sdm_data(src$names, regime, validation = validation, read = src$read)
    tmp <- paste0(f, ".tmp")
    saveRDS(d, tmp, compress = FALSE)
    if (!file.exists(tmp) || file.size(tmp) == 0) stop("empty write: ", tmp)
    file.rename(tmp, f)
  }
  f
}

#' Fit one model x seed on one regime's table and score it, in a fresh R process: the fit runs the package's Python
#' trainer through reticulate, and Python's PyTorch must not share a process with R's torch (the MLP comparator).
#' A finished run directory is reused without training.
deep_fit_scores <- function(cfg, data_file, model, seed) {
  s <- deep_settings(cfg)
  regime <- sub("^data_(.*)[.]rds$", "\\1", basename(data_file))
  run_dir <- file.path(deep_dir(cfg), sprintf("%s_%s_s%d", model, regime, seed))
  done <- file.path(run_dir, "runs", sprintf("%s_%s_s%d", model, if (regime == "block") "block" else "asis", seed), "done.json")
  if (!file.exists(done) && !s$reduced)
    guard_slow(cfg, sprintf("%s fit, regime %s, seed %d (1-2 h on a GPU); or put the finished run directory at %s",
                            model, regime, seed, run_dir))
  args <- s$fit_args
  if (s$reduced) args$arch <- deep_reduced_arch(model)
  res <- callr::r(function(data_file, model, seed, run_dir, device, args) {
    d <- readRDS(data_file)
    fit <- do.call(tabpfnsdm::fit_deep_sdm, c(list(data = d, model = model, seed = seed, run_dir = run_dir,
                                                   device = device), args))
    sc <- tabpfnsdm::score_deep_sdm(d, fit)
    sc$seed <- seed; sc$attempt <- fit$attempt; sc$best_epoch <- fit$best_epoch
    sc
  }, args = list(data_file = data_file, model = model, seed = seed, run_dir = run_dir, device = s$device, args = args),
  env = c(callr::rcmd_safe_env(), RETICULATE_PYTHON = Sys.getenv("RETICULATE_PYTHON"), R_LIBS = Sys.getenv("R_LIBS")),
  timeout = 7 * 24 * 3600)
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
    ## corpora come from the chunk files one corpus at a time (not the all-corpora corpus_data target)
    targets::tar_target(deep_validation, { contract; deep_validation_species(cfg, chunk_files, species_split, scored_roles) }),
    targets::tar_target_raw("deep_regime", deep_const(s$regimes)),
    targets::tar_target(deep_data, deep_data_file(cfg, chunk_files, deep_regime, deep_validation),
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
