## Regional-bias simulation, step 4: score default TabPFN and the finetunes on one dataset's set-aside species.
##   Rscript score.R <arm> <dataset 1-6> [models]        (GPU; ~12 s per species per model)
## models (comma-separated; default "auto"):
##   default            default TabPFN
##   pd_dNN             the per-dataset finetune of dataset NN of the same arm (own when NN is this dataset, else cross)
##   all, loo           the arm's all-datasets finetune, and the leave-one-out finetune that left THIS dataset out
##   <arm>/<model>      any manifest model by name, scored under the label "<arm>.<model>" (e.g. the pilot's)
##   auto               default + every pd_dNN of the arm + all + loo, skipping (with a note) weights not yet written
## Regimes: "survey" (the simulator's unbiased presence-absence survey) and "holdout_biased" (its biased
## presence-background hold-out), scored with the pipeline's own tabpfn_species_list() (analysis/R/scoring.R).
## Outputs: scores/<arm>/dNN__<model>.csv and sites/<arm>/dNN__<model>.rds (per-site survey predictions, one file).
## Resumable: a model whose CSV exists is skipped. BIASSIM_NSPECIES: score only the first n species into
## scores_smoke/ (smoke test).
src <- dirname(gsub("~+~", " ", sub("^--file=", "", grep("^--file=", commandArgs(FALSE), value = TRUE)[1]), fixed = TRUE))
source(file.path(src, "lib.R"))
source(file.path(REPO, "analysis/R/scoring.R"))
args <- commandArgs(TRUE)
arm <- args[1]; k <- as.integer(args[2]); models <- if (length(args) > 2) strsplit(args[3], ",", fixed = TRUE)[[1]] else "auto"
man <- utils::read.csv(path("manifest.csv"), stringsAsFactors = FALSE)
if (identical(models, "auto")) {
  m <- man[man$arm == arm & !grepl("^pilot", man$model), ]
  models <- c("default", m$model[m$kind == "per_dataset"], if (any(m$kind == "all_datasets")) "all",
              if (any(m$model == paste0("loo_", dname(k)))) "loo")
}
weights_of <- function(model) {
  if (model == "default") return(NULL)
  key <- if (grepl("/", model, fixed = TRUE)) model else paste(arm, if (model == "loo") paste0("loo_", dname(k)) else model, sep = "/")
  w <- man$weights[paste(man$arm, man$model, sep = "/") == key]
  if (length(w) != 1L) stop("no manifest model ", key)
  if (nzchar(Sys.getenv("BIASSIM_SMOKE_WEIGHTS"))) w <- sub("[.]pt$", ".smoke.pt", w)   # the smoke finetune's file
  w
}
nsp <- envint("BIASSIM_NSPECIES", 0)
sub_dir <- if (nsp > 0) "scores_smoke" else "scores"
sp <- read_species(arm, k, "eval")
if (nsp > 0) sp <- sp[seq_len(min(nsp, length(sp)))]
corpus <- paste0(arm, "_", dname(k))
stamp(corpus, ":", length(sp), "species; models", paste(models, collapse = " "))

for (model in models) {
  label <- gsub("/", ".", model, fixed = TRUE)
  f <- path(sub_dir, arm, sprintf("%s__%s.csv", dname(k), label))
  if (file.exists(f)) { stamp(label, ": done already"); next }
  w <- weights_of(model)
  if (!is.null(w) && !file.exists(w)) { stamp(label, ": weights not written yet, skipped (", w, ")"); next }
  t0 <- Sys.time()
  tmp_sites <- path(sub_dir, arm, sprintf("tmp_sites_%s__%s", dname(k), label), "x"); tmp_sites <- dirname(tmp_sites)
  r <- tabpfn_species_list(sp, corpus, regimes = c("survey", "holdout_biased"), device = Sys.getenv("TABPFNSDM_TABPFN_DEVICE", "cuda"),
                           model = label, weights = w, site_dir = tmp_sites)
  sf <- list.files(tmp_sites, pattern = "[.]rds$", full.names = TRUE)
  if (length(sf) != length(sp)) stop(label, ": ", length(sf), " site files for ", length(sp), " species")
  save_rds_atomic(do.call(rbind, lapply(sf, readRDS)), path(if (nsp > 0) "sites_smoke" else "site_preds", arm, sprintf("%s__%s.rds", dname(k), label)))
  unlink(tmp_sites, recursive = TRUE)
  r$arm <- arm; r$dataset <- dname(k)
  write_csv_atomic(r, f)
  a <- r[r$metric == "roc_auc", ]
  stamp(sprintf("%s: %d species, %.1f min; mean ROC-AUC survey %.4f, biased hold-out %.4f", label, length(sp),
                as.numeric(difftime(Sys.time(), t0, units = "mins")), mean(a$value[a$regime == "survey"], na.rm = TRUE),
                mean(a$value[a$regime == "holdout_biased"], na.rm = TRUE)))
}
stamp("score done", corpus)
