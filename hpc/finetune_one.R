## Train one finetuned model of the corpus project's manifest (one Slurm array task per model).
##
##   Rscript ../hpc/finetune_one.R <model name | manifest row number>      (from analysis/, as hpc/finetune_array.sh does)
##
## Reads what the corpus project has already written (run it first with TABPFNSDM_TARGETS=prep, see
## hpc/finetune_array.sh): output/corpus/finetune_manifest.csv, output/corpus/species_split.csv and the chunk files of
## every source (this project's, and Elith et al.'s and SAGE's when those projects have run). Trains with the same
## function and settings as the corpus project's `weights` target (train_finetune()), so the weights file is the one
## that target would have written. Resumable: a finished weights file is left alone, and an interrupted run continues
## from its last finished epoch (<weights>.state).
args <- commandArgs(trailingOnly = TRUE)
if (length(args) != 1L) stop("usage: finetune_one.R <model name | manifest row number>")
for (f in list.files("R", pattern = "[.]R$", full.names = TRUE)) source(f)
cfg <- analysis_config()
S <- cfg$corpus %||% list()

## TABPFNSDM_FT_MANIFEST: another manifest file (e.g. the hold-out finetunes' rows written by finetune_manifest())
man <- utils::read.csv(Sys.getenv("TABPFNSDM_FT_MANIFEST", out_path(cfg, "corpus", "finetune_manifest.csv")),
                       stringsAsFactors = FALSE)
man <- man[man$kind != "reptile_only", ]          # the reptiles project trains that one
row <- if (grepl("^[0-9]+$", args)) man[as.integer(args), ] else man[man$model == args, ]
if (nrow(row) != 1L || is.na(row$model)) stop("no manifest row for '", args, "' (", nrow(man), " rows)")
if (file.exists(row$weights)) {
  cat(sprintf("[finetune_one] %s: %s exists, nothing to do\n", row$model, row$weights))
  quit(save = "no", status = 0)
}
split <- utils::read.csv(out_path(cfg, "corpus", "species_split.csv"), stringsAsFactors = FALSE)
chunks <- c(sort(list.files(out_path(cfg, "corpus", "chunks"), pattern = "_chunk[0-9]+[.]rds$", full.names = TRUE)),
            other_source_chunks(cfg))
srcs <- strsplit(row$sources, ",", fixed = TRUE)[[1]]
have <- unique(split$corpus)
if (length(miss <- setdiff(srcs, have))) stop(row$model, ": no species split for source(s) ", paste(miss, collapse = ", "))
cat(sprintf("[finetune_one] %s (%s, block_cv %s): %d sources, %d finetuning species -> %s\n", row$model, row$kind,
            row$block_cv, length(srcs), sum(split$role == "finetune" & split$corpus %in% srcs), row$weights))
t0 <- Sys.time()
w <- train_finetune(row, chunks, split, S, device = Sys.getenv("TABPFNSDM_TABPFN_DEVICE", cfg$run$tabpfn_device))
cat(sprintf("[finetune_one] %s done in %.1f h: %s\n", row$model, as.numeric(difftime(Sys.time(), t0, units = "hours")), w))
