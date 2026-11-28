## Regional-bias simulation, step 3: train one finetuned model of the manifest.
##   Rscript ft.R <manifest row | arm/model>            (GPU; ~2.5 h at 1,200 tasks x 20 epochs)
## The paper's recipe through tabpfnsdm::finetune_tabpfn_sdm(): a per-dataset model duplicates its species up to
## D$tasks tasks per epoch; the all-datasets and leave-one-out models give every source an equal share of D$tasks
## (cap_sources), as analysis/R/corpus_finetune.R::train_finetune() does. Only the length differs from the paper
## (epochs and tasks per epoch, see the design note). Resumable: a finished weights file is left alone and an
## interrupted run continues from its last finished epoch (<weights>.state).
## BIASSIM_MAX_STEPS: stop after that many optimizer steps and write to <weights>.smoke.pt (smoke test).
src <- dirname(gsub("~+~", " ", sub("^--file=", "", grep("^--file=", commandArgs(FALSE), value = TRUE)[1]), fixed = TRUE))
source(file.path(src, "lib.R"))
arg <- commandArgs(TRUE)[1]
man <- utils::read.csv(path("manifest.csv"), stringsAsFactors = FALSE)
row <- if (grepl("^[0-9]+$", arg)) man[man$row == as.integer(arg), ] else man[paste(man$arm, man$model, sep = "/") == arg, ]
if (nrow(row) != 1L) stop("no manifest row for '", arg, "'")
smoke <- envint("BIASSIM_MAX_STEPS", 0)
out <- if (smoke > 0) sub("[.]pt$", ".smoke.pt", row$weights) else row$weights
if (file.exists(out)) { stamp(row$arm, row$model, ":", out, "exists, nothing to do"); quit(save = "no") }

ks <- as.integer(strsplit(as.character(row$sources), ",", fixed = TRUE)[[1]])
sp <- read_species(row$arm, ks, "finetune")
multi <- row$kind != "per_dataset"
tps <- if (multi) max(1L, as.integer(floor(D$tasks / length(ks)))) else D$tasks
stamp(sprintf("%s/%s (%s): %d sources, %d species, %d epochs, target %d per source -> %s", row$arm, row$model, row$kind,
              length(ks), length(sp), row$epochs, tps, out))
t0 <- Sys.time()
w <- tabpfnsdm::finetune_tabpfn_sdm(sp, out, epochs = as.integer(row$epochs), target_per_source = tps, cap_sources = multi,
                                    device = Sys.getenv("TABPFNSDM_TABPFN_DEVICE", "cuda"),
                                    max_steps = if (smoke > 0) smoke else NULL,
                                    max_context = if (TOY) 60L else 1500L, max_query = if (TOY) 60L else 1500L)   # the package defaults outside the toy check
h <- attr(w, "history")
write_csv_atomic(h, sub("[.]pt$", "_history.csv", out))
print(h)
stamp(sprintf("done in %.2f h: %s", as.numeric(difftime(Sys.time(), t0, units = "hours")), out))
