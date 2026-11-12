# tabpfnsdm

Species distribution modelling with [TabPFN](https://github.com/PriorLabs/TabPFN), a pretrained tabular foundation
model, and the code for the paper *A Niche in the Machine*.

> **Status: under construction.** The package and pipeline are being assembled. Nothing here is ready to use yet.

## What is here

| Folder | Contents |
|---|---|
| `R/` | The R package: default TabPFN for presence-background data (a balanced subsample ensemble), finetuning, classical comparators with matched settings, scoring against presence-absence surveys, and the joint mixed model used to compare models across datasets |
| `python/` | The Python side: the balanced ensemble, finetuning and scoring, called from R through reticulate or run directly |
| `notebooks/` | Worked examples as Jupyter notebooks, each runnable in Colab |
| `analysis/` | The pipeline that regenerates every table and figure in the paper, one `targets` project per data source |
| `hpc/` | Slurm templates for the GPU work |
| `tests/`, `python/tests/` | Unit tests on small simulated data |

## The package

```r
library(tabpfnsdm)
corpus <- simulate_sdm_corpus()                    # toy presence-background + survey data
sp  <- corpus$species$sp1

fit <- fit_tabpfn_sdm(sp$train)                   # default TabPFN: 16 balanced subsamples
p   <- predict(fit, sp$test)                      # needs Python with tabpfn (set up on first use)
score_sdm(sp$test$occ, p)                         # ROC-AUC, PR-AUC, calibration slope

cmp <- fit_comparators(sp$train)                  # RF, MaxNet, GAM, MLP with the paper's settings
w   <- finetune_tabpfn_sdm(corpus$species, "ft.pt")  # finetune on many species (GPU; hours)
fit_ft <- fit_tabpfn_sdm(sp$train, weights = w)       # default ensemble, finetuned network
cv  <- block_cv_folds(sp$train_xy, sp$test_xy,    # spatial block CV over survey sites
                      sp$train$occ, sp$test$occ, species = "sp1")
```

On a cluster, `write_sdm_tasks()` writes the species as task files for the command line:
`python -m tabpfnsdm finetune --tasks DIR --out ft.pt` and
`python -m tabpfnsdm score --tasks DIR --weights ft.pt --out-dir scores/`.

For tidymodels (and so ENMTools 2.0), default TabPFN is also a parsnip model:

```r
spec <- tabpfn_sdm(n_estimators = 16) |> parsnip::set_engine("tabpfnsdm")
wf   <- workflows::workflow(present ~ ., spec)
```

The outcome is a two-level factor; the presence level is found by name (`present`, `presence`,
`yes`, `1`, `TRUE`) or given with `set_engine("tabpfnsdm", presence_level = ...)`.
`compare_models()` fits the paper's joint mixed model to per-species scores of many models.

TabPFN runs through the Python package in `python/tabpfnsdm`. Installing the R package (from
GitHub or a source tarball) copies it into the installed package through `./configure`, so
nothing else needs installing beyond Python with `tabpfn`; it can also be pip-installed on its own
from `python/`. Python's PyTorch and the R
`torch` package (used by the MLP comparator) cannot be loaded in the same R session on
Windows; run them in separate sessions.

## Data

The survey benchmark the paper uses is released separately, with its own build code and documentation. The paper's
results are released on Zenodo, so every table and figure can be rebuilt without a GPU.

## Licence

Code: MIT. The TabPFN weights carry their own non-commercial licence from Prior Labs; this package does not
redistribute them.
