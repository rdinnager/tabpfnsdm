# analysis: the paper's pipeline

One [`targets`](https://docs.ropensci.org/targets/) project per data source (`_targets.yaml`), so each reruns only
when its own inputs change:

| Project | Inputs | What it does |
|---|---|---|
| `corpus` | the 15 corpora of the survey benchmark release | data-contract check; classical models and default TabPFN on the survey test, block CV and the random and spatial presence-background hold-outs (`tabpfnsdm::holdout_splits()`, block size chosen per species); finetuned models when their weights exist |
| `elith` | the Elith et al. (2020) benchmark | classical models and default TabPFN on the survey test and on the same random and spatial hold-outs as the corpora, with a regression check against the reported survey scores; finetuned models |
| `sage` | SAGE as distributed | released default-TabPFN and DeepSDM results; finetuned models rescored |
| `reptiles` | reptile range-map corpus (validation only) | released default TabPFN; reptile-only and all-datasets finetunes rescored |
| `simulation` | the simulator | released results |
| `paper` | the other projects' score files | Table 1 (joint mixed model) and `numbers.csv`, every number the text quotes |

## Settings

`config.yaml` holds the paths, a `compute` / `load` switch per project, and run settings (CPU workers, which
classical models, whether default TabPFN runs and on which device, bootstrap draws). Every path can be overridden by
an environment variable (`TABPFNSDM_BENCHMARK`, `TABPFNSDM_DISDAT_BUNDLE`, `TABPFNSDM_DISDAT_COORDS`, `TABPFNSDM_REFERENCE`,
`TABPFNSDM_RELEASED`, `TABPFNSDM_WEIGHTS`, `TABPFNSDM_OUTPUT`), every mode by `TABPFNSDM_MODE_<PROJECT>`, and the
config file itself by `TABPFNSDM_CONFIG`. In `load` mode a project reads the released results instead of computing.

All 37 finetuned models retrain for the rerun (`finetune_manifest()`): one per survey source (17), one on all 17,
one leaving each out (17), one block-CV-trained on all 17, and one on the reptiles. Each dataset's finetuned scores
depend on its own per-dataset model, the all-datasets model and its leave-one-out model.

## Running

From this folder, in an R script (not `Rscript -e`):

```r
Sys.setenv(TAR_PROJECT = "corpus"); targets::tar_make(callr_function = NULL)
Sys.setenv(TAR_PROJECT = "paper");  targets::tar_make(callr_function = NULL)
```

`callr_function = NULL` runs the pipeline in the current R session. On Windows, `tar_make()`'s default outer
process crashed without a message as soon as the parallel `crew` workers started; in-session it runs fine.

Smoke test on a toy release, everything on CPU:

```r
tabpfnsdm::write_toy_benchmark("output_toy/benchmark")
Sys.setenv(TABPFNSDM_CONFIG = "config_toy.yaml")
for (p in c("corpus", "paper")) { Sys.setenv(TAR_PROJECT = p); targets::tar_make(callr_function = NULL) }
```

Default TabPFN on the real corpora is a GPU job; set `run: tabpfn_device` accordingly. TabPFN runs in a separate R
process from the classical models, because Python's PyTorch and R's `torch` (used by the MLP) cannot share one.
