# analysis: the paper's pipeline

One [`targets`](https://docs.ropensci.org/targets/) project per data source (`_targets.yaml`), so each reruns only
when its own inputs change:

| Project | Inputs | What it does |
|---|---|---|
| `corpus` | the 15 corpora of the survey benchmark release | data-contract check; classical models and default TabPFN on the survey test, block CV and the random and spatial presence-background hold-outs (`tabpfnsdm::holdout_splits()`, block size chosen per species); finetuned models when their weights exist |
| `elith` | the `disdat` R package (Elith et al. 2020) | the 226-species benchmark built from the raw package data (`tabpfnsdm::build_disdat_benchmark()`, identical to the data the paper used); classical models and default TabPFN on the survey test, block CV and the same random and spatial hold-outs as the corpora, with a regression check against the reported survey scores; finetuned models |
| `sage` | the user's download of SAGE's data (Zenodo 21297133; HDF5, keep it on local disk) | the 300-species SAGE corpus built from the raw files (a finetuning source; scored like the corpora); SAGE's own benchmark, all 5,771 species trained with SAGE's own draws and scored with SAGE's evaluator ported to R, default and finetuned TabPFN against the DeepSDM's predictions; macro, by-records and slope comparisons |
| `reptiles` | the user's GBIF reptile records and expert range polygons (licensed; validation only) | the corpus built from raw downloads (thinning, CHELSA extraction, 800 species, 600/200 split, range-labelled test halves); default TabPFN and the reptile-only and all-datasets finetunes on the 196 held-out species; the records' coordinates as the simulation's effort points |
| `simulation` | CHELSA V2.1 bioclim layers and DEM, a WorldClim layer, and the reptile records (from `reptiles`) | the landscape simulator (`tabpfnsdm::simulate_species_set()`): window pools, training and evaluation species under a radial and an empirical effort bias, TabPFN finetuned on the simulated species, default and finetuned TabPFN scored on the biased hold-out and the survey, and the difference-in-differences by bias level. The CHELSA stack (~49 GB in memory), the finetune and the scoring are slow steps; `simulation: toy: true` runs it all on a synthetic landscape |
| `paper` | the other projects' score files, species data (chunk files) and per-site survey predictions | every table, figure and quoted number of the paper and Supplement: Table 1 and Figure 2, hold-out vs survey, block-CV cost, sample size and extent (M4), calibration and reliability, where finetuning helps, blanketing, recording effort, tuned RF, unbalanced TabPFN, deep SDMs, SAGE, reptiles, simulation, timing; `numbers.csv` holds every number with an id. All fast (CPU) |
| `paper_extra` | the `corpus` and `elith` outputs | the cross-dataset transfer matrix, the leave-one-out and hold-out finetunes, gain against the number of finetuning species, per-species tuned random forest, Elith et al. by region, dataset counts and the benchmark maps (Figure 2). All fast (CPU). To be merged into `paper` |
| `biassim` | CHELSA and the `simulation` project's effort windows | the regional sampling-bias simulation: datasets that differ only in their spatial bias, finetunes per dataset, on all and leaving each out, their scores and bias slopes, the tables and Figure 6. Finetunes and scoring are slow; `biassim: toy: true` runs it on a synthetic landscape |
| `xai` | the `corpus` and `biassim` outputs and the finetuned weights | what finetuning changes inside TabPFN: vote maps, task vectors, the bias probe, loss-change allocation, the context-length test, richness and community summaries, the vote-broadening tests, and Figures 7 and 8 (scripts in `xai/`; the GPU steps are slow) |

A few steps run as stand-alone scripts in `extras/` (see its README). `RESULTS_MAP.md` maps every result of the paper
and its Supplement to its project and target.

## Settings

`config.yaml` holds the paths, a `compute` / `load` switch per project, and run settings (CPU workers, which
classical models, whether default TabPFN runs and on which device, bootstrap draws). Every path can be overridden by
an environment variable (`TABPFNSDM_BENCHMARK`, `TABPFNSDM_DISDAT_BUNDLE`, `TABPFNSDM_DISDAT_COORDS`, `TABPFNSDM_REFERENCE`,
`TABPFNSDM_RELEASED`, `TABPFNSDM_WEIGHTS`, `TABPFNSDM_OUTPUT`), every mode by `TABPFNSDM_MODE_<PROJECT>`, and the
config file itself by `TABPFNSDM_CONFIG`. In `load` mode a project reads the released results instead of computing.

All 37 finetuned models retrain for the rerun (`finetune_manifest()`): one per survey source (17), one on all 17,
one leaving each out (17), one block-CV-trained on all 17, and one on the reptiles. Each dataset's finetuned scores
depend on its own per-dataset model, the all-datasets model and its leave-one-out model.

## Slow steps

Every result computes from data, but some steps take hours or a GPU: loading the global CHELSA stack, finetuning
TabPFN, scoring TabPFN on the full corpora and on SAGE's 5,771 species, the deep SDMs, tuning random forests. These
are guarded: they stop with a message naming where they are normally run unless slow steps are allowed
(`run: allow_slow: true` in the configuration, or `TABPFNSDM_ALLOW_SLOW=true`). A guarded step whose output is already
built is not rerun. Each slow step has a reduced twin, run by the test suite or the toy configuration
(`config_toy.yaml`: synthetic data, tiny models, CPU), so its code is exercised even when the full step is not.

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
