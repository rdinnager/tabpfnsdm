# analysis/extras: stand-alone steps of the paper not yet wired into a `targets` project

These scripts produced results reported in the paper or its Supplement during the v16 rerun (Vulcan, 16–28 Nov 2026).
They were ported here unchanged except for their paths: every absolute path is now an environment variable or an
argument (`TABPFNSDM_REPO`, `TABPFNSDM_PROJECT`, `TABPFNSDM_RUNS`, `TABPFNSDM_WEIGHTS_DIR`, and the `OOCS_*` inputs
below). Each writes its outputs with temp-file-then-rename and skips finished pieces, so a rerun continues where it
stopped. GPU steps are marked; run them on a GPU node, never on a login node.

| Folder | Script(s), in order | Result | Compute |
|---|---|---|---|
| `oocs/` | `oocs_build.R` → `oocs_predict.R` → `oocs_reference.R` → `oocs_analysis.R` → `fig_oocs_effort.R` | recording effort for unsurveyed GBIF species outside the benchmark (437 species): its table and figure; the main text's "it reached 437 unsurveyed GBIF species at about half the size" | build: CPU, needs the GBIF snapshot cells and the benchmark's predictor-extraction helpers (`OOCS_BENCHMARK`, `OOCS_GBIF_CELLS`, `OOCS_EXTRACTION_HELPERS`, `OOCS_PRECIP_CORRECTIONS`, `OOCS_SEASONAL_DIR`, `OOCS_TOPO_DIR`), which belong to the `sdm-survey-benchmark` release, not this repository; predict: GPU; the rest CPU |
| `blend/` | `wise-score.R` (calls `wise_blend.py`) | blending each dataset's per-dataset finetune with the pretrained weights (WiSE-FT, α = 0.25, 0.5, 0.75; models wise025 …): its table | GPU |
| `deep_checks/` | `deep_insample.py`, `deep_check.py`, `deep_holdout.R` | the DeepSDM / MaskSDM checks: in-sample scores of each fit's best checkpoint, the capped-presence and frequent-checkpoint refit, and the presence–background hold-out scores (the deep-SDM hold-out table) | GPU |
| `reptiles/` | `reptile-score.R` | the reptile-only and all-datasets finetunes and the classical models on the 196 held-out reptile species (range-map labels); default TabPFN comes from the `reptiles` project | GPU (finetunes), CPU (classical) |
| `sage/` | `sage_sites.R` | per-site survey predictions of default TabPFN and the classical models for the SAGE dataset's test species, which the SAGE corpus run did not save (feeds the recording-effort analysis) | GPU |

`oocs_reference.R` reads the `paper` project's `sites` and `effort` targets (`Rscript oocs_reference.R <store> <out_csv>`,
with `<store>` = `analysis/_targets/paper`).
