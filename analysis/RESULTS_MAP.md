# Where each result of the paper is computed

Every table, figure and quoted number of *A Niche in the Machine* and its Supplement, and the code that produces it.
Results are named by what they show, not by Supplement section number, because the Supplement is still being
renumbered. "Project" is a `targets` project of `analysis/_targets.yaml`; output files go to
`analysis/output/<project>/`. **Slow** = GPU or hours of CPU: guarded (`run: allow_slow`, see `analysis/README.md`)
and normally run on a GPU node; each has a toy twin in `config_toy.yaml`.

Status: ✅ computed by a pipeline target from data · 🟡 code is in this repository but runs as a stand-alone script
(`analysis/extras/`, see its README) · ⏳ the port is in work elsewhere (not yet in this branch) · ❌ gap.

## Main text

| Result | Project → target / file | Status |
|---|---|---|
| Benchmark counts (17 datasets, 4,466 species, 719 / 717 test species, survey sites per dataset) | corpus `species_split`; paper_extra `counts_file` (dataset_counts.csv); paper `inputs` | ✅ |
| Figure 1 (design of the benchmark) | paper `fig_overview_files` (the redrawn "v2" design figure is being ported in the main work tree, uncommitted) | ⏳ |
| Figure 2 (presence-only record density and survey sites; SAGE plots) | paper_extra `map_files` (fig_benchmark_map) | ✅ (SAGE panel needs `paths: sage_eval_locations`) |
| Figure 3 (how TabPFN is pretrained and predicts one species) | paper `fig_schematic_files`; the redrawn two-panel figure (`fig_tabpfn_main`) is in the main work tree, uncommitted | ⏳ |
| Default TabPFN = balanced 16-member ensemble; finetuning recipe (40 epochs, 53.2 M weights, 2,135–2,628 tasks per epoch) | package `fit_tabpfn_sdm()`, `finetune_tabpfn_sdm()`; corpus `weights` (slow) and its training histories | ✅ |
| Table 1 (means with 95% intervals; mean ranks; both tests) and Figure 4 | paper `table1`, `table1_files`, `ranks_files`, `fig_results_files` (the 95% species-intercept mixed model is in the main work tree, uncommitted) | ✅ / ⏳ |
| "Ranked first for 57% of species"; z = 19 for the leave-one-out finetune | paper `ranks_main` (ranks_mean.csv, ranks_posthoc.csv) | ✅ |
| Leave-one-out finetune on the 3,747 finetuning species of the withheld datasets (+0.009) | corpus `loo_all` (slow) → paper_extra `loo_all_file` | ✅ |
| Per-dataset finetunes on other datasets (−0.034 overall) | corpus `cross` (slow) → paper_extra `cm_summary_file` | ✅ |
| Gain grows with finetuning species (ρ = 0.53, p = 0.027) | paper_extra `gain_n_files` | ✅ |
| Tuned Random Forest no better than the standard one | corpus `rf_tune`/`rf_tuned` (per dataset), `rf_species` (per species; slow) → paper `rf_tuned_files`, paper_extra `rf_file` | ✅ |
| DeepSDM and MaskSDM below default TabPFN and RF | corpus `deep_sdm_targets()` (slow) → paper `deep_t1_files`, `ranks_deep`, `fig_deep_files` | ✅ |
| Calibration (median slopes 0.60–0.76; |slope − 1| 0.27 / 0.30 / 0.34) | paper `calibration_file` | ✅ |
| Spatial block survey test loss (0.020 / 0.021 / 0.019–0.022); block-trained finetunes | paper `blockcost_file`; corpus finetunes `blk_*` (slow) | ✅ |
| Figure 5 and the hold-out vs survey ranks | paper `holdout_files` | ✅ |
| Finetuning on the hold-out (+0.009 spatial hold-out, −0.022 survey) | corpus `weights` (ho_* rows, `finetunes: holdout: spatial`) and `holdout_ft` (slow) → paper_extra `ho_file` | ✅ |
| Effort-to-truth ratio (−80% per-dataset, about half for the others; 90–93% of species) | paper `effort_files` (effort_dependence.csv) | ✅ (effort counts species-cells; see the 2026-11-13 port report, gap 5) |
| Leave-one-out finetunes halve the ratio on the 3,361 species of unseen datasets | corpus `loo_all` site predictions → paper_extra `loo_effort_file` | ✅ |
| 437 unsurveyed GBIF species, about half the reduction | `analysis/extras/oocs/` | 🟡 (the species build needs inputs of the benchmark release) |
| Figure 6 (bias simulation) and its numbers (0.003 vs 0.034) | biassim (all steps; finetunes and scoring slow) → `output/biassim/figures/fig_bias_simulation` | ✅ |
| Figure 7 (attention vote: 306 → 868–1,800 voters; 24% → 5–6% within 50 km; tilt halved; effort R²) | xai `votes`, `bias` (slow) → `an_votes`, `an_bias` → `fig_main` | ✅ |
| Figure 8 (richness error vs effort; 562 species, 10 datasets) | xai `sitepreds` → `an_richness` → `fig_main` | ✅ |
| Timing (median 7.7 s TabPFN on one GPU, 8.4 s RF on one core) | paper `timing_file` | ✅ |
| Discussion: survey sites by distance from the records (absences within 10 km, presences 10–100 km) | xai `survey_dist` | ✅ |
| Discussion: finetuning on random survey splits narrows the vote; spatial presence–background splits broaden it ×4 | xai `pa_ft`, `pa_votes_*` (slow) → `an_pa` | ✅ |
| Discussion: DeepSDM best on the spatial hold-out, seventh on the surveys | corpus deep SDM hold-out regimes → paper `holdout_files`; `analysis/extras/deep_checks/deep_holdout.R` | ✅ / 🟡 |
| Limitations: GeoLifeCLEF 2023 per-dataset finetune follows effort more | paper `effort_files` (per-dataset rows) | ✅ |

## Supplement

| Result | Project → target / file | Status |
|---|---|---|
| The benchmark datasets (table of datasets: species, test species, survey sites) | paper_extra `counts_file`; site-selection design and licences are hand-entered from the sources | ✅ (counts) |
| Pairing records with surveys; predictors (24; ΔT_P and f_half) | the `sdm-survey-benchmark` release and its build code (not this repository); `benchmark_predictors()` | outside this repo |
| Predictors and GAM formulas of the Elith et al. dataset | elith `disdat`, package `disdat_covariates()`, `elith_gam_formula()` | ✅ |
| SDM as density-ratio estimation | theory, no code | — |
| SAGE comparison (macro AUROC 85.9 vs 85.7; paired Wilcoxon; by record class; finetuned on the 5,471 species outside our SAGE dataset) | sage `bench_*`, `comparisons`, `bench_files` (TabPFN scoring slow) | ✅ |
| How TabPFN makes an SDM (four-stage figure) | paper `fig_schematic_files` | ✅ |
| Simulated sampling bias (the landscape simulator, finetuned on simulated species, DiD by bias level) | simulation (finetune and scoring slow) | ✅ |
| Classical methods (MLP width search, early stopping, etc.) | package `fit_comparators()` | ✅ |
| The balanced ensemble and the unbalanced variant | package `fit_tabpfn_sdm(balanced = FALSE)`; corpus `unbalanced` (slow) → paper `unbalanced_files` | ✅ |
| Finetuning recipe table | package `finetune_tabpfn_sdm()` defaults; `analysis/config.yaml` `corpus: finetune:` | ✅ |
| Spatial block survey test: rows retained per dataset, species with no usable fold | package `block_cv_folds()` / `block_cost()`; a per-dataset rows-retained table is not written | ❌ (small: tabulate from the fold sizes) |
| Finetuning on block-split data | corpus `blk_all_datasets`, `blk_loo_*` (slow) → paper `table1`, `ranks_main` | ✅ |
| Calibration table and reliability diagrams | paper `calibration_file`, `reliability_file`, `fig_reliability_files` | ✅ |
| Range-map labels (reptiles: 0.909 default, 0.931 reptile finetune, 196 species) | reptiles (finetune and scoring slow); classical models: `analysis/extras/reptiles/reptile-score.R` | ✅ / 🟡 |
| Hold-out versus survey (PR-AUC figure) | paper `holdout_files` | ✅ |
| Sample size and range extent (slopes table and figure; deep SDMs in the same model) | paper `m4_files`, `fig_npres_files`, `fig_npres_vs_rf_files` | ✅ (deep SDMs in M4: only if their scores are in the corpus scores) |
| Species-level results (per-species table; by-species figure) | paper `species_tab_file`, `fig_species_files` | ✅ |
| Tuned Random Forest and the deep-SDM checks (in-sample 0.920; 1,000-presence cap; AusPlots-only 0.822; dense loss; seed ensemble 0.782; deep hold-out table) | corpus `rf_*`; `analysis/extras/deep_checks/` | ✅ / 🟡 |
| Dependence on GBIF recording effort (four effort measures) | paper `effort_files` (target-group 3 × 3); reptile-record effort: xai `effort` (export_effort.R); the 11 × 11 window is not computed | ✅ / ❌ (11 × 11 window) |
| Computing time and software table | paper `timing_file` | ✅ |
| Data licences | hand-entered (licence audit) | — |
| Finetuning gain and the number of finetuning species (table) | paper_extra `gain_n_files` | ✅ |
| Transfer between datasets (figure of the matrix; per-source table) | corpus `cross` (slow) → paper_extra `cm_file`, `cm_summary_file`, `cm_fig` | ✅ |
| Means across datasets (table); the Elith et al. dataset by region (table) | paper `s21_file`; paper_extra `elith_file` | ✅ |
| Which species gained from finetuning (rank correlation −0.53 with classical AUC) | paper `hardness_files` | ✅ |
| Inside the finetuned model: vote table (median ratios 3.4 / 5.6 / 5.2); loss-change allocation over 508 tensors; task-vector cosines (0.06; 0.57); effort tilt; richness; context length (+0.008–0.009 with members capped at 1,500 rows) | xai `an_votes`, `an_lca`, `taskvec`, `an_bias`, `an_richness`, `ctxlen` → `fig_supplement` (make_figures*.R) | ✅ |
| Blending finetuned and pretrained weights (α = 0.25, 0.5, 0.75) | `analysis/extras/blend/` | 🟡 |
| Simulated regional sampling bias (its table; figures of gain by arm, cross matrix, slope on the bias surface, dose; hold-out against survey) | biassim `analyse` | ✅ |
| Where the survey sites and records lie (per-dataset maps) | paper_extra `map_files` (figS_benchmark_map_by_dataset) | ✅ |
| Recording effort for unsurveyed species outside the benchmark (its table and figure; label-free check −67% vs −68%) | `analysis/extras/oocs/` | 🟡 |
| Rank-based comparisons (mean ranks, Friedman, Holm; deep-SDM ranks) | paper `ranks_main`, `ranks_deep`, `ranks_files` | ✅ |

## Not ported on purpose

The leak measure (its Methods paragraph was deleted) and the density-ratio section (theory). Ad hoc checks the
rerun's orchestrator ran to answer questions during the run (`scripts/v16_summaries/` of the private repo: finetune
traits, blanketing summaries, morning summaries) are working checks, not reported results.
