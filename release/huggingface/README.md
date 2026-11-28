---
# DRAFT model card for the gated Hugging Face repo of the all-datasets finetune. NOT PUBLISHED.
# Nothing is uploaded and no repo is created without the author's explicit go-ahead.
license: other
license_name: tabpfn-3-license-v1.0
license_link: LICENSE
library_name: tabpfn
base_model: Prior-Labs/tabpfn_3
pipeline_tag: tabular-classification
inference: false
tags:
  - tabpfn
  - tabpfn-3
  - species-distribution-modelling
  - ecology
  - fine-tuned
  - non-commercial
extra_gated_heading: "Accept the TabPFN-3 License v1.0 to access this modified TabPFN-3 model"
extra_gated_prompt: >-
  This repository holds a modified (fine-tuned) TabPFN-3 model. It is distributed under the TabPFN-3 License v1.0
  of Prior Labs GmbH (see LICENSE): it may be used, and its outputs (predictions, scores, probabilities) may be used,
  for Non-Commercial Purposes only, as that licence defines them. It is not an official Prior Labs model and is not
  endorsed by Prior Labs. Your rights to use it are granted directly by Prior Labs GmbH under that licence.
  Commercial use requires a commercial licence from Prior Labs (sales@priorlabs.ai).
extra_gated_fields:
  I have read the TabPFN-3 License v1.0 and agree to its terms: checkbox
  I will use this model and its outputs for non-commercial purposes only: checkbox
  I understand this is not an official Prior Labs model: checkbox
extra_gated_button_content: "Accept the licence and request access"
---

# TabPFN-3-SDM-all-datasets

**Built with PriorLabs-TabPFN.**

TabPFN-3 finetuned to predict independent presence–absence surveys from presence-only records and background points,
for species distribution modelling. This is the "all-datasets finetune" of the paper *A Niche in the Machine*
([citation withheld for review]).

> **Unofficial.** This is a modified (fine-tuned) TabPFN-3 model made by the paper's authors. It is not an official
> product of Prior Labs GmbH and has not been endorsed, approved or validated by Prior Labs.
>
> **Non-commercial only.** The model and everything it outputs may be used only for Non-Commercial Purposes as defined
> in the TabPFN-3 License v1.0 (research, evaluation, testing; not production, client deliverables or anything
> revenue-generating). The same licence forbids serving it as a hosted, API or SaaS service, so this repository has no
> inference widget and no Space.

## What it is

- **Base model:** TabPFN-3, classifier checkpoint `tabpfn-v3-classifier-v3_default.ckpt` (Prior Labs), all
  53.2 million weights updated.
- **Training task:** each task is one species. Its context is the species' presence-only records and background points
  (presences labelled 1, background 0) with 24 climate and topography predictors; its query is the species' survey
  sites; its targets are the survey's presence–absence labels. The inputs stay presence-only; only the target comes
  from the survey. In the paper this teaches the model to discount how a dataset's records are biased.
- **Training data:** the finetuning species of all 17 datasets of the paper (15 structured surveys paired with GBIF
  presence-only records, the Elith et al. 2020 benchmark, and 300 species of SAGE); 15% of the species of each
  dataset were set aside before finetuning and never seen.
- **Recipe:** 40 epochs, AdamW at a low learning rate with warm-up and cosine decay, about 2,258 tasks per epoch shared
  equally across the 17 datasets, balanced contexts of at most 1,500 rows, random context augmentation, final-epoch
  weights, seed 32639. Full details: the paper's Supplement and `tabpfnsdm::finetune_tabpfn_sdm()`.
- **File:** `tabpfn-v3-classifier-sdm-all-datasets.ckpt`, a TabPFN-format checkpoint. Keep "v3" in the file name:
  tabpfn 8.x reads the model version from it.
- **Tested with:** tabpfn 8.3.0.

## How to use it

Accept the gate above, make a Hugging Face token, and set it as `HF_TOKEN`. The base TabPFN-3 weights are gated too
(accept the TabPFN-3 licence with Prior Labs and set `TABPFN_TOKEN`).

R, with the paper's package (the balanced 16-member ensemble the paper scored):

```r
# remotes::install_github("<owner>/tabpfnsdm")   # [repository withheld for review]
library(tabpfnsdm)
w   <- download_finetuned_weights("all_datasets")       # downloads and caches this file
fit <- fit_tabpfn_sdm(train, weights = w)              # train: column occ (1 presence, 0 background) + predictors
p   <- predict(fit, survey_sites)
```

Python, with `tabpfn` directly (plain TabPFN ensembling, not the paper's balanced ensemble):

```python
from huggingface_hub import hf_hub_download
from tabpfn import TabPFNClassifier

path = hf_hub_download("<owner>/TabPFN-3-SDM-all-datasets", "tabpfn-v3-classifier-sdm-all-datasets.ckpt")
clf = TabPFNClassifier(model_path=path, ignore_pretraining_limits=True)
clf.fit(X_train, y_train)            # presence-background training table
p = clf.predict_proba(X_sites)[:, 1]
```

ENMTools (development branch with TabPFN): `enmtools.tabpfn(species, env, model_path = path)`.

## What to expect

On the paper's 717 test species the all-datasets finetune raised mean survey ROC-AUC from 0.798 (default TabPFN) to
0.822, and moved calibration slopes toward 1. The gain is largest for the survey programmes it learned from: a model
finetuned with one dataset left out gained only about 0.01 on that dataset. For a new region, expect a smaller gain
than on the paper's datasets, and check it against independent survey data if you can. Scored on presence–background
hold-outs, finetuned models look worse than default TabPFN even where they predict surveys better (see the paper), so
cross-validation on presence-only data is not a fair test of this model.

## Limitations

- Trained on 24 predictors at 30 arc-seconds: 18 CHELSA V2.1 variables (1981–2010), two derived seasonality variables
  and four EarthEnv topographic layers (the benchmark's predictor set). Other predictors work technically but were not
  what it learned from.
- The 17 datasets cover Europe, North America, Taiwan, Australia, and SAGE's global plots; they are not a random sample
  of survey programmes.
- Predictions are relative suitabilities from presence–background data; their intercept reflects the background count,
  not prevalence.

## Licence and attribution

- `LICENSE`: the TabPFN-3 License v1.0 of Prior Labs GmbH, verbatim. Rights to use this model are granted directly by
  Prior Labs GmbH under it.
- `NOTICE`: the attribution notice required by section 3(b) of that licence, with the statement that the model was
  modified.
- `PRIOR_LABS_LICENSE_v1.2.txt`: the Prior Labs License (Apache 2.0 with an additional attribution provision) of the
  `tabpfn` code used to train and run the model.
- The training data carry their own licences; the presence-only half of every dataset is from GBIF downloads under
  CC BY-NC 4.0.

## Citation

[withheld for review]
