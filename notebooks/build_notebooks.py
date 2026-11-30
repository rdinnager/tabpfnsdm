"""Build the tutorial notebooks (and the ENMTools vignette) from one cell list each.

Cells: ("md", text), ("py", code), ("r", code). Tags: "nb" = notebook only, "vig" = vignette only.
Writes each output to a temp file, checks it, then os.replace()s it into place.

Usage (from the repository root; needs nbformat and jupytext):
    python notebooks/build_notebooks.py .
    jupytext --to "scripts//py:percent" notebooks/tabpfn_sdm_basics.ipynb -o notebooks/scripts/tabpfn_sdm_basics.py
    jupytext --to "scripts//py:percent" notebooks/tabpfn_sdm_enmtools.ipynb -o notebooks/scripts/tabpfn_sdm_enmtools.py
    jupytext --to "scripts//py:percent" notebooks/tabpfn_sdm_in_practice.ipynb -o notebooks/scripts/tabpfn_sdm_in_practice.py
"""
import os
import re
import sys

import nbformat
from nbformat.v4 import new_code_cell, new_markdown_cell, new_notebook

ROOT = sys.argv[1]
REPO = "rdinnager/tabpfnsdm"   # GitHub owner/repo for the Colab badges and the install line


def badge(name):
    url = f"https://colab.research.google.com/github/{REPO}/blob/main/notebooks/{name}.ipynb"
    return f"[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)]({url})"


SETUP_MD = r"""## Before you start: the TabPFN-3 weights

TabPFN runs through the Python package `tabpfn` (version 8.3 or later, below 9), which R reaches through
reticulate. The TabPFN-3 weights are free for non-commercial use but **gated**: before the first fit,

1. make an account at [ux.priorlabs.ai](https://ux.priorlabs.ai) and accept the TabPFN-3 licence there (the model
   card's licence, `tabpfn-3-license-v1.0`);
2. create an API key on the same site.

**In Colab**, add the key as a secret named `TABPFN_TOKEN` (the key icon in the left sidebar) and turn on
"Notebook access". The setup cell below reads it from Colab Secrets, so it never appears in the notebook. The first
time, Colab asks you to grant the notebook access; if the cell times out waiting for that, run it again.

**On your own machine**, set the environment variable `TABPFN_TOKEN` (for example in `~/.Renviron`), point
`RETICULATE_PYTHON` at a Python that has `tabpfn>=8.3,<9`, and run the R cells in R (or in Jupyter with `rpy2`).
Without a valid key and an accepted licence, the first fit stops with a message asking for "a one-time license
acceptance"."""

SETUP_PY = r"""import os
import subprocess
import sys

IN_COLAB = "google.colab" in sys.modules
if IN_COLAB:
    from google.colab import userdata

    # The key comes from Colab Secrets and is never printed.
    os.environ["TABPFN_TOKEN"] = userdata.get("TABPFN_TOKEN")
    # Optional: a Hugging Face token, for the paper's finetuned weights (a gated repo; see below).
    try:
        os.environ["HF_TOKEN"] = userdata.get("HF_TOKEN")
    except Exception:
        pass
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "tabpfn>=8.3,<9"], check=True)
    # R runs inside this Python process (rpy2), so reticulate can use this same Python.
    os.environ["RETICULATE_PYTHON"] = sys.executable

%load_ext rpy2.ipython"""

SETUP_MD2 = r"""From here on every code cell is R: the `%%R` line at the top of a cell hands it to R (through `rpy2`). R
shares this Python process's environment, so it sees `TABPFN_TOKEN` too.

The next cell installs the R packages. In Colab they build from source, which takes several minutes the first time
in a session (`terra` and `glmnet` are the slow ones)."""

SETUP_VIG = r"""## Before you start: Python and the TabPFN-3 weights

TabPFN runs through the Python package `tabpfn` (version 8.3 or later, below 9), which R reaches through
reticulate: point `RETICULATE_PYTHON` at a Python that has `tabpfn>=8.3,<9` (`pip install "tabpfn>=8.3,<9"`). The
TabPFN-3 weights are free for non-commercial use but **gated**: make an account at
[ux.priorlabs.ai](https://ux.priorlabs.ai), accept the TabPFN-3 licence there (`tabpfn-3-license-v1.0`), create an
API key, and set it as the environment variable `TABPFN_TOKEN` (for example in `~/.Renviron`). Without a valid key
and an accepted licence, the first prediction stops with a message asking for "a one-time license acceptance".

The code below is not run when this vignette is built, because it needs Python, `tabpfn` and the weights. To run it
while building the vignette, set those up and set the environment variable
`ENVVAR=true`. The same tutorial is available as a Jupyter notebook that runs in Colab
(`notebooks/tabpfn_sdm_basics.ipynb` in the package's repository)."""

# --------------------------------------------------------------------------------------------
# Notebook 1: basics
# --------------------------------------------------------------------------------------------
basics = [
    ("md", badge("tabpfn_sdm_basics") + r"""

# Species distribution models with TabPFN: the basics""", "nb"),
    ("md", r"""This tutorial fits **default TabPFN**, the way the paper runs it, to one species, scores it against a
presence-absence survey, and compares it with a random forest and MaxNet fitted with the paper's settings. The last
part shows how to use the paper's finetuned weights, both through `tabpfnsdm` and in the Python `tabpfn` package
directly.

TabPFN is a pretrained tabular foundation model. It fits no parameters to a new species: the training table is its
*context*, passed through the network together with the rows to be predicted. "Default TabPFN" here is an ensemble
of 16 members; each sees every presence and an equal number of background points drawn at random, and the members'
logits are averaged before the softmax. This balancing matters for presence-background data, where background points
usually far outnumber presences.

Everything runs on a small simulated corpus, so the whole tutorial takes a few minutes on a CPU."""),
    ("md", SETUP_MD, "nb"),
    ("py", SETUP_PY, "nb"),
    ("md", SETUP_MD2, "nb"),
    ("md", SETUP_VIG.replace("ENVVAR", "TABPFNSDM_RUN_BASICS"), "vig"),
    ("r", r"""%%R
if (!requireNamespace("tabpfnsdm", quietly = TRUE)) {
  install.packages(c("remotes", "reticulate", "randomForest", "maxnet"))
  remotes::install_github("REPO")
}""".replace("REPO", REPO), "nb"),
    ("r", r"""%%R
library(tabpfnsdm)

# Ensemble members for default TabPFN. The paper uses 16; 4 runs about four times faster on a CPU.
n_members <- 16L"""),
    ("md", r"""## The data

`simulate_sdm_corpus()` makes a toy corpus in the shape of the paper's benchmark. Each species has

* `train`: presence records (`occ = 1`) and background points (`occ = 0`) with five predictors, `bio1` to `bio5`.
  The presences are biased towards the west of the study area, as presence-only records usually are;
* `test`: an independent presence-absence survey at random sites, with the same predictors;
* `train_xy`, `test_xy`: the coordinates, for spatial block cross-validation (`block_cv_folds()`).

Each species' niche is a Gaussian on `bio1` and `bio2`; the other three predictors carry no signal."""),
    ("r", r"""%%R
corpus <- simulate_sdm_corpus()
sp <- corpus$species$sp1
train <- sp$train
test <- sp$test

print(table(training = train$occ))
print(table(survey = test$occ))
head(train)"""),
    ("md", r"""## Default TabPFN

`fit_tabpfn_sdm()` checks the data and draws the balanced subsamples; no Python runs yet. The network runs in
`predict()`, which sets up Python on first use and, the first time on a machine, downloads the TabPFN-3 weights
(about 100 MB). The fitted classifier is kept with the fit, so later predictions from the same fit are fast."""),
    ("r", r"""%%R
fit <- fit_tabpfn_sdm(train, n_estimators = n_members)
fit"""),
    ("r", r"""%%R
p_tabpfn <- predict(fit, test)
score_sdm(test$occ, p_tabpfn)"""),
    ("md", r"""`score_sdm()` returns the paper's three statistics at the survey sites:

* **ROC-AUC**: the probability that a random occupied site scores above a random unoccupied one;
* **PR-AUC**: area under the precision-recall curve, which weighs the occupied sites more;
* **calibration slope**: the slope of a logistic regression of the survey outcome on the logit of the prediction.
  1 means the relative differences between predictions are right, below 1 that they are too extreme, above 1 too
  flat.

The intercept of that regression is not reported: for a model trained on presences and background it reflects how
many background points were drawn, not how common the species is."""),
    ("md", r"""## Comparing with a random forest and MaxNet

`fit_comparators()` fits the paper's classical models with the settings of its runs: a random forest of 1,000 trees,
each grown on a balanced bootstrap of presences and background, and MaxNet with its default feature classes and
regularisation multiplier 1 (predictions on the cloglog scale).

It can also fit a GAM (`"gam"`) and a multilayer perceptron (`"mlp"`). The MLP uses the R `torch` package, which
cannot be loaded into the same R session as Python's PyTorch on Windows, so it is left out here; fit it in a
separate R session."""),
    ("r", r"""%%R
cmp <- fit_comparators(train, models = c("rf", "maxnet"))
preds <- data.frame(tabpfn = p_tabpfn, predict(cmp, test))

scores <- sapply(preds, \(p) score_sdm(test$occ, p)$.estimate)
rownames(scores) <- c("ROC-AUC", "PR-AUC", "calibration slope")
round(scores, 3)"""),
    ("md", r"""> **The simulated data are deliberately easy, so do not read much into these scores.** The niche is a Gaussian
> on two predictors, a survey site is occupied with probability equal to the species' suitability, and the sampling
> bias in the presence records is close to a linear trend in one of the niche predictors, which shifts the niche a
> model learns without changing how steep it is. A presence-background model then learns almost exactly the scale
> the survey outcome follows, so calibration slopes near 1 are expected here. Across many simulated species they
> still vary from about 0.5 to 1.2, because 200 survey sites give a noisy estimate. On real data the slopes are
> usually well below 1 and the differences between models are larger."""),
    ("md", r"""The figure shows each model's predicted suitability at the survey sites against `bio1`, one of the two
predictors the simulated niche depends on. Filled points are sites where the survey found the species."""),
    ("r", r"""%%R -w 900 -h 320
model_names <- c(tabpfn = "Default TabPFN", rf = "Random forest", maxnet = "MaxNet")
op <- par(mfrow = c(1, 3), mar = c(4.5, 4.5, 1, 1))
for (m in names(model_names)) {
  plot(test$bio1, preds[[m]], pch = ifelse(test$occ == 1, 16, 1), col = ifelse(test$occ == 1, "black", "grey50"),
       xlab = "Predictor bio1 at survey site", ylab = paste(model_names[[m]], "predicted suitability"))
}
legend("topright", title = "Survey outcome", legend = c("present", "absent"), pch = c(16, 1),
       col = c("black", "grey50"), bty = "n")
par(op)"""),
    ("md", r"""## Using the paper's all-datasets finetuned weights

Besides default TabPFN, the paper finetunes TabPFN-3 on the finetuning species of all 17 of its datasets. Those
finetuned weights are a drop-in replacement for the network: `fit_tabpfn_sdm(train, weights = w)` runs exactly the
same balanced ensemble with the finetuned network in it, which is how the paper scored its finetuned models.

`finetuned_weights()` lists the weights the package knows by name, where they are downloaded from, and whether a copy
is already cached."""),
    ("md", r"""> **Licence.** The finetuned weights are a modified (finetuned) TabPFN-3 model, released under the TabPFN-3 licence:
> **non-commercial use only**, and the predictions you make with them are for non-commercial use too. They are not an
> official Prior Labs model and are not endorsed by Prior Labs. Built with PriorLabs-TabPFN.
>
> **Where they come from.** The weights are released as a **gated Hugging Face model repo**: open its page, accept
> the licence, and make a Hugging Face access token (huggingface.co, Settings, Access Tokens). Set it as the
> environment variable `HF_TOKEN` (in Colab: a secret named `HF_TOKEN`, read in the setup cell like `TABPFN_TOKEN`).
> `download_finetuned_weights("all_datasets")` then downloads the file `tabpfn-v3-classifier-sdm-all-datasets.ckpt`
> with `huggingface_hub` and caches it.
>
> **PLACEHOLDER: the Hugging Face repo does not exist yet.** Its name in the package is a placeholder
> (`HF-OWNER-TBD/TabPFN-3-SDM-all-datasets`), so the download stops with a message for now. With a local copy of the
> file, use `download_finetuned_weights(path = "<file>.ckpt")`, or set the environment variable
> `TABPFNSDM_WEIGHTS_ALL_DATASETS` to its path. Without weights, the cells below print a message and skip."""),
    ("r", r"""%%R
finetuned_weights()"""),
    ("r", r"""%%R
w <- tryCatch(download_finetuned_weights("all_datasets"),
              error = \(e) {
                message("No finetuned weights available: ", conditionMessage(e))
                NULL
              })
# With a local copy instead:
# w <- download_finetuned_weights(path = "path/to/tabpfn-v3-classifier-sdm-all-datasets.ckpt")"""),
    ("r", r"""%%R
if (is.null(w)) {
  message("Skipping the finetuned fit: no finetuned weights available.")
} else {
  fit_ft <- fit_tabpfn_sdm(train, weights = w, n_estimators = n_members)
  print(fit_ft)
  preds$finetuned <- predict(fit_ft, test)
  scores <- sapply(preds, \(p) score_sdm(test$occ, p)$.estimate)
  rownames(scores) <- c("ROC-AUC", "PR-AUC", "calibration slope")
  print(round(scores, 3))
}"""),
    ("md", r"""### The same weights in the Python `tabpfn` package

The released file is already a checkpoint in TabPFN's own format, so `tabpfn`'s `TabPFNClassifier(model_path = ...)`
loads it like any released checkpoint, and so does any other package that takes a TabPFN model path (for example
ENMTools; see the ENMTools tutorial). Keep "v3" in the file name: tabpfn reads the model version from the name.
`native_weights(w)` returns such a file unchanged, and converts weights you finetuned yourself with
`finetune_tabpfn_sdm()` (which hold the network's state only) into that format.

The cell below calls `TabPFNClassifier` through reticulate. Note that this is plain TabPFN, with TabPFN's own
ensembling over the whole training table, not the balanced ensemble of `fit_tabpfn_sdm()`, so its scores differ from
the finetuned fit above. In Python the same is

```python
from tabpfn import TabPFNClassifier
clf = TabPFNClassifier(model_path="tabpfn-v3-classifier-sdm-all-datasets.ckpt", ignore_pretraining_limits=True)
clf.fit(X_train, y_train)
p = clf.predict_proba(X_test)[:, 1]
```"""),
    ("r", r"""%%R
if (is.null(w)) {
  message("Skipping the native checkpoint: no finetuned weights available.")
} else {
  ckpt <- native_weights(w)
  tabpfn <- reticulate::import("tabpfn")
  clf <- tabpfn$TabPFNClassifier(model_path = ckpt, n_estimators = 4L, ignore_pretraining_limits = TRUE,
                                 random_state = 1L)
  predictors <- setdiff(names(train), "occ")
  clf$fit(as.matrix(train[predictors]), as.integer(train$occ))
  p_native <- clf$predict_proba(as.matrix(test[predictors]))[, 2]
  print(score_sdm(test$occ, p_native))
}"""),
    ("md", r"""## Where next

* `block_cv_folds()` gives the paper's spatial block cross-validation over survey sites.
* `tabpfn_sdm()` is default TabPFN as a parsnip model, for tidymodels workflows.
* `finetune_tabpfn_sdm()` finetunes TabPFN on your own set of species (it needs a GPU and takes hours).
* The ENMTools tutorial (the notebook `tabpfn_sdm_enmtools.ipynb`, or `vignette("tabpfn-enmtools")`) runs TabPFN
  through ENMTools.
* The notebook `tabpfn_sdm_in_practice.ipynb` shows, on real GBIF data, how to choose between default TabPFN and the
  all-datasets finetune with and without survey species.

The TabPFN weights carry Prior Labs' non-commercial licence. This package does not redistribute the base weights; the
paper's finetuned weights are a modified TabPFN-3 model under the same licence (non-commercial only, outputs
included), not an official Prior Labs model. Built with PriorLabs-TabPFN."""),
]

# --------------------------------------------------------------------------------------------
# Notebook 2 / vignette: ENMTools
# --------------------------------------------------------------------------------------------
enm = [
    ("md", badge("tabpfn_sdm_enmtools") + r"""

# TabPFN species distribution models through ENMTools""", "nb"),
    ("md", r"""[ENMTools](https://github.com/danlwarren/ENMTools) builds and compares niche models from its own species
objects (`enmtools.species`) and environmental rasters. Its development version can fit TabPFN models directly:
`enmtools.tabpfn()`, and a parsnip model `tabpfn_sdm()` with the engine `"tabpfn"` that `enmtools.tidy()` uses.
This tutorial shows how to run those, how to make them use the TabPFN-3 model the paper uses, and how to give them
the paper's finetuned weights.

**The TabPFN code is only on a development branch.** As of 28 November 2026 it is on the branch `add-tabpfn` of
ENMTools and on no other branch or release (not `master`, `develop` or `v2-develop`, and not CRAN), so it must be
installed from that branch. Being a development branch, its interface may change before it is merged."""),
    ("md", SETUP_MD, "nb"),
    ("py", SETUP_PY, "nb"),
    ("md", SETUP_MD2.replace("(`terra` and `glmnet` are the slow ones)",
                             "(`terra`, `sf` and the ENMTools dependencies are the slow ones)"), "nb"),
    ("md", r"""The code below is not run when this vignette is built (it needs Python, the ENMTools development branch and
the TabPFN weights). To run it while building the vignette, install those and set the environment variable
`TABPFNSDM_RUN_ENMTOOLS=true`.""", "vig"),
    ("md", r"""## Installing

```r
install.packages("remotes")
remotes::install_github("danlwarren/ENMTools@add-tabpfn")
```

The `@add-tabpfn` suffix installs that branch rather than the default one, which has no TabPFN code. `tabpfnsdm` is
needed only for the paper's checkpoints and finetuned weights (the last two sections).

ENMTools' `install.tabpfn()` installs the Python package `tabpfn` into a reticulate environment called `r-tabpfn`,
and `check.tabpfn()` reports whether reticulate can find it. `install.tabpfn()` does not pin a version; the paper's
code is tested with `tabpfn>=8.3,<9`, which is also the first release series that knows the TabPFN-3 checkpoints, so
if you manage Python yourself, install that (`pip install "tabpfn>=8.3,<9"`) and set `RETICULATE_PYTHON`."""),
    ("r", r"""%%R
if (!requireNamespace("ENMTools", quietly = TRUE) ||
    !"enmtools.tabpfn" %in% getNamespaceExports("ENMTools")) {
  install.packages(c("remotes", "reticulate"))
  remotes::install_github("danlwarren/ENMTools@add-tabpfn")
}
if (!requireNamespace("tabpfnsdm", quietly = TRUE)) remotes::install_github("REPO")""".replace("REPO", REPO), "nb"),
    ("r", r"""%%R
# Load ENMTools before calling tabpfnsdm::tabpfn_sdm(): both packages register a parsnip model called
# "tabpfn_sdm", and ENMTools stops loading if one exists already. tabpfnsdm registers its own only when
# tabpfn_sdm() is first called, and then adds its engine to ENMTools' model. The code below calls tabpfnsdm
# only with tabpfnsdm::.
library(ENMTools)
print(check.tabpfn())

# Ensemble members. ENMTools and the paper use 16; 4 runs about four times faster on a CPU.
n_members <- 16L"""),
    ("md", r"""## The example data

ENMTools ships GBIF records of a clade of Iberolacerta lizards and a coarse WorldClim stack for Europe. We use one
species, *Iberolacerta monticola*, and four of the 19 bioclim layers."""),
    ("r", r"""%%R
monticola <- iberolacerta.clade$species$monticola
env <- euro.worldclim[[c("bio1", "bio9", "bio12", "bio15")]]
print(monticola)
env"""),
    ("md", r"""## A TabPFN model with ENMTools' defaults

`enmtools.tabpfn()` draws background points (1,000 by default), fits the TabPFN ensemble, predicts suitability
across the raster, and evaluates the model on the training data and on the 20% of presences held out by
`test.prop = 0.2`. Each ensemble member sees all presences plus an equal number of background points, the same
balancing as the paper's default TabPFN.

**Its default network is TabPFN v2** (`model_path = "tabpfn-v2-classifier-v2_default.ckpt"`), which is ungated, so
this cell needs no Prior Labs key."""),
    ("r", r"""%%R
set.seed(1)
m_v2 <- enmtools.tabpfn(monticola, env, test.prop = 0.2, n_estimators = n_members)
m_v2$test.evaluation"""),
    ("r", r"""%%R
terra::plot(m_v2$suitability, xlab = "Longitude", ylab = "Latitude",
     plg = list(title = "Suitability\n(TabPFN v2)"))"""),
    ("md", r"""## The paper's TabPFN-3 network

To match the paper's default TabPFN, pass the TabPFN-3 checkpoint by its file name. `tabpfn` 8.x resolves a bare
file name against its own weight cache and downloads the checkpoint there on first use; the TabPFN-3 weights are
gated, so this needs `TABPFN_TOKEN` and the accepted licence (see the setup notes).
`tabpfnsdm::tabpfn_checkpoints()` lists the file names of the TabPFN-3 and TabPFN-2.5 checkpoints the paper uses."""),
    ("r", r"""%%R
tabpfnsdm::tabpfn_checkpoints()"""),
    ("r", r"""%%R
set.seed(1)
m_v3 <- enmtools.tabpfn(monticola, env, test.prop = 0.2, n_estimators = n_members,
                        model_path = "tabpfn-v3-classifier-v3_default.ckpt")
m_v3$test.evaluation"""),
    ("md", r"""The same model through `enmtools.tidy()`, with `model = "tabpfn"` and the TabPFN arguments in `model_args`.
`enmtools.tabpfn()` is a thin wrapper around this call. To pass a parsnip specification instead, use
`model = ENMTools::tabpfn_sdm()`, with the package prefix: `tabpfnsdm` also has a `tabpfn_sdm()`, with a different
engine (`"tabpfnsdm"`), and whichever package is attached last masks the other's."""),
    ("r", r"""%%R
set.seed(1)
m_tidy <- enmtools.tidy(monticola, env, model = "tabpfn", test.prop = 0.2,
                        model_args = list(model_path = "tabpfn-v3-classifier-v3_default.ckpt",
                                          n_estimators = n_members))
m_tidy$test.evaluation"""),
    ("md", r"""## The paper's finetuned weights

The paper also finetunes TabPFN-3 on the finetuning species of all 17 of its datasets. `tabpfnsdm` fetches those
weights and converts them into an ordinary TabPFN checkpoint, whose path ENMTools takes as `model_path`:

```r
w <- tabpfnsdm::download_finetuned_weights("all_datasets")
model_path <- tabpfnsdm::native_weights(w)
```

> **Licence.** The finetuned weights are a modified (finetuned) TabPFN-3 model, released under the TabPFN-3 licence:
> **non-commercial use only**, and the predictions you make with them are for non-commercial use too. They are not an
> official Prior Labs model and are not endorsed by Prior Labs. Built with PriorLabs-TabPFN.
>
> The weights come from a **gated Hugging Face model repo**: accept its licence on the model page and set a Hugging
> Face token as `HF_TOKEN`. **PLACEHOLDER: the repo does not exist yet**, so `download_finetuned_weights("all_datasets")`
> stops with a message for now. With a local copy, use `download_finetuned_weights(path = "<file>.ckpt")` or set the
> environment variable `TABPFNSDM_WEIGHTS_ALL_DATASETS`. Without weights, the cell below prints a message and skips.

**Do not use ENMTools' own registry of finetuned models for this.** `tabpfn_list_models()` lists two finetuned
checkpoints (`sdm-finetuned-nonspatial`, `sdm-finetuned-spatial`) whose download URLs are placeholders; they refer to
older TabPFN-2.5 finetunes, not the models in the paper."""),
    ("r", r"""%%R
w <- tryCatch(tabpfnsdm::download_finetuned_weights("all_datasets"),
              error = \(e) {
                message("No finetuned weights available: ", conditionMessage(e))
                NULL
              })
if (is.null(w)) {
  message("Skipping the finetuned model: no finetuned weights available.")
} else {
  set.seed(1)
  m_ft <- enmtools.tabpfn(monticola, env, test.prop = 0.2, n_estimators = n_members,
                          model_path = tabpfnsdm::native_weights(w))
  print(m_ft$test.evaluation)
}"""),
    ("md", r"""## How ENMTools' TabPFN differs from the paper's default TabPFN

Both average the members' logits before the softmax and rescale probabilities by the training class frequencies
(`balance_probabilities`), and both give every member all presences plus an equal number of background points. The
differences, on the `add-tabpfn` branch as of 28 November 2026:

* the default network is TabPFN v2, not TabPFN-3 (`v3_default`);
* the subsamples are drawn with `set.seed(42 + i)` for member `i`, so they differ from the paper's draws, and this
  resets R's random number generator in your session;
* inference runs at TabPFN's automatic precision; the paper fixes float32;
* the `softmax_temperature` argument is accepted but not passed on to TabPFN, which uses its own default of 0.9 (the
  paper's setting, so this changes nothing unless you want another value);
* the evaluation is ENMTools' presence-background evaluation (`dismo::evaluate()`), not scores against a
  presence-absence survey.

To run the paper's ensemble exactly on ENMTools data, take the table ENMTools built and give it to
`tabpfnsdm::fit_tabpfn_sdm()`, which also predicts straight onto a `terra` raster:"""),
    ("r", r"""%%R
d <- m_v3$analysis.df
train <- data.frame(occ = as.integer(as.character(d$presence)), d[names(env)])
fit <- tabpfnsdm::fit_tabpfn_sdm(train, n_estimators = n_members)
suit <- predict(fit, env)
terra::plot(suit, xlab = "Longitude", ylab = "Latitude", plg = list(title = "Suitability\n(default TabPFN-3)"))"""),
    ("md", r"""The TabPFN weights carry Prior Labs' non-commercial licence: neither package redistributes the base weights, and the
paper's finetuned weights are a modified TabPFN-3 model under the same licence (non-commercial only, outputs
included), not an official Prior Labs model. Built with PriorLabs-TabPFN."""),
]




sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import cells_practice  # noqa: E402

practice = cells_practice.cells(badge, SETUP_MD, SETUP_PY, SETUP_MD2, REPO)


def tagged(cells, target):
    for c in cells:
        tag = c[2] if len(c) > 2 else None
        if tag is None or tag == target:
            yield c[0], c[1]


def notebook(cells):
    nb = new_notebook()
    nb.metadata = {
        "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
        "language_info": {"name": "python"},
        "colab": {"provenance": []},
        "jupytext": {"formats": "ipynb,scripts//py:percent"},
    }
    for kind, src in tagged(cells, "nb"):
        nb.cells.append(new_markdown_cell(src) if kind == "md" else new_code_cell(src))
    for i, c in enumerate(nb.cells):   # stable ids, so rebuilding gives no spurious diffs
        c["id"] = f"cell-{i:02d}"
    nbformat.validate(nb)
    return nb


ENM_RUN = r"""# The code needs Python with tabpfn, the ENMTools development branch and the TabPFN weights, so it runs only
# when asked for. The checks are ordered so that Python is never started unless the run was asked for.
run <- identical(Sys.getenv("TABPFNSDM_RUN_ENMTOOLS"), "true") &&
  requireNamespace("ENMTools", quietly = TRUE) &&
  "enmtools.tabpfn" %in% getNamespaceExports("ENMTools") &&
  reticulate::py_module_available("tabpfn")"""

BASICS_RUN = r"""# The code needs Python with tabpfn and the TabPFN weights, so it runs only when asked for. The checks are
# ordered so that Python is never started unless the run was asked for.
run <- identical(Sys.getenv("TABPFNSDM_RUN_BASICS"), "true") &&
  all(vapply(c("randomForest", "maxnet"), requireNamespace, logical(1), quietly = TRUE)) &&
  reticulate::py_module_available("tabpfn")"""

PRACTICE_RUN = r"""# The code downloads data from GBIF and CHELSA and needs Python with tabpfn and the TabPFN weights, so it runs only
# when asked for. The checks are ordered so that Python is never started unless the run was asked for.
run <- identical(Sys.getenv("TABPFNSDM_RUN_PRACTICE"), "true") &&
  all(vapply(c("rgbif", "jsonlite"), requireNamespace, logical(1), quietly = TRUE)) &&
  reticulate::py_module_available("tabpfn")"""


def vignette(cells, title, run_code):
    head = rf"""---
title: "{title}"
output: rmarkdown::html_vignette
vignette: >
  %\VignetteIndexEntry{{{title}}}
  %\VignetteEngine{{knitr::rmarkdown}}
  %\VignetteEncoding{{UTF-8}}
---

```{{r setup, include = FALSE}}
{run_code}
knitr::opts_chunk$set(collapse = TRUE, comment = "#>", eval = run)
```
"""
    out = [head]
    for kind, src in tagged(cells, "vig"):
        if kind == "md":
            out.append(src + "\n")
        elif kind == "r":
            opts = ""
            if src.startswith("%%R"):
                magic, body = src.split("\n", 1)
                w = re.search(r"-w (\d+)", magic)
                h = re.search(r"-h (\d+)", magic)
                if w and h:   # rpy2 sizes in pixels at 100 dpi; knitr in inches
                    opts = f", fig.width = {int(w.group(1)) / 100:g}, fig.height = {int(h.group(1)) / 100:g}"
            else:
                body = src
            out.append("```{r" + opts + "}\n" + body + "\n```\n")
    return "\n".join(out)


def put(path, text):
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8", newline="\n") as f:
        f.write(text)
    if os.path.getsize(tmp) < 100:
        raise RuntimeError(f"{tmp} is suspiciously small")
    os.replace(tmp, path)


os.makedirs(os.path.join(ROOT, "notebooks", "scripts"), exist_ok=True)
os.makedirs(os.path.join(ROOT, "vignettes"), exist_ok=True)
for name, cells in (("tabpfn_sdm_basics", basics), ("tabpfn_sdm_enmtools", enm),
                    ("tabpfn_sdm_in_practice", practice)):
    put(os.path.join(ROOT, "notebooks", name + ".ipynb"), nbformat.writes(notebook(cells)) + "\n")
put(os.path.join(ROOT, "vignettes", "tabpfn-basics.Rmd"),
    vignette(basics, "Species distribution models with TabPFN: the basics", BASICS_RUN))
put(os.path.join(ROOT, "vignettes", "tabpfn-enmtools.Rmd"),
    vignette(enm, "TabPFN species distribution models through ENMTools", ENM_RUN))
put(os.path.join(ROOT, "vignettes", "tabpfn-in-practice.Rmd"),
    vignette(practice, "Using TabPFN for species distribution models in practice", PRACTICE_RUN))
print("ok")
