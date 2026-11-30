# ---
# jupyter:
#   jupytext:
#     formats: ipynb,scripts//py:percent
#     text_representation:
#       extension: .py
#       format_name: percent
#       format_version: '1.3'
#       jupytext_version: 1.19.7
#   kernelspec:
#     display_name: Python 3
#     language: python
#     name: python3
# ---

# %% [markdown]
# [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/rdinnager/tabpfnsdm/blob/main/notebooks/tabpfn_sdm_basics.ipynb)
#
# # Species distribution models with TabPFN: the basics

# %% [markdown]
# This tutorial fits **default TabPFN**, the way the paper runs it, to one species, scores it against a
# presence-absence survey, and compares it with a random forest and MaxNet fitted with the paper's settings. The last
# part shows how to use the paper's finetuned weights, both through `tabpfnsdm` and in the Python `tabpfn` package
# directly.
#
# TabPFN is a pretrained tabular foundation model. It fits no parameters to a new species: the training table is its
# *context*, passed through the network together with the rows to be predicted. "Default TabPFN" here is an ensemble
# of 16 members; each sees every presence and an equal number of background points drawn at random, and the members'
# logits are averaged before the softmax. This balancing matters for presence-background data, where background points
# usually far outnumber presences.
#
# Everything runs on a small simulated corpus, so the whole tutorial takes a few minutes on a CPU.

# %% [markdown]
# ## Before you start: the TabPFN-3 weights
#
# TabPFN runs through the Python package `tabpfn` (version 8.3 or later, below 9), which R reaches through
# reticulate. The TabPFN-3 weights are free for non-commercial use but **gated**: before the first fit,
#
# 1. make an account at [ux.priorlabs.ai](https://ux.priorlabs.ai) and accept the TabPFN-3 licence there (the model
#    card's licence, `tabpfn-3-license-v1.0`);
# 2. create an API key on the same site.
#
# **In Colab**, add the key as a secret named `TABPFN_TOKEN` (the key icon in the left sidebar) and turn on
# "Notebook access". The setup cell below reads it from Colab Secrets, so it never appears in the notebook. The first
# time, Colab asks you to grant the notebook access; if the cell times out waiting for that, run it again.
#
# **On your own machine**, set the environment variable `TABPFN_TOKEN` (for example in `~/.Renviron`), point
# `RETICULATE_PYTHON` at a Python that has `tabpfn>=8.3,<9`, and run the R cells in R (or in Jupyter with `rpy2`).
# Without a valid key and an accepted licence, the first fit stops with a message asking for "a one-time license
# acceptance".

# %%
import os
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

# %load_ext rpy2.ipython

# %% [markdown]
# From here on every code cell is R: the `%%R` line at the top of a cell hands it to R (through `rpy2`). R
# shares this Python process's environment, so it sees `TABPFN_TOKEN` too.
#
# The next cell installs the R packages. In Colab they build from source, which takes several minutes the first time
# in a session (`terra` and `glmnet` are the slow ones).

# %% language="R"
# if (!requireNamespace("tabpfnsdm", quietly = TRUE)) {
#   install.packages(c("remotes", "reticulate", "randomForest", "maxnet"))
#   remotes::install_github("rdinnager/tabpfnsdm")
# }

# %% language="R"
# library(tabpfnsdm)
#
# # Ensemble members for default TabPFN. The paper uses 16; 4 runs about four times faster on a CPU.
# n_members <- 16L

# %% [markdown]
# ## The data
#
# `simulate_sdm_corpus()` makes a toy corpus in the shape of the paper's benchmark. Each species has
#
# * `train`: presence records (`occ = 1`) and background points (`occ = 0`) with five predictors, `bio1` to `bio5`.
#   The presences are biased towards the west of the study area, as presence-only records usually are;
# * `test`: an independent presence-absence survey at random sites, with the same predictors;
# * `train_xy`, `test_xy`: the coordinates, for spatial block cross-validation (`block_cv_folds()`).
#
# Each species' niche is a Gaussian on `bio1` and `bio2`; the other three predictors carry no signal.

# %% language="R"
# corpus <- simulate_sdm_corpus()
# sp <- corpus$species$sp1
# train <- sp$train
# test <- sp$test
#
# print(table(training = train$occ))
# print(table(survey = test$occ))
# head(train)

# %% [markdown]
# ## Default TabPFN
#
# `fit_tabpfn_sdm()` checks the data and draws the balanced subsamples; no Python runs yet. The network runs in
# `predict()`, which sets up Python on first use and, the first time on a machine, downloads the TabPFN-3 weights
# (about 100 MB). The fitted classifier is kept with the fit, so later predictions from the same fit are fast.

# %% language="R"
# fit <- fit_tabpfn_sdm(train, n_estimators = n_members)
# fit

# %% language="R"
# p_tabpfn <- predict(fit, test)
# score_sdm(test$occ, p_tabpfn)

# %% [markdown]
# `score_sdm()` returns the paper's three statistics at the survey sites:
#
# * **ROC-AUC**: the probability that a random occupied site scores above a random unoccupied one;
# * **PR-AUC**: area under the precision-recall curve, which weighs the occupied sites more;
# * **calibration slope**: the slope of a logistic regression of the survey outcome on the logit of the prediction.
#   1 means the relative differences between predictions are right, below 1 that they are too extreme, above 1 too
#   flat.
#
# The intercept of that regression is not reported: for a model trained on presences and background it reflects how
# many background points were drawn, not how common the species is.

# %% [markdown]
# ## Comparing with a random forest and MaxNet
#
# `fit_comparators()` fits the paper's classical models with the settings of its runs: a random forest of 1,000 trees,
# each grown on a balanced bootstrap of presences and background, and MaxNet with its default feature classes and
# regularisation multiplier 1 (predictions on the cloglog scale).
#
# It can also fit a GAM (`"gam"`) and a multilayer perceptron (`"mlp"`). The MLP uses the R `torch` package, which
# cannot be loaded into the same R session as Python's PyTorch on Windows, so it is left out here; fit it in a
# separate R session.

# %% language="R"
# cmp <- fit_comparators(train, models = c("rf", "maxnet"))
# preds <- data.frame(tabpfn = p_tabpfn, predict(cmp, test))
#
# scores <- sapply(preds, \(p) score_sdm(test$occ, p)$.estimate)
# rownames(scores) <- c("ROC-AUC", "PR-AUC", "calibration slope")
# round(scores, 3)

# %% [markdown]
# > **The simulated data are deliberately easy, so do not read much into these scores.** The niche is a Gaussian
# > on two predictors, a survey site is occupied with probability equal to the species' suitability, and the sampling
# > bias in the presence records is close to a linear trend in one of the niche predictors, which shifts the niche a
# > model learns without changing how steep it is. A presence-background model then learns almost exactly the scale
# > the survey outcome follows, so calibration slopes near 1 are expected here. Across many simulated species they
# > still vary from about 0.5 to 1.2, because 200 survey sites give a noisy estimate. On real data the slopes are
# > usually well below 1 and the differences between models are larger.

# %% [markdown]
# The figure shows each model's predicted suitability at the survey sites against `bio1`, one of the two
# predictors the simulated niche depends on. Filled points are sites where the survey found the species.

# %% magic_args="-w 900 -h 320" language="R"
# model_names <- c(tabpfn = "Default TabPFN", rf = "Random forest", maxnet = "MaxNet")
# op <- par(mfrow = c(1, 3), mar = c(4.5, 4.5, 1, 1))
# for (m in names(model_names)) {
#   plot(test$bio1, preds[[m]], pch = ifelse(test$occ == 1, 16, 1), col = ifelse(test$occ == 1, "black", "grey50"),
#        xlab = "Predictor bio1 at survey site", ylab = paste(model_names[[m]], "predicted suitability"))
# }
# legend("topright", title = "Survey outcome", legend = c("present", "absent"), pch = c(16, 1),
#        col = c("black", "grey50"), bty = "n")
# par(op)

# %% [markdown]
# ## Using the paper's all-datasets finetuned weights
#
# Besides default TabPFN, the paper finetunes TabPFN-3 on the finetuning species of all 17 of its datasets. Those
# finetuned weights are a drop-in replacement for the network: `fit_tabpfn_sdm(train, weights = w)` runs exactly the
# same balanced ensemble with the finetuned network in it, which is how the paper scored its finetuned models.
#
# `finetuned_weights()` lists the weights the package knows by name, where they are downloaded from, and whether a copy
# is already cached.

# %% [markdown]
# > **Licence.** The finetuned weights are a modified (finetuned) TabPFN-3 model, released under the TabPFN-3 licence:
# > **non-commercial use only**, and the predictions you make with them are for non-commercial use too. They are not an
# > official Prior Labs model and are not endorsed by Prior Labs. Built with PriorLabs-TabPFN.
# >
# > **Where they come from.** The weights are released as a **gated Hugging Face model repo**: open its page, accept
# > the licence, and make a Hugging Face access token (huggingface.co, Settings, Access Tokens). Set it as the
# > environment variable `HF_TOKEN` (in Colab: a secret named `HF_TOKEN`, read in the setup cell like `TABPFN_TOKEN`).
# > `download_finetuned_weights("all_datasets")` then downloads the file `tabpfn-v3-classifier-sdm-all-datasets.ckpt`
# > with `huggingface_hub` and caches it.
# >
# > **PLACEHOLDER: the Hugging Face repo does not exist yet.** Its name in the package is a placeholder
# > (`HF-OWNER-TBD/TabPFN-3-SDM-all-datasets`), so the download stops with a message for now. With a local copy of the
# > file, use `download_finetuned_weights(path = "<file>.ckpt")`, or set the environment variable
# > `TABPFNSDM_WEIGHTS_ALL_DATASETS` to its path. Without weights, the cells below print a message and skip.

# %% language="R"
# finetuned_weights()

# %% language="R"
# w <- tryCatch(download_finetuned_weights("all_datasets"),
#               error = \(e) {
#                 message("No finetuned weights available: ", conditionMessage(e))
#                 NULL
#               })
# # With a local copy instead:
# # w <- download_finetuned_weights(path = "path/to/tabpfn-v3-classifier-sdm-all-datasets.ckpt")

# %% language="R"
# if (is.null(w)) {
#   message("Skipping the finetuned fit: no finetuned weights available.")
# } else {
#   fit_ft <- fit_tabpfn_sdm(train, weights = w, n_estimators = n_members)
#   print(fit_ft)
#   preds$finetuned <- predict(fit_ft, test)
#   scores <- sapply(preds, \(p) score_sdm(test$occ, p)$.estimate)
#   rownames(scores) <- c("ROC-AUC", "PR-AUC", "calibration slope")
#   print(round(scores, 3))
# }

# %% [markdown]
# ### The same weights in the Python `tabpfn` package
#
# The released file is already a checkpoint in TabPFN's own format, so `tabpfn`'s `TabPFNClassifier(model_path = ...)`
# loads it like any released checkpoint, and so does any other package that takes a TabPFN model path (for example
# ENMTools; see the ENMTools tutorial). Keep "v3" in the file name: tabpfn reads the model version from the name.
# `native_weights(w)` returns such a file unchanged, and converts weights you finetuned yourself with
# `finetune_tabpfn_sdm()` (which hold the network's state only) into that format.
#
# The cell below calls `TabPFNClassifier` through reticulate. Note that this is plain TabPFN, with TabPFN's own
# ensembling over the whole training table, not the balanced ensemble of `fit_tabpfn_sdm()`, so its scores differ from
# the finetuned fit above. In Python the same is
#
# ```python
# from tabpfn import TabPFNClassifier
# clf = TabPFNClassifier(model_path="tabpfn-v3-classifier-sdm-all-datasets.ckpt", ignore_pretraining_limits=True)
# clf.fit(X_train, y_train)
# p = clf.predict_proba(X_test)[:, 1]
# ```

# %% language="R"
# if (is.null(w)) {
#   message("Skipping the native checkpoint: no finetuned weights available.")
# } else {
#   ckpt <- native_weights(w)
#   tabpfn <- reticulate::import("tabpfn")
#   clf <- tabpfn$TabPFNClassifier(model_path = ckpt, n_estimators = 4L, ignore_pretraining_limits = TRUE,
#                                  random_state = 1L)
#   predictors <- setdiff(names(train), "occ")
#   clf$fit(as.matrix(train[predictors]), as.integer(train$occ))
#   p_native <- clf$predict_proba(as.matrix(test[predictors]))[, 2]
#   print(score_sdm(test$occ, p_native))
# }

# %% [markdown]
# ## Where next
#
# * `block_cv_folds()` gives the paper's spatial block cross-validation over survey sites.
# * `tabpfn_sdm()` is default TabPFN as a parsnip model, for tidymodels workflows.
# * `finetune_tabpfn_sdm()` finetunes TabPFN on your own set of species (it needs a GPU and takes hours).
# * The ENMTools tutorial (the notebook `tabpfn_sdm_enmtools.ipynb`, or `vignette("tabpfn-enmtools")`) runs TabPFN
#   through ENMTools.
# * The notebook `tabpfn_sdm_in_practice.ipynb` shows, on real GBIF data, how to choose between default TabPFN and the
#   all-datasets finetune with and without survey species.
#
# The TabPFN weights carry Prior Labs' non-commercial licence. This package does not redistribute the base weights; the
# paper's finetuned weights are a modified TabPFN-3 model under the same licence (non-commercial only, outputs
# included), not an official Prior Labs model. Built with PriorLabs-TabPFN.
