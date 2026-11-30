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
# [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/rdinnager/tabpfnsdm/blob/main/notebooks/tabpfn_sdm_enmtools.ipynb)
#
# # TabPFN species distribution models through ENMTools

# %% [markdown]
# [ENMTools](https://github.com/danlwarren/ENMTools) builds and compares niche models from its own species
# objects (`enmtools.species`) and environmental rasters. Its development version can fit TabPFN models directly:
# `enmtools.tabpfn()`, and a parsnip model `tabpfn_sdm()` with the engine `"tabpfn"` that `enmtools.tidy()` uses.
# This tutorial shows how to run those, how to make them use the TabPFN-3 model the paper uses, and how to give them
# the paper's finetuned weights.
#
# **The TabPFN code is only on a development branch.** As of 28 November 2026 it is on the branch `add-tabpfn` of
# ENMTools and on no other branch or release (not `master`, `develop` or `v2-develop`, and not CRAN), so it must be
# installed from that branch. Being a development branch, its interface may change before it is merged.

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
# in a session (`terra`, `sf` and the ENMTools dependencies are the slow ones).

# %% [markdown]
# ## Installing
#
# ```r
# install.packages("remotes")
# remotes::install_github("danlwarren/ENMTools@add-tabpfn")
# ```
#
# The `@add-tabpfn` suffix installs that branch rather than the default one, which has no TabPFN code. `tabpfnsdm` is
# needed only for the paper's checkpoints and finetuned weights (the last two sections).
#
# ENMTools' `install.tabpfn()` installs the Python package `tabpfn` into a reticulate environment called `r-tabpfn`,
# and `check.tabpfn()` reports whether reticulate can find it. `install.tabpfn()` does not pin a version; the paper's
# code is tested with `tabpfn>=8.3,<9`, which is also the first release series that knows the TabPFN-3 checkpoints, so
# if you manage Python yourself, install that (`pip install "tabpfn>=8.3,<9"`) and set `RETICULATE_PYTHON`.

# %% language="R"
# if (!requireNamespace("ENMTools", quietly = TRUE) ||
#     !"enmtools.tabpfn" %in% getNamespaceExports("ENMTools")) {
#   install.packages(c("remotes", "reticulate"))
#   remotes::install_github("danlwarren/ENMTools@add-tabpfn")
# }
# if (!requireNamespace("tabpfnsdm", quietly = TRUE)) remotes::install_github("rdinnager/tabpfnsdm")

# %% language="R"
# # Load ENMTools before calling tabpfnsdm::tabpfn_sdm(): both packages register a parsnip model called
# # "tabpfn_sdm", and ENMTools stops loading if one exists already. tabpfnsdm registers its own only when
# # tabpfn_sdm() is first called, and then adds its engine to ENMTools' model. The code below calls tabpfnsdm
# # only with tabpfnsdm::.
# library(ENMTools)
# print(check.tabpfn())
#
# # Ensemble members. ENMTools and the paper use 16; 4 runs about four times faster on a CPU.
# n_members <- 16L

# %% [markdown]
# ## The example data
#
# ENMTools ships GBIF records of a clade of Iberolacerta lizards and a coarse WorldClim stack for Europe. We use one
# species, *Iberolacerta monticola*, and four of the 19 bioclim layers.

# %% language="R"
# monticola <- iberolacerta.clade$species$monticola
# env <- euro.worldclim[[c("bio1", "bio9", "bio12", "bio15")]]
# print(monticola)
# env

# %% [markdown]
# ## A TabPFN model with ENMTools' defaults
#
# `enmtools.tabpfn()` draws background points (1,000 by default), fits the TabPFN ensemble, predicts suitability
# across the raster, and evaluates the model on the training data and on the 20% of presences held out by
# `test.prop = 0.2`. Each ensemble member sees all presences plus an equal number of background points, the same
# balancing as the paper's default TabPFN.
#
# **Its default network is TabPFN v2** (`model_path = "tabpfn-v2-classifier-v2_default.ckpt"`), which is ungated, so
# this cell needs no Prior Labs key.

# %% language="R"
# set.seed(1)
# m_v2 <- enmtools.tabpfn(monticola, env, test.prop = 0.2, n_estimators = n_members)
# m_v2$test.evaluation

# %% language="R"
# terra::plot(m_v2$suitability, xlab = "Longitude", ylab = "Latitude",
#      plg = list(title = "Suitability\n(TabPFN v2)"))

# %% [markdown]
# ## The paper's TabPFN-3 network
#
# To match the paper's default TabPFN, pass the TabPFN-3 checkpoint by its file name. `tabpfn` 8.x resolves a bare
# file name against its own weight cache and downloads the checkpoint there on first use; the TabPFN-3 weights are
# gated, so this needs `TABPFN_TOKEN` and the accepted licence (see the setup notes).
# `tabpfnsdm::tabpfn_checkpoints()` lists the file names of the TabPFN-3 and TabPFN-2.5 checkpoints the paper uses.

# %% language="R"
# tabpfnsdm::tabpfn_checkpoints()

# %% language="R"
# set.seed(1)
# m_v3 <- enmtools.tabpfn(monticola, env, test.prop = 0.2, n_estimators = n_members,
#                         model_path = "tabpfn-v3-classifier-v3_default.ckpt")
# m_v3$test.evaluation

# %% [markdown]
# The same model through `enmtools.tidy()`, with `model = "tabpfn"` and the TabPFN arguments in `model_args`.
# `enmtools.tabpfn()` is a thin wrapper around this call. To pass a parsnip specification instead, use
# `model = ENMTools::tabpfn_sdm()`, with the package prefix: `tabpfnsdm` also has a `tabpfn_sdm()`, with a different
# engine (`"tabpfnsdm"`), and whichever package is attached last masks the other's.

# %% language="R"
# set.seed(1)
# m_tidy <- enmtools.tidy(monticola, env, model = "tabpfn", test.prop = 0.2,
#                         model_args = list(model_path = "tabpfn-v3-classifier-v3_default.ckpt",
#                                           n_estimators = n_members))
# m_tidy$test.evaluation

# %% [markdown]
# ## The paper's finetuned weights
#
# The paper also finetunes TabPFN-3 on the finetuning species of all 17 of its datasets. `tabpfnsdm` fetches those
# weights and converts them into an ordinary TabPFN checkpoint, whose path ENMTools takes as `model_path`:
#
# ```r
# w <- tabpfnsdm::download_finetuned_weights("all_datasets")
# model_path <- tabpfnsdm::native_weights(w)
# ```
#
# > **Licence.** The finetuned weights are a modified (finetuned) TabPFN-3 model, released under the TabPFN-3 licence:
# > **non-commercial use only**, and the predictions you make with them are for non-commercial use too. They are not an
# > official Prior Labs model and are not endorsed by Prior Labs. Built with PriorLabs-TabPFN.
# >
# > The weights come from a **gated Hugging Face model repo**: accept its licence on the model page and set a Hugging
# > Face token as `HF_TOKEN`. **PLACEHOLDER: the repo does not exist yet**, so `download_finetuned_weights("all_datasets")`
# > stops with a message for now. With a local copy, use `download_finetuned_weights(path = "<file>.ckpt")` or set the
# > environment variable `TABPFNSDM_WEIGHTS_ALL_DATASETS`. Without weights, the cell below prints a message and skips.
#
# **Do not use ENMTools' own registry of finetuned models for this.** `tabpfn_list_models()` lists two finetuned
# checkpoints (`sdm-finetuned-nonspatial`, `sdm-finetuned-spatial`) whose download URLs are placeholders; they refer to
# older TabPFN-2.5 finetunes, not the models in the paper.

# %% language="R"
# w <- tryCatch(tabpfnsdm::download_finetuned_weights("all_datasets"),
#               error = \(e) {
#                 message("No finetuned weights available: ", conditionMessage(e))
#                 NULL
#               })
# if (is.null(w)) {
#   message("Skipping the finetuned model: no finetuned weights available.")
# } else {
#   set.seed(1)
#   m_ft <- enmtools.tabpfn(monticola, env, test.prop = 0.2, n_estimators = n_members,
#                           model_path = tabpfnsdm::native_weights(w))
#   print(m_ft$test.evaluation)
# }

# %% [markdown]
# ## How ENMTools' TabPFN differs from the paper's default TabPFN
#
# Both average the members' logits before the softmax and rescale probabilities by the training class frequencies
# (`balance_probabilities`), and both give every member all presences plus an equal number of background points. The
# differences, on the `add-tabpfn` branch as of 28 November 2026:
#
# * the default network is TabPFN v2, not TabPFN-3 (`v3_default`);
# * the subsamples are drawn with `set.seed(42 + i)` for member `i`, so they differ from the paper's draws, and this
#   resets R's random number generator in your session;
# * inference runs at TabPFN's automatic precision; the paper fixes float32;
# * the `softmax_temperature` argument is accepted but not passed on to TabPFN, which uses its own default of 0.9 (the
#   paper's setting, so this changes nothing unless you want another value);
# * the evaluation is ENMTools' presence-background evaluation (`dismo::evaluate()`), not scores against a
#   presence-absence survey.
#
# To run the paper's ensemble exactly on ENMTools data, take the table ENMTools built and give it to
# `tabpfnsdm::fit_tabpfn_sdm()`, which also predicts straight onto a `terra` raster:

# %% language="R"
# d <- m_v3$analysis.df
# train <- data.frame(occ = as.integer(as.character(d$presence)), d[names(env)])
# fit <- tabpfnsdm::fit_tabpfn_sdm(train, n_estimators = n_members)
# suit <- predict(fit, env)
# terra::plot(suit, xlab = "Longitude", ylab = "Latitude", plg = list(title = "Suitability\n(default TabPFN-3)"))

# %% [markdown]
# The TabPFN weights carry Prior Labs' non-commercial licence: neither package redistributes the base weights, and the
# paper's finetuned weights are a modified TabPFN-3 model under the same licence (non-commercial only, outputs
# included), not an official Prior Labs model. Built with PriorLabs-TabPFN.
