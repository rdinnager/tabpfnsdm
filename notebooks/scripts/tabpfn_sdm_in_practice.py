# ---
# jupyter:
#   jupytext:
#     formats: ipynb,scripts//py:percent
#     text_representation:
#       extension: .py
#       format_name: percent
#       format_version: '1.3'
#       jupytext_version: 1.19.5
#   kernelspec:
#     display_name: Python 3
#     language: python
#     name: python3
# ---

# %% [markdown]
# [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/rdinnager/tabpfnsdm/blob/main/notebooks/tabpfn_sdm_in_practice.ipynb)
#
# # Using TabPFN for species distribution models in practice

# %% [markdown]
# This tutorial is for the common situation: you have GBIF records for a handful of species in one region and want
# suitability predictions you can trust. It compares two models the paper scores:
#
# * **default TabPFN**: TabPFN-3 as released, run as the paper runs it (a balanced ensemble of presences and
#   background points);
# * **the all-datasets finetune**: TabPFN-3 finetuned to predict independent presence-absence surveys from
#   presence-only records, on the finetuning species of all 17 of the paper's datasets.
#
# MaxNet, fitted through ENMTools on the same data, is shown beside them as a classic point of reference.
#
# The finetune learned to discount how records are biased in the survey programmes it was trained on, and its gain is
# largest there. A new region is not one of those programmes, so you should check whether it helps *you*. How depends
# on what you have:
#
# * **Case A, some species have an independent presence-absence survey.** Score both models against the survey labels
#   on those species, and use the result to choose a model for the species without a survey.
# * **Case B, no species has a survey.** Use the all-datasets finetune, and check with a label-free diagnostic how
#   strongly each model's predictions follow recording effort.
#
# The example region is southern and central Sweden (11–20° E, 55.3–64.5° N), with six vascular plants. The survey is the
# Swedish National Forest Inventory's presence-absence vegetation data (SLU, published on GBIF under CC0): permanent
# plots where every species on a fixed list is recorded as present or absent. It is not one of the paper's 17 datasets.
# Four species play the surveyed species of Case A; two play species without a survey, and their survey is held back
# until a check at the very end.
#
# A survey can only tell models apart if the species' occurrence on it varies with the predictors. The six species
# were picked, from 45 on the Inventory's list, as ones whose survey presences and absences a two-variable climate
# model (annual temperature and precipitation, fitted to the survey itself) separates well, with at least 3 % of plots
# occupied, and with both southern species (*Frangula alnus*, *Corylus avellana*, *Pteridium aquilinum*) and northern
# ones (*Betula nana*, *Linnaea borealis*), and the widespread oak fern *Gymnocarpium dryopteris*. No SDM was used
# to pick them, but one candidate was dropped after a look at its records: GBIF's *Empetrum nigrum* records are mostly
# west-coast heath, while its survey presences are in northern forest, probably the two subspecies under one name. For your own region, pick
# species the survey records well: a forest inventory says little about bog or alpine plants, for example.
#
# **What runs where.** Everything except one optional step runs on a CPU; TabPFN uses a GPU if one is visible. On a
# workstation with a GPU the first run took about 35 minutes: about 8 for the downloads (GBIF slows down repeated
# queries), about 16 for the recording-effort counts at 1,300 locations, and about 10 for the TabPFN predictions and
# hold-outs (16 ensemble members) and the MaxNet fits. On a CPU the TabPFN steps take longer. Everything downloaded or
# predicted is cached, so a second run takes seconds. The optional per-dataset finetune needs a GPU and is off by
# default.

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
# pkgs <- c("remotes", "reticulate", "rgbif", "jsonlite", "terra")
# missing <- pkgs[!vapply(pkgs, requireNamespace, logical(1), quietly = TRUE)]
# if (length(missing)) install.packages(missing)
# if (!requireNamespace("ENMTools", quietly = TRUE)) remotes::install_github("danlwarren/ENMTools@add-tabpfn")
# if (!requireNamespace("tabpfnsdm", quietly = TRUE)) remotes::install_github("rdinnager/tabpfnsdm")

# %% language="R"
# # ENMTools (for the MaxNet comparison) must load before tabpfnsdm: both register a parsnip model called
# # "tabpfn_sdm", and ENMTools fails to load if the name is already taken.
# if (requireNamespace("ENMTools", quietly = TRUE)) loadNamespace("ENMTools")
# library(tabpfnsdm)
#
# n_members <- 16L          # ensemble members per model; the paper uses 16, 4 runs about four times faster
# max_presences <- 500L     # presence cells per species (a random subset when there are more), to keep CPU time down
# n_background <- 5000L     # background cells for the region
# n_plots <- 1000L          # survey plots to score on (Case A)
# n_sites <- 300L           # background locations for the label-free check (Case B)
# run_gpu <- FALSE          # TRUE runs the optional per-dataset finetune (needs a GPU)
# seed <- 32639L
#
# region <- c(xmin = 11, xmax = 20, ymin = 55.3, ymax = 64.5)
# surveyed   <- c("Betula nana", "Gymnocarpium dryopteris", "Frangula alnus", "Corylus avellana")  # Case A
# unsurveyed <- c("Linnaea borealis", "Pteridium aquilinum")      # no survey (held back for a check)
# species <- c(surveyed, unsurveyed)
#
# # The survey: Swedish National Forest Inventory presence-absence vegetation data on GBIF (the current sample, and the
# # discontinued one). Their records are left out of the presence-only data and of recording effort.
# nfi <- c("d59ccafb-251e-46cf-9319-37b58d88e7c5", "e1a32bea-73df-4b9b-af2e-6e148ab2641b")
#
# # Every download is cached here; rerun and it reads the cache. Delete the folder to download afresh.
# cache <- Sys.getenv("TABPFNSDM_PRACTICE_CACHE", file.path(getwd(), "tabpfnsdm-practice-cache"))
# dir.create(cache, showWarnings = FALSE, recursive = TRUE)
# cached <- function(name, expr) {
#   f <- file.path(cache, paste0(name, ".rds"))
#   if (file.exists(f)) return(readRDS(f))
#   x <- expr
#   tmp <- paste0(f, ".tmp")
#   saveRDS(x, tmp)
#   file.rename(tmp, f)      # written whole, then renamed: an interrupted run never leaves a broken file
#   x
# }
# key <- function(lon, lat) paste(round(lon, 5), round(lat, 5))

# %% [markdown]
# ## Predictors
#
# The all-datasets finetune was trained on 24 predictors at 30 arc-seconds: 18 CHELSA V2.1 climate variables
# (1981–2010), two seasonality variables derived from CHELSA, and four EarthEnv topographic layers. The two derived
# variables and the topography are not available as a quick download, so this tutorial uses the 18 CHELSA variables
# only. TabPFN takes any set of predictors, but with fewer than it was trained on, expect the finetune's advantage (if
# any) to be smaller.
#
# The layers are read straight from the CHELSA server, only the window of the region (a few minutes for all 18).

# %% language="R"
# Sys.setenv(GDAL_DISABLE_READDIR_ON_OPEN = "EMPTY_DIR", CPL_VSIL_CURL_CHUNK_SIZE = "4194304",
#            GDAL_HTTP_MULTIRANGE = "YES", GDAL_HTTP_MERGE_CONSECUTIVE_RANGES = "YES", VSI_CACHE = "TRUE")
# chelsa <- c(bio01 = "bio1", bio02 = "bio2", bio04 = "bio4", bio05 = "bio5", bio06 = "bio6",
#             setNames(paste0("bio", 10:17), sprintf("bio%02d", 10:17)),
#             fcf = "fcf", gsl = "gsl", gsp = "gsp", scd = "scd", swe = "swe")
# env_file <- file.path(cache, "chelsa_region.tif")
# if (!file.exists(env_file)) {
#   url <- "/vsicurl/https://os.zhdk.cloud.switch.ch/chelsav2/GLOBAL/climatologies/1981-2010/bio/CHELSA_%s_1981-2010_V.2.1.tif"
#   env <- terra::rast(lapply(chelsa, \(v) terra::crop(terra::rast(sprintf(url, v)), terra::ext(region))))
#   names(env) <- names(chelsa)
#   # CHELSA's conventions for two layers: no growing season means no growing-season precipitation, and no snow
#   # cover means no snow water.
#   env$gsp <- terra::ifel(is.na(env$gsp) & env$gsl == 0, 0, env$gsp)
#   env$swe <- terra::ifel(is.na(env$swe) & env$scd == 0, 0, env$swe)
#   tmp <- file.path(cache, "chelsa_region_tmp.tif")
#   terra::writeRaster(env, tmp, overwrite = TRUE, datatype = "FLT4S")   # float: CHELSA stores scaled integers
#   file.rename(tmp, env_file)
# }
# env <- terra::rast(env_file)
# predictors <- names(env)
# env

# %% [markdown]
# ## The survey
#
# The Forest Inventory records every plot as a presence or an absence of each species on its list. Plots from
# 2021–2024 are used (one row per plot; a species counts as present if it was found at any visit), and `n_plots` of them
# are drawn at random and shared by all species.

# %% language="R"
# region_args <- list(decimalLongitude = paste(region[c("xmin", "xmax")], collapse = ","),
#                     decimalLatitude = paste(region[c("ymin", "ymax")], collapse = ","))
# gbif <- function(...) {
#   out <- do.call(rgbif::occ_data, c(list(...), region_args))$data
#   if (is.null(out)) data.frame() else as.data.frame(out)
# }
# taxon_key <- function(s) rgbif::name_backbone(s)$usageKey
#
# survey_raw <- cached("survey", do.call(rbind, lapply(species, function(s) {
#   do.call(rbind, lapply(c("PRESENT", "ABSENT"), function(st) {
#     d <- gbif(taxonKey = taxon_key(s), datasetKey = nfi[1], occurrenceStatus = st, year = "2021,2024", limit = 5000)
#     if (nrow(d)) data.frame(species = s, lon = d$decimalLongitude, lat = d$decimalLatitude, occ = as.integer(st == "PRESENT"))
#   }))
# })))
#
# survey_raw$plot <- key(survey_raw$lon, survey_raw$lat)
# survey <- aggregate(occ ~ species + plot + lon + lat, survey_raw, max)
# common <- Reduce(intersect, split(survey$plot, survey$species))   # plots recorded for every species
# set.seed(seed)
# plots <- sample(common, min(n_plots, length(common)))
# survey <- survey[survey$plot %in% plots, ]
# survey <- cbind(survey, terra::extract(env, as.matrix(survey[c("lon", "lat")]))[predictors])
# survey <- survey[stats::complete.cases(survey[predictors]), ]
# table(survey$species, ifelse(survey$occ == 1, "present", "absent"))

# %% [markdown]
# ## Presence-only records and the training tables
#
# The training data are what you would have without the survey: GBIF records of each species in the region (from 1981 on,
# with a stated coordinate uncertainty of at most 1 km), with the Forest Inventory's own records left out. To keep the
# download small, about `n_records` records are sampled, spread over 1° tiles in proportion to where the
# records are (GBIF returns records in index order, so simply taking the first few thousand can leave out whole parts of
# the region). For a real study, take all records with a
# GBIF download (`rgbif::occ_download()`), which also gives the data a DOI to cite.
#
# Records are thinned to one per 30-arc-second cell, cells that hold a survey plot are dropped (the paper's rule: the
# training data never contain the cell being predicted), and at most `max_presences` cells are kept. The background is
# `n_background` random cells of the region, shared by all species. The paper draws each species' background from a
# buffered hull around its records; a whole-region background is the simpler, common choice.

# %% language="R"
# cell_of <- function(lon, lat) terra::cellFromXY(env, cbind(lon, lat))
# survey_cells <- unique(cell_of(survey$lon, survey$lat))
#
# # GBIF returns records in its index order, not at random, so the first few hundred can all come from one part of the
# # region. Instead, count the records in each 1-degree tile and take a sample from each tile in proportion to its count.
# n_records <- 3000L
# breaks_x <- seq(region[["xmin"]], region[["xmax"]], by = 1)
# breaks_y <- unique(c(seq(region[["ymin"]], region[["ymax"]], by = 1), region[["ymax"]]))
# tiles <- expand.grid(i = seq_len(length(breaks_x) - 1), j = seq_len(length(breaks_y) - 1))
# tile_query <- function(k, t, limit) {
#   args <- list(taxonKey = k, occurrenceStatus = "PRESENT", hasCoordinate = TRUE, hasGeospatialIssue = FALSE,
#                year = "1981,2024", coordinateUncertaintyInMeters = "0,1000", limit = limit,
#                decimalLongitude = paste(breaks_x[t$i], breaks_x[t$i + 1], sep = ","),
#                decimalLatitude = paste(breaks_y[t$j], breaks_y[t$j + 1], sep = ","))
#   if (limit == 0) do.call(rgbif::occ_search, args)$meta$count else do.call(rgbif::occ_data, args)$data
# }
# records <- cached("records", do.call(rbind, lapply(species, function(s) {
#   k <- taxon_key(s)
#   counts <- vapply(seq_len(nrow(tiles)), \(i) tile_query(k, tiles[i, ], 0), numeric(1))
#   take <- round(n_records * counts / sum(counts))
#   do.call(rbind, lapply(which(take > 0), function(i) {
#     d <- tile_query(k, tiles[i, ], take[i])
#     if (!is.null(d) && nrow(d)) {
#       d <- d[!d$datasetKey %in% nfi, ]
#       data.frame(species = s, lon = d$decimalLongitude, lat = d$decimalLatitude)
#     }
#   }))
# })))
#
# set.seed(seed)
# bg <- terra::spatSample(env, round(n_background * 1.2), "random", na.rm = TRUE, cells = TRUE, xy = TRUE)
# bg <- bg[!bg$cell %in% survey_cells, ][seq_len(n_background), ]
#
# training <- lapply(setNames(species, species), function(s) {
#   r <- records[records$species == s, ]
#   cells <- setdiff(unique(cell_of(r$lon, r$lat)), c(survey_cells, NA))
#   set.seed(seed)
#   if (length(cells) > max_presences) cells <- sample(cells, max_presences)
#   pres <- data.frame(terra::xyFromCell(env, cells), terra::extract(env, cells))
#   pres <- pres[stats::complete.cases(pres[predictors]), ]
#   list(train = rbind(data.frame(occ = 1L, pres[predictors]), data.frame(occ = 0L, bg[predictors])),
#        train_xy = rbind(data.frame(lon = pres$x, lat = pres$y), data.frame(lon = bg$x, lat = bg$y)))
# })
# sapply(training, \(t) c(presences = sum(t$train$occ == 1), background = sum(t$train$occ == 0)))

# %% [markdown]
# ## The two models
#
# Default TabPFN needs only the TabPFN-3 weights. The all-datasets finetune comes from a gated Hugging Face repo (see
# the basics notebook, and the licence note below); if it cannot be had, the tutorial carries on with default TabPFN
# alone and says so.
#
# > **Licence.** The all-datasets finetune is a modified (finetuned) TabPFN-3 model under the TabPFN-3 licence:
# > non-commercial use only, and the predictions you make with it are for non-commercial use too. It is not an official
# > Prior Labs model and is not endorsed by Prior Labs. Built with PriorLabs-TabPFN.
# >
# > **PLACEHOLDER: the Hugging Face repo does not exist yet.** Until it does, the download stops with a message; with a
# > local copy of the file, set the environment variable `TABPFNSDM_WEIGHTS_ALL_DATASETS` to its path.

# %% language="R"
# w <- tryCatch(download_finetuned_weights("all_datasets"),
#               error = \(e) {
#                 message("No all-datasets finetune available, so only default TabPFN is run: ", conditionMessage(e))
#                 NULL
#               })
# models <- list(default = NULL)
# if (!is.null(w)) models$all_datasets_finetune <- w

# %% [markdown]
# Each species gets one fit per model. The fit predicts at the survey plots (for Case A) and at `n_sites` background
# cells, the locations of the label-free check (Case B). Predictions are cached too.

# %% language="R"
# set.seed(seed)
# check_pts <- bg[sample(nrow(bg), n_sites), ]
#
# preds <- cached(paste0("preds_", n_members, "_", paste(names(models), collapse = "_")),
#   do.call(rbind, lapply(species, function(s) do.call(rbind, lapply(names(models), function(m) {
#     fit <- fit_tabpfn_sdm(training[[s]]$train, weights = models[[m]], n_estimators = n_members, seed = seed)
#     sv <- survey[survey$species == s, ]
#     rbind(data.frame(species = s, model = m, where = "survey", lon = sv$lon, lat = sv$lat, y = sv$occ,
#                      p = predict(fit, sv)),
#           data.frame(species = s, model = m, where = "check", lon = check_pts$x, lat = check_pts$y, y = NA,
#                      p = predict(fit, check_pts)))
#   })))))
# table(preds$model, preds$where)

# %% [markdown]
# ## A classic method for comparison: MaxNet through ENMTools
#
# To see where TabPFN stands against a standard method, the same presences and the same background points go to
# MaxNet (the R version of MaxEnt), fitted with [ENMTools](https://github.com/danlwarren/ENMTools)'
# `enmtools.maxnet()` at its default settings. ENMTools predicts a suitability raster for the region; the predictions
# at the survey plots and check locations are read off it. If ENMTools is not installed, this comparison is skipped.
#
# ENMTools is installed from GitHub, as in the ENMTools notebook:
# `remotes::install_github("danlwarren/ENMTools@add-tabpfn")`.

# %% language="R"
# has_enmtools <- requireNamespace("ENMTools", quietly = TRUE) &&
#   "enmtools.maxnet" %in% getNamespaceExports("ENMTools")
# to_vect <- function(xy) terra::vect(as.data.frame(xy), geom = c("lon", "lat"), crs = "EPSG:4326")
# fit_maxnet <- function(train, train_xy) {
#   sp <- ENMTools::enmtools.species(species.name = "sp",
#                                    presence.points = to_vect(train_xy[train$occ == 1, ]),
#                                    background.points = to_vect(train_xy[train$occ == 0, ]))
#   m <- ENMTools::enmtools.maxnet(sp, env, bg.source = "points", eval = FALSE)
#   function(xy) terra::extract(m$suitability, as.matrix(xy))[[1]]
# }
# if (has_enmtools) {
#   preds_mx <- cached("preds_maxnet", do.call(rbind, lapply(species, function(s) {
#     pr <- fit_maxnet(training[[s]]$train, training[[s]]$train_xy)
#     sv <- survey[survey$species == s, ]
#     rbind(data.frame(species = s, model = "maxnet", where = "survey", lon = sv$lon, lat = sv$lat, y = sv$occ,
#                      p = pr(sv[c("lon", "lat")])),
#           data.frame(species = s, model = "maxnet", where = "check", lon = check_pts$x, lat = check_pts$y, y = NA,
#                      p = pr(data.frame(lon = check_pts$x, lat = check_pts$y))))
#   })))
#   preds <- rbind(preds, preds_mx)
# } else message("ENMTools with enmtools.maxnet() is not installed, so the MaxNet comparison is skipped.")
# table(preds$model, preds$where)

# %% [markdown]
# ## Case A: some species have a survey
#
# Score both models on the surveyed species with the survey labels: ROC-AUC, PR-AUC and the calibration slope (the
# slope of the survey outcome on the logit of the prediction, with a free intercept; 1 is right, below 1 too extreme,
# above 1 too flat).

# %% language="R"
# score_table <- function(d) {
#   out <- do.call(rbind, lapply(split(d, list(d$species, d$model), drop = TRUE), function(x) {
#     s <- score_sdm(x$y, x$p)$.estimate
#     data.frame(species = x$species[1], model = x$model[1], sites = nrow(x), prevalence = round(mean(x$y), 2),
#                roc_auc = s[1], pr_auc = s[2], calibration_slope = s[3])
#   }))
#   rownames(out) <- NULL
#   out[order(out$species, out$model), ]
# }
# scores <- score_table(preds[preds$where == "survey" & preds$species %in% surveyed, ])
# scores

# %% language="R"
# summary_a <- aggregate(cbind(roc_auc, pr_auc, slope_error = abs(calibration_slope - 1)) ~ model, scores, mean)
# print(summary_a)
# chosen <- "default"
# if (length(models) > 1) {
#   wins <- reshape(scores[, c("species", "model", "roc_auc", "calibration_slope")], idvar = "species",
#                   timevar = "model", direction = "wide")
#   n_roc <- sum(wins$roc_auc.all_datasets_finetune > wins$roc_auc.default)
#   n_cal <- sum(abs(wins$calibration_slope.all_datasets_finetune - 1) < abs(wins$calibration_slope.default - 1))
#   cat("Species where the all-datasets finetune has the higher survey ROC-AUC:", n_roc, "of", nrow(wins), "\n")
#   cat("Species where its calibration slope is closer to 1:", n_cal, "of", nrow(wins), "\n")
#   # The rule used here: the finetune only if it ranks the survey sites better on most surveyed species.
#   if (n_roc > nrow(wins) / 2) chosen <- "all_datasets_finetune"
# }
# cat("Chosen for the species without a survey:", chosen, "\n")

# %% [markdown]
# **Use the survey, not a presence-background hold-out, to choose.** It is tempting to score both models by holding
# out some of the presence and background points instead. In the paper (Section 3.5) the finetuned models score
# *worse* than default TabPFN on presence-background hold-outs, even where they predict the surveys better. A hold-out
# rewards a model for reproducing where records are, bias included, and the finetune was trained to discount that
# bias. Only labels that do not share the records' bias, such as an independent survey, can tell you which model is
# better.
#
# The cell below runs that hold-out here, so you can compare. For each surveyed species it holds out 20 % of the
# presence and background points, either at random or as spatial blocks (`holdout_splits()`, the paper's splits), fits
# each model on the rest, and scores it on the held-out points. MaxNet gets the same hold-outs. Compare which model wins on the hold-outs with
# which wins on the survey.

# %% language="R"
# holdout <- cached(paste0("holdout_", n_members, "_", paste(c(names(models), if (has_enmtools) "maxnet"), collapse = "_")),
#   do.call(rbind, lapply(surveyed, function(s) do.call(rbind, lapply(c("random", "spatial"), function(regime) {
#     tr <- training[[s]]
#     sp <- holdout_splits(tr$train, tr$train_xy, regime = regime, species = s)
#     te <- tr$train[sp$test, ]
#     out <- do.call(rbind, lapply(names(models), function(m) {
#       fit <- fit_tabpfn_sdm(tr$train[sp$train, ], weights = models[[m]], n_estimators = n_members, seed = seed)
#       data.frame(species = s, model = m, regime = paste0("holdout_", regime),
#                  roc_auc = score_sdm(te$occ, predict(fit, te))$.estimate[1])
#     }))
#     if (has_enmtools) {
#       pr <- fit_maxnet(tr$train[sp$train, ], tr$train_xy[sp$train, ])
#       out <- rbind(out, data.frame(species = s, model = "maxnet", regime = paste0("holdout_", regime),
#                                    roc_auc = score_sdm(te$occ, pr(tr$train_xy[sp$test, ]))$.estimate[1]))
#     }
#     out
#   })))))
# compare <- rbind(holdout, data.frame(species = scores$species, model = scores$model, regime = "survey",
#                                      roc_auc = scores$roc_auc))
# compare <- reshape(compare, idvar = c("species", "regime"), timevar = "model", direction = "wide")
# compare[order(compare$regime, compare$species), ]

# %% language="R"
# # Mean ROC-AUC of each model under each kind of test, over the surveyed species
# aggregate(roc_auc ~ regime + model, rbind(holdout, data.frame(species = scores$species, model = scores$model,
#                                                              regime = "survey", roc_auc = scores$roc_auc)), mean)

# %% [markdown]
# If the finetune loses on the hold-outs but not on the survey, that is the pattern the paper reports: the hold-out
# would have steered you away from the model that predicts the survey better.

# %% [markdown]
# **How far to trust the choice.** With four species the comparison is noisy, so the rule above asks for the same
# direction on most species rather than a higher mean, which one species can swing. ROC-AUC and the calibration slope
# can disagree: a model can rank sites no better and still have relative suitabilities closer to right (a slope nearer
# 1). Which matters more depends on the use: ranking for choosing sites to survey, calibration for comparing
# suitability between places or species. Change the rule if yours differs. If the models are close, either is
# defensible. Then use the chosen model for the species without a survey:

# %% language="R"
# use <- preds[preds$model == chosen & preds$species %in% unsurveyed & preds$where == "check", ]
# aggregate(p ~ species, use, \(x) round(quantile(x, c(0.1, 0.5, 0.9)), 3))

# %% [markdown]
# ### Optional: a per-dataset finetune on your own survey species (GPU)
#
# With enough surveyed species you can go further and finetune TabPFN on your own survey programme, a **per-dataset
# finetune**: the tasks are your surveyed species, the context their presence-only table and the targets their survey
# labels (`finetune_tabpfn_sdm()`, the paper's recipe). In the paper, per-dataset finetunes gave the largest gains on
# their own dataset, but each was trained on hundreds of species; with two or three it will mostly learn those species.
# Two rules if you try it:
#
# * judge it only on surveyed species it was **not** trained on (leave one out, or set some aside), never on its
#   training species;
# * it needs a GPU: the recipe runs 40 epochs over all of TabPFN's parameters.
#
# The cell below is skipped unless `run_gpu` is `TRUE`. It leaves one surveyed species out, finetunes on the others
# and scores the result on the one left out.

# %% language="R"
# if (!run_gpu) {
#   message("Skipping the per-dataset finetune (set run_gpu <- TRUE on a machine with a GPU).")
# } else {
#   held_out <- surveyed[1]
#   fit_on <- setdiff(surveyed, held_out)
#   tasks <- lapply(setNames(fit_on, fit_on), function(s) {
#     sv <- survey[survey$species == s, ]
#     list(train = training[[s]]$train, train_xy = training[[s]]$train_xy,
#          test = data.frame(occ = sv$occ, sv[predictors]), test_xy = sv[c("lon", "lat")], source = "nfi")
#   })
#   w_own <- finetune_tabpfn_sdm(tasks, file.path(cache, "per_dataset_finetune.pt"), device = "cuda")
#   sv <- survey[survey$species == held_out, ]
#   fit_own <- fit_tabpfn_sdm(training[[held_out]]$train, weights = w_own, n_estimators = n_members, seed = seed)
#   s <- score_sdm(sv$occ, predict(fit_own, sv))$.estimate
#   print(rbind(scores[scores$species == held_out, ],
#               data.frame(species = held_out, model = "per_dataset_finetune", sites = nrow(sv),
#                          prevalence = round(mean(sv$occ), 2), roc_auc = s[1], pr_auc = s[2], calibration_slope = s[3])))
# }

# %% [markdown]
# ## Case B: no species has a survey
#
# Without survey labels nothing can measure accuracy directly. Use the all-datasets finetune, and run the paper's
# label-free diagnostic: how strongly each model's predictions follow **recording effort**.
#
# Recording effort here is target-group effort: the number of GBIF records of vascular plants (any species) in the
# 3 × 3 block of 0.05° cells around each location (about 15 km across; `site_effort()` uses the same window), with the
# survey's own records left out. Where botanists have looked harder, a model that learned the records' bias predicts
# higher suitability. The diagnostic is the slope of the logit of the prediction on log(1 + effort), per species and
# model, at the same locations for both models: **a flatter slope means the predictions follow recording effort less.**
#
# On its own the slope is not a measure of bias: well-recorded places can really be better habitat. Read it as a
# comparison between models at the same places, not as a number to drive to zero.
#
# The effort counts take one GBIF query per location (about 15 minutes for 1,300 locations). They are saved as they come,
# so an interrupted run continues where it stopped.

# %% language="R"
# effort_at <- function(lon, lat, cell = 0.05, half_width = 1) {
#   x <- floor(lon / cell); y <- floor(lat / cell)
#   q <- sprintf(paste0("https://api.gbif.org/v1/occurrence/search?taxonKey=7707728&occurrenceStatus=PRESENT",
#                       "&decimalLongitude=%.4f,%.4f&decimalLatitude=%.4f,%.4f&limit=0",
#                       "&facet=datasetKey&datasetKey.facetLimit=1000"),
#                (x - half_width) * cell, (x + half_width + 1) * cell, (y - half_width) * cell, (y + half_width + 1) * cell)
#   r <- jsonlite::fromJSON(q)
#   f <- r$facets$counts[[1]]
#   r$count - if (is.null(f)) 0 else sum(f$count[f$name %in% nfi])   # minus the survey's own records
# }
# locations <- unique(preds[c("lon", "lat")])
# effort_file <- file.path(cache, "effort.csv")
# done <- if (file.exists(effort_file)) utils::read.csv(effort_file) else data.frame(lon = numeric(), lat = numeric())
# todo <- locations[!key(locations$lon, locations$lat) %in% key(done$lon, done$lat), ]
# for (i in seq_len(nrow(todo))) {
#   e <- data.frame(lon = todo$lon[i], lat = todo$lat[i], effort = effort_at(todo$lon[i], todo$lat[i]))
#   new <- !file.exists(effort_file)
#   utils::write.table(e, effort_file, sep = ",", row.names = FALSE, col.names = new, append = !new)
# }
# done <- utils::read.csv(effort_file)
# preds$effort <- done$effort[match(key(preds$lon, preds$lat), key(done$lon, done$lat))]
# summary(done$effort)

# %% language="R"
# chk <- preds[preds$where == "check", ]
# chk$y <- NULL                                       # label-free: no survey labels
# slopes_b <- effort_slopes(chk)
# slopes_b[, c("species", "model", "n", "b_effort", "b_effort_sd")]

# %% language="R"
# if (length(models) > 1) {
#   wide <- reshape(slopes_b[, c("species", "model", "b_effort")], idvar = "species", timevar = "model",
#                   direction = "wide")
#   wide$finetune_flatter <- abs(wide$b_effort.all_datasets_finetune) < abs(wide$b_effort.default)
#   wide
# }

# %% [markdown]
# Two columns matter: `b_effort`, the slope itself, and `b_effort_sd`, the slope divided by the standard deviation of
# that model's logits. A model whose predictions vary less overall has a flatter raw slope for that reason alone; if
# only `b_effort` is flatter and `b_effort_sd` is not, the model is more conservative everywhere rather than less tied
# to effort in particular.
#
# The figure shows, for one species, the logit of each model's prediction at the check locations against recording
# effort (records of vascular plants in the surrounding 3 × 3 cells), with the fitted line whose slope the table
# reports. Both panels share the vertical axis.

# %% magic_args="-w 1250 -h 380" language="R"
# model_names <- c(default = "Default TabPFN", all_datasets_finetune = "All-datasets finetune", maxnet = "MaxNet")
# s1 <- unsurveyed[1]
# d1 <- chk[chk$species == s1, ]
# d1$lp <- qlogis(pmin(pmax(d1$p, 1e-4), 1 - 1e-4))
# shown <- intersect(names(model_names), unique(d1$model))
# op <- par(mfrow = c(1, length(shown)), mar = c(4.5, 4.5, 2.5, 1))
# for (m in shown) {
#   d <- d1[d1$model == m, ]
#   lp <- d$lp
#   le <- log1p(d$effort)
#   plot(le, lp, pch = 16, col = grDevices::adjustcolor("black", 0.4), ylim = range(d1$lp),
#        xlab = "Recording effort, log(1 + plant records nearby)", ylab = "Logit of predicted suitability")
#   abline(lm(lp ~ le), lwd = 2)
#   mtext(paste0(model_names[[m]], ": ", s1), side = 3, line = 0.5, adj = 0)
# }
# par(op)

# %% [markdown]
# ### With labels: the same diagnostic on the surveyed species
#
# Where there is a survey, the paper's version holds the truth fixed, `logit(p) ~ survey label + log(1 + effort)`, so
# the effort slope measures how much a model raises suitability at well-recorded plots over what the survey warrants.
# `effort_slopes()` fits that version whenever the table has a `y` column.

# %% language="R"
# effort_slopes(preds[preds$where == "survey" & preds$species %in% surveyed, ])[
#   , c("species", "model", "n", "b_truth", "b_effort", "rel")]

# %% [markdown]
# ## A check you will not have: the held-back survey
#
# The two "unsurveyed" species do have a Forest Inventory survey; it was held back so that Cases A and B could be shown
# honestly. Scoring them now shows whether the choice made in Case A, and the reading of the diagnostic in Case B, held
# for species the decision was not based on. With truly unsurveyed species this step is impossible, which is why the
# decision has to rest on the surveyed species and the diagnostic.

# %% language="R"
# score_table(preds[preds$where == "survey" & preds$species %in% unsurveyed, ])

# %% [markdown]
# ## Summary
#
# * With survey species: score both models on the survey labels and choose on that; never on a presence-background
#   hold-out, which favours models that reproduce recording bias.
# * Without: use the all-datasets finetune, and compare the models' effort slopes at the same places; a flatter slope
#   means predictions follow recording effort less.
# * A per-dataset finetune on your own survey programme can help most, but it needs many surveyed species, a GPU, and
#   scoring on surveyed species it was not trained on.
#
# Data: GBIF occurrence records and the Swedish National Forest Inventory presence-absence vegetation data (SLU, CC0),
# through GBIF; CHELSA V2.1 climatologies. For a publication, cite a GBIF download by its DOI.
#
# The TabPFN weights carry Prior Labs' non-commercial licence. This package does not redistribute the base weights; the
# paper's finetuned weights are a modified TabPFN-3 model under the same licence (non-commercial only, outputs
# included), not an official Prior Labs model. Built with PriorLabs-TabPFN.
