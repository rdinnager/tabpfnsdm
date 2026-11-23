sc <- .toy_scores(n_corpora = 4, n_species = 10)
roc <- sc[sc$metric == "roc_auc", ]

test_that("complete_species keeps species scored by every non-optional model", {
  d <- data.frame(regime = "survey", metric = "roc_auc", corpus = "a",
                  species = c("s1", "s1", "s1", "s2", "s2", "s3"),
                  model = c("default", "rf", "maxnet", "default", "rf", "default"),
                  value = c(0.8, 0.7, 0.6, 0.9, NA, 0.5))
  k <- complete_species(d)
  expect_setequal(unique(k$species), "s1")
  d2 <- d[d$model != "maxnet" | d$species != "s1", ]
  expect_setequal(unique(complete_species(d2)$species), "s1")   # MaxNet is optional
  expect_true(all(is.finite(k$value)))
})

test_that("holdout_vs_survey: gaps, differences from default and the difference in differences", {
  skip_if_not_installed("lme4")
  ms <- c("default", "per_dataset", "rf", "gam")
  h <- roc[roc$regime == "holdout_random" & roc$model %in% ms, ]
  s <- roc[roc$regime == "survey" & roc$model %in% ms, ]
  r <- holdout_vs_survey(h, s, nsim = 30)
  expect_setequal(r$gaps$model, ms)
  expect_equal(nrow(r$means), 2 * length(ms))
  g <- r$gaps
  m <- r$means
  est <- \(mod, t) m$est[m$model == mod & m$test == t]
  ## gap = hold-out mean minus survey mean; did = (survey diff) - (hold-out diff) against default
  expect_equal(g$gap[g$model == "gam"], est("gam", "holdout") - est("gam", "survey"))
  expect_equal(g$did[g$model == "per_dataset"],
               (est("per_dataset", "survey") - est("default", "survey")) -
                 (est("per_dataset", "holdout") - est("default", "holdout")))
  expect_true(is.na(g$did_p[g$model == "default"]))
  expect_true(is.na(g$vs_baseline_p[g$model == "rf"]))
  ## the toy finetune gains on the survey and loses on the hold-out
  expect_gt(g$did[g$model == "per_dataset"], 0)
  expect_equal(unique(g$n_species), 40)
  expect_equal(dim(r$boot), c(30L, 2L * length(ms)))
})

test_that("block_cost: per-model drop from the survey test to block CV", {
  skip_if_not_installed("lme4")
  d <- complete_species(roc[roc$regime %in% c("survey", "block"), ])
  r <- block_cost(d, nsim = 30)
  expect_false("rf_tuned" %in% r$model)          # scored on the survey test only
  expect_false("blk_all_datasets" %in% r$model)  # block only
  expect_equal(r$model[1], "rf")
  expect_true(is.na(r$drop_vs_baseline[1]))
  expect_equal(r$drop, r$block - r$survey)
  expect_true(all(r$drop < 0))                   # the toy block test is 0.04 harder
})

test_that("hold-out and block-cost: pooled is the default, the mixed models still run", {
  skip_if_not_installed("lme4")
  ms <- c("default", "per_dataset", "rf", "gam")
  h <- roc[roc$regime == "holdout_random" & roc$model %in% ms, ]
  s <- roc[roc$regime == "survey" & roc$model %in% ms, ]
  rp <- holdout_vs_survey(h, s, nsim = 30)
  expect_equal(rp$method, "pooled")
  expect_equal(rp$means$est[rp$means$model == "rf" & rp$means$test == "survey"],
               mean(s$value[s$model == "rf"]))
  rm <- holdout_vs_survey(h, s, nsim = 30, method = "mixed")
  expect_setequal(rm$gaps$model, ms)
  d <- complete_species(roc[roc$regime %in% c("survey", "block"), ])
  bm <- block_cost(d, nsim = 30, method = "mixed")
  expect_true(all(bm$drop < 0))
})

test_that("dataset_means: every dataset counts once", {
  d <- data.frame(corpus = c("a", "a", "a", "b", "a", "a", "a", "b"), species = c(1:4, 1:4),
                  model = rep(c("default", "ft"), each = 4), value = c(0.6, 0.6, 0.6, 0.9, 0.7, 0.7, 0.7, 0.9))
  r <- dataset_means(d)
  expect_equal(r$mean[r$model == "default"], mean(c(0.6, 0.9)))
  expect_equal(r$diff[r$model == "ft"], mean(c(0.1, 0)))
  expect_equal(r$corpora_above_reference[r$model == "ft"], 1L)
})

test_that("covariate_curve and slope_contrasts read the joint model with slopes", {
  skip_if_not_installed("lme4")
  me <- .toy_measures(4, 10)
  d <- merge(roc[roc$regime == "survey" & roc$model %in% c("default", "per_dataset", "rf"), ], me,
             by = c("corpus", "species"))
  cmp <- compare_models(d, slopes = "n_pres", nsim = 30)
  cen <- attr(cmp, "centre")[["n_pres"]]
  cv <- covariate_curve(cmp, values = 10^cen)                          # at the centre: the level means
  lv <- cmp[cmp$term == "level", ]
  expect_equal(cv$est[match(lv$model, cv$model)], lv$mean)
  fe <- lme4::fixef(attr(cmp, "fit"))
  at <- covariate_curve(cmp, values = 300, relative_to = "default")
  x <- log10(300) - cen
  expect_equal(at$est[at$model == "rf"],
               unname((fe["modelrf"] + x * fe["modelrf:x1"]) - (fe["modeldefault"] + x * fe["modeldefault:x1"])))
  expect_false("default" %in% at$model)
  sc1 <- slope_contrasts(cmp)
  sl <- cmp[cmp$term == "n_pres", ]
  expect_equal(sc1$slope_diff[match(sl$model, sc1$model)], sl$diff)
  sc2 <- slope_contrasts(cmp, reference = "rf")
  expect_equal(sc2$slope_diff[sc2$model == "rf"], 0)
  expect_equal(sc2$slope_diff[sc2$model == "default"], -sc1$slope_diff[sc1$model == "rf"])
})

test_that("calibration_summary: medians of the slope and of its distance from 1", {
  d <- data.frame(model = rep(c("a", "b"), each = 4), value = c(0.8, 1.1, 0.9, 1.3, 0.4, 2.2, 0.6, 1.9))
  s <- calibration_summary(d)
  expect_equal(s$model, c("a", "b"))
  expect_equal(s$median_slope[1], median(c(0.8, 1.1, 0.9, 1.3)))
  expect_equal(s$median_abs_dev[2], median(abs(c(0.4, 2.2, 0.6, 1.9) - 1)))
  expect_equal(s$share_below_1[1], 0.5)
})

test_that("paired_summary matches a hand computation", {
  set.seed(4)
  d <- data.frame(corpus = "c", species = rep(1:20, 2), model = rep(c("a", "b"), each = 20),
                  value = c(runif(20, 0.7, 0.9), runif(20, 0.6, 0.8)))
  p <- paired_summary(d, "a", "b")
  dd <- d$value[1:20] - d$value[21:40]
  expect_equal(p$mean_diff, mean(dd))
  expect_equal(p$share_a_better, mean(dd > 0))
  expect_equal(p$wilcox_p, wilcox.test(dd)$p.value)
  d$grp <- rep(c("x", "y"), 20)
  expect_equal(nrow(paired_summary(d, "a", "b", group = "grp")), 2)
  expect_equal(paired_summary(d, "a", "b", lower_better = TRUE)$share_a_better, mean(dd < 0))
})

test_that("hardness_correlations reproduces the within-dataset rank analysis", {
  w <- stats::reshape(roc[roc$regime == "survey", c("corpus", "species", "model", "value")],
                      idvar = c("corpus", "species"), timevar = "model", direction = "wide")
  names(w) <- sub("^value[.]", "", names(w))
  h <- hardness_correlations(w)
  expect_equal(h$test, c("gain_vs_hardness", "gain_vs_baseline_hardness", "default_vs_baseline_hardness",
                         "between_datasets"))
  hard <- rowMeans(w[, c("rf", "maxnet", "gam")], na.rm = TRUE)
  gain <- w$per_dataset - w$default
  rk <- \(v) ave(v, w$corpus, FUN = \(z) rank(z) / length(z))
  ref <- suppressWarnings(cor.test(rk(hard), rk(gain), method = "spearman", exact = FALSE))
  expect_equal(h$rho[1], unname(ref$estimate))
  expect_equal(nrow(attr(h, "by_dataset")), 4)
})

test_that("timing_summary gives the medians per model", {
  s <- timing_summary(sc[sc$regime == "survey", ])
  x <- sc[sc$regime == "survey" & sc$model == "mlp" & sc$metric == "roc_auc", ]
  expect_equal(s$median_secs[s$model == "mlp"], median(x$secs))
  expect_equal(s$n[s$model == "mlp"], nrow(x))
})

test_that("species_spatial_measures on a hand-made layout", {
  ## at the equator: 10 km cells are 0.0898 degrees wide, 50 km cells 0.449 degrees
  tr <- data.frame(lon = c(0.01, 0.02, 0.9, 5, 6), lat = c(0, 0, 0, 0, 0))
  occ <- c(1, 1, 1, 0, 0)
  te <- data.frame(lon = c(0.03, 0.15, 3), lat = c(0, 0, 0))
  m <- species_spatial_measures(occ, tr, te, c(1, 0, 0))
  expect_equal(m$n_pres, 3)
  expect_equal(m$occ10, 2)                     # 0.01 and 0.02 share a 10 km cell; 0.9 is ~100 km away
  expect_equal(m$occ50, 2)
  expect_equal(m$extent_km2, 5000)
  expect_equal(m$bg50, 4)
  expect_equal(m$fill, 0.5)
  expect_equal(m$near10, 2 / 3)                # 0.03 shares a cell with presences, 0.15 is in the next cell
  expect_equal(m$survey_prev, 1 / 3)
})

test_that("site_effort sums records in the window around each site", {
  r <- data.frame(lon = c(0.01, 0.02, 0.06, 0.2), lat = c(0.01, 0.01, 0.01, 0.01))
  s <- data.frame(lon = c(0.01, 0.52), lat = c(0.01, 0.01))
  expect_equal(site_effort(r, s), c(3, 0))
  expect_equal(site_effort(r, s, half_width = 0), c(2, 0))
  expect_equal(site_effort(r, s, counts = c(5, 1, 1, 1)), c(7, 0))
})

test_that("effort_slopes and effort_comparison find the model that follows effort", {
  st <- .toy_sites()
  sl <- effort_slopes(st)
  expect_true(all(c("b_truth", "b_effort", "rel", "b_effort_sd") %in% names(sl)))
  x <- st[st$model == "default" & st$species == st$species[1], ]
  co <- coef(lm(qlogis(pmin(pmax(p, 1e-4), 1 - 1e-4)) ~ y + log1p(effort), data = x))
  expect_equal(sl$b_effort[sl$model == "default" & sl$species == st$species[1]], unname(co[3]))
  ec <- effort_comparison(sl)
  expect_setequal(ec$model, c("per_dataset", "all_datasets", "rf"))
  expect_true(all(ec$reduction > 0))           # the toy default follows effort three times as strongly
  r <- ec[ec$model == "rf", ]
  d <- merge(sl[sl$model == "rf", ], sl[sl$model == "default", ], by = c("corpus", "species"))
  m <- tapply(abs(d$b_effort_sd.x), d$corpus, mean) < tapply(abs(d$b_effort_sd.y), d$corpus, mean)
  expect_equal(r$datasets_lower, sum(m))
  expect_equal(r$sign_p, binom.test(sum(m), length(m))$p.value)
})

test_that("blanketing_check returns within, between and per-dataset results", {
  skip_if_not_installed("lme4")
  set.seed(9)
  me <- .toy_measures(4, 20)
  me$default <- runif(nrow(me), 0.7, 0.9)
  me$gain <- 0.02 * me$near10 + rnorm(nrow(me), 0, 0.01)
  b <- blanketing_check(me)
  expect_equal(nrow(b$within), 3)
  expect_gt(b$within$estimate[1], 0)
  expect_equal(b$between$n_datasets, 4)
  expect_equal(nrow(b$by_dataset), 4)
})
