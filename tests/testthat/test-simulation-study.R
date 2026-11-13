test_that("sim_did() recovers a known difference-in-differences and its slope on bias", {
  set.seed(1)
  sp <- sprintf("s%03d", 1:200); b <- rep(c(0, 1, 2, 4), each = 50)
  ## finetuning: + 0.02 * bias on the survey, - 0.03 * bias on the biased hold-out
  base <- runif(200, 0.6, 0.9)
  rows <- function(model, regime, v) data.frame(species = sp, regime = regime, model = model,
                                                metric = "roc_auc", value = v)
  sc <- rbind(rows("default", "survey", base), rows("default", "holdout_biased", base + 0.1),
              rows("sim_finetuned", "survey", base + 0.02 * b + rnorm(200, 0, 0.001)),
              rows("sim_finetuned", "holdout_biased", base + 0.1 - 0.03 * b + rnorm(200, 0, 0.001)))
  d <- sim_did(sc, data.frame(species = sp, bias_strength = b, arm = "hub"))
  expect_equal(nrow(d$species), 200)
  expect_lt(abs(d$slope$slope - 0.05), 0.002)
  lv <- d$by_level[order(d$by_level$bias_strength), ]
  expect_lt(max(abs(lv$did - 0.05 * c(0, 1, 2, 4))), 0.002)
  expect_true(all(lv$did_lo <= lv$did & lv$did <= lv$did_hi))
})

test_that("sim_study_species() gives the benchmark's species form", {
  st <- sim_toy_stack(size = 340L)
  pl <- sim_window_pool(st, n_windows = 4, n_cell_range = c(250L, 300L))
  sims <- simulate_species_set(st, pl, n = 2, set = 9, arm = "hub", bias = "levels", bg_range = c(200L, 400L))
  skip_if(length(sims) == 0, "no species accepted on the toy landscape")
  sp <- sim_study_species(sims, "sim_hub")
  s <- sp[[1]]
  expect_true(all(c("train", "test", "holdout", "train_xy", "test_xy", "source", "bias_strength") %in% names(s)))
  expect_null(attr(s$train, "coords"))
  expect_equal(nrow(s$train_xy), nrow(s$train))
  expect_lte(sum(s$train$occ == "no"), 400)
})
