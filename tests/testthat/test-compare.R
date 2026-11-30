## Simulated per-species scores with corpus, species and corpus-by-model effects, and a known
## difference of +0.02 for "finetuned" and 0 for "rf" relative to "default".
sim_scores <- function(seed = 11, n_corpus = 8, n_species = 25) {
  withr::with_seed(seed, {
    d <- expand.grid(corpus = paste0("c", seq_len(n_corpus)), sp = seq_len(n_species),
                     model = c("default", "finetuned", "rf"), stringsAsFactors = FALSE)
    d$species <- paste0(d$corpus, "_", d$sp)
    ce <- setNames(rnorm(n_corpus, 0, 0.04), unique(d$corpus))
    se <- setNames(rnorm(length(unique(d$species)), 0, 0.06), unique(d$species))
    cm <- setNames(rnorm(n_corpus * 3, 0, 0.005), unique(paste(d$corpus, d$model)))
    eff <- c(default = 0, finetuned = 0.02, rf = 0)
    d$value <- 0.75 + ce[d$corpus] + se[d$species] + cm[paste(d$corpus, d$model)] +
      eff[d$model] + rnorm(nrow(d), 0, 0.02)
    d[, c("corpus", "species", "model", "value")]
  })
}

test_that("the joint model recovers a known contrast", {
  skip_if_not_installed("lme4")
  res <- compare_models(sim_scores(), nsim = 200)
  expect_s3_class(res, "sdm_comparison")
  ft <- res[res$model == "finetuned" & !is.na(res$contrast), ]
  expect_lt(abs(ft$diff - 0.02), 0.006)
  expect_lt(ft$diff_lo, 0.02)
  expect_gt(ft$diff_hi, 0.02)
  expect_lt(ft$diff_p, 0.05)
  rf <- res[res$model == "rf" & !is.na(res$contrast), ]
  expect_true(rf$diff_lo < 0 && rf$diff_hi > 0)
  expect_equal(res$n_species[res$model == "default"], 200L)
  expect_equal(res$n_corpora[1], 8L)
  expect_gte(ft$corpora_above_reference, 6L)
  expect_equal(dim(attr(res, "boot")), c(200L, 3L))
})

test_that("extra contrasts use the same bootstrap draws", {
  skip_if_not_installed("lme4")
  res <- compare_models(sim_scores(), nsim = 100, contrasts = list(ft_vs_rf = c("finetuned", "rf")))
  x <- res[res$contrast %in% "ft_vs_rf", ]
  B <- attr(res, "boot")
  expect_equal(x$diff_lo, unname(quantile(B[, "finetuned"] - B[, "rf"], 0.025)))
  expect_equal(x$diff, x$mean - res$mean[res$model == "rf" & !is.na(res$contrast)])
})

test_that("only species scored by every model are kept, unless a model is optional", {
  skip_if_not_installed("lme4")
  d <- sim_scores()
  drop <- d$model == "rf" & d$corpus == "c1"
  d2 <- d[!drop, ]
  res <- compare_models(d2, nsim = 20)
  expect_equal(res$n_species[1], 175L)
  res_opt <- compare_models(d2, nsim = 20, optional = "rf")
  expect_equal(res_opt$n_species[res_opt$model == "default"], 200L)
  expect_equal(res_opt$n_species[res_opt$model == "rf"], 175L)
})

test_that("the bootstrap is reproducible and leaves the caller's seed alone", {
  skip_if_not_installed("lme4")
  set.seed(9)
  a <- runif(1)
  set.seed(9)
  r1 <- compare_models(sim_scores(), nsim = 30)
  b <- runif(1)
  r2 <- compare_models(sim_scores(), nsim = 30)
  expect_identical(a, b)
  expect_identical(attr(r1, "boot"), attr(r2, "boot"))
})

test_that("bad input is rejected clearly", {
  skip_if_not_installed("lme4")
  d <- sim_scores()
  expect_error(compare_models(d[, -4]), "lacks columns")
  expect_error(compare_models(d, reference = "maxnet"), "not in `scores`")
  expect_error(compare_models(rbind(d, d[1, ])), "more than one value")
})

test_that("the bootstrap gives identical draws on one and two CPUs (workers get lme4)", {
  skip_on_cran()
  set.seed(1)
  g <- expand.grid(corpus = paste0("c", 1:3), species = paste0("s", 1:8), model = c("default", "rf"),
                   stringsAsFactors = FALSE)
  g$value <- 0.8 + 0.02 * (g$model == "rf") + stats::rnorm(nrow(g), 0, 0.05)
  a <- suppressMessages(compare_models(g, reference = "default", nsim = 10, ncpus = 1, method = "mixed"))
  b <- suppressMessages(compare_models(g, reference = "default", nsim = 10, ncpus = 2, method = "mixed"))
  expect_identical(attr(a, "boot"), attr(b, "boot"))
})

test_that("the pooled method gives means over species and mean paired differences", {
  d <- sim_scores()
  d <- d[!(d$model == "rf" & d$corpus == "c1"), ]               # rf optional: fewer species
  res <- compare_models(d, optional = "rf", nsim = 200)
  expect_identical(attr(res, "method"), "pooled")
  mean_of <- \(m) mean(d$value[d$model == m])
  expect_equal(res$mean[res$model == "default"], mean_of("default"))
  expect_equal(res$mean[res$model == "rf"], mean_of("rf"))
  ## rf's difference is paired over the species both scored, not a difference of means over different species
  w <- reshape(d[d$model %in% c("rf", "default"), ], idvar = c("corpus", "species"), timevar = "model",
               direction = "wide")
  ok <- !is.na(w$value.rf)
  expect_equal(res$diff[res$model == "rf"], mean(w$value.rf[ok] - w$value.default[ok]))
  expect_true(all(res$diff_lo68 >= res$diff_lo, res$diff_hi68 <= res$diff_hi, na.rm = TRUE))
  expect_error(compare_models(d, slopes = "value", method = "pooled"), "Slopes need")
})

test_that("the mixed method is still available", {
  skip_if_not_installed("lme4")
  res <- compare_models(sim_scores(), nsim = 50, method = "mixed")
  expect_identical(attr(res, "method"), "mixed")
  expect_lt(abs(res$diff[res$model == "finetuned"] - 0.02), 0.006)
})

test_that("a species-only random intercept gives the pooled means, with conditional intervals around them", {
  skip_if_not_installed("lme4")
  set.seed(4)
  d <- expand.grid(corpus = paste0("c", 1:3), species = 1:12, model = c("default", "a", "b"),
                   stringsAsFactors = FALSE)
  d$species <- paste(d$corpus, d$species)
  d$value <- 0.7 + 0.03 * (d$model == "a") + rnorm(nrow(d), sd = 0.05)
  m <- compare_models(d, method = "mixed", random = "species", use_u = TRUE, nsim = 40)
  p <- tapply(d$value, d$model, mean)
  expect_equal(m$mean, as.vector(p[m$model]), tolerance = 1e-8)
  expect_true(all(m$mean_lo < m$mean & m$mean < m$mean_hi))
  expect_error(compare_models(cbind(d, x = 1), slopes = "x", random = "species"), "random")
})
