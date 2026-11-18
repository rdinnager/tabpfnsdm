test_that("the corpus regression reads the revision's score files and sorts species into same / changed / missing", {
  an <- test_path("..", "..", "analysis", "R")
  skip_if_not(dir.exists(an), "analysis/ not available (installed package)")
  e <- new.env()
  sys.source(file.path(an, "corpus_regression.R"), envir = e)
  d <- withr::local_tempdir()
  rep_rows <- function(sp, fam, auc) data.frame(source = "toy", species = sp, family = fam, ok = TRUE,
                                                .metric = c("roc_auc", "pr_auc", "boyce", "miller_slope"),
                                                .estimate = c(auc, 0.3, 0.1, 1.1))
  saveRDS(rbind(rep_rows("a", "rf", 0.8), rep_rows("b", "rf", 0.7), rep_rows("c", "rf", 0.6)), file.path(d, "toy.rds"))
  saveRDS(rbind(rep_rows("a", "tabpfn_default", 0.85), rep_rows("b", "tabpfn_default", 0.75)),
          file.path(d, "toy_tabpfn_default.rds"))
  cur <- e$current_corpus_scores(d, "toy")
  expect_setequal(unique(cur$model), c("rf", "default"))
  expect_setequal(unique(cur$metric), c("roc_auc", "pr_auc", "calibration_slope"))   # boyce dropped, miller renamed
  expect_error(e$current_corpus_scores(d, "nope"), "no reported scores")
  new <- data.frame(corpus = "toy", regime = "survey",
                    species = rep(c("a", "b"), each = 6),
                    model = rep(rep(c("rf", "default"), each = 3), 2),
                    metric = rep(c("roc_auc", "pr_auc", "calibration_slope"), 4),
                    value = c(0.8, 0.3, 1.1, 0.85, 0.3, 1.1,    # a: all the same
                              0.7, 0.3, 1.1, 0.751, 0.3, 1.1))  # b: default's ROC-AUC moved by 0.001
  new <- rbind(new, transform(new[1, ], regime = "block", value = 0.1))   # other regimes are ignored
  reg <- e$corpus_regression(new, cur)
  expect_equal(nrow(reg), 12)                                     # species c, not run, is not reported missing
  expect_equal(sum(reg$status == "CHANGED"), 1)
  expect_equal(reg$species[1], "b")                               # CHANGED rows first
  expect_equal(reg$model[1], "default")
  ## a looser tolerance for default TabPFN only
  reg2 <- e$corpus_regression(new, cur, tol = c(default = 0.01, default_tol = 1e-6))
  expect_true(all(reg2$status == "same"))
  ## every reported species, when asked
  reg3 <- e$corpus_regression(new, cur, only_new_species = FALSE)
  expect_equal(sum(reg3$status == "missing_new"), 3)
  s <- e$summarise_corpus_regression(reg)
  expect_equal(s$n[s$model == "default" & s$status == "CHANGED"], 1)
  expect_equal(s$max_abs_diff[s$model == "default" & s$status == "CHANGED"], 0.001, tolerance = 1e-9)
})
