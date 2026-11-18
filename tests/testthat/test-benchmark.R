skip_if_not_installed("arrow")
d <- withr::local_tempdir()
write_toy_benchmark(d)

test_that("the toy release reads back, scored species only, and passes the data contract", {
  expect_equal(benchmark_corpora(d), c("toyA", "toyB"))
  info <- benchmark_species(d, "toyA")
  expect_equal(sum(info$scored), 3L)
  expect_equal(nrow(info), 4L)
  sp <- read_benchmark(d, "toyA")
  expect_named(sp, sort(info$species_key[info$scored]))       # the unscored species is left out
  s1 <- sp[[1]]
  expect_setequal(names(s1$train), c("occ", benchmark_predictors()))   # no season columns
  expect_setequal(names(s1$test), c("occ", benchmark_predictors()))    # no survey_months
  expect_equal(levels(s1$train$occ), c("no", "yes"))
  expect_equal(names(s1$test_xy), c("site", "lon", "lat"))
  expect_equal(nrow(s1$train_xy), nrow(s1$train))
  expect_equal(nrow(s1$test_xy), nrow(s1$test))
  expect_equal(nrow(s1$train_cell), nrow(s1$train))
  expect_equal(nrow(s1$test_cell), nrow(s1$test))
  expect_equal(s1$source, "toyA")
  chk <- check_benchmark(sp)
  expect_true(attr(chk, "ok"))
  expect_setequal(unique(chk$check), c("columns_train", "columns_test", "labels", "complete_survey",
                                       "coordinates", "cell_ids", "no_site_cells"))
  expect_length(benchmark_predictors(), 24L)
})

test_that("the grid is recovered from the release's own rows and cells", {
  sp <- read_benchmark(d, "toyB")
  g <- sp[[1]]$grid
  ref <- tabpfnsdm:::.chelsa_grid()
  expect_equal(g$res, ref$res, tolerance = 1e-9)
  expect_equal(g$xmin, ref$xmin, tolerance = 1e-7)
  expect_equal(g$ymax, ref$ymax, tolerance = 1e-7)
  ## the same reading with the grid given
  expect_identical(read_benchmark(d, "toyB", grid = ref)[[1]]$test_cell, sp[[1]]$test_cell)
})

test_that("a subset of species can be read; unknown and unscored keys are reported", {
  info <- benchmark_species(d, "toyA")
  one <- info$species_key[info$scored][2]
  sp <- read_benchmark(d, "toyA", species = one)
  expect_named(sp, one)
  expect_error(read_benchmark(d, "toyA", species = "nope"), "Not in toyA")
  unsc <- info$species_key[!info$scored]
  expect_warning(r <- read_benchmark(d, "toyA", species = c(one, unsc)), "Not scored")
  expect_named(r, one)
})

test_that("survey rows with a missing occ are dropped", {
  d2 <- withr::local_tempdir()
  file.copy(file.path(d, "toyA"), d2, recursive = TRUE)
  f <- file.path(d2, "toyA", "test_env.parquet")
  te <- as.data.frame(arrow::read_parquet(f, mmap = FALSE))
  s <- benchmark_species(d2, "toyA")$species_key[1]
  i <- which(te$species_key == s)[1:3]
  te$occ[i] <- NA
  arrow::write_parquet(te, f)
  sp <- read_benchmark(d2, "toyA")
  expect_equal(nrow(sp[[s]]$test), sum(te$species_key == s) - 3)
  expect_false(anyNA(sp[[s]]$test$occ))
})

test_that("the survey-site cell check uses the release grid, not a re-gridding from (-180, 90)", {
  sp <- read_benchmark(d, "toyA")
  g <- sp[[1]]$grid
  ## a training row put just west of a 1/120-degree line from -180: in the cell east of that line on
  ## the release grid (whose origin is 0.5 arc seconds west of -180), in the cell west of it on a naive one
  s <- sp[[1]]$test_xy[1, ]
  lon <- -180 + round((s$lon + 180) * 120) / 120 - 2e-5
  rc <- tabpfnsdm:::.cell_rc(lon, s$lat, g)
  expect_false(floor((lon + 180) * 120) == rc$col)
  bad <- sp
  bad[[2]]$test_xy$lon[1] <- lon                               # a survey site there ...
  bad[[2]]$test_xy$lat[1] <- s$lat
  bad[[2]]$test_cell[1, ] <- rc
  bad[[3]]$train_cell[1, ] <- rc                               # ... and a training row in its cell
  bad[[3]]$train_xy[1, ] <- c(g$xmin + (rc$col + 0.5) * g$res, g$ymax - (rc$row + 0.5) * g$res)
  chk <- check_benchmark(bad)
  expect_false(attr(chk, "ok"))
  fail <- chk[!chk$ok, ]
  expect_equal(paste(fail$species, fail$check), paste(names(sp)[3], "no_site_cells"))
})

test_that("each contract violation is caught", {
  sp <- read_benchmark(d, "toyA")
  bad <- sp
  bad[[1]]$train$bio01 <- NULL                                   # a predictor missing
  bad[[2]]$train_cell[1, ] <- bad[[1]]$test_cell[1, ]            # a training row in a survey-site cell, whose
                                                                  # row, col no longer matches its coordinates
  bad[[3]]$test_xy <- NULL                                       # no site coordinates
  bad[[3]]$test$bio02[1] <- NA                                   # a site with a missing predictor
  chk <- check_benchmark(bad)
  expect_false(attr(chk, "ok"))
  fails <- chk[!chk$ok, c("species", "check")]
  expect_true(any(fails$species == names(sp)[1] & fails$check == "columns_train"))
  expect_true(any(fails$species == names(sp)[2] & fails$check == "no_site_cells"))
  expect_true(any(fails$species == names(sp)[2] & fails$check == "cell_ids"))
  expect_true(any(fails$species == names(sp)[3] & fails$check == "coordinates"))
  expect_true(any(fails$species == names(sp)[3] & fails$check == "complete_survey"))
  expect_match(chk$detail[chk$species == names(sp)[1] & chk$check == "columns_train"], "missing: bio01")
})

test_that("the legacy format reads beside the release format and has its own contract", {
  expect_length(benchmark_predictors("legacy"), 23L)
  sp <- read_benchmark(d, "toyA")
  ## a legacy-style corpus: the revision's 23 predictor names, a survey element per species, as tibbles
  leg <- function(df) { df <- df[, 1:24]; names(df) <- c("occ", benchmark_predictors("legacy")); df }
  d3 <- withr::local_tempdir()
  saveRDS(lapply(sp, \(x) list(random = list(), survey = list(train = leg(x$train), test = leg(x$test)),
                               meta = list(species = "x"))), file.path(d3, "old.rds"))
  expect_equal(benchmark_corpora(d3), "old")
  expect_equal(benchmark_format(d3, "old"), "legacy")
  expect_equal(benchmark_format(d, "toyA"), "v16")
  o <- read_benchmark(d3, "old")
  expect_named(o, names(sp))
  expect_null(o[[1]]$train_cell)
  expect_null(o[[1]]$train_xy)
  expect_named(read_benchmark(d3, "old", species = names(sp)[2]), names(sp)[2])
  ## no coordinates, no site-cell check: the legacy contract passes
  chk <- check_benchmark(o)
  expect_equal(attr(chk, "release"), "legacy")
  expect_true(attr(chk, "ok"))
  expect_false(any(c("cell_ids", "no_site_cells") %in% chk$check))
  ## the v16 contract on the same corpus fails on predictors, coordinates and the site-cell check
  strict <- check_benchmark(o, release = "v16")
  expect_false(attr(strict, "ok"))
  expect_setequal(unique(strict$check[!strict$ok]), c("columns_train", "columns_test", "coordinates", "no_site_cells"))
  ## coordinates, when a legacy corpus has them, are still checked
  saveRDS(lapply(sp, \(x) list(train = x$train_xy[-1, ], test = x$test_xy)), file.path(d3, "old_coords.rds"))
  chk2 <- check_benchmark(read_benchmark(d3, "old"))
  expect_false(attr(chk2, "ok"))
  expect_setequal(unique(chk2$check[!chk2$ok]), "coordinates")
  ## a release corpus can be forced through the legacy reader only when the rds exists
  expect_error(read_benchmark(d, "toyA", format = "legacy"), "No corpus")
})

test_that("a read corpus feeds the package's model functions directly", {
  sp <- read_benchmark(d, "toyB")[[1]]
  cv <- block_cv_folds(sp$train_xy, sp$test_xy, sp$train$occ, sp$test$occ, species = "x")
  expect_s3_class(cv, "sdm_block_cv")
  skip_if_not_installed("mgcv")
  f <- fit_comparators(sp$train, models = "gam")
  expect_length(predict(f, sp$test)$gam, nrow(sp$test))
})

test_that("a corpus read in batches of species is the corpus read whole", {
  whole <- read_benchmark(d, "toyB")
  g <- benchmark_grid(d, "toyB")
  expect_identical(whole[[1]]$grid, g)
  k <- names(whole)
  parts <- c(read_benchmark(d, "toyB", species = k[1:2], grid = g), read_benchmark(d, "toyB", species = k[3]))
  expect_identical(parts, whole)
  ## the corpus's survey-site cells, given to a batch, catch a training row in the cell of a site of another species
  sites <- benchmark_site_cells(d, "toyB")
  expect_setequal(sites, unique(unlist(lapply(whole, \(x) paste(x$test_cell$row, x$test_cell$col)))))
  b <- read_benchmark(d, "toyB", species = k[1], grid = g)
  rc <- whole[[3]]$test_cell[1, ]
  b[[1]]$train_cell[1, ] <- rc
  b[[1]]$train_xy[1, ] <- c(g$xmin + (rc$col + 0.5) * g$res, g$ymax - (rc$row + 0.5) * g$res)
  expect_true(attr(check_benchmark(b), "ok"))                       # the batch alone cannot see it
  chk <- check_benchmark(b, site_keys = sites)
  expect_equal(chk$check[!chk$ok], "no_site_cells")
})

test_that("the corpus project's batched chunking writes the same chunk files as a whole-corpus read", {
  an <- test_path("..", "..", "analysis", "R")
  skip_if_not(dir.exists(an), "analysis/ not available (installed package)")
  e <- new.env()
  for (f in c("config.R", "scoring.R", "corpus_chunks.R")) sys.source(file.path(an, f), envir = e)
  out <- withr::local_tempdir()
  sp <- read_benchmark(d, "toyA")
  old <- e$write_species_chunks(sp, file.path(out, "old"), "toyA", 2L)
  r <- e$build_corpus_chunks(d, "toyA", file.path(out, "new"), 2L, max_rows = 1)   # one batch per chunk
  expect_identical(basename(r$files), basename(old))
  expect_identical(unname(tools::md5sum(r$files)), unname(tools::md5sum(old)))
  expect_true(all(r$contract$ok))
  expect_setequal(unique(r$contract$species), names(sp))
  b <- e$species_batches(letters[1:7], stats::setNames(c(5, 5, 5, 5, 20, 1, 1), letters[1:7]), 2L, 12)
  expect_equal(b$batch, c(1L, 2L, 3L, 4L))                            # 10 | 10 | 21 (alone) | 1
  ## a corpus failing its contract leaves no chunk files
  bad <- file.path(out, "bad"); dir.create(bad)
  file.copy(file.path(d, "toyA"), bad, recursive = TRUE)
  f <- file.path(bad, "toyA", "test_env.parquet")
  te <- as.data.frame(arrow::read_parquet(f, mmap = FALSE))
  te$bio02[te$species_key == names(sp)[3]][1] <- NA
  arrow::write_parquet(te, f)
  expect_error(e$build_corpus_chunks(bad, "toyA", file.path(out, "bad_out"), 2L, max_rows = 1), "fails its data contract")
  expect_length(list.files(file.path(out, "bad_out")), 0L)
})
