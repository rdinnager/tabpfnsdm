## The reptile corpus, on a small synthetic download (occurrences, range polygons, CHELSA-like layers).

toy_rep <- local({
  p <- NULL
  function() {
    if (is.null(p)) p <<- write_toy_reptiles(file.path(tempdir(), "toy_reptiles"))
    p
  }
})

test_that("records are cleaned and thinned to one per species per cell", {
  skip_if_not_installed("arrow"); skip_if_not_installed("sf")
  p <- toy_rep()
  raw <- arrow::read_parquet(p$occurrences)
  occ <- reptile_occurrences(p$occurrences)
  expect_equal(nrow(occ), sum(is.na(raw$coordinateUncertaintyInMeters) | raw$coordinateUncertaintyInMeters <= 10000))
  th <- reptile_thin(occ)
  expect_false(anyDuplicated(th[, c("species", "ix", "iy")]) > 0)
  expect_equal(th$lon, (th$ix + 0.5) / 120)
})

test_that("build_reptile_corpus() builds disjoint finetuning and held-out species with range-labelled tests", {
  skip_if_not_installed("arrow"); skip_if_not_installed("sf"); skip_if_not_installed("dplyr")
  p <- toy_rep()
  b <- build_reptile_corpus(p$occurrences, p$ranges, chelsa_dir = p$chelsa_dir, n_species = 20, n_finetune = 10)
  expect_equal(nrow(attr(b, "per")), 20); expect_true(length(b$finetune) >= 5)
  expect_length(intersect(names(b$finetune), names(b$holdout)), 0)
  expect_true(length(b$holdout) >= 1)
  s <- b$holdout[[1]]
  expect_identical(names(s$train), c("occ", sprintf("bio%02d", 1:19)))
  expect_identical(s$source, "reptile")
  expect_true(all(c("no", "yes") %in% s$test$occ))
  expect_equal(nrow(s$train_xy), nrow(s$train)); expect_equal(nrow(s$test_xy), nrow(s$test))
  ## the test half is disjoint from the training background
  bg_tr <- s$train_xy[s$train$occ == "no", ]
  expect_false(any(paste(s$test_xy$lon, s$test_xy$lat) %in% paste(bg_tr$lon, bg_tr$lat)))
  ## test labels are the range polygon
  rng <- sf::st_read(p$ranges, quiet = TRUE)
  poly <- sf::st_geometry(rng[rng$species == names(b$holdout)[1], ])
  inside <- lengths(sf::st_intersects(sf::st_as_sf(s$test_xy, coords = c("lon", "lat"), crs = 4326), poly)) > 0
  expect_identical(inside, s$test$occ == "yes")
  ## same seed, same corpus
  b2 <- build_reptile_corpus(p$occurrences, p$ranges, chelsa_dir = p$chelsa_dir, n_species = 20, n_finetune = 10)
  expect_identical(b2$holdout, b$holdout)
})

test_that("the species draw is stratified by presence count and the split keeps the draw order", {
  skip_if_not_installed("dplyr")
  set.seed(1)
  cells <- data.frame(species = rep(sprintf("s%03d", 1:200), times = sample(15:300, 200, TRUE)))
  per <- reptile_select_species(cells, n_species = 50)
  expect_equal(nrow(per), 50); expect_true(all(per$n_pres >= 20))
  sp <- reptile_split_species(per, n_finetune = 30)
  expect_length(intersect(sp$finetune, sp$holdout), 0)
  expect_setequal(c(sp$finetune, sp$holdout), per$species)
  expect_identical(sp$holdout, per$species[per$species %in% sp$holdout])
})

test_that("effort points carry GBIF's column names", {
  skip_if_not_installed("arrow")
  p <- toy_rep()
  f <- write_reptile_effort_points(p$occurrences, file.path(tempdir(), "effort.parquet"))
  e <- sim_effort_points(f)
  expect_equal(length(e$lon), nrow(arrow::read_parquet(p$occurrences)))
})
