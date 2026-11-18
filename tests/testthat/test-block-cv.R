sp <- simulate_sdm_corpus()$species$sp2

haversine_km <- function(lon1, lat1, lon2, lat2) {
  r <- pi / 180
  a <- sin((lat2 - lat1) * r / 2)^2 + cos(lat1 * r) * cos(lat2 * r) * sin((lon2 - lon1) * r / 2)^2
  2 * 6371 * asin(sqrt(a))
}

test_that("no training row lies in its fold's blocks or within 10 km of its sites", {
  cv <- block_cv_folds(sp$train_xy, sp$test_xy)
  expect_s3_class(cv, "sdm_block_cv")
  expect_gt(length(cv$folds), 1)
  for (f in cv$folds) {
    blocks <- unique(cv$test_block[f$test])
    expect_false(any(cv$train_block[f$train] %in% blocks))
    d <- outer(seq_along(f$train), seq_along(f$test), \(i, j)
               haversine_km(sp$train_xy$lon[f$train[i]], sp$train_xy$lat[f$train[i]],
                            sp$test_xy$lon[f$test[j]], sp$test_xy$lat[f$test[j]]))
    expect_gt(min(d), 10 - 1e-6)
    ## and nothing that qualified was left out
    out <- setdiff(seq_len(nrow(sp$train_xy)), f$train)
    dd <- vapply(out, \(i) min(haversine_km(sp$train_xy$lon[i], sp$train_xy$lat[i],
                                            sp$test_xy$lon[f$test], sp$test_xy$lat[f$test])), 1)
    expect_true(all(cv$train_block[out] %in% blocks | dd <= 10 + 1e-6))
  }
  ## every site is in exactly one fold
  expect_setequal(unlist(lapply(cv$folds, `[[`, "test")), seq_len(nrow(sp$test_xy)))
})

test_that("blocks are assigned to folds exactly as survey_block_cv() did", {
  lat0 <- median(c(sp$train_xy$lat, sp$test_xy$lat))
  sb <- paste(floor(sp$test_xy$lon * 111.32 * cos(lat0 * pi / 180) / 50), floor(sp$test_xy$lat * 110.57 / 50))
  ref <- withr::with_preserve_seed({
    set.seed(32639)
    ub <- unique(sb)
    fold_of <- setNames(sample(rep_len(1:5, length(ub))), ub)
    unname(fold_of[sb])
  })
  expect_identical(block_cv_folds(sp$train_xy, sp$test_xy)$test_fold, ref)
})

test_that("the scored fold is chosen in the order seeded on the species name", {
  cv <- block_cv_folds(sp$train_xy, sp$test_xy, sp$train$occ, sp$test$occ, species = "Genus species")
  expect_false(is.null(cv$chosen))
  expect_length(unique(sp$train$occ[cv$chosen$train]), 2)
  expect_length(unique(sp$test$occ[cv$chosen$test]), 2)
  ## reference: survey_block_fold()'s loop
  key <- "Genus species"
  u <- utf8ToInt(enc2utf8(key))
  s <- 32639L + as.integer(sum(as.numeric(u) * seq_along(u)) %% 1000003)
  ord <- withr::with_preserve_seed({ set.seed(s); sample.int(length(cv$folds)) })
  ok <- vapply(cv$folds, \(f) length(unique(sp$train$occ[f$train])) == 2 &&
                 length(unique(sp$test$occ[f$test])) == 2, logical(1))
  expect_identical(cv$chosen$fold, cv$folds[[ord[ok[ord]][1]]]$fold)
  ## same name, same fold; whichever list the species sits in
  cv2 <- block_cv_folds(sp$train_xy, sp$test_xy, sp$train$occ, sp$test$occ, species = "Genus species")
  expect_identical(cv2$chosen, cv$chosen)
  expect_null(block_cv_folds(sp$train_xy, sp$test_xy)$chosen)
})

test_that("the brute-force distance search matches nabor", {
  skip_if_not_installed("nabor")
  p1 <- tabpfnsdm:::.xyz_km(sp$test_xy$lon[1:30], sp$test_xy$lat[1:30])
  p2 <- tabpfnsdm:::.xyz_km(sp$train_xy$lon, sp$train_xy$lat)
  a <- tabpfnsdm:::.nearest_dist(p1, p2, use_nabor = TRUE)
  b <- tabpfnsdm:::.nearest_dist(p1, p2, use_nabor = FALSE)
  expect_equal(a, b, tolerance = 1e-8)
})

test_that("coordinates are taken by column name, never by position", {
  xy <- data.frame(site = 101:103, lat = c(45, 46, 47), lon = c(10, 11, 12))   # site id first, lat before lon
  ll <- .lonlat(xy)
  expect_equal(ll$lon, c(10, 11, 12))
  expect_equal(ll$lat, c(45, 46, 47))
  expect_error(.lonlat(data.frame(a = 1, b = 2)), "named `lon` and `lat`")
})
