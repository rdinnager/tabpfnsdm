test_that("the random split reproduces the paper's 15% rule", {
  sp <- paste0("sp", sprintf("%02d", 1:40))
  s <- species_split(sp)
  expect_identical(s$species, sp)
  set.seed(32639)
  vi <- sample.int(40, max(2, round(0.15 * 40)))
  expect_identical(which(s$role == "validation"), sort(vi))
  expect_equal(sum(s$role == "validation"), 6)
  expect_setequal(unique(s$role), c("finetune", "validation"))
})

test_that("the random split ignores the caller's RNG state and kind", {
  sp <- paste0("sp", 1:25)
  a <- species_split(sp)
  old <- RNGkind()
  on.exit(RNGkind(old[1], old[2], old[3]))
  RNGkind("Wichmann-Hill")
  set.seed(1)
  b <- species_split(sp)
  expect_identical(a, b)
  expect_identical(RNGkind()[1], "Wichmann-Hill")
})

test_that("small datasets set aside at least two species", {
  expect_equal(sum(species_split(paste0("s", 1:5))$role == "validation"), 2)
  expect_error(species_split(c("a", "b")), "Too few")
  expect_error(species_split(c("a", "a", "b")), "duplicated")
})

test_that("the stratified split has exact group sizes and splits every stratum proportionally", {
  n <- 226
  set.seed(4)
  region <- rep(c("AWT", "CAN", "NSW", "NZ", "SA", "SWI"), length.out = n)
  np <- rpois(n, 40) + 1
  s <- species_split(sprintf("sp%03d", 1:n), "stratified", n_pres = np, region = region)
  expect_equal(as.vector(table(factor(s$role, c("finetune", "validation", "test")))), c(142, 17, 67))
  # every stratum within one species of its proportional share of finetuning species
  for (st in unique(s$stratum)) {
    k <- s$stratum == st
    expect_lte(abs(sum(s$role[k] == "finetune") - 0.625 * sum(k)), 1)
  }
  # terciles are within region and ordered by presence count
  for (r in unique(region)) {
    k <- s$region == r
    expect_true(all(tapply(s$n_pres[k], s$tercile[k], max)[-3] <= tapply(s$n_pres[k], s$tercile[k], min)[-1]))
  }
  expect_identical(s, species_split(sprintf("sp%03d", 1:n), "stratified", n_pres = np, region = region))
  expect_error(species_split(letters, "stratified"), "needs")
})
