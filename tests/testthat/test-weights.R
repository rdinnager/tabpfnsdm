test_that("the weights registry lists the all-datasets model, marked unavailable while the repo is a placeholder", {
  w <- finetuned_weights()
  expect_true("all_datasets" %in% w$name)
  expect_false(w$available[w$name == "all_datasets"])
  expect_identical(w$base_checkpoint[w$name == "all_datasets"], "v3_default")
  expect_match(w$hf_filename[w$name == "all_datasets"], "v3")   # tabpfn reads the version from the name
})

test_that("download_finetuned_weights uses a local path, then the environment variable, else stops", {
  f <- withr::local_tempfile(fileext = ".ckpt")
  writeLines("x", f)
  expect_identical(download_finetuned_weights(path = f), normalizePath(f, winslash = "/"))
  expect_error(download_finetuned_weights(path = file.path(tempdir(), "none.ckpt")), "No weights file")
  withr::local_options(tabpfnsdm.weights_dir = withr::local_tempdir())
  withr::local_envvar(TABPFNSDM_WEIGHTS_ALL_DATASETS = f)
  expect_identical(download_finetuned_weights(), normalizePath(f, winslash = "/"))
  withr::local_envvar(TABPFNSDM_WEIGHTS_ALL_DATASETS = "")
  expect_error(download_finetuned_weights(), "placeholder")
  expect_error(download_finetuned_weights("nope"), "Unknown finetuned weights")
})

test_that("a URL download goes to a temporary file and is renamed only when complete", {
  src <- withr::local_tempfile(fileext = ".ckpt")
  writeLines("weights", src)
  withr::local_options(tabpfnsdm.weights_dir = withr::local_tempdir())
  withr::local_envvar(TABPFNSDM_WEIGHTS_ALL_DATASETS = "")
  got <- download_finetuned_weights(url = paste0("file:///", normalizePath(src, winslash = "/")))
  expect_true(file.exists(got))
  expect_false(file.exists(paste0(got, ".part")))
  expect_identical(readLines(got), "weights")
  expect_true(finetuned_weights()$cached[finetuned_weights()$name == "all_datasets"])
})

test_that("a Hugging Face download is copied into the cache under the registry's file name", {
  src <- withr::local_tempfile(fileext = ".ckpt")
  writeLines("hf weights", src)
  withr::local_options(tabpfnsdm.weights_dir = withr::local_tempdir())
  withr::local_envvar(TABPFNSDM_WEIGHTS_ALL_DATASETS = "")
  seen <- NULL
  local_mocked_bindings(.hf_download = function(repo, filename, token) { seen <<- c(repo, filename); src })
  got <- download_finetuned_weights(repo = "someone/TabPFN-3-SDM-all-datasets")
  expect_identical(seen, c("someone/TabPFN-3-SDM-all-datasets", "tabpfn-v3-classifier-sdm-all-datasets.ckpt"))
  expect_identical(basename(got), "tabpfn-v3-classifier-sdm-all-datasets.ckpt")
  expect_identical(readLines(got), "hf weights")
})
