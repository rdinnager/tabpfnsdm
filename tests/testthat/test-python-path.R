test_that("the Python code ships with the package and is found", {
  ## Installed from a tarball, ./configure has copied python/tabpfnsdm into inst/python;
  ## under pkgload::load_all() the source tree's python/ is used.
  path <- tabpfnsdm_python_path()
  expect_false(is.null(path))
  expect_true(all(file.exists(file.path(path, "tabpfnsdm", c("__init__.py", "ensemble.py", "variants.py")))))
})

test_that("an explicit option wins", {
  withr::local_options(tabpfnsdm.python_path = tabpfnsdm_python_path())
  expect_identical(tabpfnsdm_python_path(), normalizePath(getOption("tabpfnsdm.python_path"), winslash = "/"))
})
