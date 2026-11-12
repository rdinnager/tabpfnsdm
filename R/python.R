## The Python side, set up lazily. Nothing here runs at load time, so `library(tabpfnsdm)`
## works on a machine with no Python at all; Python is found (or installed) on the first
## TabPFN prediction.

.pkgenv <- new.env(parent = emptyenv())

#' Where the package's Python code lives
#'
#' TabPFN is called through the Python package `tabpfnsdm` (the folder `python/tabpfnsdm` of
#' this repository). It is looked for, in order, at:
#'
#' 1. the option `tabpfnsdm.python_path` or the environment variable `TABPFNSDM_PYTHON_PATH`
#'    (a folder that contains the `tabpfnsdm` Python package);
#' 2. `python/` inside the installed R package, when a build ships it there;
#' 3. `python/` in the source tree, when the package is loaded with `pkgload::load_all()`.
#'
#' If none of these exists, a pip-installed `tabpfnsdm` Python module is used.
#'
#' @return A folder path, or `NULL` when the code must come from a pip install.
#' @export
#' @examples
#' tabpfnsdm_python_path()
tabpfnsdm_python_path <- function() {
  has_pkg <- function(p) nzchar(p) && file.exists(file.path(p, "tabpfnsdm", "__init__.py"))
  cand <- c(getOption("tabpfnsdm.python_path", ""), Sys.getenv("TABPFNSDM_PYTHON_PATH"),
            system.file("python", package = "tabpfnsdm"),
            file.path(system.file(package = "tabpfnsdm"), "..", "python"),
            file.path(system.file(package = "tabpfnsdm"), "python"))
  for (p in cand) if (has_pkg(p)) return(normalizePath(p, winslash = "/"))
  NULL
}

#' Import the Python module, setting Python up on first use
#'
#' If reticulate has not been pointed at a Python (no `RETICULATE_PYTHON`, no active
#' environment) and `getOption("tabpfnsdm.install_python", TRUE)` is `TRUE`, this declares
#' `tabpfn` as a requirement with `reticulate::py_require()`, which builds an isolated
#' environment on first use (it downloads PyTorch, so it takes a few minutes once).
#' @noRd
.tabpfn_py <- function() {
  if (!is.null(.pkgenv$py)) return(.pkgenv$py)
  if (!reticulate::py_available(initialize = FALSE) &&
      !nzchar(Sys.getenv("RETICULATE_PYTHON")) &&
      isTRUE(getOption("tabpfnsdm.install_python", TRUE)) &&
      exists("py_require", envir = asNamespace("reticulate"))) {
    message("tabpfnsdm: setting up Python with 'tabpfn' on first use (reticulate::py_require). ",
            "This downloads PyTorch once. To use your own environment instead, set ",
            "RETICULATE_PYTHON before calling TabPFN.")
    reticulate::py_require(c("tabpfn>=8.3,<9", "numpy"))
  }
  if (!reticulate::py_module_available("tabpfn")) {
    stop("The Python package 'tabpfn' is not available in the Python reticulate is using (",
         tryCatch(reticulate::py_config()$python, error = function(e) "none"), ").\n",
         "Install it there (pip install 'tabpfn>=8.3,<9') or set RETICULATE_PYTHON to an ",
         "environment that has it.", call. = FALSE)
  }
  path <- tabpfnsdm_python_path()
  py <- if (!is.null(path)) {
    reticulate::import_from_path("tabpfnsdm", path = path)
  } else if (reticulate::py_module_available("tabpfnsdm")) {
    reticulate::import("tabpfnsdm")
  } else {
    stop("Could not find the tabpfnsdm Python code. Set options(tabpfnsdm.python_path = ",
         "\"<repo>/python\") or pip install the repository's python/ folder.", call. = FALSE)
  }
  .pkgenv$py <- py
  py
}

#' The TabPFN checkpoints this package knows by name
#'
#' The default TabPFN-3 classifier is `"v3_default"`, the checkpoint used for every "default
#' TabPFN" result in the revision. The two TabPFN-2.5 names reproduce the submitted version.
#' A name resolves to a file in the TabPFN weight cache, downloaded on first use (the weights
#' are gated: accept the licence on Hugging Face and set `TABPFN_TOKEN`).
#'
#' `"auto"` is not accepted anywhere in this package: under tabpfn 8.x it silently means
#' whatever the library's current default is, which changed from TabPFN-2.5 to TabPFN-3
#' between releases.
#'
#' @return A named character vector, checkpoint name to file name.
#' @export
#' @examples
#' tabpfn_checkpoints()
tabpfn_checkpoints <- function() {
  c(v3_default = "tabpfn-v3-classifier-v3_default.ckpt",
    v3_binary = "tabpfn-v3-classifier-v3_20260417_binary.ckpt",
    v3_ood = "tabpfn-v3-classifier-v3_20260506_ood.ckpt",
    v25_default = "tabpfn-v2.5-classifier-v2.5_default.ckpt",
    v25_real = "tabpfn-v2.5-classifier-v2.5_real.ckpt")
}

#' Check a checkpoint argument without touching Python
#' @noRd
.check_checkpoint <- function(checkpoint) {
  if (!is.character(checkpoint) || length(checkpoint) != 1L || is.na(checkpoint) || !nzchar(checkpoint)) {
    stop("`checkpoint` must be one checkpoint name or file path.", call. = FALSE)
  }
  if (identical(tolower(checkpoint), "auto")) {
    stop("checkpoint = \"auto\" is not allowed: it resolves to whichever model the installed ",
         "tabpfn release treats as default. Name one, e.g. \"v3_default\".", call. = FALSE)
  }
  if (!checkpoint %in% names(tabpfn_checkpoints()) && !grepl("[.](ckpt|pt|safetensors)$", checkpoint)) {
    stop("Unknown checkpoint \"", checkpoint, "\". Use one of ",
         paste(names(tabpfn_checkpoints()), collapse = ", "), " or a path to a .ckpt file.",
         call. = FALSE)
  }
  checkpoint
}
