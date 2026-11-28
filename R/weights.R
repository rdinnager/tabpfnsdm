## Released finetuned weights: where they live, how to fetch them, and how to hand them to
## tabpfn itself (or to another package, such as ENMTools) as an ordinary TabPFN checkpoint.

## 🔴 PLACEHOLDER. The release location of the finetuned weights is not decided yet (Hugging Face
## or Zenodo, pending a check of the TabPFN-3 weight licence). Until it is, `url` below is a
## placeholder and download_finetuned_weights() stops with a message; pass `path =` (or set
## TABPFNSDM_WEIGHTS_ALL_DATASETS) to use a local copy instead. Fill `url` and `sha256` at release.
.finetuned_registry <- list(
  all_datasets = list(
    description = "TabPFN-3 finetuned on the finetuning species of all 17 datasets of the paper",
    url = "https://RELEASE-LOCATION-TBD.example/tabpfnsdm/all_datasets.pt",
    sha256 = NA_character_,
    filename = "tabpfnsdm_all_datasets.pt",
    base_checkpoint = "v3_default",
    env = "TABPFNSDM_WEIGHTS_ALL_DATASETS"
  )
)

.is_placeholder_url <- function(url) grepl("RELEASE-LOCATION-TBD", url, fixed = TRUE)

#' Finetuned TabPFN weights released with the paper
#'
#' Lists the finetuned weights this package knows by name, with where each is downloaded from
#' and whether a copy is already in the local cache.
#'
#' The release location is not final: while the URL is a placeholder, `available` is `FALSE`
#' and [download_finetuned_weights()] needs a local file (`path =`).
#'
#' @return A data frame with one row per named set of weights.
#' @export
#' @examples
#' finetuned_weights()
finetuned_weights <- function() {
  cache <- finetuned_weights_dir(create = FALSE)
  data.frame(
    name = names(.finetuned_registry),
    description = vapply(.finetuned_registry, `[[`, "", "description"),
    base_checkpoint = vapply(.finetuned_registry, `[[`, "", "base_checkpoint"),
    url = vapply(.finetuned_registry, `[[`, "", "url"),
    available = !vapply(.finetuned_registry, function(x) .is_placeholder_url(x$url), TRUE),
    cached = vapply(.finetuned_registry, function(x) file.exists(file.path(cache, x$filename)), TRUE),
    row.names = NULL, stringsAsFactors = FALSE
  )
}

#' Where downloaded finetuned weights are kept
#'
#' The option `tabpfnsdm.weights_dir`, else the environment variable `TABPFNSDM_WEIGHTS_DIR`,
#' else the user cache directory of this package ([tools::R_user_dir()]).
#'
#' @param create Create the folder if it does not exist.
#' @return A folder path.
#' @export
finetuned_weights_dir <- function(create = TRUE) {
  d <- getOption("tabpfnsdm.weights_dir", Sys.getenv("TABPFNSDM_WEIGHTS_DIR"))
  if (!nzchar(d)) d <- tools::R_user_dir("tabpfnsdm", "cache")
  if (create && !dir.exists(d)) dir.create(d, recursive = TRUE)
  d
}

#' Get the paper's finetuned TabPFN weights
#'
#' Returns the path of a local copy of a named set of finetuned weights, downloading it on first
#' use. The result goes straight to [fit_tabpfn_sdm()] (`weights =`); for tabpfn's own
#' `TabPFNClassifier(model_path = )`, or for ENMTools' `enmtools.tabpfn(model_path = )`, convert it
#' first with [native_weights()].
#'
#' The weights are looked for, in order, at: `path`, if given; the environment variable named in
#' the registry (for `"all_datasets"`, `TABPFNSDM_WEIGHTS_ALL_DATASETS`); the cache
#' ([finetuned_weights_dir()]); and finally the release URL, from which they are downloaded into
#' the cache (temporary file, checked, then renamed, so an interrupted download leaves nothing).
#'
#' 🔴 The release URL is a placeholder until the release location is decided; until then a
#' download stops with a message, and `path` (or the environment variable) is the way in.
#'
#' The finetuned weights are a derivative of the TabPFN-3 weights and carry the Prior Labs licence
#' (non-commercial). Using them also needs the base TabPFN-3 checkpoint, which is gated: accept its
#' licence and set `TABPFN_TOKEN` (see the package README).
#'
#' @param name A name from [finetuned_weights()]; `"all_datasets"` is the model finetuned on all
#'   17 datasets of the paper.
#' @param path Optional path of a local copy, used as is.
#' @param url Optional URL overriding the registry.
#' @param sha256 Optional expected SHA-256 of the file (checked when the `openssl` package is
#'   installed).
#' @param force Download again even if the cache holds a copy.
#' @return The path of the weights file.
#' @export
#' @examples
#' \dontrun{
#' w <- download_finetuned_weights("all_datasets")      # once the release URL is set
#' w <- download_finetuned_weights(path = "all_datasets.pt")  # a local copy
#' fit <- fit_tabpfn_sdm(train, weights = w)
#' }
download_finetuned_weights <- function(name = "all_datasets", path = NULL, url = NULL,
                                       sha256 = NULL, force = FALSE) {
  if (!is.null(path)) {
    if (!file.exists(path)) stop("No weights file at `path`: ", path, call. = FALSE)
    return(normalizePath(path, winslash = "/"))
  }
  if (!name %in% names(.finetuned_registry)) {
    stop("Unknown finetuned weights '", name, "'. Known: ",
         paste(names(.finetuned_registry), collapse = ", "), call. = FALSE)
  }
  info <- .finetuned_registry[[name]]
  envp <- Sys.getenv(info$env)
  if (nzchar(envp)) {
    if (!file.exists(envp)) stop(info$env, " is set but no file is there: ", envp, call. = FALSE)
    return(normalizePath(envp, winslash = "/"))
  }
  dest <- file.path(finetuned_weights_dir(), info$filename)
  if (file.exists(dest) && !force) return(normalizePath(dest, winslash = "/"))
  url <- url %||% info$url
  if (.is_placeholder_url(url)) {
    stop("The release location of the finetuned weights is not set yet (placeholder URL).\n",
         "Use a local copy: download_finetuned_weights(path = \"<file>.pt\"), or set ",
         info$env, ", or give `url =`.", call. = FALSE)
  }
  tmp <- paste0(dest, ".part")
  on.exit(if (file.exists(tmp)) unlink(tmp), add = TRUE)
  utils::download.file(url, tmp, mode = "wb", quiet = FALSE)
  if (!file.exists(tmp) || file.size(tmp) == 0) stop("Download failed: ", url, call. = FALSE)
  sha256 <- sha256 %||% info$sha256
  if (!is.na(sha256) && requireNamespace("openssl", quietly = TRUE)) {
    got <- as.character(openssl::sha256(file(tmp)))
    if (!identical(tolower(got), tolower(sha256))) {
      stop("SHA-256 mismatch for ", url, ": expected ", sha256, ", got ", got, call. = FALSE)
    }
  }
  if (!file.rename(tmp, dest)) stop("Could not move the download to ", dest, call. = FALSE)
  normalizePath(dest, winslash = "/")
}

#' Finetuned weights as an ordinary TabPFN checkpoint
#'
#' Finetuned weights written by this package (and the paper's released weights) hold the
#' network's state only. This builds, once per file, a checkpoint in TabPFN's own format, which
#' `tabpfn`'s `TabPFNClassifier(model_path = )` and other packages that take a TabPFN model path
#' (for example ENMTools' `enmtools.tabpfn(model_path = )`) can load directly.
#'
#' @param weights Path of a finetuned weights file ([download_finetuned_weights()],
#'   [finetune_tabpfn_sdm()]).
#' @param checkpoint The base checkpoint the weights were finetuned from; `NULL` reads it from the
#'   file (the paper's weights: `"v3_default"`).
#' @param dest Optional path to copy the native checkpoint to (it is otherwise written to a
#'   temporary folder that lasts for the R session).
#' @return The path of the TabPFN-format checkpoint.
#' @export
native_weights <- function(weights, checkpoint = NULL, dest = NULL) {
  if (!file.exists(weights)) stop("No weights file at ", weights, call. = FALSE)
  .tabpfn_py()
  ft <- reticulate::import("tabpfnsdm.finetuning")   # a submodule of the package .tabpfn_py() loaded
  out <- ft$native_checkpoint(normalizePath(weights, winslash = "/"), checkpoint)
  if (is.null(dest)) return(out)
  tmp <- paste0(dest, ".part")
  if (!file.copy(out, tmp, overwrite = TRUE) || !file.rename(tmp, dest)) {
    stop("Could not write ", dest, call. = FALSE)
  }
  normalizePath(dest, winslash = "/")
}
