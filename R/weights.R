## Released finetuned weights: where they live, how to fetch them, and how to hand them to
## tabpfn itself (or to another package, such as ENMTools) as an ordinary TabPFN checkpoint.

## 🔴 PLACEHOLDER. The all-datasets finetune will be released as a GATED Hugging Face model repo under
## the TabPFN-3 licence (non-commercial; decided 2026-11-28). The repo does not exist yet: `hf_repo`
## below is a placeholder and download_finetuned_weights() stops with a message until it is filled;
## pass `path =` (or set TABPFNSDM_WEIGHTS_ALL_DATASETS) to use a local copy meanwhile. At release fill
## `hf_repo` (and `sha256`). The released file is a TabPFN-format checkpoint whose name contains "v3":
## tabpfn 8.x reads the model version from the file name.
.finetuned_registry <- list(
  all_datasets = list(
    description = "TabPFN-3 finetuned on the finetuning species of all 17 datasets of the paper",
    hf_repo = "HF-OWNER-TBD/TabPFN-3-SDM-all-datasets",
    hf_filename = "tabpfn-v3-classifier-sdm-all-datasets.ckpt",
    sha256 = NA_character_,
    base_checkpoint = "v3_default",
    env = "TABPFNSDM_WEIGHTS_ALL_DATASETS"
  )
)

.is_placeholder_repo <- function(repo) grepl("TBD", repo, fixed = TRUE)

#' Finetuned TabPFN weights released with the paper
#'
#' Lists the finetuned weights this package knows by name: the Hugging Face repo and file each is
#' downloaded from, and whether a copy is already in this package's cache.
#'
#' The weights are a modified (finetuned) TabPFN-3 model and carry the TabPFN-3 licence: use for
#' non-commercial purposes only, and outputs too. The Hugging Face repo is gated: accept its licence
#' on the model page, then give a Hugging Face token (`HF_TOKEN`). While the repo name is a
#' placeholder, `available` is `FALSE` and [download_finetuned_weights()] needs a local file.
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
    hf_repo = vapply(.finetuned_registry, `[[`, "", "hf_repo"),
    hf_filename = vapply(.finetuned_registry, `[[`, "", "hf_filename"),
    available = !vapply(.finetuned_registry, function(x) .is_placeholder_repo(x$hf_repo), TRUE),
    cached = vapply(.finetuned_registry, function(x) file.exists(file.path(cache, x$hf_filename)), TRUE),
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
#' use from its gated Hugging Face repo. The file is a TabPFN-format checkpoint: it goes to
#' [fit_tabpfn_sdm()] as `weights =` (or as `checkpoint =`), straight to tabpfn's
#' `TabPFNClassifier(model_path = )`, and to ENMTools' `enmtools.tabpfn(model_path = )`.
#'
#' The weights are looked for, in order, at: `path`, if given; the environment variable named in
#' the registry (for `"all_datasets"`, `TABPFNSDM_WEIGHTS_ALL_DATASETS`); this package's cache
#' ([finetuned_weights_dir()]); and finally the Hugging Face repo (`hf_repo`, `hf_filename`), with
#' `huggingface_hub` in the Python that tabpfn uses, or `url` if one is given. A download goes to a
#' temporary file that is renamed only when complete.
#'
#' 🔴 Until the Hugging Face repo exists its name in the registry is a placeholder, and a download
#' stops with a message; `path` (or the environment variable) is the way in meanwhile.
#'
#' **Licence.** The weights are a modified (finetuned) TabPFN-3 model, released under the TabPFN-3
#' licence: non-commercial use only, and the same holds for the predictions made with them. They are
#' not an official Prior Labs model. Built with PriorLabs-TabPFN. Accept the licence on the
#' Hugging Face model page, then set `HF_TOKEN` (or pass `token`). Using them also needs the base
#' TabPFN-3 checkpoint, which is gated in the same way (`TABPFN_TOKEN`; see the README).
#'
#' @param name A name from [finetuned_weights()]; `"all_datasets"` is the model finetuned on all
#'   17 datasets of the paper.
#' @param path Optional path of a local copy, used as is.
#' @param repo,filename Optional Hugging Face repo id and file name overriding the registry.
#' @param url Optional plain download URL, used instead of Hugging Face.
#' @param token Hugging Face token; default the environment variable `HF_TOKEN`.
#' @param sha256 Optional expected SHA-256 of the file (checked when the `openssl` package is
#'   installed).
#' @param force Download again even if the cache holds a copy.
#' @return The path of the weights file.
#' @export
#' @examples
#' \dontrun{
#' w <- download_finetuned_weights("all_datasets")              # once the Hugging Face repo exists
#' w <- download_finetuned_weights(path = "tabpfn-v3-classifier-sdm-all-datasets.ckpt")  # local copy
#' fit <- fit_tabpfn_sdm(train, weights = w)
#' }
download_finetuned_weights <- function(name = "all_datasets", path = NULL, repo = NULL, filename = NULL,
                                       url = NULL, token = Sys.getenv("HF_TOKEN"), sha256 = NULL,
                                       force = FALSE) {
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
  repo <- repo %||% info$hf_repo
  filename <- filename %||% info$hf_filename
  dest <- file.path(finetuned_weights_dir(), filename)
  if (file.exists(dest) && !force) return(normalizePath(dest, winslash = "/"))
  tmp <- paste0(dest, ".part")
  on.exit(if (file.exists(tmp)) unlink(tmp), add = TRUE)
  if (!is.null(url)) {
    utils::download.file(url, tmp, mode = "wb", quiet = FALSE)
  } else {
    if (.is_placeholder_repo(repo)) {
      stop("The finetuned weights are not on Hugging Face yet (placeholder repo '", repo, "').\n",
           "Use a local copy: download_finetuned_weights(path = \"<file>.ckpt\"), or set ",
           info$env, ", or give `repo =` / `url =`.", call. = FALSE)
    }
    got <- .hf_download(repo, filename, token)
    if (!file.copy(got, tmp, overwrite = TRUE)) stop("Could not copy the download from ", got, call. = FALSE)
  }
  if (!file.exists(tmp) || file.size(tmp) == 0) stop("Download failed: ", url %||% paste(repo, filename), call. = FALSE)
  sha256 <- sha256 %||% info$sha256
  if (!is.na(sha256) && requireNamespace("openssl", quietly = TRUE)) {
    sum <- as.character(openssl::sha256(file(tmp)))
    if (!identical(tolower(sum), tolower(sha256))) {
      stop("SHA-256 mismatch for ", filename, ": expected ", sha256, ", got ", sum, call. = FALSE)
    }
  }
  if (!file.rename(tmp, dest)) stop("Could not move the download to ", dest, call. = FALSE)
  normalizePath(dest, winslash = "/")
}

## One file of a (gated) Hugging Face model repo, through huggingface_hub in the Python tabpfn uses
## (tabpfn depends on it). Returns the path in Hugging Face's own cache. Mocked in the tests.
.hf_download <- function(repo, filename, token) {
  .tabpfn_py()
  hub <- reticulate::import("huggingface_hub")
  tryCatch(hub$hf_hub_download(repo_id = repo, filename = filename,
                               token = if (nzchar(token %||% "")) token else NULL),
           error = function(e) stop("Hugging Face download of ", repo, "/", filename, " failed: ",
                                    conditionMessage(e), "\nThe repo is gated: accept its licence on ",
                                    "https://huggingface.co/", repo, " and set HF_TOKEN.", call. = FALSE))
}

#' Finetuned weights as an ordinary TabPFN checkpoint
#'
#' Finetuned weights written by [finetune_tabpfn_sdm()] hold the network's state only. This builds,
#' once per file, a checkpoint in TabPFN's own format, which `tabpfn`'s
#' `TabPFNClassifier(model_path = )` and other packages that take a TabPFN model path (for example
#' ENMTools' `enmtools.tabpfn(model_path = )`) can load directly. A file that is already in that
#' format (such as the released weights) is returned as it is, or copied to a name that carries the
#' TabPFN version: tabpfn 8.x reads the model version from the file name (a name without one is
#' treated as TabPFN-2; checked 2026-11-28 to leave predictions unchanged, but the name is kept
#' right).
#'
#' @param weights Path of a finetuned weights file ([download_finetuned_weights()],
#'   [finetune_tabpfn_sdm()]).
#' @param checkpoint The base checkpoint the weights were finetuned from; `NULL` reads it from the
#'   file (the paper's weights: `"v3_default"`).
#' @param dest Optional path to copy the native checkpoint to (it is otherwise written to a
#'   temporary folder that lasts for the R session). Its file name should contain `v3`.
#' @return The path of the TabPFN-format checkpoint.
#' @export
native_weights <- function(weights, checkpoint = NULL, dest = NULL) {
  if (!file.exists(weights)) stop("No weights file at ", weights, call. = FALSE)
  if (!is.null(dest) && !grepl("v3|v2[.][56]", basename(dest))) {
    warning("`dest` has no TabPFN version in its name; tabpfn will treat it as TabPFN-2. ",
            "Use a name such as tabpfn-v3-classifier-<name>.ckpt.", call. = FALSE)
  }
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
