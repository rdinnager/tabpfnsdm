## A minimal reader for NumPy .npy files (SAGE ships its split and subsample indices as .npy).
## Format: 6-byte magic, 2 version bytes, a header length, an ASCII dict header, then raw little-endian data.
## int64 arrays are read as pairs of 32-bit words and only the low word is kept; a non-zero high word means
## that shortcut is invalid and stops with an error rather than returning wrong indices.

#' Read a NumPy .npy array
#'
#' Reads one-dimensional or multi-dimensional `.npy` files of little-endian integers or floats
#' (no pickled objects). Used for SAGE's `test_indices.npy`, `val_indices.npy` and its
#' `subsample_indices/*.npy`.
#'
#' @param path Path to the `.npy` file.
#' @return A vector (C-order flattened for multi-dimensional arrays) with attribute `npy_shape`.
#' @export
#' @examples
#' f <- tempfile(fileext = ".npy")
#' write_npy_int(c(3L, 1L, 2L), f)
#' read_npy(f)
read_npy <- function(path) {
  con <- file(path, "rb"); on.exit(close(con))
  magic <- readBin(con, "raw", 6)
  if (!identical(magic, as.raw(c(0x93, 0x4e, 0x55, 0x4d, 0x50, 0x59)))) stop("not a .npy file: ", path)
  ver <- readBin(con, "integer", 2, size = 1, signed = FALSE)
  hlen <- if (ver[1] == 1) readBin(con, "integer", 1, size = 2, endian = "little", signed = FALSE) else
    readBin(con, "integer", 1, size = 4, endian = "little")
  hdr <- rawToChar(readBin(con, "raw", hlen))
  descr <- sub(".*'descr': *'([^']*)'.*", "\\1", hdr)
  if (grepl("'fortran_order': *True", hdr)) stop("Fortran-ordered .npy files are not supported")
  shp <- sub(".*'shape': *\\(([^)]*)\\).*", "\\1", hdr)
  dims <- as.numeric(Filter(nzchar, trimws(strsplit(shp, ",", fixed = TRUE)[[1]])))
  n <- if (length(dims)) prod(dims) else 1
  if (substr(descr, 1, 1) == ">") stop("big-endian .npy files are not supported")
  kind <- substr(descr, 2, 2); sz <- as.integer(substring(descr, 3))
  v <- if (kind %in% c("i", "u") && sz == 8) {
    w <- readBin(con, "integer", n = n * 2, size = 4, endian = "little")
    lo <- w[c(TRUE, FALSE)]; hi <- w[c(FALSE, TRUE)]
    if (any(hi != 0L)) stop("int64 values beyond 32 bits in ", path)
    lo
  } else if (kind %in% c("i", "u")) {
    readBin(con, "integer", n = n, size = sz, endian = "little", signed = kind == "i" || sz >= 4)
  } else if (kind == "f") {
    readBin(con, "double", n = n, size = sz, endian = "little")
  } else stop("unsupported .npy dtype ", descr)
  attr(v, "npy_shape") <- dims
  v
}

#' Write an integer vector as a .npy file (int64), for test fixtures
#' @param x Integer vector.
#' @param path Output path.
#' @return `path`, invisibly.
#' @export
write_npy_int <- function(x, path) {
  hdr <- sprintf("{'descr': '<i8', 'fortran_order': False, 'shape': (%d,), }", length(x))
  pad <- 64 - ((10 + nchar(hdr) + 1) %% 64)
  hdr <- paste0(hdr, strrep(" ", pad %% 64), "\n")
  con <- file(path, "wb"); on.exit(close(con))
  writeBin(as.raw(c(0x93, 0x4e, 0x55, 0x4d, 0x50, 0x59, 1, 0)), con)
  writeBin(nchar(hdr), con, size = 2, endian = "little")
  writeBin(charToRaw(hdr), con)
  x <- as.integer(x)
  writeBin(as.vector(rbind(x, ifelse(x < 0L, -1L, 0L))), con, size = 4, endian = "little")
  invisible(path)
}
