## Reading a corpus into chunk files without holding the whole corpus in memory. The v16 corpora run to tens of GB in
## R (nwca: 33.5 M training rows), and each crew worker would hold one, so a corpus is read in batches of species
## (read_benchmark(species = )), each batch checked against the data contract and written as its chunk files.
## The chunk files are the same as write_species_chunks() writes from a whole-corpus read: same names, same species in
## the same order, same contents (the grid and the survey-site cells are taken once per corpus, so a batch is read
## exactly as the whole corpus would be). The legacy corpora (the revision's .rds files) are read whole, as before:
## an .rds cannot be read in part, and only the parity run reads them.

#' Species batches for reading: consecutive chunks (of `size` species, in chunk order) grouped while their training
#' rows stay under `max_rows`; a chunk larger than `max_rows` is a batch of its own.
species_batches <- function(keys, rows, size, max_rows) {
  ch <- chunk_names(keys, size)
  n <- vapply(ch, \(k) sum(rows[k]), 0)
  b <- integer(length(ch)); cur <- 1L; acc <- 0
  for (i in seq_along(ch)) {
    if (acc > 0 && acc + n[i] > max_rows) { cur <- cur + 1L; acc <- 0 }
    b[i] <- cur; acc <- acc + n[i]
  }
  list(chunks = ch, batch = b)
}

#' Read, check and chunk one corpus. Chunk files are written under a staging name and put in place only when every
#' batch has passed its contract, so a failing corpus leaves its old chunks (if any) untouched and no new ones.
#' Returns list(contract = the check table, files = the chunk files).
build_corpus_chunks <- function(dir, corpus, chunk_dir, size, max_rows = 2e6) {
  dir.create(chunk_dir, recursive = TRUE, showWarnings = FALSE)
  if (tabpfnsdm::benchmark_format(dir, corpus) == "legacy") {
    sp <- tabpfnsdm::read_benchmark(dir, corpus)
    chk <- check_corpus(sp)
    return(list(contract = chk, files = write_species_chunks(sp, chunk_dir, corpus, size)))
  }
  info <- tabpfnsdm::benchmark_species(dir, corpus)
  info <- info[info$scored, ]
  keys <- sort(info$species_key)
  rows <- stats::setNames(info$presences_used + info$background, info$species_key)
  rows[is.na(rows)] <- 0
  B <- species_batches(keys, rows, size, max_rows)
  grid <- tabpfnsdm::benchmark_grid(dir, corpus)
  sites <- tabpfnsdm::benchmark_site_cells(dir, corpus, grid)
  final <- file.path(chunk_dir, sprintf("%s_chunk%04d.rds", corpus, seq_along(B$chunks)))
  staged <- paste0(final, ".stage")
  done <- FALSE
  on.exit(if (!done) unlink(staged), add = TRUE)
  chks <- list()
  for (b in unique(B$batch)) {
    idx <- which(B$batch == b)
    sp <- tabpfnsdm::read_benchmark(dir, corpus, species = unlist(B$chunks[idx]), grid = grid)
    chks[[length(chks) + 1L]] <- check_corpus(sp, site_keys = sites)        # stops the build on a failure
    for (i in idx) {
      saveRDS(sp[B$chunks[[i]]], staged[i])
      if (!file.exists(staged[i]) || file.size(staged[i]) == 0) stop("empty write: ", staged[i])
    }
    rm(sp); gc()
  }
  old <- list.files(chunk_dir, pattern = paste0("^", corpus, "_chunk[0-9]+[.]rds$"), full.names = TRUE)
  unlink(old)
  ok <- file.rename(staged, final)
  if (!all(ok)) stop("could not put chunk files in place: ", paste(final[!ok], collapse = ", "))
  done <- TRUE
  list(contract = do.call(rbind, chks), files = final)
}
