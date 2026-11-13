## Tables and the numbers file for the paper.

#' Table 1: one joint model per regime x metric (compare_models), reference default TabPFN when present.
#' Only the survey tests (as-is and block CV); the presence-background hold-outs are a separate analysis.
table1_joint <- function(scores, nsim = 1000L, ncpus = 1L, metrics = c("roc_auc", "pr_auc"),
                         regimes = c("survey", "block")) {
  sc <- scores[scores$metric %in% metrics & is.finite(scores$value) & scores$regime %in% regimes, ]
  out <- list()
  for (rg in unique(sc$regime)) for (mt in metrics) {
    g <- sc[sc$regime == rg & sc$metric == mt, c("corpus", "species", "model", "value")]
    if (length(unique(g$model)) < 2) next
    ref <- if ("default" %in% g$model) "default" else sort(unique(g$model))[1]
    r <- tabpfnsdm::compare_models(g, reference = ref, optional = "maxnet", nsim = nsim, ncpus = ncpus)
    r <- as.data.frame(unclass(r))
    r$regime <- rg; r$metric <- mt; r$reference <- ref
    out[[length(out) + 1L]] <- r
  }
  do.call(rbind, out)
}

#' Every number the text quotes, one row each: id, value, what it is, where it comes from.
numbers_table1 <- function(t1) {
  t1 <- t1[t1$term == "level" & !is.na(t1$model), ]
  rows <- list()
  for (i in seq_len(nrow(t1))) {
    r <- t1[i, ]
    base <- sprintf("table1.%s.%s.%s", r$regime, r$metric, r$model)
    rows[[length(rows) + 1L]] <- data.frame(
      id = paste0(base, c(".mean", ".mean_lo", ".mean_hi", ".diff", ".diff_lo", ".diff_hi", ".diff_p",
                          ".n_species", ".n_corpora", ".corpora_above_reference")),
      value = c(r$mean, r$mean_lo, r$mean_hi, r$diff, r$diff_lo, r$diff_hi, r$diff_p,
                r$n_species, r$n_corpora, r$corpora_above_reference),
      description = sprintf("%s, %s test, %s; difference from %s", r$model, r$regime, r$metric, r$reference),
      source = "table1")
  }
  do.call(rbind, rows)
}

write_numbers <- function(parts, path) {
  x <- do.call(rbind, Filter(Negate(is.null), parts))
  if (anyDuplicated(x$id)) stop("duplicate number ids: ", paste(unique(x$id[duplicated(x$id)]), collapse = ", "))
  write_csv_atomic(x, path)
}
