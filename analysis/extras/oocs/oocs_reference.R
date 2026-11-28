## Out-of-corpus species check, reference: the same label-free effort slope on the paper's set-aside species, where the
## survey labels are known, so the label-free change can be set beside the truth-controlled one.
## Reads the pooled paper run's `sites` and `effort` targets. Writes <out_csv>: one row per corpus x species x model
## with b_free (logit p ~ log1p(effort)), sd_logit, b_effort and b_truth (logit p ~ y + log1p(effort)).
## 2026-11-25, tabpfn-rev-orch.   Rscript oocs_reference.R <store> <out_csv>
suppressPackageStartupMessages({ library(targets); library(data.table) })
a <- commandArgs(TRUE)
s <- as.data.table(tar_read(sites, store = a[1])); e <- as.data.table(tar_read(effort, store = a[1]))
cat("sites:", paste(names(s), collapse = ","), nrow(s), "\neffort:", paste(names(e), collapse = ","), nrow(e), "\n")
d <- merge(s[model %in% c("default", "per_dataset", "loo", "all_datasets")], e, by = c("corpus", "species", "site"))
d <- d[is.finite(p) & is.finite(effort) & !is.na(y)]
d[, `:=`(lp = qlogis(pmin(pmax(p, 1e-4), 1 - 1e-4)), le = log1p(effort))]
r <- d[, {
  ok <- sd(le) > 0
  free <- if (ok) coef(lm(lp ~ le))[["le"]] else NA_real_
  full <- if (ok && length(unique(y)) == 2) coef(lm(lp ~ y + le)) else c(y = NA_real_, le = NA_real_)
  .(n = .N, b_free = free, sd_logit = sd(lp), b_effort = unname(full["le"]), b_truth = unname(full["y"]))
}, by = .(corpus, species, model)]
tmp <- paste0(a[2], ".tmp"); fwrite(r, tmp); file.rename(tmp, a[2])
print(r[, .(n_species = .N, med_free_sd = median(b_free / sd_logit, na.rm = TRUE),
            med_effort_sd = median(b_effort / sd_logit, na.rm = TRUE)), by = model])
