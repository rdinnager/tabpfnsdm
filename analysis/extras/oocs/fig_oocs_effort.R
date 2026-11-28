## Out-of-corpus species check: how much finetuning changes the pull of predictions toward recording effort, for
## presence-only species that no model saw, at each survey dataset's sites. Reads the oocs_analysis.R outputs
## (manuscript/revision/oocs_2026-11-25/). Writes manuscript/figures/figS_oocs_effort.{png,pdf}.
## Rows: each survey dataset, then all species pooled, then the paper's set-aside species (where survey labels exist)
## as the reference. Panels: target-group effort, reptile-record effort. Points: species-pooled mean change in the
## standardised effort slope, finetuned minus default; bars: 95% species-bootstrap intervals.
## 2026-11-25, tabpfn-rev-orch.
suppressPackageStartupMessages({ library(data.table); library(ggplot2) })
a <- commandArgs(TRUE)
D <- a[1]   # the oocs_analysis.R output folder
O <- a[2]   # where the figure goes
s <- fread(file.path(D, "oocs_paired_summary.csv"))
r <- fread(file.path(D, "oocs_reference_paired.csv"))[measure == "free"]
r[, scope := "reference"]
x <- rbind(s, r[, names(s), with = FALSE])
lab <- c(abmi = "ABMI", ausplots = "AusPlots", czech = "Czech birds", fithian = "Fithian (NSW)", glc2023 = "GLC 2023",
         naamp = "NAAMP", neon = "NEON birds", nwca = "NWCA", sebms = "SeBMS", snapshot_usa = "Snapshot USA",
         swiss = "Swiss birds", taiwan = "Taiwan birds", uk = "UK birds", wcbs = "WCBS", wet_tropics = "Wet Tropics")
ns <- x[model == "per_dataset" & effort == "tg", setNames(n_species, scope)]
x[, row := ifelse(scope == "pooled", sprintf("All out-of-corpus species (%d)", ns[["pooled"]]),
           ifelse(scope == "reference", sprintf("Set-aside species, reference (%d)", ns[["reference"]]),
                  sprintf("%s (%d)", lab[scope], ns[scope])))]
lv <- c(sprintf("Set-aside species, reference (%d)", ns[["reference"]]),
        sprintf("All out-of-corpus species (%d)", ns[["pooled"]]),
        rev(sort(sprintf("%s (%d)", lab[names(lab)], ns[names(lab)]))))
x[, row := factor(row, levels = rev(rev(lv)))]
x[, model := factor(model, c("per_dataset", "loo", "all_datasets"),
                    c("Finetuned on this dataset", "Finetuned on the other datasets", "Finetuned on all datasets"))]
x[, effort := factor(effort, c("tg", "rep"), c("Effort: records of the dataset's species", "Effort: GBIF reptile records"))]
x <- x[!(scope == "reference" & effort == "Effort: GBIF reptile records")]
x[, summary_row := scope %in% c("pooled", "reference")]
p <- ggplot(x, aes(mean_diff, row, colour = model)) +
  geom_vline(xintercept = 0, linewidth = 0.3, colour = "grey40") +
  geom_hline(yintercept = 2.5, linewidth = 0.3, colour = "grey60") +
  geom_errorbar(aes(xmin = lo, xmax = hi), width = 0, linewidth = 0.4, orientation = "y",
                position = position_dodge(width = 0.6)) +
  geom_point(aes(shape = summary_row), size = 1.6, position = position_dodge(width = 0.6)) +
  scale_shape_manual(values = c(`FALSE` = 16, `TRUE` = 18), guide = "none") +
  scale_colour_manual(values = c("#1b6ca8", "#d1495b", "#66a182"), name = "Model compared with default TabPFN") +
  guides(colour = guide_legend(title.position = "top")) +
  facet_wrap(~effort, nrow = 1) +
  labs(x = "Change in standardised effort slope (finetuned minus default; negative = follows effort less)",
       y = "Survey dataset (number of species)") +
  theme_bw(base_size = 8) +
  theme(legend.position = "bottom", panel.grid.minor = element_blank(), panel.grid.major.y = element_blank(),
        strip.background = element_rect(fill = "grey95"))
dir.create(O, showWarnings = FALSE)
for (ext in c("png", "pdf")) {
  f <- file.path(O, paste0("figS_oocs_effort.", ext)); tmp <- sub(paste0("[.]", ext, "$"), paste0("_tmp.", ext), f)
  ggsave(tmp, p, width = 180, height = 130, units = "mm", dpi = 300, bg = "white")
  stopifnot(file.size(tmp) > 0, file.rename(tmp, f))
}
cat("written figS_oocs_effort\n")
