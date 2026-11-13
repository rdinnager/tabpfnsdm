## Project "reptiles": the reptile range-map corpus, used for validation only (Russell, 2026-11-12).
##   load:  default TabPFN (released results);
##   always: the reptile-only finetune and the all-datasets finetune (17 survey sources, no reptiles) are
##           retrained and scored on the reptiles. Nothing else trains on them. Scoring targets: design step 5.
library(targets)
for (f in list.files("R", pattern = "[.]R$", full.names = TRUE)) source(f)
cfg <- analysis_config()

list(
  tar_target(released_file, released_path(cfg, "reptiles", "scores.csv"), format = "file"),
  tar_target(released, read_csv_plain(released_file)),
  tar_target(manifest, finetune_manifest(cfg)),
  tar_target(finetunes_needed, models_for_dataset(manifest, "reptile"))
)
