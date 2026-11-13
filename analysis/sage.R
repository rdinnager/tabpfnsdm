## Project "sage": the SAGE benchmark as distributed.
##   load:  default TabPFN and DeepSDM (unchanged; released results);
##   always: the all-datasets, SAGE per-dataset and SAGE leave-one-out finetunes rescore, because every
##           finetune retrains. Scoring uses SAGE's own evaluator; the targets for it are added in design step 5.
library(targets)
for (f in list.files("R", pattern = "[.]R$", full.names = TRUE)) source(f)
cfg <- analysis_config()

list(
  tar_target(released_file, released_path(cfg, "sage", "scores.csv"), format = "file"),
  tar_target(released, read_csv_plain(released_file)),
  tar_target(manifest, finetune_manifest(cfg)),
  tar_target(finetunes_needed, models_for_dataset(manifest, "sage"))
)
