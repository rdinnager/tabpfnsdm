## Project "simulation": the simulator's validation of the finetuning recipe and the bias sweep.
## Unchanged by the rerun, so released results load. (The simulator code itself is ported in a later step.)
library(targets)
for (f in list.files("R", pattern = "[.]R$", full.names = TRUE)) source(f)
cfg <- analysis_config()

list(
  tar_target(released_file, released_path(cfg, "simulation", "results.csv"), format = "file"),
  tar_target(released, read_csv_plain(released_file))
)
