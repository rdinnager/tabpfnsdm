## Project "paper": tables, figures and the numbers file, from the other projects' score files.
## Reads the projects' outputs as files, so a changed score file reruns exactly what depends on it.
library(targets)
for (f in list.files("R", pattern = "[.]R$", full.names = TRUE)) source(f)
cfg <- analysis_config()
tar_option_set(packages = "tabpfnsdm", error = "stop")

list(
  tar_target(corpus_scores_file, if (project_mode(cfg, "corpus") == "load")
               released_path(cfg, "corpus", "scores.csv") else out_path(cfg, "corpus", "scores.csv"),
             format = "file"),
  tar_target(corpus_scores, read_csv_plain(corpus_scores_file)),
  ## Table 1: the joint model per test and metric
  tar_target(table1, table1_joint(corpus_scores, nsim = cfg$run$nsim)),
  tar_target(table1_file, write_csv_atomic(table1, out_path(cfg, "paper", "table1.csv")), format = "file"),
  ## every number the text quotes, in one file
  tar_target(numbers, numbers_table1(table1)),
  tar_target(numbers_file, write_numbers(list(numbers), out_path(cfg, "paper", "numbers.csv")), format = "file")
)
