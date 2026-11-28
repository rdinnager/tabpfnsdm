## Project "biassim": the regional sampling-bias simulation (Supplement S25; main-text Figure 6).
## Six simulated datasets per arm, which differ only in the spatial pattern of their sampling bias: one region with
## its own bias surface in each dataset (A), one surface shared by all (B), no bias (C), arm A's surfaces at other
## strengths (F075, F150, F600: the dose response), and six separate regions thinned by real recording-effort
## surfaces (D) or not at all (E). TabPFN is finetuned per dataset, on all datasets and leaving each out, with the
## paper's recipe; default and finetuned TabPFN are scored on each dataset's test species, on the survey and on the
## biased presence-background hold-out; slopes of the predictions on each bias surface are then estimated.
##
## The steps are the scripts in analysis/biassim/ (ported 2026-11-28 from the private hpc/jobs/biassim-*.R, which
## produced the paper's numbers on Vulcan, 2026-11-17/18). Each is resumable on its own (finished pieces are skipped),
## and each runs here as one target. Slow steps (finetuning: ~2.5 h per model on a GPU; scoring) are guarded
## (R/slow.R). `biassim: toy: true` runs everything on a synthetic landscape at toy size on CPU.
## The real run reads CHELSA (TABPFNSDM_CHELSA_DIR, TABPFNSDM_LAND_MASK) and the effort window pool of the
## `simulation` project (its target `pool_effort`).
## Run:  Sys.setenv(TAR_PROJECT = "biassim"); targets::tar_make(callr_function = NULL)     (from analysis/)
library(targets)
for (f in list.files("R", pattern = "[.]R$", full.names = TRUE)) source(f)
cfg <- analysis_config()
B <- cfg$biassim %||% list()
toy <- isTRUE(B$toy)
n_data <- as.integer(B$n_datasets %||% if (toy) 2L else 6L)
slow <- function(what, how = "a GPU node (see hpc/README.md)") if (!toy) guard_slow(cfg, what, how)
tar_option_set(error = "stop")

root <- normalizePath(out_path(cfg, "biassim", "."), winslash = "/", mustWork = FALSE)
repo <- normalizePath("..", winslash = "/")
env <- c(BIASSIM_ROOT = root, BIASSIM_REPO = repo,
         BIASSIM_TOY = if (toy) "1" else "",
         TABPFNSDM_TABPFN_DEVICE = if (toy) "cpu" else (cfg$run$tabpfn_device %||% "cuda"),
         if (!is.null(B$n_ft)) c(BIASSIM_NFT = B$n_ft), if (!is.null(B$n_eval)) c(BIASSIM_NEVAL = B$n_eval),
         if (!is.null(B$max_steps)) c(BIASSIM_MAX_STEPS = B$max_steps),
         if (!is.null(B$pool)) c(BIASSIM_POOL = B$pool),
         if (!is.null(B$arms)) c(BIASSIM_ARMS = paste(unlist(B$arms), collapse = ",")),
         BIASSIM_NDATASETS = n_data)

#' Run one step script of analysis/biassim/ in a fresh R process with the project's settings; return its outputs.
run_step <- function(step, args = character(), outputs = character()) {
  callr::rscript(file.path("biassim", paste0(step, ".R")), cmdargs = as.character(args),
                 env = c(callr::rcmd_safe_env(), env), show = TRUE)
  f <- file.path(root, outputs)
  if (length(f) && !all(file.exists(f))) stop(step, ": expected output missing: ", paste(f[!file.exists(f)], collapse = ", "))
  f
}

list(
  tar_target(scripts, list.files("biassim", pattern = "[.]R$", full.names = TRUE), format = "file"),
  ## step 1: the windows and the finetune manifest (CPU, minutes; a parity check against the simulation project)
  tar_target(prep, { scripts; run_step("prep", outputs = c("windows.rds", "manifest.csv")) }, format = "file"),
  tar_target(gen_tasks, expand.grid(group = c("one", "sep"), k = seq_len(n_data), stringsAsFactors = FALSE)),
  ## step 2: the species of each dataset under every arm of its group (CPU, minutes each)
  tar_target(gen, { prep; run_step("gen", c(gen_tasks$group, gen_tasks$k, cfg$run$workers %||% 1L))
                    sprintf("%s_d%02d", gen_tasks$group, gen_tasks$k) },
             pattern = map(gen_tasks)),
  tar_target(manifest, { prep; utils::read.csv(file.path(root, "manifest.csv"), stringsAsFactors = FALSE) }),
  tar_target(ft_rows, if (toy) manifest[!grepl("^pilot", manifest$model), ] else manifest),
  ## step 3: the finetunes (GPU, hours each)
  tar_target(ft, { gen; slow(paste("finetuning", ft_rows$arm, ft_rows$model), "a GPU node (~2.5 h per model)")
                   run_step("ft", ft_rows$row); ft_rows$weights },
             pattern = map(ft_rows)),
  tar_target(score_tasks, {
    m <- manifest[!grepl("^pilot", manifest$model), ]
    do.call(rbind, lapply(unique(m$arm), \(a) data.frame(arm = a, k = sort(unique(as.integer(unlist(
      strsplit(m$sources[m$arm == a & m$kind == "per_dataset"], ","))))))))
  }),
  ## step 4: default and finetuned TabPFN on each dataset's test species (GPU)
  tar_target(score, { ft; slow(paste("scoring arm", score_tasks$arm, "dataset", score_tasks$k))
                      run_step("score", c(score_tasks$arm, score_tasks$k)); paste(score_tasks$arm, score_tasks$k) },
             pattern = map(score_tasks)),
  ## step 5: slopes on the bias surfaces, and the merged result tables (CPU)
  tar_target(slopes, { score; run_step("slopes", outputs = c("slopes.csv", "scores.csv", "species_meta.csv",
                                                              "surfaces.csv", "surface_cor.csv")) }, format = "file"),
  ## step 6: Supplement S25 tables (Table S17 and the rest), Figures S14-S17 and main-text Figure 6
  tar_target(analyse, { slopes; run_step("analyse", outputs = c(file.path("an", c("gain_by_arm_type.csv", "own_minus_cross.csv",
                                                                                  "arm_contrasts.csv", "cross_matrix_long.csv"))))
                        list.files(file.path(root, c("an", "figures")), full.names = TRUE) }, format = "file")
)
