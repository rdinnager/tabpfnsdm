## Project "simulation": the controlled check that finetuning tracks the truth rather than the sampling bias.
## Species are simulated on CHELSA climate windows (tabpfnsdm::simulate_species_set()) under two forms of bias, a
## radial accessibility gradient ("hub") and an empirical effort surface from GBIF reptile records ("effort").
## TabPFN is finetuned on simulated species with the paper's recipe (context: biased presence-background data;
## target: the survey), then default and finetuned TabPFN are scored on evaluation species at fixed bias levels,
## on the biased hold-out and on the survey. The difference-in-differences by bias level is the result.
##
## Slow steps (guarded, see R/slow.R): loading the global CHELSA stack (~49 GB), the effort pool, the finetune and
## the scoring (GPU). In the toy configuration (simulation: toy: true) a synthetic landscape replaces CHELSA and
## every step runs small on CPU.
library(targets)
for (f in list.files("R", pattern = "[.]R$", full.names = TRUE)) source(f)
cfg <- analysis_config()
S <- cfg$simulation
toy <- isTRUE(S$toy)
slow <- function(what, how = "a GPU node (see hpc/README.md)") if (!toy) guard_slow(cfg, what, how)
bg <- as.integer(unlist(S$bg_range %||% c(10000L, 40000L)))
tar_option_set(packages = "tabpfnsdm", error = "stop")

## The environment stack is held once per R session, never written to the targets store (the global CHELSA stack is
## ~49 GB). Targets that need it call get_stack() and depend on `stack_id`, which changes when the inputs do.
.stack_cache <- new.env()
get_stack <- function(id) {
  if (!identical(.stack_cache$id, id)) {
    .stack_cache$s <- if (toy) tabpfnsdm::sim_toy_stack(size = 400L) else
      tabpfnsdm::sim_env_stack(S$chelsa_dir, attr(id, "mask"))
    .stack_cache$id <- id
  }
  .stack_cache$s
}

inputs <- if (toy) list(
  tar_target(stack_id, "toy"),
  tar_target(effort_pts, {
    ## a clustered synthetic record cloud over the toy landscape
    set.seed(32639); k <- 30
    cx <- runif(k, 10, 13.3); cy <- runif(k, 46.7, 50)
    list(lon = rep(cx, each = 200) + rnorm(200 * k, 0, 0.05), lat = rep(cy, each = 200) + rnorm(200 * k, 0, 0.05))
  })
) else list(
  tar_target(chelsa_files, file.path(S$chelsa_dir, sprintf("CHELSA_bio%02d_1981-2010_V.2.1.tif", 1:19)),
             format = "file"),
  ## the land mask: built from CHELSA's DEM and a WorldClim layer, or an existing one (simulation: land_mask)
  if (!is.null(S$land_mask)) tar_target(land_mask, S$land_mask, format = "file") else list(
    tar_target(dem_file, S$chelsa_dem, format = "file"),
    tar_target(worldclim_file, S$worldclim_5m, format = "file"),
    tar_target(land_mask, {slow("CHELSA land mask")
      tabpfnsdm::sim_land_mask(dem_file, worldclim_file, out_path(cfg, "simulation", "chelsa_land_mask.tif"))},
      format = "file")),
  tar_target(stack_id, structure(unname(tools::md5sum(c(chelsa_files, land_mask))), mask = land_mask)),
  ## the GBIF reptile records of the reptile corpus (built by the reptiles project)
  tar_target(effort_file, S$effort_points, format = "file"),
  tar_target(effort_pts, tabpfnsdm::sim_effort_points(effort_file))
)

pools <- list(
  tar_target(pool_hub, {slow("window pool (loads the ~49 GB CHELSA stack)")
    tabpfnsdm::sim_window_pool(get_stack(stack_id), n_windows = S$n_windows, seed = 32639L)}),
  tar_target(pool_effort, {slow("effort window pool")
    tabpfnsdm::sim_window_pool(get_stack(stack_id), n_windows = S$n_windows, seed = 42639L, pts = effort_pts)})
)

## Training species (bias drawn continuously over each arm's range) and evaluation species (balanced levels).
## Sets: 1 = training, -1 = evaluation; arms never share a seed.
sets <- list(
  tar_target(train_hub, {slow("simulated training species")
    tabpfnsdm::simulate_species_set(get_stack(stack_id), pool_hub, S$n_train, set = 1, arm = "hub", workers = S$workers, bg_range = bg)}),
  tar_target(train_effort, {slow("simulated training species")
    tabpfnsdm::simulate_species_set(get_stack(stack_id), pool_effort, S$n_train, set = 1, arm = "effort", workers = S$workers, bg_range = bg)}),
  tar_target(eval_hub, {slow("simulated evaluation species")
    tabpfnsdm::simulate_species_set(get_stack(stack_id), pool_hub, S$n_eval, set = -1, arm = "hub", bias = "levels",
                                    workers = S$workers, bg_range = bg)}),
  tar_target(eval_effort, {slow("simulated evaluation species")
    tabpfnsdm::simulate_species_set(get_stack(stack_id), pool_effort, S$n_eval, set = -1, arm = "effort", bias = "levels",
                                    workers = S$workers, bg_range = bg)}),
  tar_target(sim_meta, do.call(rbind, lapply(c(train_hub, train_effort, eval_hub, eval_effort), function(s)
    data.frame(id = s$id, as.data.frame(s$meta[c("bias_kind", "bias_strength", "n_pres", "n_bg", "prevalence",
                                                  "prevalence_survey", "bias_realised", "bias_realised_holdout",
                                                  "region_truncated", "n_causal", "survey_n_sites")]))))),
  tar_target(sim_meta_file, write_csv_atomic(sim_meta, out_path(cfg, "simulation", "species_meta.csv")),
             format = "file")
)

model <- list(
  tar_target(sim_weights, {slow("finetuning on simulated species", "a GPU node (hours)")
    sp <- c(tabpfnsdm::sim_study_species(train_hub, "sim_hub"), tabpfnsdm::sim_study_species(train_effort, "sim_effort"))
    w <- tabpfnsdm::finetune_tabpfn_sdm(sp, out_path(cfg, "simulation", "sim_finetuned.pt"),
                                        epochs = S$epochs, target_per_source = S$target_per_source,
                                        max_steps = S$max_steps, max_context = S$max_context %||% 1500L,
                                        max_query = S$max_query %||% 1500L, device = cfg$run$tabpfn_device)
    as.character(w)}, format = "file"),
  tar_target(eval_species, c(tabpfnsdm::sim_study_species(eval_hub, "sim_hub"),
                             tabpfnsdm::sim_study_species(eval_effort, "sim_effort"))),
  tar_target(scores_default, {slow("scoring default TabPFN on simulated species")
    tabpfn_species_list(eval_species, "simulation", regimes = c("survey", "holdout_biased"),
                        device = cfg$run$tabpfn_device, model = "default")}),
  tar_target(scores_finetuned, {slow("scoring sim-finetuned TabPFN")
    tabpfn_species_list(eval_species, "simulation", regimes = c("survey", "holdout_biased"),
                        device = cfg$run$tabpfn_device, model = "sim_finetuned", weights = sim_weights)}),
  tar_target(scores, rbind(scores_default, scores_finetuned)),
  tar_target(scores_file, write_csv_atomic(scores, out_path(cfg, "simulation", "scores.csv")), format = "file")
)

analysis <- list(
  tar_target(bias_table, data.frame(species = names(eval_species),
                                    bias_strength = vapply(eval_species, `[[`, numeric(1), "bias_strength"),
                                    arm = vapply(eval_species, `[[`, character(1), "source"))),
  tar_target(did, tabpfnsdm::sim_did(scores, bias_table)),
  tar_target(did_files, c(
    write_csv_atomic(did$species, out_path(cfg, "simulation", "did_species.csv")),
    write_csv_atomic(did$by_level, out_path(cfg, "simulation", "did_by_level.csv")),
    write_csv_atomic(did$overall, out_path(cfg, "simulation", "did_overall.csv")),
    write_csv_atomic(did$slope, out_path(cfg, "simulation", "did_slope.csv"))), format = "file")
)

c(inputs, pools, sets, model, analysis)
