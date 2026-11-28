## Regional-bias simulation, step 5: how much each model's survey predictions follow each bias surface, with the
## survey outcome held fixed.
##   Rscript slopes.R            (CPU; minutes)
## For every per-site prediction file (site_preds/<arm>/dNN__<model>.rds) and every bias surface known at the
## dataset's survey sites (sites/<group>_dNN.rds: s1..s6 on the shared window, kde on a separate window),
## tabpfnsdm::effort_slopes() regresses logit(p) on the survey label and the surface. The surface enters as its
## standardised bias covariate z (effort = exp(z - min z) - 1, so that the function's log1p(effort) is z - min z and
## the slope is per SD of the surface). Output: slopes/<arm>__dNN__<model>.csv, one per prediction file (resumable),
## and slopes.csv with all of them.
src <- dirname(gsub("~+~", " ", sub("^--file=", "", grep("^--file=", commandArgs(FALSE), value = TRUE)[1]), fixed = TRUE))
source(file.path(src, "lib.R"))
files <- list.files(path("site_preds", "x") |> dirname(), pattern = "[.]rds$", recursive = TRUE, full.names = TRUE)
stamp(length(files), "prediction files")
for (f in files) {
  arm <- basename(dirname(f)); k <- as.integer(sub("^d([0-9]+)__.*$", "\\1", basename(f)))
  model <- sub("^d[0-9]+__(.*)[.]rds$", "\\1", basename(f))
  out <- path("slopes", sprintf("%s__%s__%s.csv", arm, dname(k), model))
  if (file.exists(out)) next
  group <- ARMS$group[ARMS$arm == arm]
  st <- readRDS(path("sites", sprintf("%s_%s.rds", group, dname(k))))
  p <- readRDS(f)
  res <- lapply(setdiff(names(st), c("site", "lon", "lat")), function(s) {
    z <- st[[s]][p$site]
    d <- data.frame(corpus = p$corpus, species = p$species, model = p$model, y = p$y, p = p$p, effort = exp(z - min(st[[s]])) - 1)
    r <- tabpfnsdm::effort_slopes(d)
    if (!nrow(r)) return(NULL)
    cbind(arm = arm, dataset = dname(k), surface = s, r)
  })
  res <- do.call(rbind, res)
  if (is.null(res)) { stamp("no slopes for", basename(f)); next }
  write_csv_atomic(res, out)
}
all <- list.files(dirname(path("slopes", "x")), pattern = "[.]csv$", full.names = TRUE)
write_csv_atomic(do.call(rbind, lapply(all, utils::read.csv, stringsAsFactors = FALSE)), path("slopes.csv"))
sc <- list.files(dirname(path("scores", "x")), pattern = "[.]csv$", recursive = TRUE, full.names = TRUE)
write_csv_atomic(do.call(rbind, lapply(sc, utils::read.csv, stringsAsFactors = FALSE)), path("scores.csv"))
mt <- list.files(dirname(path("species", "x")), pattern = "_meta[.]csv$", recursive = TRUE, full.names = TRUE)
write_csv_atomic(do.call(rbind, lapply(mt, utils::read.csv, stringsAsFactors = FALSE)), path("species_meta.csv"))
sf <- list.files(dirname(path("surfaces", "x")), pattern = "[.]csv$", full.names = TRUE)
write_csv_atomic(do.call(rbind, lapply(sf, function(f) cbind(file = sub("[.]csv$", "", basename(f)), utils::read.csv(f)))), path("surfaces.csv"))
## the correlation between the six surfaces of the shared window, at its survey sites
s1 <- readRDS(path("sites", "one_d01.rds"))
write_csv_atomic(as.data.frame(stats::cor(s1[, grep("^s[0-9]+$", names(s1))])), path("surface_cor.csv"))
stamp("slopes done:", length(all), "files; scores.csv, species_meta.csv, surfaces.csv, surface_cor.csv written")
