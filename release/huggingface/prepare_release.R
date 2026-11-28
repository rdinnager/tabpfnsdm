## Build the release file of the all-datasets finetune from the trained weights, and print its SHA-256 for the
## registry in R/weights.R. CPU, a minute. Nothing is uploaded: the upload to the gated Hugging Face repo is done by
## hand, after the author's go-ahead (see README.md in this folder's parent).
##   Rscript prepare_release.R <all_datasets.pt> <out_dir>
a <- commandArgs(TRUE)
library(tabpfnsdm)
out <- file.path(a[2], "tabpfn-v3-classifier-sdm-all-datasets.ckpt")   # "v3" in the name: tabpfn reads the version from it
dir.create(a[2], recursive = TRUE, showWarnings = FALSE)
native_weights(a[1], checkpoint = "v3_default", dest = out)
for (f in c("README.md", "LICENSE", "NOTICE", "PRIOR_LABS_LICENSE_v1.2.txt"))
  file.copy(file.path(dirname(sub("^--file=", "", grep("^--file=", commandArgs(FALSE), value = TRUE)[1])), f), a[2], overwrite = TRUE)
cat("release file:", out, "\nsha256:", as.character(openssl::sha256(file(out))), "\n")
