#!/bin/bash -l
# Run one targets project of the analysis pipeline as a Slurm job, with slow steps allowed and TabPFN on the GPU.
#
#   sbatch [resources] hpc/run_project.sh <project>        # project: corpus, elith, sage, reptiles, simulation, paper
#
# Site-specific setup (modules, the Python environment with tabpfn, RETICULATE_PYTHON, offline weight cache) comes from
# the file named by TABPFNSDM_SITE_ENV; data and output locations from the TABPFNSDM_* variables read by
# analysis/R/config.R. Rerunning the same command resumes: targets skips what is already built.
#SBATCH --job-name=tabpfnsdm
#SBATCH --gpus-per-node=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --time=24:00:00
set -u
PROJECT=${1:?usage: run_project.sh <project>}
[ -n "${TABPFNSDM_SITE_ENV:-}" ] && source "$TABPFNSDM_SITE_ENV"
cd "${TABPFNSDM_REPO:?set TABPFNSDM_REPO to the tabpfnsdm checkout}/analysis" || exit 1
export TAR_PROJECT="$PROJECT" TABPFNSDM_ALLOW_SLOW=true TABPFNSDM_TABPFN_DEVICE="${TABPFNSDM_TABPFN_DEVICE:-cuda}"
echo "=== tabpfnsdm $PROJECT START $(date -Is) on $(hostname) ==="
nvidia-smi -L 2>/dev/null
Rscript ../hpc/run_targets.R
rc=$?
echo "=== tabpfnsdm $PROJECT END rc=$rc $(date -Is) ==="
exit $rc
