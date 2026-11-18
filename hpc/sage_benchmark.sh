#!/bin/bash -l
# TabPFN on SAGE's own benchmark (5,771 species in 116 jobs of 50), split over several GPUs.
#
# As an ARRAY, each task scores a block of SAGE_JOBS_PER_TASK jobs (50 species each) into the shared
# <output>/sage/benchmark/ folder, with its own targets store, so tasks never touch each other's metadata:
#   sbatch --array=0-14 [resources] hpc/sage_benchmark.sh          # 15 tasks x 8 jobs = 120 >= 116
# WITHOUT an array task id it is the assembly step: the whole sage project in the main store. Job files the array
# already wrote are reused (analysis/R/sage_reptiles.R: sage_bench_job keeps a finished file for the same species
# and models), so it only scores, compares and writes the CSVs. Submit it with --dependency=afterok:<array id>.
#
# Smoke run on chosen species, apart from the real output (no array):
#   sbatch --export=ALL,TABPFNSDM_SITE_ENV=...,TABPFNSDM_SAGE_SPECIES=450-549,\
#     TABPFNSDM_OUTPUT=<runs>/sage_smoke_output,TABPFNSDM_STORE=<runs>/sage_smoke_store hpc/sage_benchmark.sh
#
# Models: config `sage: benchmark_models`, or TABPFNSDM_SAGE_MODELS=default,all_datasets.
#SBATCH --job-name=tpsdm-sagebench
#SBATCH --gpus-per-node=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=8:00:00
set -u
[ -n "${TABPFNSDM_SITE_ENV:-}" ] && source "$TABPFNSDM_SITE_ENV"
if [ -n "${SLURM_ARRAY_TASK_ID:-}" ]; then
  per=${SAGE_JOBS_PER_TASK:-8}
  from=$(( SLURM_ARRAY_TASK_ID * per * 50 ))
  to=$(( from + per * 50 - 1 ))
  if [ "$from" -ge 5771 ]; then echo "task $SLURM_ARRAY_TASK_ID: species $from+ beyond SAGE's 5,771; nothing to do"; exit 0; fi
  export TABPFNSDM_SAGE_SPECIES="$from-$to"
  export TABPFNSDM_TARGETS=bench_job_files
  export TABPFNSDM_STORE="${TABPFNSDM_SAGE_STORES:-${TABPFNSDM_OUTPUT:?}/../sage_stores}/task_${SLURM_ARRAY_TASK_ID}"
  mkdir -p "$(dirname "$TABPFNSDM_STORE")"
  echo "=== sage benchmark array task $SLURM_ARRAY_TASK_ID: species $from-$to, store $TABPFNSDM_STORE ==="
fi
exec bash "${TABPFNSDM_REPO:?set TABPFNSDM_REPO (the site env file does)}/hpc/run_project.sh" sage
