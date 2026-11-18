#!/bin/bash -l
# Train the corpus project's finetuned models as a Slurm array, one GPU task per manifest row.
#
#   1. prep (once; no GPU needed): species split, chunk files and manifest of the corpus project
#        sbatch [resources] --export=ALL,TABPFNSDM_TARGETS=manifest_file,species_split_file hpc/run_project.sh corpus
#   2. the finetunes (rows of output/corpus/finetune_manifest.csv without the reptile-only model, 1-based):
#        sbatch [resources] --array=1-<n> hpc/finetune_array.sh
#      or by name, one model:  sbatch [resources] hpc/finetune_array.sh per_dataset_swiss
#   3. scoring: run_project.sh corpus with corpus: score_finetunes: true (reads the weights files).
#
# Resumable: resubmitting skips finished weights files and continues interrupted ones from their last epoch.
#SBATCH --job-name=tpsdm-ft
#SBATCH --gpus-per-node=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --time=24:00:00
set -u
[ -n "${TABPFNSDM_SITE_ENV:-}" ] && source "$TABPFNSDM_SITE_ENV"
cd "${TABPFNSDM_REPO:?set TABPFNSDM_REPO to the tabpfnsdm checkout}/analysis" || exit 1
export TABPFNSDM_ALLOW_SLOW=true TABPFNSDM_TABPFN_DEVICE="${TABPFNSDM_TABPFN_DEVICE:-cuda}"
WHICH=${1:-${SLURM_ARRAY_TASK_ID:?give a model name or run as an array}}
echo "=== tabpfnsdm finetune $WHICH START $(date -Is) on $(hostname) ==="
nvidia-smi -L 2>/dev/null
Rscript ../hpc/finetune_one.R "$WHICH"
rc=$?
echo "=== tabpfnsdm finetune $WHICH END rc=$rc $(date -Is) ==="
exit $rc
