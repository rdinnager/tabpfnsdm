#!/bin/bash -l
# The M3 deep SDM fits (DeepSDM, MaskSDM) of the corpus project as a Slurm array: one fit per task.
#
#   sbatch [resources] hpc/deep_sdm.sh            # all fits: models x regimes x seeds from the config (12 by default)
#   sbatch --array=5 hpc/deep_sdm.sh              # one fit again (after a timeout or a node failure)
#   sbatch --array=0 --export=ALL,DEEP_SDM_LIST=1 hpc/deep_sdm.sh    # print the task table and exit
#
# Task i is row i of the table that hpc/deep_sdm_fit.R builds from the `deep_sdm:` section of the config (models x
# regimes x seeds, model varying slowest). Each task runs analysis/R/deep_sdm.R's deep_fit_scores(): the joint table of
# its regime -> tabpfnsdm::fit_deep_sdm() (the package's Python trainer, through reticulate, on the GPU) -> per-species
# scores, written next to the run as scores.csv.
#
# Prerequisite: the joint tables output/corpus/deep/data_<regime>.rds. They are a CPU step (built one corpus at a time;
# peak memory about the finished table plus the largest corpus) and depend on the species split, so build them first:
#     cd analysis && TAR_PROJECT=corpus TABPFNSDM_ALLOW_SLOW=true Rscript -e 'targets::tar_make(names = deep_data)'
# A task whose table is missing stops at once with exit 3.
#
# Resumable: the trainer checkpoints every epoch (ckpt_last.pt) and resumes from it, and a run with done.json is not
# trained again, so resubmitting a task continues where it stopped. After the array, `tar_make()` of the corpus project
# picks the finished runs up without training (deep_scores -> deep_scores.csv, deep_scores_mean.csv).
#
# Site setup (modules, the Python environment, RETICULATE_PYTHON, offline caches) comes from TABPFNSDM_SITE_ENV; data
# and output locations from the TABPFNSDM_* variables read by analysis/R/config.R; the checkout from TABPFNSDM_REPO.
#
# --output is relative to the submit directory: `hpc run` / claude-hpc submits from a job directory that persists, so
# it is safe there. For a plain sbatch, pass an absolute one: sbatch --output=/abs/dir/%x_%A_%a.out hpc/deep_sdm.sh
#SBATCH --job-name=tabpfnsdm-deep
#SBATCH --array=0-11
#SBATCH --gpus-per-node=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=192G
#SBATCH --time=12:00:00
#SBATCH --output=%x_%A_%a.out
#SBATCH --exclude=rack01-13,rack01-15,rack02-05,rack05-06

[ -n "${TABPFNSDM_SITE_ENV:-}" ] && source "$TABPFNSDM_SITE_ENV"
cd "${TABPFNSDM_REPO:?set TABPFNSDM_REPO to the tabpfnsdm checkout}/analysis" || exit 1
export TAR_PROJECT=corpus TABPFNSDM_ALLOW_SLOW=true
export DEEP_SDM_TASK="${SLURM_ARRAY_TASK_ID:-${DEEP_SDM_TASK:-0}}"
echo "=== tabpfnsdm deep task $DEEP_SDM_TASK START $(date -Is) on $(hostname) job ${SLURM_JOB_ID:-none} ==="

if [ -n "${DEEP_SDM_LIST:-}" ]; then
  Rscript ../hpc/deep_sdm_fit.R; exit $?
fi

# ---- GPU preflight (_tools/hpc/jobs/example-gpu.sh): a sick node fails in seconds with exit 97 -------------------
gpu_preflight() {
  local min_free="${PREFLIGHT_MIN_FREE_PCT:-50}" fail="" py="${RETICULATE_PYTHON:-python}"
  if nvidia-smi -q -d PERFORMANCE 2>/dev/null | grep -qE 'HW Power Brake Slowdown[[:space:]]*:[[:space:]]*Active'; then
    fail="$fail power-brake-active"
  fi
  while IFS=', ' read -r free total; do
    [ -n "$total" ] && [ "$total" -gt 0 ] && [ $((free * 100 / total)) -lt "$min_free" ] && \
      fail="$fail gpu-mem-free=${free}/${total}MiB"
  done < <(nvidia-smi --query-gpu=memory.free,memory.total --format=csv,noheader,nounits 2>/dev/null | tr -d '\r')
  if "$py" -c 'import torch' >/dev/null 2>&1; then
    "$py" -c 'import torch,sys
if not torch.cuda.is_available(): sys.exit("cuda-unavailable")
x=torch.randn(512,512); sys.exit(0 if torch.equal(x.cuda().cpu(), x) else "roundtrip-mismatch")' \
      >/dev/null 2>&1 || fail="$fail cuda-roundtrip"
  else
    fail="$fail no-torch-in-$py"
  fi
  if [ -n "$fail" ]; then
    echo "GPU PREFLIGHT FAIL on $(hostname):$fail (a bad node goes in _tools/hpc/vulcan-bad-nodes.txt)" >&2
    exit 97
  fi
  echo "gpu preflight ok on $(hostname)"
}
nvidia-smi -L 2>/dev/null
gpu_preflight

Rscript ../hpc/deep_sdm_fit.R
rc=$?
echo "=== tabpfnsdm deep task $DEEP_SDM_TASK END rc=$rc $(date -Is) ==="
exit $rc
