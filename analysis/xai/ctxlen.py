"""Context-length test: does a finetune's gain or loss depend on how many context rows each ensemble member gets?
(xai prototype C; notes/2026-11-17_xai_brainstorm.md, idea 6.)

The finetunes were trained on balanced contexts of at most 1,500 rows; at prediction time a member gets every
presence plus as many background rows. Here each species' survey sites are predicted by default and finetuned
weights with members capped at several sizes (cap/2 presences + cap/2 background, drawn per member; "full" =
the paper's members). Same index sets for every model. One CSV per species; resumable; temp-then-rename.

Usage: python ctxlen.py --corpus nwca [--limit N] [--min-pres 0]
"""
import argparse
import csv
import os
import sys
import time
import zlib

import numpy as np

## Paths (ported 2026-11-28 from the private xai/ folder, where they were fixed to the Vulcan project folder):
## REPO is this repository; RUNS the run folder (TABPFNSDM_RUNS; on Vulcan the original tabpfnsdm_runs/). Each input
## can be pointed elsewhere: TABPFNSDM_WEIGHTS_DIR (finetuned weights), TABPFNSDM_CORPUS_OUT (the corpus project's
## output: chunks, species_split.csv, finetune_manifest.csv), TABPFNSDM_XAI_OUT (this analysis's outputs).
REPO = os.environ.get("TABPFNSDM_REPO", os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..")))
RUNS = os.environ.get("TABPFNSDM_RUNS", os.path.join(REPO, "analysis", "output", "runs"))
WEIGHTS = os.environ.get("TABPFNSDM_WEIGHTS_DIR", os.path.join(RUNS, "weights"))
XAI = os.environ.get("TABPFNSDM_XAI_OUT", os.path.join(RUNS, "xai"))
P = RUNS
sys.path.insert(0, os.path.join(REPO, "python"))
from tabpfnsdm.ensemble import balanced_subsample_indices, predict_balanced_ensemble  # noqa: E402
from tabpfnsdm.finetuning import score  # noqa: E402
from tabpfnsdm.tasks import load_tasks  # noqa: E402

SEED = 32639
CAPS = [200, 500, 1500, 5000, 0]          # 0 = full (all presences + as many background)


def capped_indices(y, cap, members, rng):
    ip, ia = np.flatnonzero(y == 1), np.flatnonzero(y == 0)
    n = min(cap // 2, len(ip), len(ia))
    out = []
    for _ in range(members):
        idx = np.concatenate([rng.choice(ip, n, replace=False), rng.choice(ia, n, replace=False)])
        rng.shuffle(idx)
        out.append(idx.astype(np.int64))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--corpus", required=True)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--min-pres", type=int, default=0)
    ap.add_argument("--members", type=int, default=16)
    ap.add_argument("--out", default=os.path.join(XAI, "ctxlen"))
    a = ap.parse_args()
    cp = a.corpus
    W = WEIGHTS
    models = {"default": None, "per_dataset": f"{W}/per_dataset_{cp}.pt", "loo": f"{W}/loo_{cp}.pt",
              "all_datasets": f"{W}/all_datasets.pt"}
    tasks = load_tasks(os.path.join(XAI, "tasks", cp))
    tasks = [t for t in tasks if (t.y_train == 1).sum() >= a.min_pres and len(np.unique(t.y_test)) == 2
             and len(np.unique(t.y_train)) == 2]
    if a.limit:
        tasks = tasks[:a.limit]
    od = os.path.join(a.out, cp)
    os.makedirs(od, exist_ok=True)
    print(f"{cp}: {len(tasks)} species", flush=True)
    for t in tasks:
        safe = "".join(c if c.isalnum() or c in "-_." else "_" for c in f"{t.source}__{t.species}")
        f = os.path.join(od, safe + ".csv")
        if os.path.exists(f):
            continue
        t0 = time.time()
        n_pres, n_bg = int((t.y_train == 1).sum()), int((t.y_train == 0).sum())
        full = 2 * min(n_pres, n_bg)
        rows = []
        for cap in CAPS:
            if cap and cap >= full:
                continue                      # the cap does not bind: same as "full"
            if cap:
                rng = np.random.default_rng([SEED, zlib.crc32(t.key.encode("utf-8")), cap])
                idx = capped_indices(t.y_train, cap, a.members, rng)
            else:
                idx = balanced_subsample_indices(t.y_train, n_estimators=a.members, seed=SEED)
            for m, w in models.items():
                p = predict_balanced_ensemble(t.X_train, t.y_train, t.X_test, idx, device=os.environ.get("TABPFNSDM_XAI_DEVICE", "cuda"), seed=SEED, weights=w)
                s = score(t.y_test, p)
                rows.append([cp, t.species, m, cap if cap else "full", len(idx[0]), n_pres, len(t.y_test),
                             s["roc_auc"], s["pr_auc"], s["calibration_slope"]])
        tmp = f + ".tmp"
        with open(tmp, "w", newline="") as fh:
            w_ = csv.writer(fh)
            w_.writerow(["corpus", "species", "model", "cap", "n_context", "n_pres", "n_sites", "roc_auc", "pr_auc",
                         "calibration_slope"])
            w_.writerows(rows)
        os.replace(tmp, f)
        print(f"{time.strftime('%H:%M:%S')} {t.key} n_pres {n_pres} caps {sorted({r[3] if r[3] != 'full' else 0 for r in rows})} "
              f"{time.time() - t0:.0f} s", flush=True)
    print("END", flush=True)


if __name__ == "__main__":
    main()
