"""Vote maps (as vote_maps.py) for an arbitrary task directory and arbitrary weights: the presence-absence vs
presence-background context tests (2026-11-27, tabpfn-rev-orch; tasks from export_pa.R).

Usage: python vote_ctx.py --tasks DIR --out DIR --models default per_dataset=/path/w.pt ... [--limit N]
Writes <out>/<model>/<species>.npz with the same per-site summaries as vote_maps.py. Tasks without coordinates
get NaN geographic summaries. Resumable per species and model; temp-then-rename.
"""
import argparse
import os
import sys
import time

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import vote_maps as vm  # noqa: E402
from vote_maps import Collector, Species, save_npz, SUM_KEYS, DEV, SEED  # noqa: E402
from tabpfnsdm.ensemble import balanced_subsample_indices, combine_member_logits, fit_balanced_ensemble, predict_presence  # noqa: E402
from tabpfnsdm.finetuning import score  # noqa: E402
from tabpfnsdm.tasks import load_tasks  # noqa: E402

GEO = ["dgeo_w", "dgeo_u", "dgeo_w_pres", "dgeo_u_pres", "sh10_w", "sh10_u", "sh50_w", "sh50_u", "sh250_w", "sh250_u",
       "dens_w_pres", "dens_u_pres", "contam_abs", "contam_u"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tasks", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--models", nargs="+", required=True)
    ap.add_argument("--members", type=int, default=16)
    ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args()
    wfile = {}
    for m in a.models:
        name, _, path = m.partition("=")
        wfile[name] = path or None
        if path and not os.path.exists(path):
            raise FileNotFoundError(path)
    tasks = load_tasks(a.tasks)
    if a.limit:
        tasks = tasks[:a.limit]
    col = Collector()
    print(f"{a.tasks}: {len(tasks)} tasks; models {list(wfile)}", flush=True)
    for t in tasks:
        safe = "".join(c if c.isalnum() or c in "-_." else "_" for c in f"{t.source}__{t.species}")
        todo = [m for m in wfile if not os.path.exists(os.path.join(a.out, m, safe + ".npz"))]
        if not todo or len(np.unique(t.y_train)) < 2:
            continue
        t0 = time.time()
        no_xy = t.train_xy is None or t.test_xy is None
        if no_xy:
            t.train_xy = np.zeros((len(t.y_train), 2))
            t.test_xy = np.zeros((len(t.y_test), 2))
        sp = Species(t)
        idx = balanced_subsample_indices(t.y_train, n_estimators=a.members, seed=SEED)
        msg = []
        for m in todo:
            od = os.path.join(a.out, m)
            os.makedirs(od, exist_ok=True)
            clf = fit_balanced_ensemble(t.X_train, t.y_train, idx, device=DEV, seed=SEED, weights=wfile[m])
            col.start(sp, idx)
            p = predict_presence(clf, t.X_test)
            res = col.finish()
            del clf
            if res["m"] != a.members:
                raise RuntimeError(f"{t.key} {m}: {res['m']} decoder calls for {a.members} members")
            v = np.stack(res["votes"])
            lg = np.stack([np.log(np.clip(1 - v, 1e-5, None) + 3e-5), np.log(np.clip(v, 1e-5, None) + 3e-5)], -1)
            p_rec = combine_member_logits(lg, [int((t.y_train == 0).sum()), int((t.y_train == 1).sum())])[:, 1]
            sums = {k: (x / a.members).cpu().numpy() for k, x in res["sums"].items()}
            if no_xy:
                for k in GEO:
                    sums[k] = np.full_like(sums[k], np.nan)
            nM = a.members * len(t.y_test)
            sc = score(t.y_test, p)
            fid = float(np.max(np.abs(p_rec - p)))
            save_npz(os.path.join(od, safe + ".npz"), occ=t.y_test, p=p, p_rec=p_rec,
                     env_w_feat=(res["env_w"] / nM).cpu().numpy(), env_u_feat=(res["env_u"] / nM).cpu().numpy(),
                     features=np.array(t.features, dtype=str), fidelity_maxdiff=fid,
                     fidelity_corr=float(np.corrcoef(p_rec, p)[0, 1]), n_context=len(idx[0]),
                     n_pres=int((t.y_train == 1).sum()), n_train=len(t.y_train), no_xy=no_xy, **sums,
                     **{"score_" + k: v for k, v in sc.items()})
            msg.append(f"{m} auc {sc['roc_auc']:.3f} neff {np.median(sums['neff']):.0f} fid {fid:.1e}")
            torch.cuda.empty_cache()
        print(f"{time.strftime('%H:%M:%S')} {t.key} n_ctx {len(idx[0])} q {len(t.y_test)} | " + " | ".join(msg)
              + f" | {time.time() - t0:.0f} s", flush=True)
        del sp
        torch.cuda.empty_cache()
    print("END", flush=True)


if __name__ == "__main__":
    main()
