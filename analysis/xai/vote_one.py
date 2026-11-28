"""Full vote vectors for a few survey sites of ONE species (for a map figure; companion to vote_maps.py, which
stores only per-site summaries). For each model and each chosen site: the weight every training record gets,
averaged over the 16 ensemble members (a record outside a member's context gets 0 from that member).

Sites are chosen by rule, not by eye: (1) the survey presence nearest the centroid of the survey presences;
(2) the survey absence with the most training presences within 25 km; (3) the survey absence farthest from any
training presence.

Usage: python vote_one.py --corpus uk --species 4T4PL [--models default per_dataset loo all_datasets rf]
Output: tabpfnsdm_runs/xai/votes_one/<corpus>__<species>.npz (temp-then-rename; skipped if it exists).
"""
import argparse
import os

import numpy as np
import torch

import vote_maps as vm
from vote_maps import DEV, P, SEED, WEIGHTS, XAI, Collector, Species, haversine, save_npz
from tabpfnsdm.ensemble import balanced_subsample_indices, fit_balanced_ensemble, predict_presence
from tabpfnsdm.tasks import load_tasks


class SiteCollector(Collector):
    def start(self, sp, idx, sites):
        self.active = dict(sp=sp, idx=idx, m=0, sites=torch.tensor(sites, device=DEV),
                           acc=torch.zeros(len(sites), len(sp.y), device=DEV, dtype=torch.float64))

    def on_call(self, module, tr, te, targets):
        a = self.active
        rows = torch.tensor(a["idx"][a["m"]], device=DEV)
        if tr.shape[1] != len(rows):
            raise RuntimeError("context rows do not match the member")
        w = module.attention_weights(tr.float(), te[:, a["sites"]].float())[0].double()   # (S, N), rows sum to 1
        if not torch.allclose(w.sum(1), torch.ones(len(a["sites"]), device=DEV, dtype=torch.float64), atol=1e-3):
            raise RuntimeError("vote weights do not sum to 1")
        a["acc"].index_add_(1, rows, w)
        a["m"] += 1


def rf_site_weights(sp, rf, sites):
    rows = torch.tensor(rf["ok_train"], device=DEV)
    pos = {int(s): i for i, s in enumerate(rf["ok_test"])}
    ntr = torch.tensor(rf["nodes_train"], device=DEV, dtype=torch.int32)
    nte = torch.tensor(rf["nodes_test"], device=DEV, dtype=torch.int32)
    inb = torch.tensor(rf["inbag"], device=DEV, dtype=torch.float64)
    out = torch.full((len(sites), len(sp.y)), float("nan"), device=DEV, dtype=torch.float64)
    p = np.full(len(sites), np.nan)
    for j, s in enumerate(sites):
        if int(s) not in pos:
            continue
        i = pos[int(s)]
        W = torch.zeros(ntr.shape[0], device=DEV, dtype=torch.float64)
        for t in range(ntr.shape[1]):
            mt = (ntr[:, t] == nte[i, t]).double() * inb[:, t]
            W += mt / mt.sum().clamp(min=1e-12)
        out[j] = 0
        out[j, rows] = W / ntr.shape[1]
        p[j] = rf["p_rf"][i]
    return out.cpu().numpy(), p


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--corpus", required=True)
    ap.add_argument("--species", required=True)
    ap.add_argument("--models", nargs="+", default=["default", "per_dataset", "loo", "all_datasets", "rf"])
    ap.add_argument("--members", type=int, default=16)
    a = ap.parse_args()
    cp = a.corpus
    od = os.path.join(XAI, "votes_one")
    os.makedirs(od, exist_ok=True)
    out = os.path.join(od, f"{cp}__{a.species}.npz")
    if os.path.exists(out):
        print("exists", out)
        return
    W = WEIGHTS
    wfile = {"default": None, "per_dataset": f"{W}/per_dataset_{cp}.pt", "loo": f"{W}/loo_{cp}.pt",
             "all_datasets": f"{W}/all_datasets.pt"}
    t = [x for x in load_tasks(os.path.join(XAI, "tasks", cp)) if str(x.species) == a.species]
    if len(t) != 1:
        raise SystemExit(f"{len(t)} tasks match {a.species}")
    t = t[0]
    sp = Species(t)
    ys = torch.tensor(t.y_test, device=DEV)
    pres_tr = sp.xy[sp.y == 1]
    d = haversine(sp.xys, pres_tr)                                  # (sites, training presences) km
    n25 = (d <= 25).sum(1)
    dmin = d.min(1).values
    del d
    lonlat = torch.tensor(t.test_xy, dtype=torch.float32, device=DEV)
    cen = lonlat[ys == 1].mean(0, keepdim=True)
    dc = haversine(torch.deg2rad(lonlat), torch.deg2rad(cen)).reshape(-1)      # one centroid: (sites, 1) -> (sites,)
    big = torch.tensor(float("inf"), device=DEV)
    s1 = int(torch.where(ys == 1, dc, big).argmin())
    s2 = int(torch.where(ys == 0, n25.float(), -big).argmax())
    s3 = int(torch.where(ys == 0, dmin, -big).argmax())
    sites = [s1, s2, s3]
    print(f"{t.key}: {len(sp.y)} training rows, {int((sp.y == 1).sum())} presences, {len(ys)} sites; chosen {sites} "
          f"occ {[int(ys[s]) for s in sites]} presences within 25 km {[int(n25[s]) for s in sites]}", flush=True)
    idx = balanced_subsample_indices(t.y_train, n_estimators=a.members, seed=SEED)
    col = SiteCollector()
    res = {}
    for m in a.models:
        if m == "rf":
            safe = "".join(c if c.isalnum() or c in "-_." else "_" for c in f"{t.source}__{t.species}")
            with torch.inference_mode():
                w, p = rf_site_weights(sp, np.load(os.path.join(XAI, "rf", cp, safe + ".npz")), sites)
        else:
            clf = fit_balanced_ensemble(t.X_train, t.y_train, idx, device=DEV, seed=SEED, weights=wfile[m])
            col.start(sp, idx, sites)
            pa = predict_presence(clf, t.X_test)
            r = col.finish()
            del clf
            if r["m"] != a.members:
                raise RuntimeError(f"{m}: {r['m']} decoder calls")
            w = (r["acc"] / a.members).cpu().numpy()
            p = pa[sites]
            torch.cuda.empty_cache()
        res["w_" + m] = w.astype(np.float32)
        res["p_" + m] = np.asarray(p, dtype=np.float64)
        yv = (t.y_train == 1)
        print(m, "sum", np.round(np.nansum(w, 1), 4), "presence vote", np.round(np.nansum(w * yv, 1), 3), "p", np.round(p, 3),
              "neff", np.round(np.exp(-np.nansum(w * np.log(w + 1e-30), 1)), 0), flush=True)
    save_npz(out, train_xy=t.train_xy, y_train=t.y_train, test_xy=t.test_xy, y_test=t.y_test, sites=np.array(sites),
             n_members=a.members, in_members=np.bincount(np.concatenate(idx), minlength=len(t.y_train)),
             models=np.array(a.models, dtype=str), **res)
    print("END", flush=True)


if __name__ == "__main__":
    main()
