"""Vote maps: the exact per-context-row weights behind TabPFN-3's survey predictions, and a random forest's
leaf-sharing weights on the same rows (xai prototype A; notes/2026-11-17_xai_brainstorm.md, ideas 1-3a).

TabPFN-3's classifier head (ManyClassDecoder) outputs log(sum_n w_n * onehot(y_n)): each survey site's prediction
is an attention-weighted vote over the context rows. The decoder's forward is wrapped so that, for each ensemble
member, the weights w (sites x context rows, mean over heads) are computed with the module's own
attention_weights() and summarised on the GPU; the full matrix is never stored.

Per species and model one .npz with per-site summaries (mean over members) and a faithfulness check (the
prediction rebuilt from the votes against predict_proba). Resumable: finished files are skipped; temp-then-rename.

Usage: python vote_maps.py --corpus czech --models default per_dataset loo all_datasets rf [--limit N]
"""
import argparse
import math
import os
import sys
import time

import numpy as np
import torch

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
from tabpfnsdm.ensemble import balanced_subsample_indices, combine_member_logits, fit_balanced_ensemble, predict_presence  # noqa: E402
from tabpfnsdm.finetuning import score  # noqa: E402
from tabpfnsdm.tasks import load_tasks  # noqa: E402

DEV = os.environ.get("TABPFNSDM_XAI_DEVICE", "cuda")   # "cpu" for the toy check
SEED = 32639
R_EARTH = 6371.0
LON, LAT = 0, 1   # the package's Task.train_xy / test_xy matrices are (lon, lat) by construction (tasks.py)
SUM_KEYS = ["vote_p", "neff", "neff_pres", "neff_abs", "top1", "dgeo_w", "dgeo_u", "dgeo_w_pres", "dgeo_u_pres",
            "sh10_w", "sh10_u", "sh50_w", "sh50_u", "sh250_w", "sh250_u", "env_w", "env_u",
            "dens_w_pres", "dens_u_pres", "contam_abs", "contam_u"]


def save_npz(path, **arrays):
    tmp = path[:-4] + ".tmp.npz"
    np.savez_compressed(tmp, **arrays)
    if os.path.getsize(tmp) == 0:
        raise OSError("empty write " + tmp)
    os.replace(tmp, path)


def haversine(a, b):
    """km between rows of a (c,2 lon,lat radians) and b (N,2)."""
    dlon = a[:, None, LON] - b[None, :, LON]
    dlat = a[:, None, LAT] - b[None, :, LAT]
    h = torch.sin(dlat / 2) ** 2 + torch.cos(a[:, None, LAT]) * torch.cos(b[None, :, LAT]) * torch.sin(dlon / 2) ** 2
    return 2 * R_EARTH * torch.asin(torch.clamp(h, 0, 1).sqrt())


class Species:
    """GPU copies of what the summaries need, for one task."""

    def __init__(self, t):
        self.t = t
        X = torch.tensor(t.X_train, dtype=torch.float32, device=DEV)
        mu = torch.nanmean(X, 0)
        Xc = torch.where(torch.isnan(X), mu, X)
        sd = Xc.std(0)
        sd = torch.where(sd > 0, sd, torch.ones_like(sd))
        self.Z = (Xc - mu) / sd
        Xs = torch.tensor(t.X_test, dtype=torch.float32, device=DEV)
        self.Zs = (torch.where(torch.isnan(Xs), mu, Xs) - mu) / sd
        self.y = torch.tensor(t.y_train, device=DEV)
        self.xy = torch.deg2rad(torch.tensor(t.train_xy, dtype=torch.float32, device=DEV))
        self.xys = torch.deg2rad(torch.tensor(t.test_xy, dtype=torch.float32, device=DEV))
        pres = self.xy[self.y == 1]
        n = len(self.y)
        dens = torch.zeros(n, device=DEV)
        near = torch.zeros(n, dtype=torch.bool, device=DEV)
        step = max(1, int(2e7 // max(1, len(pres))))
        for s in range(0, n, step):
            d = haversine(self.xy[s:s + step], pres)
            dens[s:s + step] = (d <= 25.0).sum(1)
            near[s:s + step] = (d <= 10.0).any(1)
        self.logdens = torch.log1p(dens)   # presences within 25 km of each training row (itself included if a presence)
        self.near_pres = near              # a presence within 10 km


def summarise(sp, w, rows, sites):
    """w: (c, N) non-negative weights summing to 1 over context rows `rows` (indices into the training table),
    for survey sites `sites`. Returns a dict of (c,) tensors and the (c, F) per-predictor squared differences."""
    w = w.float()
    y = (sp.y[rows] == 1).float()
    eps = 1e-30
    out = {}
    vp = w @ y
    out["vote_p"] = vp
    out["neff"] = torch.exp(-(w * torch.log(w + eps)).sum(1))
    wp = w * y
    wp = wp / (wp.sum(1, keepdim=True) + eps)
    wa = w * (1 - y)
    wa = wa / (wa.sum(1, keepdim=True) + eps)
    out["neff_pres"] = torch.exp(-(wp * torch.log(wp + eps)).sum(1))
    out["neff_abs"] = torch.exp(-(wa * torch.log(wa + eps)).sum(1))
    out["top1"] = w.max(1).values
    d = haversine(sp.xys[sites], sp.xy[rows])
    up = y / y.sum()
    out["dgeo_w"] = (w * d).sum(1)
    out["dgeo_u"] = d.mean(1)
    out["dgeo_w_pres"] = (wp * d).sum(1)
    out["dgeo_u_pres"] = d @ up
    for r in (10, 50, 250):
        m = (d <= r).float()
        out[f"sh{r}_w"] = (w * m).sum(1)
        out[f"sh{r}_u"] = m.mean(1)
    del d
    Z = sp.Z[rows]
    zs = sp.Zs[sites]
    env_w = w @ (Z ** 2) - 2 * zs * (w @ Z) + zs ** 2
    env_u = (Z ** 2).mean(0)[None, :] - 2 * zs * Z.mean(0)[None, :] + zs ** 2
    out["env_w"] = env_w.sum(1)
    out["env_u"] = env_u.sum(1)
    ld = sp.logdens[rows]
    out["dens_w_pres"] = wp @ ld
    out["dens_u_pres"] = (up @ ld).expand(len(sites))
    npz = sp.near_pres[rows].float() * (1 - y)
    out["contam_abs"] = wa @ npz
    out["contam_u"] = (npz.sum() / (1 - y).sum().clamp(min=1)).expand(len(sites))
    return out, env_w, env_u


class Collector:
    """Wraps ManyClassDecoder.forward; one call per ensemble member, in order."""

    def __init__(self):
        from tabpfn.architectures.tabpfn_v3 import ManyClassDecoder

        self.cls = ManyClassDecoder
        self.orig = ManyClassDecoder.forward
        self.active = None
        col = self

        def wrapped(module, train_embeddings, test_embeddings, targets, highest_target=None):
            if col.active is not None:
                col.on_call(module, train_embeddings, test_embeddings, targets)
            return col.orig(module, train_embeddings, test_embeddings, targets, highest_target=highest_target)

        ManyClassDecoder.forward = wrapped

    def start(self, sp, idx):
        M = len(sp.t.y_test)
        self.active = dict(sp=sp, idx=idx, m=0, sums={k: torch.zeros(M, device=DEV) for k in SUM_KEYS},
                           env_w=None, env_u=None, votes=[], flips=[], top=None)

    def on_call(self, module, tr, te, targets):
        a = self.active
        sp, m = a["sp"], a["m"]
        rows = torch.tensor(a["idx"][m], device=DEV)
        tg = targets.reshape(-1).long()
        ym = sp.y[rows].long()
        if tr.shape[0] != 1 or len(tg) != len(rows):
            raise RuntimeError(f"member {m}: decoder saw {tuple(tr.shape)} context rows, expected {len(rows)}")
        if torch.equal(tg, ym):
            flip = False
        elif torch.equal(tg, 1 - ym):
            flip = True
        else:
            raise RuntimeError(f"member {m}: decoder targets do not match the member's labels in order")
        M, N = te.shape[1], tr.shape[1]
        if M != len(sp.t.y_test):
            raise RuntimeError(f"member {m}: {M} query rows, expected {len(sp.t.y_test)}")
        step = max(1, int(1.2e8 // N))
        votes = torch.zeros(M, device=DEV)
        ew = eu = None
        for s in range(0, M, step):
            sites = torch.arange(s, min(M, s + step), device=DEV)
            w = module.attention_weights(tr.float(), te[:, s:s + step].float())[0]
            o, env_w, env_u = summarise(sp, w, rows, sites)
            for k in SUM_KEYS:
                a["sums"][k][sites] += o[k]
            votes[sites] = o["vote_p"]
            ew = env_w.sum(0) if ew is None else ew + env_w.sum(0)
            eu = env_u.sum(0) if eu is None else eu + env_u.sum(0)
            if m == 0:
                tk = torch.topk(w, min(20, N), dim=1)
                part = (rows[tk.indices].cpu().numpy(), tk.values.cpu().numpy())
                a["top"] = part if a["top"] is None else (np.vstack([a["top"][0], part[0]]), np.vstack([a["top"][1], part[1]]))
        a["env_w"] = ew if a["env_w"] is None else a["env_w"] + ew
        a["env_u"] = eu if a["env_u"] is None else a["env_u"] + eu
        a["votes"].append(votes.cpu().numpy())
        a["flips"].append(flip)
        a["m"] += 1

    def finish(self):
        a, self.active = self.active, None
        return a


def rf_weights_summary(sp, rf):
    """The forest's weights: for each tree, a site's weight goes to the in-bag training rows in its leaf, in
    proportion to their in-bag counts; averaged over trees (Lin & Jeon 2006)."""
    rows = torch.tensor(rf["ok_train"], device=DEV)
    sites_all = torch.tensor(rf["ok_test"], device=DEV)
    ntr = torch.tensor(rf["nodes_train"], device=DEV, dtype=torch.int32)
    nte = torch.tensor(rf["nodes_test"], device=DEV, dtype=torch.int32)
    inb = torch.tensor(rf["inbag"], device=DEV, dtype=torch.float32)
    N, T = ntr.shape
    M_all = len(sp.t.y_test)
    sums = {k: torch.full((M_all,), float("nan"), device=DEV) for k in SUM_KEYS}
    ew = eu = None
    step = max(1, int(3e7 // N))
    for s in range(0, len(sites_all), step):
        sites = sites_all[s:s + step]
        W = torch.zeros(len(sites), N, device=DEV)
        for t in range(T):
            mt = (nte[s:s + step, t][:, None] == ntr[None, :, t]).float() * inb[None, :, t]
            W += mt / mt.sum(1, keepdim=True).clamp(min=1e-12)
        W /= T
        o, env_w, env_u = summarise(sp, W, rows, sites)
        for k in SUM_KEYS:
            sums[k][sites] = o[k]
        ew = env_w.sum(0) if ew is None else ew + env_w.sum(0)
        eu = env_u.sum(0) if eu is None else eu + env_u.sum(0)
    p = np.full(M_all, np.nan)
    p[rf["ok_test"]] = rf["p_rf"]
    n = len(sites_all)
    return {k: v.cpu().numpy() for k, v in sums.items()}, (ew / n).cpu().numpy(), (eu / n).cpu().numpy(), p


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--corpus", required=True)
    ap.add_argument("--models", nargs="+", default=["default", "per_dataset", "loo", "all_datasets", "rf"])
    ap.add_argument("--members", type=int, default=16)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--donors", nargs="*", default=[],
                    help="other corpora whose per-dataset finetune is applied to this corpus (model name donor_<corpus>)")
    ap.add_argument("--out", default=os.path.join(XAI, "votes"))
    a = ap.parse_args()
    cp = a.corpus
    W = WEIGHTS
    wfile = {"default": None, "per_dataset": f"{W}/per_dataset_{cp}.pt", "loo": f"{W}/loo_{cp}.pt",
             "all_datasets": f"{W}/all_datasets.pt",
             # finetunes trained on the spatial presence-background hold-out task (2026-11-18)
             "ho_per_dataset": f"{W}/ho_per_dataset_{cp}.pt", "ho_loo": f"{W}/ho_loo_{cp}.pt",
             "ho_all_datasets": f"{W}/ho_all_datasets.pt"}
    for dn in a.donors:
        wfile[f"donor_{dn}"] = f"{W}/per_dataset_{dn}.pt"
    a.models = a.models + [f"donor_{dn}" for dn in a.donors if dn != cp]
    tasks = load_tasks(os.path.join(XAI, "tasks", cp))
    if a.limit:
        tasks = tasks[:a.limit]
    col = Collector()
    print(f"{cp}: {len(tasks)} species; models {a.models}", flush=True)
    for t in tasks:
        safe = "".join(c if c.isalnum() or c in "-_." else "_" for c in f"{t.source}__{t.species}")
        todo = [m for m in a.models if not os.path.exists(os.path.join(a.out, m, cp, safe + ".npz"))]
        if not todo:
            continue
        t0 = time.time()
        if t.train_xy is None or t.test_xy is None or len(np.unique(t.y_train)) < 2:
            print("skip", t.key, flush=True)
            continue
        sp = Species(t)
        idx = balanced_subsample_indices(t.y_train, n_estimators=a.members, seed=SEED)
        msg = []
        for m in todo:
            od = os.path.join(a.out, m, cp)
            os.makedirs(od, exist_ok=True)
            if m == "rf":
                rfp = os.path.join(XAI, "rf", cp, safe + ".npz")
                if not os.path.exists(rfp):
                    msg.append("rf: no node file")
                    continue
                with torch.inference_mode():
                    sums, ew, eu, p = rf_weights_summary(sp, np.load(rfp))
                ok = ~np.isnan(p)
                fid = float(np.corrcoef(p[ok], sums["vote_p"][ok])[0, 1]) if ok.sum() > 2 else float("nan")
                sc = score(t.y_test[ok], p[ok])
                save_npz(os.path.join(od, safe + ".npz"), occ=t.y_test, p=p, env_w_feat=ew, env_u_feat=eu,
                         features=np.array(t.features, dtype=str), fidelity_corr=fid, fidelity_maxdiff=np.nan,
                         n_context=len(t.y_train), n_pres=int((t.y_train == 1).sum()), **sums,
                         **{"score_" + k: v for k, v in sc.items()})
                msg.append(f"rf auc {sc['roc_auc']:.3f} fid {fid:.3f}")
                continue
            clf = fit_balanced_ensemble(t.X_train, t.y_train, idx, device=DEV, seed=SEED, weights=wfile[m])
            col.start(sp, idx)
            p = predict_presence(clf, t.X_test)
            res = col.finish()
            del clf
            if res["m"] != a.members:
                raise RuntimeError(f"{t.key} {m}: {res['m']} decoder calls for {a.members} members")
            # rebuild the prediction from the votes: member logits = log(clamp(vote, 1e-5) + 3e-5) per class
            v = np.stack(res["votes"])                                     # (members, sites) presence vote
            lg = np.stack([np.log(np.clip(1 - v, 1e-5, None) + 3e-5), np.log(np.clip(v, 1e-5, None) + 3e-5)], -1)
            # TabPFN balances by the class shares of the FULL training labels it was fitted on, not the member's
            p_rec = combine_member_logits(lg, [int((t.y_train == 0).sum()), int((t.y_train == 1).sum())])[:, 1]
            sums = {k: (x / a.members).cpu().numpy() for k, x in res["sums"].items()}
            nM = a.members * len(t.y_test)
            sc = score(t.y_test, p)
            fid = float(np.max(np.abs(p_rec - p)))
            save_npz(os.path.join(od, safe + ".npz"), occ=t.y_test, p=p, p_rec=p_rec,
                     env_w_feat=(res["env_w"] / nM).cpu().numpy(), env_u_feat=(res["env_u"] / nM).cpu().numpy(),
                     features=np.array(t.features, dtype=str), fidelity_maxdiff=fid,
                     fidelity_corr=float(np.corrcoef(p_rec, p)[0, 1]), flips=np.array(res["flips"]),
                     top_rows=res["top"][0], top_w=res["top"][1], member0_rows=idx[0],
                     n_context=len(idx[0]), n_pres=int((t.y_train == 1).sum()), **sums,
                     **{"score_" + k: v for k, v in sc.items()})
            msg.append(f"{m} auc {sc['roc_auc']:.3f} neff {np.median(sums['neff']):.0f} fid {fid:.1e}")
            torch.cuda.empty_cache()
        print(f"{time.strftime('%H:%M:%S')} {t.key} n_ctx {len(idx[0])} sites {len(t.y_test)} | " + " | ".join(msg)
              + f" | {time.time() - t0:.0f} s", flush=True)
        del sp
        torch.cuda.empty_cache()
    print("END", flush=True)


if __name__ == "__main__":
    main()
