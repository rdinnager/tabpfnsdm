"""Species richness from thresholded predictions, against observed richness and recording effort (local, CPU).
Input: the per-corpus tables from export_sitepreds.R (species x site, survey label y, predictions p_<model>).
Usage: python analyse_richness.py <sitepreds_dir> <out_dir>

Per species and model a presence/absence threshold is chosen on one half of the survey sites (the threshold with
the largest sensitivity + specificity) and applied to the other half, and the reverse, so every site gets an
out-of-sample presence/absence call. The split of sites into halves is random and shared by all species of a
corpus. Predicted richness of a site = number of species called present; observed richness = number present in
the survey, over the same species. A species with only one class in a calibration half is left out of that half's
sums (both predicted and observed).

Two species sets per corpus:
  set-aside  - the species no finetune trained on; every model
  all        - every species of the corpus; default TabPFN and the classical models (never trained on any species)
Sites kept: at least 90% of the set's species evaluated there, or at least 20 species."""
import glob
import os
import sys

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

SP, OUT = sys.argv[1], sys.argv[2]
# threshold rule: "tss" = largest sensitivity + specificity (default); "prev" = prevalence matching, the threshold
# at which the share of calibration sites called present equals the species' observed prevalence there
RULE = sys.argv[3] if len(sys.argv) > 3 else "tss"
assert RULE in ("tss", "prev")
SUFFIX = "" if RULE == "tss" else "_" + RULE
SEED = 32639
pd.set_option("display.width", 260)
CLASSICAL = ["default", "rf", "gam", "maxnet", "mlp"]
FT = ["per_dataset", "loo", "all_datasets"]


def best_threshold(p, y):
    """Threshold t (call present when p >= t) maximising sensitivity + specificity; None if one class only."""
    npos, nneg = y.sum(), len(y) - y.sum()
    if npos == 0 or nneg == 0:
        return None
    o = np.argsort(-p, kind="stable")
    ps, ys = p[o], y[o]
    if RULE == "prev":
        # call present the npos highest predictions; ties at the cut are all called present
        return float(ps[int(npos) - 1])
    tp, fp = np.cumsum(ys), np.cumsum(1 - ys)
    last = np.r_[ps[1:] != ps[:-1], True]                 # evaluate only at the end of a run of tied values
    tss = np.where(last, tp / npos - fp / nneg, -np.inf)
    return float(ps[int(np.argmax(tss))])


def resid(a, x):
    X = np.column_stack([np.ones(len(a)), x])
    return a - X @ np.linalg.lstsq(X, a, rcond=None)[0]


def pcorr(a, b, c):
    ra, rb = resid(a, c), resid(b, c)
    d = np.sqrt((ra ** 2).sum() * (rb ** 2).sum())
    return float((ra * rb).sum() / d) if d > 0 else np.nan


rows, site_tabs = [], []
for f in sorted(glob.glob(os.path.join(SP, "*.csv.gz"))):
    cp = os.path.basename(f)[:-7]
    D = pd.read_csv(f, dtype={"species": str})
    D["key"] = D.lon.round(5).astype(str) + "_" + D.lat.round(5).astype(str)
    keys = np.sort(D.key.unique())
    fold_of = pd.Series(np.random.default_rng(SEED).permutation(len(keys)) % 2, index=keys)
    D["fold"] = fold_of.reindex(D.key).to_numpy()
    eff = D.groupby("key")[["effort_target_group", "effort_reptile"]].first()
    for sset in ("set-aside", "all"):
        d = D[D.role != "finetune"] if sset == "set-aside" else D
        models = [m for m in (CLASSICAL + FT if sset == "set-aside" else CLASSICAL) if "p_" + m in d and d["p_" + m].notna().any()]
        nsp = d.species.nunique()
        if nsp < 2:
            continue
        for m in models:
            dm = d[d["p_" + m].notna()]
            calls = np.full(len(dm), np.nan)
            pos = {s: ix for s, ix in dm.groupby("species", sort=False).indices.items()}
            pv, yv, fv = dm["p_" + m].to_numpy(), dm.y.to_numpy(), dm.fold.to_numpy()
            dropped = 0
            for s, ix in pos.items():
                for cal in (0, 1):
                    c, e = ix[fv[ix] == cal], ix[fv[ix] != cal]
                    t = best_threshold(pv[c], yv[c]) if len(c) else None
                    if t is None:
                        dropped += 1
                        continue
                    calls[e] = pv[e] >= t
            dm = dm.assign(call=calls)
            dm = dm[np.isfinite(dm.call)]
            A = dm.groupby("key").agg(n=("call", "size"), pred=("call", "sum"), obs=("y", "sum"), soft=("p_" + m, "mean"))
            A = A[(A.n >= 0.9 * nsp) | (A.n >= 20)].join(eff)
            if len(A) < 20:
                continue
            r = dict(corpus=cp, species_set=sset, model=m, n_species=nsp, n_sites=len(A), species_halves_dropped=dropped,
                     obs_mean=A.obs.mean(), pred_mean=A.pred.mean(), ratio=A.pred.mean() / max(A.obs.mean(), 1e-9),
                     rmse=float(np.sqrt(((A.pred - A.obs) ** 2).mean())),
                     spearman=spearmanr(A.pred, A.obs).statistic, pearson=float(np.corrcoef(A.pred, A.obs)[0, 1]),
                     spearman_soft=spearmanr(A.soft, A.obs).statistic)
            for en in ("target_group", "reptile"):
                e = A["effort_" + en].to_numpy()
                ok = np.isfinite(e)
                if ok.sum() > 20 and e[ok].std() > 0:
                    r["effort_r_" + en] = pcorr(A.pred.to_numpy()[ok], e[ok], A.obs.to_numpy()[ok])
                    r["error_effort_r_" + en] = float(np.corrcoef((A.pred - A.obs).to_numpy()[ok], e[ok])[0, 1])
                    r["obs_effort_r_" + en] = float(np.corrcoef(A.obs.to_numpy()[ok], e[ok])[0, 1])
            rows.append(r)
            site_tabs.append(A.reset_index().assign(corpus=cp, species_set=sset, model=m)[
                ["corpus", "species_set", "model", "key", "n", "pred", "obs", "effort_target_group"]])
    print(cp, "done", flush=True)
R = pd.DataFrame(rows)
R.to_csv(os.path.join(OUT, f"richness{SUFFIX}_corpus.csv"), index=False)
pd.concat(site_tabs).to_csv(os.path.join(OUT, f"richness{SUFFIX}_sites.csv.gz"), index=False, compression="gzip")
for sset, mo in (("set-aside", CLASSICAL + FT), ("all", CLASSICAL)):
    r = R[R.species_set == sset]
    if r.empty:
        continue
    print(f"\n================ species set: {sset}")
    info = r.groupby("corpus")[["n_species", "n_sites", "obs_mean"]].first()
    print(info.round(2).to_string())
    big = info.index[info.n_species >= 14]
    for v in ["spearman", "pearson", "ratio", "rmse", "effort_r_target_group", "error_effort_r_target_group", "effort_r_reptile", "spearman_soft"]:
        t = r.pivot_table(index="corpus", columns="model", values=v)[[m for m in mo if m in set(r.model)]]
        print(f"\n{v}")
        print(t.round(3).to_string())
        print("  median, corpora with >= 14 species:", t.loc[t.index.intersection(big)].median().round(3).to_dict())
