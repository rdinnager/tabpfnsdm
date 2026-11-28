"""Where do the finetunes gain? Survey sites by distance from the presence-only records (2026-11-28, tabpfn-rev-orch).

Asked by Russell after the vote-broadening tests: does the finetunes' gain, and their broader vote, sit at survey sites
far from the GBIF presences? Uses the pb arm of the vote tests (context = the full presence-background table, queries =
survey half B, xai/pa/tasks/pb and votes/pb), so every number is on half B.

Per survey site: distance (km, haversine) to the nearest presence-only record in the context; the same divided by the
species' median presence-to-nearest-presence spacing (d_rel); per model the prediction, effective voters (neff) and the
site's share of ROC-AUC: a presence scores the fraction of absences ranked below it, an absence the fraction of
presences ranked above it (both: higher = better), so species AUC = mean over presences = mean over absences, and the AUC gain of a finetune
splits exactly into the gains at its presences, or at its absences, by distance band.

Usage: python survey_dist.py --pa DIR --out DIR [--sources a,b] [--workers N]
Writes <out>/sites/<source>.csv.gz (one per source; resumable, temp-then-rename), then <out>/report.txt and
<out>/species.csv from all of them. Columns are selected by name.
"""
import argparse
import glob
import os
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd
from sklearn.neighbors import BallTree

R_KM = 6371.0088
ALIAS = {"own": "per_dataset", "all": "all_datasets"}  # the simulations' names for the paper's two finetunes
BANDS = [0, 5, 10, 25, 50, 100, 250, np.inf]
BAND_LAB = ["<5", "5-10", "10-25", "25-50", "50-100", "100-250", ">250"]


def auc_shares(y, p):
    """Per-site share of ROC-AUC (ties half; higher = better): presence = P(absence below), absence = P(presence above).
    Each averages to the species' ROC-AUC."""
    pres, absn = p[y == 1], p[y == 0]
    a_sorted, p_sorted = np.sort(absn), np.sort(pres)
    c = np.empty(len(p))
    lo = np.searchsorted(a_sorted, pres, "left"); hi = np.searchsorted(a_sorted, pres, "right")
    c[y == 1] = (lo + 0.5 * (hi - lo)) / len(absn)
    lo = np.searchsorted(p_sorted, absn, "left"); hi = np.searchsorted(p_sorted, absn, "right")
    c[y == 0] = (len(pres) - hi + 0.5 * (hi - lo)) / len(pres)
    return c


def one_source(job):
    pa, src, out = job
    dst = os.path.join(out, "sites", src + ".csv.gz")
    if os.path.exists(dst):
        return src, "exists"
    vdir = os.path.join(pa, "votes", "pb", src)
    models = sorted(os.listdir(vdir))
    rows = []
    for tf in sorted(glob.glob(os.path.join(pa, "tasks", "pb", src, "*.npz"))):
        key = os.path.basename(tf)
        t = np.load(tf, allow_pickle=True)
        y_tr, y = t["y_train"].astype(int), t["y_test"].astype(int)
        if len(np.unique(y)) < 2:
            continue
        P = np.radians(t["train_xy"][y_tr == 1][:, ::-1])  # (lat, lon)
        Q = np.radians(t["test_xy"][:, ::-1])
        tree = BallTree(P, metric="haversine")
        d = tree.query(Q, k=1)[0][:, 0] * R_KM
        nn = tree.query(P, k=2)[0][:, 1] * R_KM
        spacing = float(np.median(nn))
        n50 = tree.query_radius(Q, r=50 / R_KM, count_only=True)
        df = pd.DataFrame({"source": src, "species": str(t["species"]), "site": np.arange(len(y)), "occ": y,
                           "d_pres": d, "d_rel": d / max(spacing, 1e-3), "n_pres50": n50,
                           "spacing": spacing, "n_po": int(P.shape[0])})
        for m in models:
            vf = os.path.join(vdir, m, key)
            if not os.path.exists(vf):
                continue
            v = np.load(vf, allow_pickle=True)
            if not np.array_equal(v["occ"].astype(int), y):
                raise RuntimeError(f"{src} {key} {m}: vote file occ does not match the task")
            mm = ALIAS.get(m, m)
            df["p_" + mm] = v["p"]
            df["neff_" + mm] = v["neff"]
            df["c_" + mm] = auc_shares(y, v["p"])
        rows.append(df)
    if not rows:
        return src, "no species"
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    tmp = dst + ".tmp.csv.gz"
    pd.concat(rows).to_csv(tmp, index=False)
    os.replace(tmp, dst)
    return src, f"{len(rows)} species"


def kind(src):
    return "real" if "_d0" not in src else "sim_" + src.split("_")[0]


def boot_ci(fn, sp_groups, n=300, seed=1):
    """Species-bootstrap 95 % interval of fn(list of per-species frames)."""
    rng = np.random.default_rng(seed)
    keys = list(sp_groups)
    est = [fn([sp_groups[keys[i]] for i in rng.integers(0, len(keys), len(keys))]) for _ in range(n)]
    return np.nanpercentile(est, [2.5, 97.5])


def report(out):
    s = pd.concat([pd.read_csv(f) for f in sorted(glob.glob(os.path.join(out, "sites", "*.csv.gz")))])
    s["kind"] = s["source"].map(kind)
    s["band"] = pd.cut(s["d_pres"], BANDS, labels=BAND_LAB, right=False)
    L = []
    w = L.append
    w("Survey sites by distance from the presence-only records (pb context, survey half B). tabpfn-rev-orch 2026-11-28")
    w(f"{s.groupby(['kind']).species.nunique().to_dict()} species; {len(s):,} survey sites\n")

    ## 1. how far the survey lies from the PO records, per data group / corpus
    w("== 1. Distance (km) from survey site to nearest presence-only record: median [IQR]; share > 50 km; share > 100 km")
    g = s.assign(grp=np.where(s["kind"] == "real", s["source"], s["kind"]))
    for (grp, occ), x in g.groupby(["grp", "occ"]):
        q = x["d_pres"].quantile([.25, .5, .75]).round(1).tolist()
        w(f"  {grp:14s} {'pres' if occ else 'abs '} n {len(x):7d}  {q[1]:7.1f} [{q[0]:.1f}, {q[2]:.1f}]  "
          f">50: {np.mean(x['d_pres'] > 50):.3f}  >100: {np.mean(x['d_pres'] > 100):.3f}")

    ## 2. where the AUC gain lives: per band, the band's contribution to species ΔAUC, averaged over species
    comps = [("per_dataset", "default"), ("all_datasets", "default"), ("ho_per_dataset", "default"),
             ("ft_pb_spatial", "default"), ("ft_pa_random", "default"), ("ft_pa_spatial", "default"),
             ("ft_pb_random", "default")]
    w("\n== 2. ΔAUC (finetune − default) split by distance band of the survey ABSENCES (rows sum to the mean ΔAUC),")
    w("   and the mean change in an absence's AUC share within the band (positive = more presences ranked above it = better).")
    w("   Same with PRESENCES: contribution of each band of survey presences.")
    for k, x in s.groupby("kind"):
        for ft, base in comps:
            if "c_" + ft not in x or x["c_" + ft].isna().all():
                continue
            x2 = x.dropna(subset=["c_" + ft, "c_" + base])
            sp = {key: v for key, v in x2.groupby(["source", "species"])}
            for occ, nm in [(0, "absences"), (1, "presences")]:
                def contrib(groups, occ=occ):
                    out = np.zeros(len(BAND_LAB))
                    for v in groups:
                        z = v[v["occ"] == occ]
                        dc = (z["c_" + ft] - z["c_" + base]).to_numpy()
                        out += np.bincount(z["band"].cat.codes, weights=dc, minlength=len(BAND_LAB)) / len(z)
                    return out / len(groups)
                tot = contrib(list(sp.values()))
                lo_hi = boot_ci(lambda gr: contrib(gr).sum(), sp, n=200)
                share = x2[x2["occ"] == occ]["band"].value_counts(normalize=True).reindex(BAND_LAB).fillna(0)
                w(f"  {k:6s} {ft:15s} {nm:9s} ΔAUC {tot.sum():+.4f} [{lo_hi[0]:+.4f}, {lo_hi[1]:+.4f}] | "
                  + "  ".join(f"{b}:{c:+.4f}({sh:.2f})" for b, c, sh in zip(BAND_LAB, tot, share)))
            ## mean per-site change in AUC share of absences within band, and log neff ratio within band
            z = x2[x2["occ"] == 0]
            dc = (z["c_" + ft] - z["c_" + base]).groupby(z["band"], observed=False).mean()
            ln = (np.log(z["neff_" + ft]) - np.log(z["neff_" + base])).groupby(z["band"], observed=False).mean()
            w(f"  {'':6s} {ft:15s} absences: mean Δshare  " + "  ".join(f"{b}:{v:+.3f}" for b, v in dc.items()))
            w(f"  {'':6s} {ft:15s} absences: neff ratio    " + "  ".join(f"{b}:×{np.exp(v):.2f}" for b, v in ln.items()))
            z = x2[x2["occ"] == 1]
            ln = (np.log(z["neff_" + ft]) - np.log(z["neff_" + base])).groupby(z["band"], observed=False).mean()
            w(f"  {'':6s} {ft:15s} presences: neff ratio   " + "  ".join(f"{b}:×{np.exp(v):.2f}" for b, v in ln.items()))

    ## 3. species level
    w("\n== 3. Species level: survey geometry against the per-dataset finetune's ΔAUC and its log neff ratio")
    rows = []
    for (src, spn), v in s.groupby(["source", "species"]):
        a, p = v[v["occ"] == 0], v[v["occ"] == 1]
        r = {"source": src, "species": spn, "kind": kind(src), "n_po": v["n_po"].iloc[0],
             "spacing_km": v["spacing"].iloc[0], "n_abs": len(a), "n_pres": len(p),
             "abs_med_km": a["d_pres"].median(), "pres_med_km": p["d_pres"].median(),
             "abs_far50": np.mean(a["d_pres"] > 50), "pres_far50": np.mean(p["d_pres"] > 50),
             "abs_med_rel": a["d_rel"].median(), "pres_med_rel": p["d_rel"].median(),
             "sep_ratio": (a["d_pres"].median() + 1) / (p["d_pres"].median() + 1)}
        for m in ["default", "per_dataset", "all_datasets", "ho_per_dataset", "ft_pb_spatial", "ft_pa_random"]:
            if "c_" + m in v and v["c_" + m].notna().all():
                r["auc_" + m] = p["c_" + m].mean()
                r["lneff_" + m] = np.log(v["neff_" + m]).mean()
        rows.append(r)
    sp = pd.DataFrame(rows)
    sp["dauc_pd"] = sp["auc_per_dataset"] - sp["auc_default"]
    sp["dauc_all"] = sp["auc_all_datasets"] - sp["auc_default"]
    sp["lnr_pd"] = sp["lneff_per_dataset"] - sp["lneff_default"]
    sp["lnr_all"] = sp["lneff_all_datasets"] - sp["lneff_default"]
    tmp = os.path.join(out, "species.tmp.csv"); sp.to_csv(tmp, index=False); os.replace(tmp, os.path.join(out, "species.csv"))
    feats = ["abs_med_km", "pres_med_km", "abs_far50", "pres_far50", "abs_med_rel", "pres_med_rel", "sep_ratio",
             "n_po", "auc_default"]
    for k, x in sp.groupby("kind"):
        w(f"  -- {k} ({len(x)} species). Spearman rho, pooled | within source (ranks demeaned by source)")
        for resp in ["dauc_pd", "lnr_pd", "dauc_all", "lnr_all"]:
            cells = []
            for f in feats:
                xx = x[[f, resp, "source"]].dropna()
                rp = xx[f].rank().corr(xx[resp].rank())
                rk = xx.assign(a=xx[f].rank(), b=xx[resp].rank())
                rk["a"] -= rk.groupby("source")["a"].transform("mean"); rk["b"] -= rk.groupby("source")["b"].transform("mean")
                cells.append(f"{f} {rp:+.2f}|{rk['a'].corr(rk['b']):+.2f}")
            w(f"    {resp:9s} " + "  ".join(cells))
        if k == "real":
            w("  -- real, per corpus: medians; ΔAUC and neff ratio of the per-dataset finetune")
            c = x.groupby("source").agg(n=("species", "size"), abs_med_km=("abs_med_km", "median"),
                                         pres_med_km=("pres_med_km", "median"), abs_far50=("abs_far50", "median"),
                                         pres_far50=("pres_far50", "median"), sep_ratio=("sep_ratio", "median"),
                                         dauc_pd=("dauc_pd", "mean"), nr_pd=("lnr_pd", lambda z: np.exp(z.mean())),
                                         dauc_all=("dauc_all", "mean"))
            w(c.round(3).to_string())
            for f in ["abs_med_km", "pres_med_km", "abs_far50", "pres_far50", "sep_ratio"]:
                w(f"    corpus-level Spearman {f}: ΔAUC {c[f].corr(c['dauc_pd'], method='spearman'):+.2f}, "
                  f"neff ratio {c[f].corr(c['nr_pd'], method='spearman'):+.2f} (n {len(c)})")
            ## quartiles of absence distance, ΔAUC per quartile (within source quartiles)
            x = x.copy()
            x["q_abs"] = x.groupby("source")["abs_med_rel"].transform(lambda z: pd.qcut(z.rank(method="first"), 4, labels=False))
            w("  -- real, within-source quartile of median absence distance (relative): mean ΔAUC pd / all, neff ratio pd")
            w(x.groupby("q_abs").agg(n=("species", "size"), abs_med_km=("abs_med_km", "median"),
                                     dauc_pd=("dauc_pd", "mean"), dauc_all=("dauc_all", "mean"),
                                     nr_pd=("lnr_pd", lambda z: np.exp(z.mean()))).round(3).to_string())
    txt = "\n".join(L)
    tmp = os.path.join(out, "report.tmp.txt")
    with open(tmp, "w") as fh:
        fh.write(txt + "\n")
    os.replace(tmp, os.path.join(out, "report.txt"))
    print(txt)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pa", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--sources", default="")
    ap.add_argument("--workers", type=int, default=4)
    a = ap.parse_args()
    srcs = a.sources.split(",") if a.sources else sorted(os.listdir(os.path.join(a.pa, "votes", "pb")))
    with ProcessPoolExecutor(a.workers) as ex:
        for src, msg in ex.map(one_source, [(a.pa, s, a.out) for s in srcs]):
            print(src, msg, flush=True)
    report(a.out)


if __name__ == "__main__":
    main()
