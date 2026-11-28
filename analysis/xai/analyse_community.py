"""PR-AUC and community-level metrics against recording effort (local, CPU), from the full 16-member predictions
stored in the vote files and the site tables from export_sites.py.
Usage: python analyse_community.py <votes_dir> <sites_dir> <out_dir>
Per species x model: ROC-AUC, PR-AUC, calibration slope, and the dependence of the presence logit on site effort
with the survey label held fixed. Per corpus x model, over the validation species of the corpus:
  predicted richness of a site = mean prediction over species; observed richness = mean survey label;
  their rank correlation; the dependence of predicted richness on effort with observed richness held fixed;
  and the within-site ranking of species (mean ROC-AUC across species at a site), which a bias shared by all
  species cannot change."""
import glob
import os
import sys

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.metrics import average_precision_score, roc_auc_score

V, SD, OUT = sys.argv[1], sys.argv[2], sys.argv[3]
pd.set_option("display.width", 250)
EFF = {"target_group": "effort_target_group", "reptile": "effort_reptile"}


def resid(a, X):
    X = np.column_stack([np.ones(len(a))] + list(X))
    return a - X @ np.linalg.lstsq(X, a, rcond=None)[0]


def pcorr(a, b, covs):
    ra, rb = resid(a, covs), resid(b, covs)
    den = np.sqrt((ra ** 2).sum() * (rb ** 2).sum())
    return float((ra * rb).sum() / den) if den > 0 else np.nan


def slope_sd(a, e, covs):
    """coefficient of e in a ~ covs + e, in SDs of a per unit of e."""
    X = np.column_stack([np.ones(len(a))] + list(covs) + [e])
    return float(np.linalg.lstsq(X, a, rcond=None)[0][-1] / a.std()) if a.std() > 0 else np.nan


def cal_slope(y, z):
    from sklearn.linear_model import LogisticRegression
    try:
        return float(LogisticRegression(C=1e8, max_iter=500).fit(z[:, None], y).coef_[0, 0])
    except Exception:
        return np.nan


def safe(s):
    return "".join(c if c.isalnum() or c in "-_." else "_" for c in s)


sp_rows, com_rows = [], []
for sf in sorted(glob.glob(os.path.join(SD, "*.csv.gz"))):
    cp = os.path.basename(sf)[:-7]
    S = pd.read_csv(sf, dtype={"species": str})
    S["key"] = S.lon.round(5).astype(str) + "_" + S.lat.round(5).astype(str)
    nsp = S.species.nunique()
    models = sorted(m for m in os.listdir(V) if os.path.isdir(os.path.join(V, m, cp)))
    for m in models:
        parts = []
        for sp, g in S.groupby("species", sort=False):
            f = os.path.join(V, m, cp, safe(f"{cp}__{sp}") + ".npz")
            if not os.path.exists(f):
                continue
            z = np.load(f, allow_pickle=False)
            if len(z["p"]) != len(g) or not np.array_equal(z["occ"], g.occ.to_numpy()):
                raise RuntimeError(f"site order mismatch {cp} {sp} {m}")
            g = g.assign(p=z["p"])
            g = g[np.isfinite(g.p)]
            pc = np.clip(g.p, 1e-4, 1 - 1e-4)
            g = g.assign(z=np.log(pc / (1 - pc)))
            parts.append(g)
            y = g.occ.to_numpy()
            if y.min() == y.max():
                continue
            r = dict(corpus=cp, species=sp, model=m, n_sites=len(g), prev=y.mean(), roc_auc=roc_auc_score(y, g.p),
                     pr_auc=average_precision_score(y, g.p), cal_slope=cal_slope(y, g.z.to_numpy()))
            for en, col in EFF.items():
                e = g[col].to_numpy()
                ok = np.isfinite(e)
                if ok.sum() > 20 and e[ok].std() > 0:
                    r["r_" + en] = pcorr(g.z.to_numpy()[ok], e[ok], [y[ok]])
                    r["b_" + en] = slope_sd(g.z.to_numpy()[ok], e[ok], [y[ok]])
            sp_rows.append(r)
        if not parts:
            continue
        D = pd.concat(parts)
        ns = D.species.nunique()
        A = D.groupby("key").agg(n=("p", "size"), pred=("p", "mean"), predz=("z", "mean"), obs=("occ", "mean"),
                                 e_target_group=("effort_target_group", "first"), e_reptile=("effort_reptile", "first"))
        A = A[(A.n >= 0.9 * ns) | (A.n >= 20)]      # all (or nearly all) species, or at least 20 where sites differ by species
        r = dict(corpus=cp, model=m, n_species=ns, n_sites=len(A), obs_richness_mean=float(A.obs.mean() * ns),
                 rho_richness=spearmanr(A.pred, A.obs).statistic, rho_richness_z=spearmanr(A.predz, A.obs).statistic)
        for en in EFF:
            e = A["e_" + en].to_numpy()
            ok = np.isfinite(e)
            if ok.sum() > 20 and e[ok].std() > 0:
                r["rich_r_" + en] = pcorr(A.pred.to_numpy()[ok], e[ok], [A.obs.to_numpy()[ok]])
                r["rich_b_" + en] = slope_sd(A.pred.to_numpy()[ok], e[ok], [A.obs.to_numpy()[ok]])
                r["richz_r_" + en] = pcorr(A.predz.to_numpy()[ok], e[ok], [A.obs.to_numpy()[ok]])
                r["obs_r_" + en] = float(np.corrcoef(A.obs.to_numpy()[ok], e[ok])[0, 1])
        Dk = D[D.key.isin(A.index)]
        aucs = []
        for _, g in Dk.groupby("key"):
            y = g.occ.to_numpy()
            if 0 < y.sum() < len(y):
                aucs.append(roc_auc_score(y, g.p))
        r["within_site_auc"] = float(np.mean(aucs)) if aucs else np.nan
        r["n_sites_mixed"] = len(aucs)
        com_rows.append(r)
    print(cp, nsp, "species;", len(models), "models", flush=True)
SP, CM = pd.DataFrame(sp_rows), pd.DataFrame(com_rows)
SP.to_csv(os.path.join(OUT, "community_species.csv"), index=False)
CM.to_csv(os.path.join(OUT, "community_corpus.csv"), index=False)
MO = ["rf", "default", "per_dataset", "loo", "all_datasets"]
print("\n== Species level (full predictions), medians over species")
print(SP[SP.model.isin(MO)].groupby("model")[[c for c in ["roc_auc", "pr_auc", "cal_slope", "r_target_group", "b_target_group",
                                                           "r_reptile"] if c in SP.columns]]   # r_reptile: only with the reptile records
      .median().reindex(MO).round(3).to_string())
w = SP[SP.model.isin(MO)].pivot_table(index=["corpus", "species"], columns="model",
                                      values=["roc_auc", "pr_auc", "cal_slope", "r_target_group", "b_target_group", "prev"])
print("\n== Does the change in effort dependence go with the change in each metric? (species within corpus, Spearman;"
      " d = finetune minus default; effort dependence = |partial correlation|, target-group effort)")
for m in ["per_dataset", "loo", "all_datasets"]:
    x = pd.DataFrame({"d_eff": w["r_target_group"][m].abs() - w["r_target_group"]["default"].abs(),
                      "d_eff_signed": w["r_target_group"][m] - w["r_target_group"]["default"],
                      "d_roc": w["roc_auc"][m] - w["roc_auc"]["default"], "d_pr": w["pr_auc"][m] - w["pr_auc"]["default"],
                      "d_logpr": np.log(w["pr_auc"][m] / w["pr_auc"]["default"]),
                      "d_mis": np.log(w["cal_slope"][m].clip(0.05, 20)).abs() - np.log(w["cal_slope"]["default"].clip(0.05, 20)).abs()}).dropna()
    xc = x - x.groupby(level=0).transform("mean")
    print(f"  {m:13s} n {len(x)}: |effort| vs ROC {spearmanr(xc.d_eff, xc.d_roc).statistic:+.2f}, vs PR-AUC {spearmanr(xc.d_eff, xc.d_pr).statistic:+.2f}, "
          f"vs log PR-AUC {spearmanr(xc.d_eff, xc.d_logpr).statistic:+.2f}, vs miscalibration {spearmanr(xc.d_eff, xc.d_mis).statistic:+.2f} | signed effort vs ROC "
          f"{spearmanr(xc.d_eff_signed, xc.d_roc).statistic:+.2f}, vs PR-AUC {spearmanr(xc.d_eff_signed, xc.d_pr).statistic:+.2f}, "
          f"vs log PR-AUC {spearmanr(xc.d_eff_signed, xc.d_logpr).statistic:+.2f}")
x = SP[SP.model == "default"].copy()
x["absr"] = x.r_target_group.abs()
x["mis"] = np.log(x.cal_slope.clip(0.05, 20)).abs()
cols = ["absr", "r_target_group", "roc_auc", "pr_auc", "mis"]
xc = x[cols] - x.groupby("corpus")[cols].transform("mean")
print("  default, levels within corpus: |effort| vs ROC %+.2f, PR-AUC %+.2f, miscalibration %+.2f; signed effort vs ROC %+.2f, PR-AUC %+.2f" % tuple(
    spearmanr(xc[a], xc[b], nan_policy="omit").statistic for a, b in
    [("absr", "roc_auc"), ("absr", "pr_auc"), ("absr", "mis"), ("r_target_group", "roc_auc"), ("r_target_group", "pr_auc")]))
print("\n== Community level, by corpus and model")
C = CM[CM.model.isin(MO)]
for v in ["rho_richness", "rich_r_target_group", "rich_b_target_group", "richz_r_target_group", "rich_r_reptile", "within_site_auc"]:
    print("\n", v)
    t = C.pivot_table(index="corpus", columns="model", values=v)[MO]
    t["n_species"] = C.groupby("corpus").n_species.first()
    t["n_sites"] = C.groupby("corpus").n_sites.first()
    print(t.round(3).to_string())
    big = t[t.n_species >= 14]
    print("  median, corpora with >= 14 species:", big[MO].median().round(3).to_dict())
    print("  mean, same corpora:", big[MO].mean().round(3).to_dict())
print("\nobserved richness vs effort (corr):",
      CM[CM.model == "default"].set_index("corpus")[["obs_r_target_group", "obs_r_reptile"]].round(2).to_dict())
ms = SP[SP.model.isin(MO)].groupby(["corpus", "model"]).r_target_group.mean().unstack()[MO]
print("\nMean per-species effort dependence (partial r) by corpus, for comparison with the richness one:")
print(ms.round(3).to_string())
