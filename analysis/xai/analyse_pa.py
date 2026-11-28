"""Vote-broadening tests (2026-11-27, tabpfn-rev-orch): summarise vote_ctx.py outputs.
Usage: python analyse_pa.py <votes_root> <out_dir>
votes_root/<arm>/<source>/<model>/<species>.npz, arm in pb (presence-background context), pa (survey half A,
true absences), pbm (presence-background with presences cut to half A's count). Query sites are survey half B in
every arm. Writes pa_species.csv (one row per arm x source x species x model) and prints the comparisons.
"""
import glob
import os
import sys

import numpy as np
import pandas as pd

V, OUT = sys.argv[1], sys.argv[2]
os.makedirs(OUT, exist_ok=True)
rows = []
for f in sorted(glob.glob(os.path.join(V, "*", "*", "*", "*.npz"))):
    arm, src, model = f.replace("\\", "/").split("/")[-4:-1]
    z = np.load(f, allow_pickle=False)
    ok = ~np.isnan(z["neff"])
    g = lambda k: z[k][ok]
    med = lambda x: float(np.nanmedian(x)) if len(x) else np.nan
    rows.append(dict(arm=arm, source=src, species=os.path.basename(f)[:-4].split("__", 1)[1], model=model,
                     n_context=int(z["n_context"]), n_pres=int(z["n_pres"]), auc=float(z["score_roc_auc"]),
                     neff=med(g("neff")), top1=med(g("top1")), reach_geo=med(g("dgeo_w") / g("dgeo_u")),
                     reach_env=med(g("env_w") / g("env_u")), sh50_w=float(np.nanmean(g("sh50_w"))),
                     sh50_u=float(np.nanmean(g("sh50_u"))), fid=float(z["fidelity_maxdiff"])))
d = pd.DataFrame(rows)
d["neff_frac"] = d.neff / d.n_context
d["sh50_ratio"] = d.sh50_w / d.sh50_u
d["kind"] = np.where(d.source.str.match(r"^[A-F]_d\d\d$"), "sim_" + d.source.str[0], "real")
d.to_csv(os.path.join(OUT, "pa_species.csv"), index=False)
print(len(d), "rows; max fidelity error", d.fid.max())
pd.set_option("display.width", 250)
cols = ["auc", "neff", "neff_frac", "top1", "reach_geo", "reach_env", "sh50_w", "sh50_ratio"]
print("\nMedians by group, arm and model:")
print(d.groupby(["kind", "arm", "model"])[cols].median().round(3).to_string())

key = ["arm", "source", "species"]
rng = np.random.default_rng(1)


def boot_ratio(x, groups, n=2000):
    """median of log ratio, back-transformed, with a cluster (source) bootstrap of the mean log ratio."""
    x = np.asarray(x); groups = np.asarray(groups)
    ix = [np.flatnonzero(groups == s) for s in np.unique(groups)]
    bs = [np.mean(np.concatenate([x[rng.choice(i, len(i))] for i in ix])) for _ in range(n)]
    return np.exp(np.mean(x)), np.exp(np.percentile(bs, [2.5, 97.5])), float(np.mean(x > 0))


print("\n(1) Finetuned vs default, within each context arm: geometric-mean ratio of effective voters "
      "[95% CI, source bootstrap], share of species where it rises")
for kind in sorted(d.kind.unique()):
    dk = d[d.kind == kind]
    w = dk.pivot_table(index=key, columns="model", values="neff")
    for m in [c for c in w.columns if c != "default"]:
        for arm in ["pb", "pbm", "pa"]:
            x = np.log(w[m] / w["default"]).xs(arm, level="arm").dropna()
            if len(x) < 5:
                continue
            r, ci, up = boot_ratio(x.values, x.index.get_level_values("source"))
            print(f"  {kind:6s} {m:15s} {arm:4s} x{r:5.2f} [{ci[0]:.2f}, {ci[1]:.2f}] rises in {up:.2f}  n {len(x)}")

print("\n(2) Context: presence-absence (pa) vs matched presence-background (pbm), same model, same query sites: "
      "ratio of effective voters and of neff/context size, and reach_geo")
for kind in sorted(d.kind.unique()):
    dk = d[d.kind == kind]
    for v in ["neff", "neff_frac", "reach_geo", "reach_env", "sh50_ratio"]:
        w = dk.pivot_table(index=["source", "species", "model"], columns="arm", values=v)
        for m in sorted(dk.model.unique()):
            if not {"pa", "pbm"} <= set(w.columns):
                continue
            x = np.log(w.xs(m, level="model")["pa"] / w.xs(m, level="model")["pbm"]).replace([np.inf, -np.inf], np.nan).dropna()
            if len(x) < 5:
                continue
            r, ci, up = boot_ratio(x.values, x.index.get_level_values("source"))
            print(f"  {kind:6s} {v:10s} {m:15s} pa/pbm x{r:5.2f} [{ci[0]:.2f}, {ci[1]:.2f}] higher in {up:.2f}  n {len(x)}")

print("\n(3) ROC-AUC by context arm and model (mean):")
print(d.pivot_table(index=["kind", "model"], columns="arm", values="auc", aggfunc="mean").round(3).to_string())
