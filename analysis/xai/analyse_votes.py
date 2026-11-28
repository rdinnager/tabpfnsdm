"""Species-level tables from the vote-map files (local, CPU). Usage: python analyse_votes.py <votes_dir> <out_dir>
Writes species_votes.csv (one row per corpus x species x model) and prints the summaries used in the note."""
import glob
import os
import sys

import numpy as np
import pandas as pd

V, OUT = sys.argv[1], sys.argv[2]
os.makedirs(OUT, exist_ok=True)
rows, feat = [], []
for f in sorted(glob.glob(os.path.join(V, "*", "*", "*.npz"))):
    model, corpus = f.replace("\\", "/").split("/")[-3:-1]
    z = np.load(f, allow_pickle=False)
    ok = ~np.isnan(z["neff"])
    occ = z["occ"][ok] == 1
    g = lambda k: z[k][ok]
    med = lambda x: float(np.median(x)) if len(x) else np.nan
    r = dict(corpus=corpus, species=os.path.basename(f)[:-4].split("__", 1)[1], model=model,
             n_sites=int(ok.sum()), prev=float(occ.mean()), n_context=int(z["n_context"]), n_pres=int(z["n_pres"]),
             auc=float(z["score_roc_auc"]), slope=float(z["score_calibration_slope"]),
             fid_max=float(z["fidelity_maxdiff"]), fid_corr=float(z["fidelity_corr"]),
             neff=med(g("neff")), neff_pres=med(g("neff_pres")), neff_abs=med(g("neff_abs")), top1=med(g("top1")),
             neff_at_pres=med(g("neff")[occ]), neff_at_abs=med(g("neff")[~occ]),
             reach_geo=med(g("dgeo_w") / g("dgeo_u")), reach_geo_pres=med(g("dgeo_w_pres") / g("dgeo_u_pres")),
             dgeo_w=med(g("dgeo_w")), dgeo_w_pres=med(g("dgeo_w_pres")),
             reach_env=med(g("env_w") / g("env_u")),
             sh10_w=float(np.mean(g("sh10_w"))), sh10_u=float(np.mean(g("sh10_u"))),
             sh50_w=float(np.mean(g("sh50_w"))), sh50_u=float(np.mean(g("sh50_u"))),
             blanket=float(np.mean(g("sh10_u") > 0)),
             dens_tilt=float(np.mean(g("dens_w_pres") - g("dens_u_pres"))),
             contam_abs=float(np.mean(g("contam_abs"))), contam_u=float(np.mean(g("contam_u"))),
             contam_abs_at_pres=float(np.mean(g("contam_abs")[occ])) if occ.any() else np.nan,
             vote_sd=float(np.std(g("vote_p"))))
    rows.append(r)
    ew, eu = z["env_w_feat"], z["env_u_feat"]
    for j, name in enumerate(z["features"]):
        feat.append(dict(corpus=corpus, species=r["species"], model=model, feature=str(name),
                         ratio=float(ew[j] / eu[j]) if eu[j] > 0 else np.nan))
d = pd.DataFrame(rows)
d["neff_frac"] = d.neff / d.n_context
d.to_csv(os.path.join(OUT, "species_votes.csv"), index=False)
pd.DataFrame(feat).to_csv(os.path.join(OUT, "feature_reach.csv"), index=False)
print(len(d), "rows;", d.groupby("model").size().to_dict())
tab = d[d.model != "rf"]
print("fidelity (TabPFN models): max |p_rebuilt - p| over all species =", tab.fid_max.max(), "; min corr =", tab.fid_corr.min())
print("RF: corr(vote, predict prob) median", d[d.model == "rf"].fid_corr.median(), "min", d[d.model == "rf"].fid_corr.min())
cols = ["auc", "slope", "neff", "neff_frac", "top1", "reach_geo", "reach_geo_pres", "reach_env", "sh10_w", "sh10_u", "sh50_w",
        "dens_tilt", "contam_abs", "contam_u"]
pd.set_option("display.width", 250)
print("\nMedians across species, by model:\n", d.groupby("model")[cols].median().round(3).to_string())
print("\nMedian neff by corpus and model:\n", d.pivot_table(index="corpus", columns="model", values="neff", aggfunc="median").round(0).to_string())

w = d.pivot_table(index=["corpus", "species"], columns="model", values=["auc", "neff", "reach_geo", "reach_env", "sh10_w",
                  "dens_tilt", "contam_abs", "slope", "top1", "reach_geo_pres"])
base = d[d.model == "default"].set_index(["corpus", "species"])[["blanket", "n_pres", "n_context", "prev", "sh10_u"]]


def within(y, x):
    """Slope of y on x after centring both within corpus, x scaled to within-corpus SD; with a t value."""
    df = pd.DataFrame(dict(y=y, x=x)).dropna()
    df = df[np.isfinite(df.x) & np.isfinite(df.y)]
    df = df - df.groupby(level=0).transform("mean")
    sx = df.x.std()
    if sx == 0 or len(df) < 10:
        return np.nan, np.nan, len(df)
    x1 = df.x / sx
    b = float((x1 * df.y).sum() / (x1 ** 2).sum())
    res = df.y - b * x1
    se = float(np.sqrt((res ** 2).sum() / (len(df) - df.index.get_level_values(0).nunique() - 1) / (x1 ** 2).sum()))
    return b, b / se, len(df)


def show(title, y, xs):
    print("\n" + title)
    for name, x in xs.items():
        b, t, n = within(y, x)
        print(f"  {name:38s} slope/SD {b:+.4f}  t {t:+.2f}  n {n}")


L = np.log
default_x = {"log neff": L(w["neff"]["default"]), "log reach_geo": L(w["reach_geo"]["default"]),
             "log reach_env": L(w["reach_env"]["default"]), "sh10_w (votes within 10 km)": w["sh10_w"]["default"],
             "blanket (sites with a record within 10 km)": base.blanket, "log n_pres": L(base.n_pres),
             "dens_tilt": w["dens_tilt"]["default"], "contam_abs": w["contam_abs"]["default"], "top1": w["top1"]["default"]}
show("Default TabPFN ROC-AUC ~ its own vote descriptors (within corpus):", w["auc"]["default"], default_x)
show("Default calibration |slope - 1| ~ vote descriptors:", (w["slope"]["default"] - 1).abs().clip(upper=5),
     {"log neff": L(w["neff"]["default"]), "top1": w["top1"]["default"]})
for m in ("per_dataset", "loo", "all_datasets"):
    if m not in w["auc"]:
        continue
    gain = w["auc"][m] - w["auc"]["default"]
    print(f"\n{m}: mean gain {gain.mean():+.4f}, median neff ratio {np.exp(np.median((L(w['neff'][m]) - L(w['neff']['default'])).dropna())):.2f}, "
          f"share of species with larger neff {(w['neff'][m] > w['neff']['default']).mean():.2f}")
    show(f"  gain of {m} ~", gain, {
        "default: log neff": L(w["neff"]["default"]), "default: log reach_geo": L(w["reach_geo"]["default"]),
        "default: blanket": base.blanket, "default: log n_pres": L(base.n_pres),
        "change in log neff": L(w["neff"][m]) - L(w["neff"]["default"]),
        "change in log reach_geo": L(w["reach_geo"][m]) - L(w["reach_geo"]["default"]),
        "change in log reach_env": L(w["reach_env"][m]) - L(w["reach_env"]["default"]),
        "change in sh10_w": w["sh10_w"][m] - w["sh10_w"]["default"],
        "change in dens_tilt": w["dens_tilt"][m] - w["dens_tilt"]["default"],
        "change in contam_abs": w["contam_abs"][m] - w["contam_abs"]["default"]})
if "rf" in w["auc"]:
    diff = w["auc"]["default"] - w["auc"]["rf"]
    print(f"\nTabPFN - RF: mean {diff.mean():+.4f}, TabPFN wins {(diff > 0).mean():.2f} of {diff.notna().sum()}")
    show("  TabPFN - RF ROC-AUC ~", diff, {
        "log neff TabPFN - RF": L(w["neff"]["default"]) - L(w["neff"]["rf"]),
        "log reach_geo TabPFN - RF": L(w["reach_geo"]["default"]) - L(w["reach_geo"]["rf"]),
        "log reach_env TabPFN - RF": L(w["reach_env"]["default"]) - L(w["reach_env"]["rf"]),
        "sh10_w TabPFN - RF": w["sh10_w"]["default"] - w["sh10_w"]["rf"],
        "dens_tilt TabPFN - RF": w["dens_tilt"]["default"] - w["dens_tilt"]["rf"],
        "contam_abs TabPFN - RF": w["contam_abs"]["default"] - w["contam_abs"]["rf"],
        "TabPFN: log neff": L(w["neff"]["default"]), "RF: log neff": L(w["neff"]["rf"]),
        "blanket": base.blanket, "log n_pres": L(base.n_pres)})
f = pd.DataFrame(feat)
print("\nPer-predictor reach (weighted / uniform squared difference; < 1 = the kernel is narrow in that predictor), median over species:")
print(f.pivot_table(index="feature", columns="model", values="ratio", aggfunc="median").round(2).to_string())
