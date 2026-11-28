"""Tables from the bias.py files (local, CPU). Usage: python analyse_bias.py <bias_dir> <out_dir> [tag]
Writes bias_species.csv (species x model), bias_probe.csv (species x path model x row set x layer),
bias_first.csv (species x finetune) and prints the summaries used in the note."""
import glob
import os
import sys

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

B, OUT = sys.argv[1], sys.argv[2]
TAG = sys.argv[3] if len(sys.argv) > 3 else ""
os.makedirs(OUT, exist_ok=True)
pd.set_option("display.width", 250)
EF = ["target_group", "reptile"]
rows, prow, frow = [], [], []
for f in sorted(glob.glob(os.path.join(B, "*", "*.npz"))):
    corpus = f.replace("\\", "/").split("/")[-2]
    z = np.load(f, allow_pickle=False)
    sp = os.path.basename(f)[:-4].split("__", 1)[1]
    ft = [str(x) for x in z["finetunes"]]
    models = ["default"] + ft
    for k, en in enumerate(EF):
        if np.isnan(z["outcome"][k, 0]).all():
            continue
        for i, m in enumerate(models):
            o, t, v = z["outcome"][k, i], z["tilt"][k, i], z["vote_reg"][k, i]
            rows.append(dict(corpus=corpus, species=sp, effort=en, model=m, auc=z["auc"][i], b_effort=o[0], b_effort_sd=o[1],
                             r_partial=o[2], tilt_all=t[0], tilt_pres=t[1], tilt_bg=t[2], v_effort=v[0], v_dist=v[1],
                             v_class=v[2], v_match=v[3], sd_sites=z["effort_sd_sites"][k], sd_context=z["effort_sd_context"][k],
                             n_sites=int(z["n_sites"])))
        pm = [str(x) for x in z["path_models"]]
        for j, m in enumerate(pm):
            for s, sn in enumerate(["sites", "context"]):
                for L in range(z["probe"].shape[-1]):
                    prow.append(dict(corpus=corpus, species=sp, effort=en, model=m, rows=sn, layer=L, r2=z["probe"][k, j, s, L],
                                     base=z["probe_baseline"][k, s]))
        fb = z["first_bias"][k].sum(-1)
        cosbr = float(z["gbias_grank"][k].sum() / np.sqrt(z["gbias2"][k].sum() * z["grank2"].sum()))
        for j, m in enumerate(ft):
            frow.append(dict(corpus=corpus, species=sp, effort=en, finetune=m, first_bias=fb[j], first_rank=z["first_rank"][j].sum(),
                             lbias0=z["lbias0"][k], cos_bias_rank=cosbr, gbias_norm=float(np.sqrt(z["gbias2"][k].sum()))))
S, PR, FR = pd.DataFrame(rows), pd.DataFrame(prow), pd.DataFrame(frow)
pre = "ho_" if TAG else ""


def kind(m, c):
    m = m[len(pre):] if pre and m.startswith(pre) else m
    if m == "default":
        return "default"
    if m == f"per_dataset_{c}":
        return "own"
    if m == f"loo_{c}":
        return "loo_own"
    if m == "all_datasets":
        return "all"
    if m.startswith("per_dataset_"):
        return "donor"
    if m.startswith("loo_"):
        return "loo_other"
    return m


S["kind"] = [kind(m, c) for m, c in zip(S.model, S.corpus)]
S["r2_partial"] = S.r_partial ** 2
S.to_csv(os.path.join(OUT, f"bias{TAG}_species.csv"), index=False)
PR.to_csv(os.path.join(OUT, f"bias{TAG}_probe.csv"), index=False)
FR.to_csv(os.path.join(OUT, f"bias{TAG}_first.csv"), index=False)
print(S.groupby(["effort", "corpus"]).species.nunique().unstack(0).to_string())
MET = ["auc", "b_effort_sd", "r_partial", "r2_partial", "tilt_all", "tilt_pres", "tilt_bg", "v_effort", "v_match", "v_dist"]
KO = ["default", "own", "loo_own", "all", "donor", "loo_other", "reptile_only"]
for en in EF:
    d = S[S.effort == en]
    if d.empty:
        continue
    print(f"\n================ effort = {en}: {d[['corpus', 'species']].drop_duplicates().shape[0]} species")
    g = d.groupby(["corpus", "species", "kind"])[MET].mean().reset_index()       # donors averaged within species
    print("Medians over species (donor = mean over the 16 other one-corpus finetunes):")
    print(g.groupby("kind")[MET].median().reindex([k for k in KO if k in set(g.kind)]).round(3).to_string())
    print("Means:")
    print(g.groupby("kind")[MET].mean().reindex([k for k in KO if k in set(g.kind)]).round(3).to_string())
    w = g.pivot_table(index=["corpus", "species"], columns="kind", values=MET)
    print("\nPaired against default (share of species where the value is lower; mean difference; t over corpus means):")
    for met in ["r2_partial", "b_effort_sd", "tilt_all", "tilt_pres", "tilt_bg", "v_effort", "v_match"]:
        line = f"  {met:12s}"
        for k in ["own", "loo_own", "all", "donor"]:
            if k not in w[met]:
                continue
            x = (w[met][k] - w[met]["default"]).dropna()
            cm = x.groupby(level=0).mean()
            line += f" | {k}: lower {np.mean(x < 0):.2f} mean {x.mean():+.3f} t_corpus {cm.mean() / (cm.std() / np.sqrt(len(cm))):+.1f}"
        print(line)
    if "own" in w["r2_partial"] and "donor" in w["r2_partial"]:
        x = (w["r2_partial"]["own"] - w["r2_partial"]["donor"]).dropna()
        cm = x.groupby(level=0).mean()
        print(f"\nOwn finetune vs the mean donor, effort dependence (r2 partial): own lower in {np.mean(x < 0):.2f} of species, "
              f"mean diff {x.mean():+.4f}, t over corpus means {cm.mean() / (cm.std() / np.sqrt(len(cm))):+.1f}")
        x = (w["b_effort_sd"]["own"].abs() - w["b_effort_sd"]["donor"].abs()).dropna()
        print(f"  |effort slope in SD|: own lower in {np.mean(x < 0):.2f}, mean diff {x.mean():+.4f}")
    # donor x target matrix of effort dependence and its relation to the gain
    dd = d[d.model.str.startswith(pre + "per_dataset_") | (d.model == "default")].copy()
    base = dd[dd.model == "default"].set_index(["corpus", "species"])
    dn = dd[dd.model != "default"].copy()
    dn["donor"] = dn.model.str[len(pre + "per_dataset_"):]
    dn = dn.join(base[["auc", "r2_partial", "b_effort_sd", "tilt_all", "v_effort"]].add_suffix("_0"), on=["corpus", "species"])
    dn["gain"] = dn.auc - dn.auc_0
    dn["d_r2"] = dn.r2_partial - dn.r2_partial_0
    dn["d_abs_b"] = dn.b_effort_sd.abs() - dn.b_effort_sd_0.abs()
    dn["d_tilt"] = dn.tilt_all - dn.tilt_all_0
    dn["d_v"] = dn.v_effort - dn.v_effort_0
    M = dn.groupby(["corpus", "donor"])[["gain", "d_r2", "d_abs_b", "d_tilt", "d_v"]].mean()
    Mr = M.d_r2.unstack("donor")
    print("\nChange in effort dependence (r2 partial, x1000) when a one-corpus finetune (columns) is applied to a corpus (rows):")
    print((Mr * 1000).round(1).to_string())
    own = [(c, Mr.loc[c, c], int((Mr.loc[c] <= Mr.loc[c, c]).sum())) for c in Mr.index if c in Mr.columns]
    print("  own cell and its rank among donors (1 = largest reduction):", [(c, round(v * 1000, 1), r) for c, v, r in own])
    Mm = M.reset_index()
    off = Mm[Mm.corpus != Mm.donor]
    print(f"  own cells: mean d_r2 {Mm[Mm.corpus == Mm.donor].d_r2.mean():+.4f}, gain {Mm[Mm.corpus == Mm.donor].gain.mean():+.4f}; "
          f"other cells: d_r2 {off.d_r2.mean():+.4f}, gain {off.gain.mean():+.4f}")
    for v in ["d_r2", "d_abs_b", "d_tilt", "d_v"]:
        a = off[[v, "gain"]].dropna()
        ac = off[[v, "gain"]] - off.groupby("corpus")[[v, "gain"]].transform("mean") - off.groupby("donor")[[v, "gain"]].transform("mean")
        print(f"  cells off the diagonal: Spearman(gain, {v}) {spearmanr(a[v], a.gain).statistic:+.2f}; with corpus and donor means removed "
              f"{spearmanr(ac[v], ac.gain, nan_policy='omit').statistic:+.2f}")
    print("  donor means (off-diagonal):")
    print(off.groupby("donor")[["gain", "d_r2", "d_abs_b", "d_tilt", "d_v"]].mean().sort_values("gain").round(4).to_string())
    # species level: does the change in effort dependence go with the gain of the own finetune?
    o = dn[dn.corpus == dn.donor]
    oc = o[["gain", "d_r2", "d_abs_b", "d_tilt", "d_v"]] - o.groupby("corpus")[["gain", "d_r2", "d_abs_b", "d_tilt", "d_v"]].transform("mean")
    print("  own finetune, species within corpus: Spearman of gain with " + ", ".join(
        f"{v} {spearmanr(oc[v], oc.gain, nan_policy='omit').statistic:+.2f}" for v in ["d_r2", "d_abs_b", "d_tilt", "d_v"]))
    M.reset_index().to_csv(os.path.join(OUT, f"bias{TAG}_matrix_{en}.csv"), index=False)
    # probes
    p = PR[PR.effort == en]
    if not p.empty:
        p = p.assign(kind=[kind(m, c) for m, c in zip(p.model, p.corpus)])
        t = p.groupby(["rows", "kind", "layer"]).r2.median().unstack("layer")
        print("\nProbe R2 for effort by layer (median over species; 0 = entering block 1):")
        print(t[[0, 4, 8, 12, 16, 20, 24]].round(3).to_string())
        print("  raw-predictor baseline (median):", p.groupby("rows").base.median().round(3).to_dict())
        pw = p.pivot_table(index=["corpus", "species", "rows", "layer"], columns="kind", values="r2")
        for k in [c for c in ["own", "loo_own", "all"] if c in pw]:
            x = (pw[k] - pw["default"]).dropna()
            print(f"  {k} minus default at layer 24: " + ", ".join(
                f"{r}: {x.xs(24, level='layer').xs(r, level='rows').median():+.3f} (lower in {np.mean(x.xs(24, level='layer').xs(r, level='rows') < 0):.2f})"
                for r in ["sites", "context"]))
    # first-order debiasing
    fr = FR[FR.effort == en].copy()
    if not fr.empty:
        fr["kind"] = [kind(m, c) for m, c in zip(fr.finetune, fr.corpus)]
        print("\nFirst order: gradient of the debiasing loss . weight change (negative = the finetune reduces effort dependence):")
        g2 = fr.groupby(["corpus", "species", "kind"]).first_bias.mean().reset_index()
        print(g2.groupby("kind").first_bias.agg(["mean", "median", lambda x: np.mean(x < 0)]).round(4).to_string())
        sp1 = fr.drop_duplicates(["corpus", "species"])
        print(f"  cosine(debiasing gradient, survey ranking gradient): median {sp1.cos_bias_rank.median():+.3f}, "
              f"IQR [{sp1.cos_bias_rank.quantile(.25):+.3f}, {sp1.cos_bias_rank.quantile(.75):+.3f}], share > 0 {np.mean(sp1.cos_bias_rank > 0):.2f}")
        T = fr[fr.finetune.str.startswith(pre + "per_dataset_")].copy()
        T["donor"] = T.finetune.str[len(pre + "per_dataset_"):]
        Mf = T.groupby(["corpus", "donor"]).first_bias.mean().unstack("donor")
        print("  rank of the own finetune among one-corpus finetunes (1 = most debiasing):",
              [(c, int((Mf.loc[c] <= Mf.loc[c, c]).sum())) for c in Mf.index if c in Mf.columns])
        j = T.groupby(["corpus", "donor"]).first_bias.mean().rename("first").reset_index().merge(M.reset_index(), on=["corpus", "donor"])
        print(f"  first-order vs realised change in r2 partial over cells: Spearman {spearmanr(j['first'], j.d_r2).statistic:+.2f}")
