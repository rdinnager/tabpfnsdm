"""Tables from the loss-change-allocation files (local, CPU). Usage: python analyse_lca.py <lca_dir> <out_dir>"""
import glob
import os
import sys

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from taskvec import group_of  # noqa: E402

L, OUT = sys.argv[1], sys.argv[2]
os.makedirs(OUT, exist_ok=True)
pd.set_option("display.width", 250)
OBJ = ["ce", "rank"]
sp_rows, grp_rows, tm_rows = [], [], []
groups = None
for f in sorted(glob.glob(os.path.join(L, "*", "*.npz"))):
    corpus = f.replace("\\", "/").split("/")[-2]
    z = np.load(f, allow_pickle=False)
    species = os.path.basename(f)[:-4].split("__", 1)[1]
    tens = [str(t) for t in z["tensors"]]
    if groups is None:
        gnames = sorted({group_of(t) for t in tens})
        gidx = np.array([gnames.index(group_of(t)) for t in tens])
        G = np.zeros((len(gnames), len(tens)))
        G[gidx, np.arange(len(tens))] = 1
        groups = gnames
    ft = [str(x) for x in z["finetunes"]]
    pm = [str(x) for x in z["path_models"]]
    lca, loss, auc, first = z["lca"], z["loss"], z["auc"], z["first"]          # (O,D,K,T) (O,D,K,A) (D,K,A) (O,D,F,T)
    gs_gh, gs2, gh2, sh = z["gs_gh"], z["gs2"], z["gh2"], z["gs_split_half"]
    hold_first = z["hold_first"]
    D = lca.shape[1]
    for o, on in enumerate(OBJ):
        cos_sh = float(sh[o].sum() / np.sqrt(gs2[o, 0].sum() * gs2[o, 1].sum())) if D > 1 else np.nan
        cos_th = float(np.nanmean(gs_gh[o].sum(1) / np.sqrt(gs2[o].sum(1) * gh2[o].sum(1))))
        cos_th_g = (gs_gh[o] @ G.T).mean(0) / np.sqrt((gs2[o] @ G.T).mean(0) * (gh2[o] @ G.T).mean(0))
        for k, m in enumerate(pm):
            kind = m[:-len(corpus) - 1] if m.endswith("_" + corpus) else m
            dl = float((loss[o, :, k, -1] - loss[o, :, k, 0]).mean())
            tot = float(lca[o, :, k].sum(-1).mean())
            kk = ft.index(m)
            sp_rows.append(dict(corpus=corpus, species=species, objective=on, model=kind, dloss=dl, lca_total=tot,
                                first_order=float(first[o, :, kk].sum(-1).mean()),
                                hold_first=float(np.nanmean(hold_first[o, :, kk].sum(-1))),
                                dauc=float((auc[:, k, -1] - auc[:, k, 0]).mean()), auc0=float(auc[:, k, 0].mean()),
                                loss0=float(loss[o, :, k, 0].mean()), cos_split_half=cos_sh, cos_two_target=cos_th,
                                n_pres=int(z["n_pres"]), n_sites=int(z["n_sites"])))
            gl = (lca[o, :, k] @ G.T).mean(0)
            for gi, gn in enumerate(groups):
                grp_rows.append(dict(corpus=corpus, species=species, objective=on, model=kind, group=gn, lca=float(gl[gi]),
                                     cos_two_target=float(cos_th_g[gi])))
        for j, fn in enumerate(ft):
            tm_rows.append(dict(corpus=corpus, species=species, objective=on, finetune=fn,
                                first_order=float(first[o, :, j].sum(-1).mean()),
                                hold_first=float(np.nanmean(hold_first[o, :, j].sum(-1)))))
S, GR, TM = pd.DataFrame(sp_rows), pd.DataFrame(grp_rows), pd.DataFrame(tm_rows)
S.to_csv(os.path.join(OUT, "lca_species.csv"), index=False)
GR.to_csv(os.path.join(OUT, "lca_groups.csv"), index=False)
TM.to_csv(os.path.join(OUT, "first_order_all_finetunes.csv"), index=False)
print(S.groupby(["objective", "model"]).size().unstack().to_string())

print("\n== Quadrature check: does the allocation add up to the realised change in loss?")
for (o, m), d in S.groupby(["objective", "model"]):
    r = d.lca_total - d.dloss
    print(f"  {o:5s} {m:13s} corr {np.corrcoef(d.lca_total, d.dloss)[0, 1]:.4f}  median |resid|/|dloss| "
          f"{np.median(np.abs(r) / np.abs(d.dloss).clip(lower=1e-9)):.3f}  mean dloss {d.dloss.mean():+.4f}  mean dAUC {d.dauc.mean():+.4f}")

print("\n== Rank loss tracks ROC-AUC? Spearman(d rank loss, dAUC) and (d CE, dAUC), all species x models")
w = S.pivot_table(index=["corpus", "species", "model"], columns="objective", values=["dloss", "dauc", "first_order"])
print("  rank:", spearmanr(w["dloss"]["rank"], w["dauc"]["rank"]).statistic.round(3), " ce:",
      spearmanr(w["dloss"]["ce"], w["dauc"]["ce"]).statistic.round(3))

print("\n== Where the change is made: mean allocation by module group (rank loss; negative = that module's change helped)")
R = GR[GR.objective == "rank"].merge(S[S.objective == "rank"][["corpus", "species", "model", "dloss"]], on=["corpus", "species", "model"])
t = R.groupby(["model", "group"]).lca.mean().unstack("model")
t["n_param_share"] = np.nan
print((t * 1000).round(3).to_string())
R["helped"] = np.where(R.dloss < 0, "helped", "hurt")
t2 = R.groupby(["model", "helped", "group"]).lca.mean().unstack(["model", "helped"])
print("\n  split by whether the species was helped or hurt (x1000):\n", (t2 * 1000).round(3).to_string())
coarse = lambda g: "embedder+aggregator" if g.startswith(("feature_", "column_", "x_embed", "col_y")) else \
    ("decoder" if g.startswith(("decoder", "output_norm")) else (g.split(".")[0] if g.startswith("icl_") and "y_enc" not in g else "y_encoder"))
R["coarse"] = R.group.map(coarse)
t3 = R.groupby(["model", "helped", "coarse", "corpus", "species"]).lca.sum().groupby(["model", "helped", "coarse"]).mean().unstack(["model", "helped"])
print("\n  coarse stages, mean per species (x1000):\n", (t3 * 1000).round(3).to_string())
kind = lambda g: g.split(".")[1] if g.startswith("icl_") and "." in g else "other"
R["kind"] = R.group.map(kind)
t4 = R[R.kind != "other"].groupby(["model", "helped", "kind", "corpus", "species"]).lca.sum().groupby(["model", "helped", "kind"]).mean().unstack(["model", "helped"])
print("\n  ICL blocks by parameter type, mean per species (x1000):\n", (t4 * 1000).round(3).to_string())

print("\n== Does the first-order term (one gradient at default weights) predict the realised change?")
for o in OBJ:
    for m, d in S[S.objective == o].groupby("model"):
        dc = d[["first_order", "dloss", "dauc"]] - d.groupby("corpus")[["first_order", "dloss", "dauc"]].transform("mean")
        print(f"  {o:5s} {m:13s} Spearman(first, dloss) {spearmanr(d.first_order, d.dloss).statistic:+.3f}  within corpus "
              f"{spearmanr(dc.first_order, dc.dloss).statistic:+.3f}  (first, dAUC) within corpus {spearmanr(dc.first_order, dc.dauc).statistic:+.3f}  "
              f"sign agreement {np.mean(np.sign(d.first_order) == np.sign(d.dloss)):.2f}  n {len(d)}")

print("\n== First-order predicted transfer: mean over a corpus's species of g_s . tau_j (rank loss, x1000); rows = recipient corpus")
T = TM[(TM.objective == "rank") & TM.finetune.str.startswith("per_dataset_")].copy()
T["donor"] = T.finetune.str[len("per_dataset_"):]
M = T.groupby(["corpus", "donor"]).first_order.mean().unstack("donor") * 1000
print(M.round(2).to_string())
own = np.array([M.loc[c, c] for c in M.index if c in M.columns])
rank_own = [(M.loc[c] <= M.loc[c, c]).sum() for c in M.index if c in M.columns]
print("  own-corpus finetune's predicted change (x1000):", np.round(own, 2), "\n  its rank among the 17 donors (1 = most helpful):", rank_own)
M.to_csv(os.path.join(OUT, "first_order_transfer_rank.csv"))

print("\n== Two targets: cosine between a species' survey gradient and its presence-background hold-out gradient")
for o in OBJ:
    d = S[(S.objective == o) & (S.model == S.model.iloc[0])]
    print(f"  {o:5s} median {d.cos_two_target.median():+.3f}  IQR [{d.cos_two_target.quantile(.25):+.3f}, {d.cos_two_target.quantile(.75):+.3f}]  "
          f"share < 0: {(d.cos_two_target < 0).mean():.2f}   split-half cosine of the survey gradient (noise ceiling): median {d.cos_split_half.median():+.3f}")
print("  by module group (rank loss), median across species:")
print(GR[(GR.objective == "rank") & (GR.model == GR.model.iloc[0])].groupby("group").cos_two_target.median().round(3).to_string())
print("\n== Predicted effect of each finetune on the hold-out loss (g_h . tau, rank objective, x1000), mean over species:")
print((S[S.objective == "rank"].groupby("model").hold_first.mean() * 1000).round(3).to_string())
d = S[(S.objective == "rank")]
for m, x in d.groupby("model"):
    dc = x[["cos_two_target", "dauc", "dloss"]] - x.groupby("corpus")[["cos_two_target", "dauc", "dloss"]].transform("mean")
    print(f"  {m}: within-corpus Spearman(two-target cosine, dAUC) {spearmanr(dc.cos_two_target, dc.dauc, nan_policy='omit').statistic:+.3f}")
