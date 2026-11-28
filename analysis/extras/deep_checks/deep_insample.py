"""In-sample presence-background fit of a finished deep-SDM run (2026-11-26, tabpfn-rev-orch; Russell asked whether the
deep SDMs overfit the presence-only data). Loads the run's best checkpoint and export, predicts every training pair
(own presences + background) of the set-aside species, and writes per-species ROC-AUC on those training rows:
<out_csv> (corpus, species, n_pos, n_neg, roc_auc_train). In-sample: an upper bound on a hold-out score, not one.

  python deep_insample.py <model> <run_dir> <export_dir> <out_csv>      (regime asis)
Needs TABPFNSDM_PYTHON_PATH.
"""
import csv, os, sys
import numpy as np
import torch

sys.path.insert(0, os.environ["TABPFNSDM_PYTHON_PATH"])
from tabpfnsdm import deep_sdm as d  # noqa: E402

model, run, export, out = sys.argv[1:5]
dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
Xtr, Xte, L, tel, sp_rows, info, feats = d.load_export(export, "asis", d.CORPORA)
ck = torch.load(os.path.join(run, "ckpt_best.pt"), map_location=dev, weights_only=False)
mu, sd = ck["mu"], ck["sd"]
Xtr = ((Xtr - mu) / sd).astype(np.float32)
n_sp = len(sp_rows)
net = (d.DeepSDM if model == "deepsdm" else d.MaskSDM)(len(feats), n_sp).to(dev)
net.load_state_dict(ck["net"]); net.eval()
is_val = np.array([r["is_val"] for r in sp_rows])
L = L[is_val[L[:, d.LAB_SPECIES]]]                       # set-aside species' training pairs only
L = L[np.argsort(L[:, d.LAB_CELL], kind="stable")]
cells = np.unique(L[:, d.LAB_CELL]); pos = np.append(np.searchsorted(L[:, d.LAB_CELL], cells), L.shape[0])
gX = torch.from_numpy(Xtr)
p = np.empty(L.shape[0], dtype=np.float32)
with torch.no_grad():
    for i in range(0, len(cells), 8192):
        cc = cells[i:i + 8192]
        h = net.embed(gX[torch.from_numpy(cc)].to(dev))
        a0, a1 = pos[i], pos[min(i + 8192, len(cells))]
        rows = torch.from_numpy(np.searchsorted(cc, L[a0:a1, d.LAB_CELL])).to(dev)
        spi = torch.from_numpy(L[a0:a1, d.LAB_SPECIES]).to(dev)
        p[a0:a1] = torch.sigmoid((h[rows] * net.head.weight[spi]).sum(1) + net.head.bias[spi]).float().cpu().numpy()
auc = d.auroc_by_species(L[:, d.LAB_SPECIES], L[:, d.LAB_Y], p)
npos = np.bincount(L[:, d.LAB_SPECIES], weights=L[:, d.LAB_Y], minlength=n_sp)
ntot = np.bincount(L[:, d.LAB_SPECIES], minlength=n_sp)
tmp = out + ".tmp"
with open(tmp, "w", newline="", encoding="utf-8") as f:
    w = csv.writer(f); w.writerow(["corpus", "species", "n_pos", "n_neg", "roc_auc_train"])
    for j in sorted(auc):
        w.writerow([sp_rows[j]["corpus"], sp_rows[j]["species"], int(npos[j]), int(ntot[j] - npos[j]), auc[j]])
os.replace(tmp, out)
print(f"[insample] {model} {run}: {len(auc)} species, mean train ROC-AUC {np.mean(list(auc.values())):.4f} -> {out}", flush=True)
