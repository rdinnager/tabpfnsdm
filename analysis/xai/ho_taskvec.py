"""Weight changes of ALL finetunes in the weights folder (survey-trained and hold-out-trained, ho_*): Gram matrix
of the task vectors tau = theta - theta_default, overall and per parameter group. CPU, minutes.
Output: xai/taskvec_all/gram_all.csv and gram_<group>.csv (models x models), temp-then-rename.
Usage: python ho_taskvec.py [--corpus ignored]"""
import os
import sys

import numpy as np
import pandas as pd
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
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from tabpfnsdm.finetuning import training_classifier  # noqa: E402
from taskvec import group_of  # noqa: E402

W = WEIGHTS
od = os.path.join(XAI, "taskvec_all")
os.makedirs(od, exist_ok=True)
clf = training_classifier("v3_default", "cpu", 2, 32639)
model = clf.models_[0]
theta0 = {n: p.detach().float().clone() for n, p in model.named_parameters() if p.requires_grad}
ft = sorted(f[:-3] for f in os.listdir(W) if f.endswith(".pt"))
sds = [torch.load(os.path.join(W, f + ".pt"), map_location="cpu", weights_only=False)["model_state_dict"] for f in ft]
print(len(ft), "finetunes,", len(theta0), "tensors", flush=True)
G = {}
for n, t0 in theta0.items():
    T = torch.stack([sd[n].float() - t0 for sd in sds]).flatten(1).double()
    g = (T @ T.T).numpy()
    for key in ("all", group_of(n)):
        G[key] = G.get(key, 0) + g
for key, g in G.items():
    f = os.path.join(od, f"gram_{key}.csv")
    pd.DataFrame(g, index=ft, columns=ft).to_csv(f + ".tmp")
    os.replace(f + ".tmp", f)
d = np.sqrt(np.diag(G["all"]))
C = G["all"] / np.outer(d, d)
ix = {m: i for i, m in enumerate(ft)}
pairs = [(m, "ho_" + m) for m in ft if not m.startswith("ho_") and "ho_" + m in ix]
print("norm survey", np.round(np.mean([d[ix[a]] for a, _ in pairs]), 3), "norm hold-out", np.round(np.mean([d[ix[b]] for _, b in pairs]), 3))
print("cosine(survey finetune, its hold-out counterpart): mean %.3f min %.3f max %.3f over %d" % (
    np.mean([C[ix[a], ix[b]] for a, b in pairs]), min(C[ix[a], ix[b]] for a, b in pairs), max(C[ix[a], ix[b]] for a, b in pairs), len(pairs)))
print("END", flush=True)
