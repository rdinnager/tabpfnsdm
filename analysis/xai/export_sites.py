"""Survey-site coordinates and effort for every validation species of one corpus (xai bias analysis). CPU, seconds.
One row per species x site, in the task's site order (the order of the predictions in the vote files):
species, site, lon, lat, occ, effort_target_group, effort_reptile (log1p of records in the 3 x 3 window of
0.05-degree cells). Output xai/sites/<corpus>.csv.gz, temp-then-rename.
Usage: python export_sites.py --corpus uk"""
import argparse
import os
import sys

import numpy as np
import pandas as pd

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
from tabpfnsdm.tasks import load_tasks  # noqa: E402
from bias import LAT, LON, Effort  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--corpus", required=True)
cp = ap.parse_args().corpus
od = os.path.join(XAI, "sites")
os.makedirs(od, exist_ok=True)
out = os.path.join(od, cp + ".csv.gz")
ED = os.path.join(XAI, "effort")
eff = [Effort(f) if os.path.exists(f) else None for f in (os.path.join(ED, cp + ".csv"), os.path.join(ED, cp + "_reptile.csv"))]
rows = []
for t in load_tasks(os.path.join(XAI, "tasks", cp)):
    if t.test_xy is None:
        continue
    xy = np.asarray(t.test_xy, dtype=float)
    d = pd.DataFrame(dict(species=str(t.species), site=np.arange(len(xy)), lon=xy[:, LON], lat=xy[:, LAT], occ=np.asarray(t.y_test)))
    d["effort_target_group"] = eff[0].at(xy) if eff[0] is not None else np.nan
    d["effort_reptile"] = eff[1].at(xy) if eff[1] is not None else np.nan
    rows.append(d)
d = pd.concat(rows)
tmp = out + ".tmp"
d.to_csv(tmp, index=False, compression="gzip")
assert os.path.getsize(tmp) > 0
os.replace(tmp, out)
print(cp, d.species.nunique(), "species", len(d), "rows", d[["lon", "lat"]].round(5).drop_duplicates().shape[0], "distinct sites")
