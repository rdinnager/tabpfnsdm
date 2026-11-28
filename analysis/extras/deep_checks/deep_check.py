"""Deep-SDM diagnostic fits (2026-11-26, tabpfn-rev-orch; notes/2026-11-26_deep_sdm_audit.md): run the package trainer
(tabpfnsdm.deep_sdm.main, collapse restarts as fit() does) with the arguments given, then score every species of every
trained corpus on its test pairs: <run>/species_auc.csv (corpus, species, is_val, n_test, n_test_pos, roc_auc).
ROC-AUC as the trainer's own auroc_by_species (ties averaged), which the audit matched to score_sdm() to 6e-16.

  python deep_check.py --model deepsdm --regime asis --seed 32639 --export <dir> --runs <dir> [trainer options]
Needs TABPFNSDM_PYTHON_PATH (the package's python/ folder).
"""
import csv, os, sys
import numpy as np

sys.path.insert(0, os.environ["TABPFNSDM_PYTHON_PATH"])
from tabpfnsdm import deep_sdm as d  # noqa: E402

argv = sys.argv[1:]
run = None
for attempt in range(6):
    try:
        run = d.main(argv + ["--attempt", str(attempt)])
        break
    except SystemExit as e:
        if e.code != 3:
            raise
if run is None:
    raise SystemExit("collapsed in 6 attempts")

def arg(name, default=None):
    return argv[argv.index(name) + 1] if name in argv else default

export, regime = arg("--export"), arg("--regime")
corpora = arg("--corpora", ",".join(d.CORPORA)).split(",")
rows = []
for c in corpora:
    dd = os.path.join(export, regime, c)
    T = np.fromfile(os.path.join(dd, "test_lab.i32"), dtype="<i4").reshape(-1, 3)
    p = np.fromfile(os.path.join(run, f"preds_{c}.f32"), dtype="<f4")
    assert len(p) == T.shape[0], c
    S = d.read_csv_species(os.path.join(dd, "species.csv"))
    auc = d.auroc_by_species(T[:, d.LAB_SPECIES], T[:, d.LAB_Y], p)
    nt = np.bincount(T[:, d.LAB_SPECIES], minlength=len(S)); npos = np.bincount(T[:, d.LAB_SPECIES], weights=T[:, d.LAB_Y], minlength=len(S))
    for i, s in enumerate(S):
        rows.append(dict(corpus=c, species=s["species"], is_val=s["is_val"], n_test=int(nt[i]), n_test_pos=int(npos[i]),
                         roc_auc=auc.get(i, float("nan"))))
out = os.path.join(run, "species_auc.csv"); tmp = out + ".tmp"
with open(tmp, "w", newline="", encoding="utf-8") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(rows)
os.replace(tmp, out)
v = [r["roc_auc"] for r in rows if r["is_val"] == "TRUE" and np.isfinite(r["roc_auc"])]
print(f"[check] {run}: {len(v)} set-aside species, mean ROC-AUC {np.mean(v):.4f} -> {out}", flush=True)
