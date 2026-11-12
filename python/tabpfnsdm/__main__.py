"""Command-line interface.

    python -m tabpfnsdm finetune --tasks DIR --out weights.pt [options]
    python -m tabpfnsdm score    --tasks DIR --out-dir DIR [--weights weights.pt] [options]

``--tasks`` is a directory of one ``.npz`` per species (``tabpfnsdm.tasks.save_task``, or
``write_sdm_tasks()`` in R): X_train, y_train, X_test, y_test, features, source, species and
optionally train_xy / test_xy (lon, lat) for block CV. ``score`` writes sites.csv (one row per
survey site: source, species, row, occ, p) and scores.csv (one row per species).
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import sys

from .finetuning import FinetuneConfig, finetune, score_tasks
from .tasks import load_tasks


def _write_csv(rows, path):
    if not rows:
        raise ValueError(f"nothing to write to {path}")
    tmp = path + ".tmp"
    with open(tmp, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    if os.path.getsize(tmp) == 0:
        raise OSError(f"empty write: {tmp}")
    os.replace(tmp, path)


def main(argv=None):
    ap = argparse.ArgumentParser(prog="tabpfnsdm")
    sub = ap.add_subparsers(dest="cmd", required=True)

    f = sub.add_parser("finetune", help="finetune TabPFN on a set of species")
    f.add_argument("--tasks", required=True)
    f.add_argument("--out", required=True, help="weights file to write (.pt)")
    d = FinetuneConfig()
    for name, val in vars(d).items():
        if name == "augment_args":
            continue
        flag = "--" + name.replace("_", "-")
        if isinstance(val, bool):
            f.add_argument(flag, type=lambda s: s.lower() in ("1", "true", "yes"), default=val)
        elif val is None:
            f.add_argument(flag, type=int, default=None)
        else:
            f.add_argument(flag, type=type(val), default=val)

    s = sub.add_parser("score", help="predict and score survey sites, default or finetuned")
    s.add_argument("--tasks", required=True)
    s.add_argument("--out-dir", required=True)
    s.add_argument("--weights", default=None)
    s.add_argument("--checkpoint", default=None, help="base model (default: v3_default, or the "
                                                       "base recorded in --weights)")
    s.add_argument("--n-estimators", type=int, default=16)
    s.add_argument("--device", default="auto")
    s.add_argument("--seed", type=int, default=32639)
    s.add_argument("--block-cv", action="store_true")

    a = ap.parse_args(argv)
    tasks = load_tasks(a.tasks)
    if a.cmd == "finetune":
        cfg = FinetuneConfig(**{k: getattr(a, k) for k in vars(d) if k != "augment_args"})
        hist = finetune(tasks, a.out, cfg)
        _write_csv(hist, os.path.splitext(a.out)[0] + "_history.csv")
        print(json.dumps(hist[-1]))
    else:
        os.makedirs(a.out_dir, exist_ok=True)
        sites, scores = score_tasks(tasks, weights=a.weights, checkpoint=a.checkpoint,
                                    n_estimators=a.n_estimators, device=a.device, seed=a.seed,
                                    block_cv=a.block_cv)
        _write_csv(sites, os.path.join(a.out_dir, "sites.csv"))
        _write_csv(scores, os.path.join(a.out_dir, "scores.csv"))
        print(f"scored {len(scores)} species, {len(sites)} sites -> {a.out_dir}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
