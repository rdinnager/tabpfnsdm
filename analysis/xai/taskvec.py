"""Task-vector geometry of the finetuned TabPFN-3 weights (CPU, weight files only; no network is run).

tau_k = theta_k - theta_default for every finetune k. Writes, under OUT:
  tensors.csv      per model x tensor: |tau|, |theta0|, mean |tau|
  groups.csv       per model x parameter group: |tau|, |theta0|
  gram_<group>.csv dot products of the task vectors (models x models), overall and per group
  scale_curves.csv the learned context-length scale base_mlp(log n) of every attention-scaling module,
                   default vs each finetune: norm ratio and cosine against default, over a grid of n

Usage: python taskvec.py <weights_dir> <default_ckpt> <out_dir>
2026-11-17, xai prototype B step 1 (notes/2026-11-17_xai_brainstorm.md).
"""
import csv
import os
import sys

import numpy as np
import torch


def group_of(k):
    p = k.split(".")
    if p[0] == "icl_blocks":
        i = int(p[1])
        band = "icl_early" if i < 8 else "icl_mid" if i < 16 else "icl_late"
        if "softmax_scaling_layer" in k:
            kind = "scale"
        elif "q_projection" in k or "k_projection" in k:
            kind = "qk"
        elif "v_projection" in k or "out_projection" in k:
            kind = "vo"
        elif ".mlp." in k:
            kind = "mlp"
        else:
            kind = "norm"
        return f"{band}.{kind}"
    if p[0] == "many_class_decoder":
        return "decoder.scale" if "softmax_scaling_layer" in k else "decoder.qk"
    if p[0] in ("feature_distribution_embedder", "column_aggregator"):
        return p[0] + (".scale" if "softmax_scaling_layer" in k else "")
    return p[0]


def write_csv(path, header, rows):
    tmp = path + ".tmp"
    with open(tmp, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(header)
        w.writerows(rows)
    if os.path.getsize(tmp) == 0:
        raise OSError("empty write " + tmp)
    os.replace(tmp, path)


def base_scale(sd, prefix, logn):
    """base_mlp(log n): Linear(1,64) -> GELU -> Linear(64, H*D); logn is (G, 1)."""
    h = torch.nn.functional.gelu(logn @ sd[prefix + "base_mlp.0.weight"].T + sd[prefix + "base_mlp.0.bias"])
    return h @ sd[prefix + "base_mlp.2.weight"].T + sd[prefix + "base_mlp.2.bias"]


def main(wdir, default_ckpt, out):
    os.makedirs(out, exist_ok=True)
    if not os.path.exists(default_ckpt):   # a checkpoint name such as "v3_default": the package resolves it
        sys.path.insert(0, os.environ.get("TABPFNSDM_REPO_PYTHON", os.path.join(
            os.path.dirname(os.path.abspath(__file__)), "..", "..", "python")))
        from tabpfnsdm.variants import resolve_checkpoint
        default_ckpt = resolve_checkpoint(default_ckpt)
    d0 = torch.load(default_ckpt, map_location="cpu", weights_only=False)["state_dict"]
    files = sorted(f for f in os.listdir(wdir) if f.endswith(".pt"))
    names = [f[:-3] for f in files]
    sds = {}
    for f, n in zip(files, names):
        sds[n] = torch.load(os.path.join(wdir, f), map_location="cpu", weights_only=False)["model_state_dict"]
    keys = [k for k, v in sds[names[0]].items() if v.is_floating_point() and k != "regression_borders"]
    missing = [k for k in keys if k not in d0]
    if missing:
        strip = {k.split(".", 1)[1] if k.startswith(("model.", "module.")) else k: v for k, v in d0.items()}
        missing = [k for k in keys if k not in strip]
        if missing:
            raise KeyError(f"{len(missing)} finetuned keys not in the default checkpoint, e.g. {missing[:3]}")
        d0 = strip
    for k in keys:
        if d0[k].shape != sds[names[0]][k].shape:
            raise ValueError(f"shape mismatch {k}")
    print(len(names), "models;", len(keys), "tensors;", sum(d0[k].numel() for k in keys), "parameters")

    groups = sorted({group_of(k) for k in keys})
    trows, grows = [], []
    gram = {g: np.zeros((len(names), len(names))) for g in groups + ["all"]}
    for g in groups:
        gk = [k for k in keys if group_of(k) == g]
        base = torch.cat([d0[k].reshape(-1).float() for k in gk])
        M = torch.stack([torch.cat([sds[n][k].reshape(-1).float() for k in gk]) - base for n in names])
        G = (M.double() @ M.double().T).numpy()
        gram[g] = G
        gram["all"] += G
        for i, n in enumerate(names):
            grows.append([n, g, base.numel(), float(np.sqrt(G[i, i])), float(base.double().norm())])
        for k in gk:
            b = d0[k].float()
            for n in names:
                t = sds[n][k].float() - b
                trows.append([n, k, g, b.numel(), float(t.double().norm()), float(b.double().norm()),
                              float(t.abs().mean())])
        del M
    write_csv(os.path.join(out, "tensors.csv"), ["model", "tensor", "group", "n", "tau_norm", "theta0_norm",
                                                 "tau_mean_abs"], trows)
    write_csv(os.path.join(out, "groups.csv"), ["model", "group", "n", "tau_norm", "theta0_norm"], grows)
    for g, G in gram.items():
        write_csv(os.path.join(out, f"gram_{g}.csv"), ["model"] + names,
                  [[n] + [float(x) for x in G[i]] for i, n in enumerate(names)])

    # context-length scale curves
    ns = np.array([25, 50, 100, 200, 400, 750, 1000, 1500, 2000, 3000, 5000, 10000, 20000, 50000, 100000])
    logn = torch.tensor(np.log(ns), dtype=torch.float32).reshape(-1, 1)
    prefixes = sorted({k[: k.index("base_mlp")] for k in keys if "softmax_scaling_layer.base_mlp" in k})
    srows = []
    for p in prefixes:
        s0 = base_scale(d0, p, logn).double()
        for j, n in enumerate(ns):
            srows.append(["default", p.rstrip("."), int(n), float(s0[j].norm()), float(s0[j].mean()), 1.0, 1.0, 0.0])
        for m in names:
            s = base_scale(sds[m], p, logn).double()
            for j, n in enumerate(ns):
                cos = float((s[j] @ s0[j]) / (s[j].norm() * s0[j].norm()))
                srows.append([m, p.rstrip("."), int(n), float(s[j].norm()), float(s[j].mean()),
                              float(s[j].norm() / s0[j].norm()), cos, float((s[j] - s0[j]).norm() / s0[j].norm())])
    write_csv(os.path.join(out, "scale_curves.csv"), ["model", "module", "n", "scale_norm", "scale_mean",
                                                      "norm_ratio", "cosine", "rel_change"], srows)
    print("wrote", out)


if __name__ == "__main__":
    main(*sys.argv[1:4])
