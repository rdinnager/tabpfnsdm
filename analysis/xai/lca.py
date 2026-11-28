"""Where a finetune's gain or loss is made: loss-change allocation along the straight weight path from default
to finetuned TabPFN-3, per species and per parameter tensor (xai prototype B; notes/2026-11-17_xai_brainstorm.md,
idea 5).

For a species s and finetune k with tau_k = theta_k - theta_0:
    L_s(theta_k) - L_s(theta_0) = integral_0^1 grad L_s(theta_0 + a tau_k) . tau_k da
evaluated by Simpson's rule on a = 0, .25, .5, .75, 1; the integrand is a sum over parameter tensors, so the
change splits exactly (up to quadrature) among them. L_s is the class-balanced cross-entropy of the species'
survey sites given a balanced context of at most 1,500 rows (the training recipe's task, without augmentation).

Also stored, from the gradient at theta_0 alone:
  * first-order prediction g_s . tau_j for EVERY finetune j (per tensor);
  * the species' presence-background hold-out gradient g_h (a random 20% of its records as query):
    g_s . g_h, |g_s|^2, |g_h|^2 and g_h . tau_j per tensor  (the two-target angle);
  * the same survey gradient from a second context draw (its dot with the first = how repeatable it is).

One .npz per species; resumable; temp-then-rename.
Usage: python lca.py --corpus czech [--limit N] [--draws 2]
"""
import argparse
import os
import sys
import time
import zlib

import numpy as np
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
from tabpfnsdm.finetuning import _preprocess, score, training_classifier  # noqa: E402
from tabpfnsdm.tasks import balanced_rows, load_tasks  # noqa: E402

DEV = os.environ.get("TABPFNSDM_XAI_DEVICE", "cuda")   # "cpu" for the toy check
SEED = 32639
ALPHAS = [0.0, 0.25, 0.5, 0.75, 1.0]
SIMPSON = np.array([1, 4, 2, 4, 1]) / 12.0


def save_npz(path, **arrays):
    tmp = path[:-4] + ".tmp.npz"
    np.savez_compressed(tmp, **arrays)
    if os.path.getsize(tmp) == 0:
        raise OSError("empty write " + tmp)
    os.replace(tmp, path)


def make_batches(clf, ds):
    from torch.utils.data import DataLoader
    from tabpfn.finetuning.data_util import meta_dataset_collator

    pre = _preprocess(clf, ds, SEED)
    return list(DataLoader(pre, batch_size=1, shuffle=False, collate_fn=meta_dataset_collator))


def loss_and_grad(clf, model, batches, perf, grads_fn):
    """Two objectives over the query rows, each with its own gradient:
    0 = class-balanced cross-entropy (the training loss, class-balanced);
    1 = pairwise rank loss, mean softplus(-(z_presence - z_absence)) over all presence-absence pairs, where z is
        the presence-minus-absence logit: a smooth stand-in for 1 - ROC-AUC that ignores any shift or rescaling
        shared by all sites (so it does not reward learning the survey's prevalence).
    Returns ([loss0, loss1], [grads0, grads1], presence probabilities, labels)."""
    if len(batches) != 1:
        raise RuntimeError(f"expected one batch per task, got {len(batches)}")
    b = batches[0]
    model.zero_grad(set_to_none=True)
    yq = b.y_query.to(DEV)
    clf.fit_from_preprocessed(b.X_context, b.y_context, b.cat_indices, b.configs, performance_options=perf)
    logits = clf.forward(b.X_query, return_logits=True)
    ce = torch.nn.functional.cross_entropy(logits, yq, reduction="none").reshape(-1)
    y = yq.reshape(-1)
    w = torch.where(y == 1, 0.5 / (y == 1).sum().clamp(min=1), 0.5 / (y == 0).sum().clamp(min=1))
    l_ce = (ce * w).sum()
    z = (logits[:, 1] - logits[:, 0]).reshape(-1).float()
    l_rank = torch.nn.functional.softplus(-(z[y == 1][:, None] - z[y == 0][None, :])).mean()
    l_ce.backward(retain_graph=True)
    g_ce = grads_fn()
    model.zero_grad(set_to_none=True)
    l_rank.backward()
    g_rank = grads_fn()
    model.zero_grad(set_to_none=True)
    with torch.no_grad():
        p = torch.softmax(logits.float(), 1)[:, 1].reshape(-1).cpu().numpy()
    return [float(l_ce.item()), float(l_rank.item())], [g_ce, g_rank], p, y.cpu().numpy()


def survey_ds(t, rng, max_context=1500, max_query=3000):
    ci = balanced_rows(t.y_train, max_context, rng)
    qi = np.arange(len(t.y_test))
    if len(qi) > max_query:
        qi = np.sort(rng.choice(qi, max_query, replace=False))
    if len(np.unique(t.y_test[qi])) < 2 or len(np.unique(t.y_train[ci])) < 2:
        return None
    return dict(X_train=t.X_train[ci].astype(np.float32), y_train=t.y_train[ci],
                X_test=t.X_test[qi].astype(np.float32), y_test=t.y_test[qi])


def holdout_ds(t, rng, max_context=1500, max_query=1500):
    ip, ia = np.flatnonzero(t.y_train == 1), np.flatnonzero(t.y_train == 0)
    if len(ip) < 10 or len(ia) < 10:
        return None
    hp = rng.choice(ip, max(2, len(ip) // 5), replace=False)
    ha = rng.choice(ia, max(2, len(ia) // 5), replace=False)
    held = np.zeros(len(t.y_train), bool)
    held[hp] = held[ha] = True
    rest = np.flatnonzero(~held)
    ci = rest[balanced_rows(t.y_train[rest], max_context, rng)]
    hq = np.concatenate([hp, ha])
    qi = hq[balanced_rows(t.y_train[hq], max_query, rng)]
    return dict(X_train=t.X_train[ci].astype(np.float32), y_train=t.y_train[ci],
                X_test=t.X_train[qi].astype(np.float32), y_test=t.y_train[qi])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--corpus", required=True)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--draws", type=int, default=2)
    ap.add_argument("--out", default=os.path.join(XAI, "lca"))
    a = ap.parse_args()
    cp = a.corpus
    from tabpfn.architectures.interface import PerformanceOptions

    torch.manual_seed(SEED)
    clf = training_classifier("v3_default", DEV, 2, SEED)
    model = clf.models_[0]
    model.to(DEV)
    model.train()
    perf = PerformanceOptions(force_recompute_layer=True, use_chunkwise_inference=False)
    params = [(n, p) for n, p in model.named_parameters() if p.requires_grad]
    names = [n for n, _ in params]
    theta0 = [p.detach().clone() for _, p in params]
    W = WEIGHTS
    ft = sorted(f[:-3] for f in os.listdir(W) if f.endswith(".pt"))
    tau = []                                    # per tensor: (n_finetunes, *shape) on the GPU
    sds = [torch.load(os.path.join(W, f + ".pt"), map_location="cpu", weights_only=False)["model_state_dict"] for f in ft]
    for (n, _), t0 in zip(params, theta0):
        tau.append(torch.stack([sd[n].to(DEV).float() for sd in sds]) - t0[None])
    del sds
    path_models = [m for m in (f"per_dataset_{cp}", f"loo_{cp}", "all_datasets") if m in ft]
    print(f"{cp}: {len(names)} tensors, {sum(p.numel() for _, p in params)} parameters, {len(ft)} finetunes; "
          f"path models {path_models}", flush=True)

    def set_weights(k, alpha):
        with torch.no_grad():
            for (_, p), t0, tk in zip(params, theta0, tau):
                p.copy_(t0 if k is None else t0 + alpha * tk[k])

    def grads():
        return [torch.zeros_like(p) if p.grad is None else p.grad.detach().clone() for _, p in params]

    def dots_all(g):                            # (n_finetunes, n_tensors): g . tau_j per tensor
        return torch.stack([(tk * gi[None]).flatten(1).sum(1) for tk, gi in zip(tau, g)], 1).cpu().numpy()

    def dots(g1, g2):
        return np.array([float((x * y).sum()) for x, y in zip(g1, g2)])

    tasks = load_tasks(os.path.join(XAI, "tasks", cp))
    if a.limit:
        tasks = tasks[:a.limit]
    od = os.path.join(a.out, cp)
    os.makedirs(od, exist_ok=True)
    nT, nK, nA, D = len(names), len(path_models), len(ALPHAS), a.draws
    for t in tasks:
        safe = "".join(c if c.isalnum() or c in "-_." else "_" for c in f"{t.source}__{t.species}")
        f = os.path.join(od, safe + ".npz")
        if os.path.exists(f):
            continue
        t0s = time.time()
        O = 2                                                      # objectives: 0 cross-entropy, 1 rank loss
        integrand = np.full((O, D, nK, nA, nT), np.nan)
        loss = np.full((O, D, nK, nA), np.nan)
        auc = np.full((D, nK, nA), np.nan)
        first = np.full((O, D, len(ft), nT), np.nan)
        hold_first = np.full((O, D, len(ft), nT), np.nan)
        gs_gh = np.full((O, D, nT), np.nan)
        gs2 = np.full((O, D, nT), np.nan)
        gh2 = np.full((O, D, nT), np.nan)
        hold_loss = np.full((O, D), np.nan)
        gs_keep = []
        ok = True
        for d in range(D):
            rng = np.random.default_rng([SEED, zlib.crc32(t.key.encode("utf-8")), d])
            ds = survey_ds(t, rng)
            if ds is None:
                ok = False
                break
            sb = make_batches(clf, ds)
            set_weights(None, 0.0)
            l0, g0, p0, y0 = loss_and_grad(clf, model, sb, perf, grads)
            gs_keep.append(g0)
            a0 = score(y0, p0)["roc_auc"]
            for o in range(O):
                first[o, d] = dots_all(g0[o])
                gs2[o, d] = dots(g0[o], g0[o])
            hd = holdout_ds(t, rng)
            if hd is not None:
                hb = make_batches(clf, hd)
                lh, gh, _, _ = loss_and_grad(clf, model, hb, perf, grads)
                for o in range(O):
                    hold_loss[o, d] = lh[o]
                    hold_first[o, d] = dots_all(gh[o])
                    gs_gh[o, d] = dots(g0[o], gh[o])
                    gh2[o, d] = dots(gh[o], gh[o])
                del gh, hb
            for k, m in enumerate(path_models):
                kk = ft.index(m)
                auc[d, k, 0] = a0
                for o in range(O):
                    integrand[o, d, k, 0] = first[o, d, kk]
                    loss[o, d, k, 0] = l0[o]
                for ai, al in enumerate(ALPHAS[1:], start=1):
                    set_weights(kk, al)
                    l, g, p, y = loss_and_grad(clf, model, sb, perf, grads)
                    for o in range(O):
                        integrand[o, d, k, ai] = np.array([float((tk[kk] * gi).sum()) for tk, gi in zip(tau, g[o])])
                        loss[o, d, k, ai] = l[o]
                    auc[d, k, ai] = score(y, p)["roc_auc"]
                    del g
            del sb
        set_weights(None, 0.0)
        model.zero_grad(set_to_none=True)
        if not ok:
            print("skip", t.key, flush=True)
            continue
        split_half = (np.stack([dots(gs_keep[0][o], gs_keep[1][o]) for o in range(O)]) if D > 1
                      else np.full((O, nT), np.nan))
        del gs_keep
        lca = np.tensordot(integrand, SIMPSON, axes=([3], [0]))          # (O, D, K, tensors)
        save_npz(f, tensors=np.array(names, dtype=str), finetunes=np.array(ft, dtype=str),
                 path_models=np.array(path_models, dtype=str), alphas=np.array(ALPHAS),
                 objectives=np.array(["cross_entropy", "rank"]), integrand=integrand,
                 lca=lca, loss=loss, auc=auc, first=first, hold_first=hold_first, gs_gh=gs_gh, gs2=gs2, gh2=gh2,
                 gs_split_half=split_half, hold_loss=hold_loss, n_pres=int((t.y_train == 1).sum()),
                 n_sites=len(t.y_test))
        dl = loss[:, :, :, -1] - loss[:, :, :, 0]                        # (O, D, K)
        print(f"{time.strftime('%H:%M:%S')} {t.key} " + " ".join(
            f"{m.split('_')[0]} dAUC {np.mean(auc[:, k, -1] - auc[:, k, 0]):+.3f} dCE {dl[0, :, k].mean():+.3f} "
            f"(lca {lca[0, :, k].sum(-1).mean():+.3f}) dRank {dl[1, :, k].mean():+.4f} "
            f"(lca {lca[1, :, k].sum(-1).mean():+.4f}, 1st {integrand[1, :, k, 0].sum(-1).mean():+.4f})"
            for k, m in enumerate(path_models)) + f" | {time.time() - t0s:.0f} s", flush=True)
        torch.cuda.empty_cache()
    print("END", flush=True)


if __name__ == "__main__":
    main()
