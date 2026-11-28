"""Does anything inside TabPFN-3 follow recording effort, and do the finetunes change it? (xai bias analysis;
notes/2026-11-17_xai_brainstorm.md section 8.)

Per species: one balanced context of at most 1,500 training records and at most 3,000 survey sites (the finetuning
recipe's task, as in lca.py). Effort of a point = log1p(records in the 3 x 3 window of 0.05-degree cells around it),
from the grids written by export_effort.R: (0) target-group effort, the presence cells of all the corpus's species;
(1) reptile GBIF records, if that grid exists.

For default TabPFN and EVERY finetune in the weights folder (forward passes only):
  * outcome: survey ROC-AUC; slope of the presence logit on site effort with the survey label held fixed
    (logit ~ y + effort), raw and in SDs of the logit; partial correlation;
  * vote vs effort: the decoder's vote weights (sites x context records). Tilt = vote-weighted mean effort of the
    context records minus their plain mean, overall and within presences / within background; and a regression of
    log vote on the record's effort, its squared predictor distance to the site (log), its class and
    |effort(record) - effort(site)|, with site fixed effects.
For default and the corpus's own finetunes (per_dataset, loo, all_datasets): a ridge probe (5-fold CV R2) of effort
from the row embedding entering block 1 and leaving each of the 24 in-context blocks, for survey sites and for
context records (context effort is centred within class first); baseline = the same probe on the raw predictors and
their squares.
From one gradient at default weights: the gradient of a "debiasing" loss (squared partial correlation between logit
and site effort given the survey label) dotted with every finetune's weight change, per tensor; and its dot with the
survey ranking-loss gradient.

One .npz per species; resumable; temp-then-rename.
Usage: python bias.py --corpus czech [--limit N] [--prefix ho_]   (--prefix ho_ : only the hold-out finetunes,
       written to xai/bias_ho, same contexts)
"""
import argparse
import os
import sys
import time
import zlib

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
from tabpfnsdm.finetuning import score, training_classifier  # noqa: E402
from tabpfnsdm.tasks import load_tasks  # noqa: E402
from lca import make_batches, save_npz, survey_ds  # noqa: E402

DEV = os.environ.get("TABPFNSDM_XAI_DEVICE", "cuda")   # "cpu" for the toy check
SEED = 32639
CELL = 0.05
LON, LAT = 0, 1   # the package's Task.train_xy / test_xy matrices are (lon, lat) by construction (tasks.py)
NL = 25                                   # embedding entering block 1, then leaving blocks 1..24
VOTE_COV = ["effort_record", "log_predictor_distance2", "class_record", "abs_effort_difference"]


class Effort:
    def __init__(self, path):
        d = pd.read_csv(path)
        key = d.ix.to_numpy(np.int64) * 100000 + d.iy.to_numpy(np.int64)
        o = np.argsort(key)
        self.key, self.n = key[o], d.n.to_numpy(float)[o]

    def at(self, xy, half_width=1):
        ix = np.floor(xy[:, LON] / CELL).astype(np.int64)
        iy = np.floor(xy[:, LAT] / CELL).astype(np.int64)
        out = np.zeros(len(xy))
        for dx in range(-half_width, half_width + 1):
            for dy in range(-half_width, half_width + 1):
                k = (ix + dx) * 100000 + (iy + dy)
                j = np.clip(np.searchsorted(self.key, k), 0, len(self.key) - 1)
                out += np.where(self.key[j] == k, self.n[j], 0.0)
        out[~np.isfinite(xy).all(1)] = np.nan
        return np.log1p(out)


class Hooks:
    """Captures, per model forward: the decoder's vote weights and (if want_layers) the row embeddings."""

    def __init__(self, model):
        from tabpfn.architectures.tabpfn_v3 import ManyClassDecoder

        self.want_layers = False
        self.reset()
        h = self
        orig = ManyClassDecoder.forward

        def wrapped(module, train_embeddings, test_embeddings, targets, highest_target=None):
            if h.on:
                with torch.no_grad():
                    w = module.attention_weights(train_embeddings.float(), test_embeddings.float())[0]
                h.votes.append(w.detach())
                h.targets.append(targets.detach().reshape(-1).long())
            return orig(module, train_embeddings, test_embeddings, targets, highest_target=highest_target)

        ManyClassDecoder.forward = wrapped

        def pre(_m, args, kwargs):
            if h.on and h.want_layers and len(h.layers) == 0:
                h.ntrain = int(args[1] if len(args) > 1 else kwargs["single_eval_pos"])
                h.layers.append(args[0].detach()[0].float().clone())

        def post(_m, args, kwargs, out):
            if h.on and h.want_layers and 0 < len(h.layers) < NL:
                h.layers.append(out[0].detach()[0].float().clone())

        model.icl_blocks[0].register_forward_pre_hook(pre, with_kwargs=True)
        for b in model.icl_blocks:
            b.register_forward_hook(post, with_kwargs=True)

    def reset(self):
        self.on = False
        self.votes, self.targets, self.layers, self.ntrain = [], [], [], None


def ols(X, y):
    """Least squares with intercept; returns coefficients of X's columns (not the intercept)."""
    A = torch.cat([torch.ones(len(y), 1, device=X.device, dtype=X.dtype), X], 1)
    return torch.linalg.lstsq(A, y[:, None]).solution[1:, 0]


def partial_corr(z, e, y):
    zr, er = z.clone(), e.clone()
    for c in (0, 1):
        m = y == c
        if m.any():
            zr[m] = zr[m] - zr[m].mean()
            er[m] = er[m] - er[m].mean()
    return (zr * er).sum() / (zr.norm() * er.norm()).clamp(min=1e-12)


def outcome(z, e, y):
    """(b_effort, b_effort in SDs of the logit, partial correlation) of the presence logit on site effort given y."""
    ok = torch.isfinite(e)
    if ok.sum() < 20 or e[ok].std() == 0:
        return [np.nan] * 3
    z, e, y = z[ok].double(), e[ok].double(), y[ok]
    b = ols(torch.stack([y.double(), e], 1), z)[1]
    return [float(b), float(b / z.std().clamp(min=1e-12)), float(partial_corr(z, e, y))]


def vote_stats(w, ec, eq, yc, d2):
    """w (M, N) vote weights; ec (N,) context effort; eq (M,) site effort; yc (N,) context class; d2 (M, N) squared
    standardised predictor distance. Returns tilts (all, presences, background) and the log-vote regression."""
    w = w.double()
    out = []
    okc = torch.isfinite(ec)
    if okc.sum() < 20 or ec[okc].std() == 0:
        return [np.nan] * 3, [np.nan] * len(VOTE_COV)
    e0 = torch.where(okc, ec, ec[okc].mean())
    for m in (torch.ones_like(yc, dtype=torch.bool), yc == 1, yc == 0):
        wm = w[:, m]
        wm = wm / wm.sum(1, keepdim=True).clamp(min=1e-30)
        out.append(float((wm @ e0[m]).mean() - e0[m].mean()))
    oks = torch.isfinite(eq)
    lw = torch.log(w[oks].clamp(min=1e-12))
    cols = [e0[None, :].expand_as(lw), torch.log(d2[oks].double() + 1e-6), yc.double()[None, :].expand_as(lw),
            (e0[None, :] - eq[oks, None]).abs()]
    X = torch.stack([c - c.mean(1, keepdim=True) for c in cols], -1).reshape(-1, len(cols))
    yv = (lw - lw.mean(1, keepdim=True)).reshape(-1)
    G = X.T @ X
    b = torch.linalg.solve(G + 1e-9 * torch.eye(len(cols), device=G.device, dtype=G.dtype) * G.diag().mean(), X.T @ yv)
    return out, [float(x) for x in b]


def ridge_cv_r2(H, y, folds=5, alphas=(1e-3, 1e-2, 1e-1, 1.0, 10.0)):
    """Best 5-fold cross-validated R2 over a small ridge grid (features standardised on the training folds)."""
    ok = torch.isfinite(y)
    H, y = H[ok].double(), y[ok].double()
    n = len(y)
    if n < 50 or y.std() == 0:
        return np.nan
    g = torch.Generator(device="cpu").manual_seed(SEED)
    fold = torch.randperm(n, generator=g).to(H.device) % folds
    pred = torch.zeros(len(alphas), n, device=H.device, dtype=torch.float64)
    for f in range(folds):
        tr, te = fold != f, fold == f
        mu, sd = H[tr].mean(0), H[tr].std(0).clamp(min=1e-8)
        A, B = (H[tr] - mu) / sd, (H[te] - mu) / sd
        ym = y[tr].mean()
        S, V = torch.linalg.eigh(A.T @ A)
        q = V.T @ (A.T @ (y[tr] - ym))
        for i, al in enumerate(alphas):
            pred[i, te] = B @ (V @ (q / (S.clamp(min=0) + al * tr.sum()))) + ym
    ss = ((y - y.mean()) ** 2).sum()
    return float((1 - ((pred - y[None]) ** 2).sum(1) / ss).max())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--corpus", required=True)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--prefix", default="")
    a = ap.parse_args()
    cp = a.corpus
    from tabpfn.architectures.interface import PerformanceOptions

    torch.manual_seed(SEED)
    clf = training_classifier("v3_default", DEV, 2, SEED)
    model = clf.models_[0]
    model.to(DEV)
    model.train()
    perf_g = PerformanceOptions(force_recompute_layer=True, use_chunkwise_inference=False)
    perf = PerformanceOptions(force_recompute_layer=False, use_chunkwise_inference=False)
    params = [(n, p) for n, p in model.named_parameters() if p.requires_grad]
    names = [n for n, _ in params]
    theta0 = [p.detach().clone() for _, p in params]
    W = WEIGHTS
    allpt = sorted(f[:-3] for f in os.listdir(W) if f.endswith(".pt"))
    ft = [f for f in allpt if f.startswith("ho_")] if a.prefix else [f for f in allpt if not f.startswith("ho_")]
    if not ft:
        raise SystemExit("no finetunes match")
    sds = [torch.load(os.path.join(W, f + ".pt"), map_location="cpu", weights_only=False)["model_state_dict"] for f in ft]
    tau = [torch.stack([sd[n].to(DEV).float() for sd in sds]) - t0[None] for (n, _), t0 in zip(params, theta0)]
    del sds
    pre = a.prefix
    path_models = [m for m in (f"{pre}per_dataset_{cp}", f"{pre}loo_{cp}", f"{pre}all_datasets") if m in ft]
    ED = os.path.join(XAI, "effort")
    efiles = [os.path.join(ED, f"{cp}.csv"), os.path.join(ED, f"{cp}_reptile.csv")]
    eff = [Effort(f) if os.path.exists(f) else None for f in efiles]
    if eff[0] is None:
        raise SystemExit("no effort grid for " + cp)
    nE = 2
    hooks = Hooks(model)
    print(f"{cp}: {len(ft)} finetunes, probes for default + {path_models}; reptile effort grid: {eff[1] is not None}", flush=True)

    def set_weights(k):
        with torch.no_grad():
            for (_, p), t0, tk in zip(params, theta0, tau):
                p.copy_(t0 if k is None else t0 + tk[k])

    def grads():
        return [torch.zeros_like(p) if p.grad is None else p.grad.detach().clone() for _, p in params]

    def dots_all(g):
        return torch.stack([(tk * gi[None]).flatten(1).sum(1) for tk, gi in zip(tau, g)], 1).cpu().numpy()

    def forward(b, grad=False, layers=False):
        hooks.reset()
        hooks.want_layers = layers
        hooks.on = True
        clf.fit_from_preprocessed(b.X_context, b.y_context, b.cat_indices, b.configs, performance_options=perf_g if grad else perf)
        logits = clf.forward(b.X_query, return_logits=True)
        hooks.on = False
        return (logits[:, 1] - logits[:, 0]).reshape(-1).float()   # class logits (model output), presence = class 1

    tasks = load_tasks(os.path.join(XAI, "tasks", cp))
    if a.limit:
        tasks = tasks[:a.limit]
    od = os.path.join(XAI, "bias_ho" if a.prefix else "bias", cp)
    os.makedirs(od, exist_ok=True)
    nF, nT, nPm = len(ft), len(names), 1 + len(path_models)
    for t in tasks:
        safe = "".join(c if c.isalnum() or c in "-_." else "_" for c in f"{t.source}__{t.species}")
        f = os.path.join(od, safe + ".npz")
        if os.path.exists(f):
            continue
        t0s = time.time()
        if t.train_xy is None or t.test_xy is None:
            print("skip (no coordinates)", t.key, flush=True)
            continue
        rng = np.random.default_rng([SEED, zlib.crc32(t.key.encode("utf-8")), 0])
        # the same draw as lca.py draw 0: context rows, then query sites
        from tabpfnsdm.tasks import balanced_rows
        ci = balanced_rows(t.y_train, 1500, rng)
        qi = np.arange(len(t.y_test))
        if len(qi) > 3000:
            qi = np.sort(rng.choice(qi, 3000, replace=False))
        if len(np.unique(t.y_test[qi])) < 2 or len(np.unique(t.y_train[ci])) < 2:
            print("skip (one class)", t.key, flush=True)
            continue
        ds = dict(X_train=t.X_train[ci].astype(np.float32), y_train=t.y_train[ci],
                  X_test=t.X_test[qi].astype(np.float32), y_test=t.y_test[qi])
        b = make_batches(clf, ds)[0]
        yq = torch.tensor(t.y_test[qi], device=DEV).long()
        yc = torch.tensor(t.y_train[ci], device=DEV).long()
        ec = [torch.tensor(e.at(t.train_xy[ci]), device=DEV) if e is not None else None for e in eff]
        eq = [torch.tensor(e.at(t.test_xy[qi]), device=DEV) if e is not None else None for e in eff]
        Xc = torch.tensor(ds["X_train"], device=DEV)
        mu = torch.nanmean(Xc, 0)
        Xc = torch.where(torch.isnan(Xc), mu, Xc)
        sd = Xc.std(0)
        sd = torch.where(sd > 0, sd, torch.ones_like(sd))
        Zc = (Xc - mu) / sd
        Xq = torch.tensor(ds["X_test"], device=DEV)
        Zq = (torch.where(torch.isnan(Xq), mu, Xq) - mu) / sd
        d2 = torch.cdist(Zq, Zc) ** 2
        ecc = []                                         # context effort centred within class, for the probes
        for e in ec:
            if e is None:
                ecc.append(None)
                continue
            x = e.clone()
            for c in (0, 1):
                m = (yc == c) & torch.isfinite(x)
                if m.any():
                    x[m] = x[m] - x[m].mean()
            ecc.append(x)

        out_o = np.full((nE, 1 + nF, 3), np.nan)          # outcome stats; model 0 = default
        out_t = np.full((nE, 1 + nF, 3), np.nan)          # vote tilts
        out_v = np.full((nE, 1 + nF, len(VOTE_COV)), np.nan)
        aucs = np.full(1 + nF, np.nan)
        probe = np.full((nE, nPm, 2, NL), np.nan)         # [effort, model, sites/context, layer]
        base = np.full((nE, 2), np.nan)                   # raw-predictor baseline [effort, sites/context]
        ncalls = 0

        def record(i, z, layers_i=None):
            nonlocal ncalls
            aucs[i] = score(yq.cpu().numpy(), torch.sigmoid(z).cpu().numpy())["roc_auc"]
            ncalls = len(hooks.votes)
            for tg in hooks.targets:
                if not (torch.equal(tg, yc) or torch.equal(tg, 1 - yc)):
                    raise RuntimeError("decoder context labels are not the context rows in order")
            w = torch.stack(hooks.votes).mean(0)
            if w.shape != (len(qi), len(ci)):
                raise RuntimeError(f"vote shape {tuple(w.shape)}")
            for k in range(nE):
                if eq[k] is None:
                    continue
                out_o[k, i] = outcome(z, eq[k], yq)
                out_t[k, i], out_v[k, i] = vote_stats(w, ec[k], eq[k], yc, d2)
            if layers_i is not None:
                if len(hooks.layers) != NL or hooks.ntrain != len(ci):
                    raise RuntimeError(f"captured {len(hooks.layers)} layers, {hooks.ntrain} context rows")
                for li, H in enumerate(hooks.layers):
                    for k in range(nE):
                        if eq[k] is None:
                            continue
                        probe[k, layers_i, 0, li] = ridge_cv_r2(H[len(ci):], eq[k])
                        probe[k, layers_i, 1, li] = ridge_cv_r2(H[:len(ci)], ecc[k])
            hooks.reset()

        # default: gradient passes first (debiasing loss per effort measure, then the survey ranking loss)
        set_weights(None)
        first = np.full((nE, nF, nT), np.nan)
        gb_gr = np.full((nE, nT), np.nan)
        gb2 = np.full((nE, nT), np.nan)
        lbias0 = np.full(nE, np.nan)
        model.zero_grad(set_to_none=True)
        z = forward(b, grad=True)
        y = yq
        l_rank = torch.nn.functional.softplus(-(z[y == 1][:, None] - z[y == 0][None, :])).mean()
        l_rank.backward(retain_graph=True)
        g_rank = grads()
        gr2 = np.array([float((x * x).sum()) for x in g_rank])
        for k in range(nE):
            if eq[k] is None or not torch.isfinite(eq[k]).any() or eq[k][torch.isfinite(eq[k])].std() == 0:
                continue
            ok = torch.isfinite(eq[k])
            model.zero_grad(set_to_none=True)
            lb = partial_corr(z[ok], eq[k][ok].float(), y[ok]) ** 2
            lb.backward(retain_graph=True)
            g = grads()
            lbias0[k] = float(lb)
            first[k] = dots_all(g)
            gb_gr[k] = np.array([float((x * yy).sum()) for x, yy in zip(g, g_rank)])
            gb2[k] = np.array([float((x * x).sum()) for x in g])
            del g
        first_rank = dots_all(g_rank)
        del g_rank, z, l_rank
        model.zero_grad(set_to_none=True)
        with torch.no_grad():
            z = forward(b, layers=True)
            record(0, z, 0)
            for k in range(nE):
                if eq[k] is None:
                    continue
                base[k, 0] = ridge_cv_r2(torch.cat([Zq, Zq ** 2], 1), eq[k])
                base[k, 1] = ridge_cv_r2(torch.cat([Zc, Zc ** 2], 1), ecc[k])
            for j, m in enumerate(ft):
                set_weights(j)
                lay = m in path_models
                z = forward(b, layers=lay)
                record(1 + j, z, 1 + path_models.index(m) if lay else None)
        set_weights(None)
        save_npz(f, finetunes=np.array(ft, dtype=str), path_models=np.array(["default"] + path_models, dtype=str),
                 tensors=np.array(names, dtype=str), efforts=np.array(["target_group", "reptile"]),
                 vote_covariates=np.array(VOTE_COV), auc=aucs, outcome=out_o, tilt=out_t, vote_reg=out_v, probe=probe,
                 probe_baseline=base, first_bias=first, first_rank=first_rank, gbias_grank=gb_gr, gbias2=gb2, grank2=gr2,
                 lbias0=lbias0, n_context=len(ci), n_sites=len(qi), n_pres=int((t.y_train == 1).sum()),
                 effort_sd_sites=np.array([float(e[torch.isfinite(e)].std()) if e is not None else np.nan for e in eq]),
                 effort_sd_context=np.array([float(e[torch.isfinite(e)].std()) if e is not None else np.nan for e in ec]),
                 decoder_calls=ncalls)
        i_own = 1 + ft.index(path_models[0]) if path_models else 0
        print(f"{time.strftime('%H:%M:%S')} {t.key} auc {aucs[0]:.3f} -> own {aucs[i_own]:.3f} | effort slope (SD) "
              f"{out_o[0, 0, 1]:+.3f} -> {out_o[0, i_own, 1]:+.3f} | tilt {out_t[0, 0, 0]:+.3f} -> {out_t[0, i_own, 0]:+.3f} | "
              f"vote b_effort {out_v[0, 0, 0]:+.3f} -> {out_v[0, i_own, 0]:+.3f} | probe sites L0/12/24 "
              f"{probe[0, 0, 0, 0]:.2f}/{probe[0, 0, 0, 12]:.2f}/{probe[0, 0, 0, 24]:.2f} base {base[0, 0]:.2f} | "
              f"calls {ncalls} | {time.time() - t0s:.0f} s", flush=True)
        torch.cuda.empty_cache()
    print("END", flush=True)


if __name__ == "__main__":
    main()
