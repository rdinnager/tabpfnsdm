"""Finetuning TabPFN on many species at once, as the paper's revision runs did, and scoring with
finetuned weights.

The recipe (the e7 runs: hpc/jobs/e7-arms.sh, e7-loo.sh, e7-blk.sh driving
scripts/run_e4_combined.R and python/finetune_tabpfn_iterative.py):

* every parameter trained, none frozen; AdamW (weight decay 0.01, torch's default);
* base learning rate 1e-6, scaled by sqrt(8) for gradient accumulation over 8 tasks;
* linear warm-up over the first 5% of optimizer steps from 1/25 of the peak, then cosine decay
  to 1/25,000 of the peak, spanning all epochs (40);
* loss: cross-entropy over the query rows, mean-reduced per task, divided by the
  accumulation count;
* one task per species per slot: context = presence-background rows, query = survey sites,
  each balanced and capped at 1,500 rows; context augmented each epoch;
* the training model is TabPFN with 2 estimators in batched fit mode;
* the final epoch's weights are kept; nothing is selected by validation.

Changed from the paper's runs on purpose (Russell, 2026-11-12, for the rerun): noise predictors
reach the query as well as the context, spatial blanking runs wherever context coordinates are
given (the runs' real tasks carried none), and the model seed is 32639, not 12345.
"""

from __future__ import annotations

import json
import math
import os
import tempfile
import time
from dataclasses import asdict, dataclass, field

import numpy as np

from .tasks import build_epoch, epoch_slots
from .variants import resolve_checkpoint

CHECKPOINT_FORMAT = "tabpfnsdm-finetuned-1"


@dataclass
class FinetuneConfig:
    checkpoint: str = "v3_default"     # the base model; never "auto"
    epochs: int = 40
    lr: float = 1e-6                   # base LR, before accumulation scaling
    grad_accum: int = 8
    lr_accum_scale: str = "sqrt"       # "sqrt", "linear" or "none"
    warmup_pct: float = 0.05
    weight_decay: float = 0.01
    max_context: int = 1500
    max_query: int = 1500
    target_per_source: int = 2270      # tasks per source per epoch (per-dataset arms: 2270)
    cap_sources: bool = False          # all-datasets models: True, target = 2258 / n_sources
    augment: bool = True
    augment_args: dict = field(default_factory=dict)
    block_cv: bool = False             # train on one block-CV fold per task, fresh each epoch
    n_estimators_train: int = 2
    seed: int = 32639                  # data draws
    model_seed: int = 32639            # torch / TabPFN seed (the paper's runs used 12345)
    device: str = "auto"
    max_steps: int | None = None       # stop after this many optimizer steps (smoke tests)
    save_every_epoch: bool = False


def _device(device):
    import torch

    if device == "auto":
        return "cuda" if torch.cuda.is_available() else "cpu"
    return device


def _set_seeds(seed):
    import random

    import torch

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def training_classifier(checkpoint, device, n_estimators=2, seed=32639):
    """The TabPFN classifier whose single model is trained (batched fit mode)."""
    import torch
    from tabpfn import TabPFNClassifier

    clf = TabPFNClassifier(model_path=resolve_checkpoint(checkpoint), ignore_pretraining_limits=True,
                           device=device, n_estimators=n_estimators, random_state=seed,
                           inference_precision=torch.float32, fit_mode="batched",
                           differentiable_input=False)
    clf._initialize_model_variables()
    clf.softmax_temperature_ = clf.softmax_temperature
    if len(clf.models_) != 1:
        raise ValueError("finetuning needs exactly one model in the classifier")
    return clf


def _preprocess(clf, ds, seed):
    """One dataset through TabPFN's preprocessing, with the caller's split kept exactly."""
    from tabpfn.finetuning.data_util import get_preprocessed_dataset_chunks

    n_train = len(ds["X_train"])

    def identity_split(X, y, random_state=None, stratify=None):  # noqa: ARG001
        return X[:n_train], X[n_train:], y[:n_train], y[n_train:]

    return get_preprocessed_dataset_chunks(
        calling_instance=clf,
        X_raw=np.vstack([ds["X_train"], ds["X_test"]]).astype(np.float32),
        y_raw=np.concatenate([ds["y_train"], ds["y_test"]]).astype(np.int64),
        split_fn=identity_split, max_data_size=None, model_type="classifier",
        equal_split_size=False, data_shuffle_seed=seed, preprocessing_random_state=seed,
        shuffle=False)


def lr_schedule(optimizer, total_steps, peak_lr, warmup_pct):
    """Linear warm-up from peak/25 to peak over warmup_pct of the steps, then cosine to peak/25000."""
    from torch.optim.lr_scheduler import CosineAnnealingLR, LinearLR, SequentialLR

    warm = max(1, int(round(warmup_pct * total_steps)))
    decay = max(1, total_steps - warm)
    for g in optimizer.param_groups:
        g["lr"] = peak_lr
    return SequentialLR(optimizer, milestones=[warm], schedulers=[
        LinearLR(optimizer, start_factor=1 / 25, end_factor=1.0, total_iters=warm),
        CosineAnnealingLR(optimizer, T_max=decay, eta_min=peak_lr / 25000)])


def peak_lr(cfg):
    f = {"sqrt": math.sqrt(cfg.grad_accum), "linear": float(cfg.grad_accum), "none": 1.0}[cfg.lr_accum_scale]
    return cfg.lr * (f if cfg.grad_accum > 1 else 1.0)


def save_weights(model, path, cfg, epoch, extra=None):
    """Weights plus the base checkpoint they came from, written temp-then-rename."""
    import torch

    payload = {"format": CHECKPOINT_FORMAT, "model_state_dict": model.state_dict(),
               "base_checkpoint": cfg.checkpoint, "epoch": int(epoch),
               "config": json.dumps(asdict(cfg)), **(extra or {})}
    d = os.path.dirname(os.path.abspath(path))
    os.makedirs(d, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=d, suffix=".tmp")
    os.close(fd)
    torch.save(payload, tmp)
    if os.path.getsize(tmp) == 0:
        raise OSError(f"empty write: {tmp}")
    os.replace(tmp, path)
    return path


def read_weights(path):
    """The saved dict, and the base checkpoint name it needs (None for the original runs'
    files, which did not record it: those were trained from v3_default)."""
    import torch

    ck = torch.load(path, map_location="cpu", weights_only=False)
    if "model_state_dict" not in ck:
        raise ValueError(f"{path}: no model_state_dict; not a finetuned TabPFN checkpoint")
    return ck, ck.get("base_checkpoint")


def _state_path(output):
    return output + ".state"


def _resume_key(cfg):
    """The settings a resumed run must share with the run that wrote the state (device and the
    smoke-test step cap may differ)."""
    d = asdict(cfg)
    for k in ("device", "max_steps", "save_every_epoch"):
        d.pop(k, None)
    return json.dumps(d, sort_keys=True)


def _save_state(path, model, optimizer, scheduler, total, epoch, steps_done, history, cfg):
    """Everything needed to continue after ``epoch``, written temp-then-rename."""
    import random

    import torch

    payload = {"model_state_dict": model.state_dict(), "optimizer": optimizer.state_dict(),
               "scheduler": scheduler.state_dict(), "total": int(total), "epoch": int(epoch),
               "steps_done": int(steps_done), "history": history, "resume_key": _resume_key(cfg),
               "rng": {"torch": torch.get_rng_state(),
                       "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
                       "numpy": np.random.get_state(), "random": random.getstate()}}
    d = os.path.dirname(os.path.abspath(path))
    os.makedirs(d, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=d, suffix=".tmp")
    os.close(fd)
    torch.save(payload, tmp)
    if os.path.getsize(tmp) == 0:
        raise OSError(f"empty write: {tmp}")
    os.replace(tmp, path)


def finetune(tasks, output, config=None, log=print):
    """Finetune on a list of Task objects and write the final weights to ``output``.

    Returns a list of per-epoch dicts (epoch, mean training loss, optimizer steps, seconds).

    Resumable: after every epoch the model, optimizer, scheduler and random states go to
    ``<output>.state``; a run started again with the same settings continues from the last
    finished epoch (each epoch's tasks are drawn from (seed, epoch), so the continuation is
    the same run). The state file is removed once the final weights are written. A state
    written with different settings is refused, never silently reused.
    """
    import torch
    from torch.optim import AdamW
    from torch.utils.data import DataLoader, ConcatDataset
    from tabpfn.architectures.interface import PerformanceOptions
    from tabpfn.finetuning.data_util import meta_dataset_collator

    cfg = config or FinetuneConfig()
    if str(cfg.checkpoint).lower() == "auto":
        raise ValueError('checkpoint "auto" is not allowed: name the base model')
    device = _device(cfg.device)
    _set_seeds(cfg.model_seed)
    clf = training_classifier(cfg.checkpoint, device, cfg.n_estimators_train, cfg.model_seed)
    model = clf.models_[0]
    model.train()

    slots, by_src = epoch_slots(tasks, cfg.target_per_source, cfg.cap_sources)
    if cfg.augment and cfg.augment_args.get("p_blank", 0.25) > 0:
        n_no = sum(t.train_xy is None for t in tasks)
        if n_no:
            log(f"[finetune] WARNING: {n_no} of {len(tasks)} species have no context coordinates "
                f"(train_xy); spatial blanking cannot run on them")
    log(f"[finetune] {len(tasks)} species in {len(by_src)} sources -> {len(slots)} tasks/epoch; "
        f"{cfg.epochs} epochs; base {cfg.checkpoint}; device {device}")
    # Activation checkpointing (recomputing layers in the backward pass) saves GPU memory and
    # leaves the numbers unchanged; the original runs used it. torch refuses it on a CPU-only
    # forward pass ("device state was initialized in the forward pass of a Checkpoint"), so it
    # is on for CUDA only.
    perf = PerformanceOptions(force_recompute_layer=device != "cpu", use_chunkwise_inference=False)
    loss_fn = torch.nn.CrossEntropyLoss(reduction="none")
    optimizer = scheduler = None
    history, steps_done, total, start = [], 0, None, 1

    state_path = _state_path(output)
    if os.path.exists(state_path):
        import random

        st = torch.load(state_path, map_location="cpu", weights_only=False)
        if st.get("resume_key") != _resume_key(cfg):
            raise ValueError(f"{state_path} was written with different settings; remove it to start "
                             f"afresh, or rerun with the settings it was written with")
        model.load_state_dict(st["model_state_dict"])
        # the model goes to its device BEFORE the optimizer state is loaded: load_state_dict() puts the state on
        # the parameters' device, and a fresh run's state is born on the GPU at its first step. Without this the
        # resumed state stayed on the CPU and the first step failed (2026-11-17, cuda:0 vs cpu).
        model.to(device)
        total = st["total"]
        optimizer = AdamW(model.parameters(), lr=peak_lr(cfg), weight_decay=cfg.weight_decay)
        scheduler = lr_schedule(optimizer, total, peak_lr(cfg), cfg.warmup_pct)
        optimizer.load_state_dict(st["optimizer"])
        scheduler.load_state_dict(st["scheduler"])
        steps_done, history, start = st["steps_done"], st["history"], st["epoch"] + 1
        torch.set_rng_state(st["rng"]["torch"])
        if st["rng"]["cuda"] is not None and torch.cuda.is_available():
            torch.cuda.set_rng_state_all(st["rng"]["cuda"])
        np.random.set_state(st["rng"]["numpy"])
        random.setstate(st["rng"]["random"])
        log(f"[finetune] resuming after epoch {st['epoch']} (step {steps_done}) from {state_path}")

    for epoch in range(start, cfg.epochs + 1):
        t0 = time.time()
        data = build_epoch(tasks, slots, by_src, epoch, cfg.seed, augment=cfg.augment,
                           block_cv=cfg.block_cv, max_context=cfg.max_context,
                           max_query=cfg.max_query, augment_args=cfg.augment_args)
        pre = ConcatDataset([_preprocess(clf, d, cfg.seed) for d in data])
        g = torch.Generator()
        g.manual_seed(cfg.model_seed + epoch)
        loader = DataLoader(pre, batch_size=1, shuffle=True, collate_fn=meta_dataset_collator,
                            generator=g)
        if optimizer is None:
            # the horizon is fixed from epoch 1's task count, as in create_training_state()
            total = -(-len(loader) // cfg.grad_accum) * cfg.epochs
            optimizer = AdamW(model.parameters(), lr=peak_lr(cfg), weight_decay=cfg.weight_decay)
            scheduler = lr_schedule(optimizer, total, peak_lr(cfg), cfg.warmup_pct)
            log(f"[finetune] {total} optimizer steps; peak LR {peak_lr(cfg):.3g}")
        losses, n_acc = [], 0
        for batch in loader:
            Xc, Xq, yc, yq = batch.X_context, batch.X_query, batch.y_context, batch.y_query
            ys = yc if isinstance(yc, (list, tuple)) else [yc]
            cls_c = set(torch.cat([t.reshape(-1).unique() for t in ys]).tolist())
            if cls_c != set(yq.reshape(-1).unique().tolist()):
                continue                 # check_class_consistency(): skip, as the original did
            if n_acc % cfg.grad_accum == 0:
                optimizer.zero_grad()
            clf.fit_from_preprocessed(Xc, yc, batch.cat_indices, batch.configs, performance_options=perf)
            logits = clf.forward(Xq, return_logits=True)
            loss = loss_fn(logits, yq.to(device)).mean()
            (loss / cfg.grad_accum).backward()
            n_acc += 1
            losses.append(float(loss.item()))
            if n_acc % cfg.grad_accum == 0:
                optimizer.step()
                scheduler.step()
                steps_done += 1
                if cfg.max_steps and steps_done >= cfg.max_steps:
                    break
        if n_acc % cfg.grad_accum and not (cfg.max_steps and steps_done >= cfg.max_steps):
            optimizer.step()          # flush the tail of the epoch
            scheduler.step()
            steps_done += 1
        rec = dict(epoch=epoch, train_loss=float(np.mean(losses)) if losses else float("nan"),
                   tasks=len(losses), steps=steps_done, lr=optimizer.param_groups[0]["lr"],
                   seconds=time.time() - t0)
        history.append(rec)
        log(f"[finetune] epoch {epoch}: loss {rec['train_loss']:.4f}, {rec['tasks']} tasks, "
            f"step {steps_done}, LR {rec['lr']:.3g}, {rec['seconds']:.0f} s")
        if cfg.save_every_epoch:
            root, ext = os.path.splitext(output)
            save_weights(model, f"{root}_epoch{epoch:03d}{ext or '.pt'}", cfg, epoch)
        if cfg.max_steps and steps_done >= cfg.max_steps:
            break
        if epoch < cfg.epochs:
            _save_state(state_path, model, optimizer, scheduler, total, epoch, steps_done, history, cfg)
    save_weights(model, output, cfg, history[-1]["epoch"], extra={"history": history})
    if os.path.exists(state_path):
        os.remove(state_path)
    return history


# ---------------------------------------------------------------------------
# Inference with finetuned weights
# ---------------------------------------------------------------------------
_NATIVE = {}


def native_checkpoint(weights, checkpoint=None):
    """A TabPFN-format checkpoint holding the finetuned weights, built once per file.

    The base architecture is ``checkpoint`` if given, else the base recorded in the file, else
    "v3_default" (what the original runs, which recorded none, were trained from).

    A file that is already a TabPFN-format checkpoint (keys ``state_dict`` and ``config``, as
    ``tabpfn.model_loading.save_tabpfn_model`` writes, and as the released weights are) is returned
    as it is when its name carries a TabPFN version (``v3``, ``v2.5``, ...), else copied to a name
    that does. tabpfn 8.x picks the model version from the FILE NAME and falls back to v2 when the
    name has none; checked 2026-11-28 that this leaves the predictions unchanged (the inference
    settings come from the checkpoint) and only lowers the CPU row limit, but the name is kept
    right so nothing depends on that.
    """
    import shutil

    import torch
    from tabpfn import TabPFNClassifier
    from tabpfn.model_loading import save_tabpfn_model

    st = os.stat(weights)
    key = (os.path.abspath(weights), st.st_mtime, st.st_size, checkpoint)
    if key in _NATIVE and os.path.exists(_NATIVE[key]):
        return _NATIVE[key]
    raw = torch.load(weights, map_location="cpu", weights_only=False)
    if isinstance(raw, dict) and "state_dict" in raw and "config" in raw and "model_state_dict" not in raw:
        name = os.path.basename(weights)
        if any(v in name for v in ("v2.5", "v2.6", "v3")):
            _NATIVE[key] = weights
            return weights
        tag = "v2.5" if str(checkpoint or "").startswith("v25") else "v3"
        path = os.path.join(tempfile.mkdtemp(prefix="tabpfnsdm_"), f"tabpfn-{tag}-classifier-{name}")
        shutil.copy(weights, path)
        _NATIVE[key] = path
        return path
    del raw
    ck, base = read_weights(weights)
    if checkpoint is not None and base is not None and checkpoint != base:
        raise ValueError(f"{weights} was finetuned from {base!r}, not {checkpoint!r}")
    base = checkpoint or base or "v3_default"
    shell = TabPFNClassifier(model_path=resolve_checkpoint(base), n_estimators=2,
                             ignore_pretraining_limits=True, device="cpu")
    shell._initialize_model_variables()
    shell.models_[0].load_state_dict(ck["model_state_dict"])
    d = tempfile.mkdtemp(prefix="tabpfnsdm_")
    tag = "v2.5" if base.startswith("v25") else "v3"   # tabpfn reads the model version from the file name
    path = os.path.join(d, f"tabpfn-{tag}-classifier-finetuned-native.ckpt")
    save_tabpfn_model(shell, path)
    _NATIVE[key] = path
    return path


def score_tasks(tasks, weights=None, checkpoint=None, n_estimators=16, device="auto",
                seed=32639, block_cv=False):
    """Per-site predictions and scores for every task, with default or finetuned weights.

    Each task's context goes to the balanced ensemble (``predict_balanced_ensemble``); its
    survey sites are predicted and scored. Returns (sites, scores) as lists of dicts. With
    ``block_cv`` each task is scored on one block-CV fold (numpy draws, not the R fold).
    ``checkpoint`` is the base model: "v3_default" when None and no weights are given; with
    weights, the base recorded in the weights file (an explicit value must agree with it).
    """
    import zlib

    from .ensemble import balanced_subsample_indices, predict_balanced_ensemble
    from .tasks import block_cv_folds, pick_fold

    ckpt = native_checkpoint(weights, checkpoint) if weights else (checkpoint or "v3_default")
    sites, scores = [], []
    for t in tasks:
        Xtr, ytr, Xte, yte, rows = t.X_train, t.y_train, t.X_test, t.y_test, np.arange(len(t.y_test))
        if block_cv:
            rng = np.random.default_rng([seed, zlib.crc32(t.key.encode("utf-8"))])
            f = pick_fold(block_cv_folds(t.train_xy, t.test_xy, rng=rng), ytr, yte, rng)
            if f is None:
                continue
            Xtr, ytr, Xte, yte, rows = Xtr[f["train"]], ytr[f["train"]], Xte[f["test"]], yte[f["test"]], f["test"]
        if len(np.unique(ytr)) < 2:
            continue
        idx = balanced_subsample_indices(ytr, n_estimators=n_estimators, seed=seed)
        p = predict_balanced_ensemble(Xtr, ytr, Xte, idx, checkpoint=ckpt, device=device, seed=seed)
        for r, o, q in zip(rows, yte, p):
            sites.append(dict(source=t.source, species=t.species, row=int(r), occ=int(o), p=float(q)))
        scores.append(dict(source=t.source, species=t.species, n_sites=len(yte), **score(yte, p)))
    return sites, scores


def score(y, p):
    """ROC-AUC, PR-AUC (yardstick's definition) and calibration slope, as the R score_sdm()."""
    y = np.asarray(y)
    p = np.asarray(p, dtype=np.float64)
    if len(np.unique(y)) < 2:
        return dict(roc_auc=float("nan"), pr_auc=float("nan"), calibration_slope=float("nan"))
    from scipy.stats import rankdata

    r = rankdata(p)
    n1, n0 = (y == 1).sum(), (y == 0).sum()
    roc = (r[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)
    o = np.argsort(-p, kind="stable")
    ps, ys = p[o], y[o]
    last = np.append(ps[1:] != ps[:-1], True)
    tp, fp = np.cumsum(ys == 1)[last], np.cumsum(ys == 0)[last]
    rec = np.concatenate([[0.0], tp / n1])
    prec = np.concatenate([[1.0], tp / (tp + fp)])
    pr = float(np.sum(np.diff(rec) * (prec[1:] + prec[:-1]) / 2))
    return dict(roc_auc=float(roc), pr_auc=pr, calibration_slope=_slope(y, p))


def _slope(y, p, iters=50):
    eps = 1e-7
    x = np.log(np.clip(p, eps, 1 - eps) / (1 - np.clip(p, eps, 1 - eps)))
    X = np.column_stack([np.ones_like(x), x])
    b = np.zeros(2)
    for _ in range(iters):           # Newton-Raphson logistic regression
        mu = 1 / (1 + np.exp(-(X @ b)))
        w = mu * (1 - mu)
        H = X.T @ (X * w[:, None])
        try:
            step = np.linalg.solve(H, X.T @ (y - mu))
        except np.linalg.LinAlgError:
            return float("nan")
        b = b + step
        if np.max(np.abs(step)) < 1e-10:
            break
    return float(b[1])
