"""Building one epoch of finetuning tasks: source weighting, block-CV folds, augmentation and
balanced subsampling, as the paper's revision runs did them (scripts/run_e4_combined.R,
R/mixed_corpus.R, create_balanced_cv_dataset() in scripts/finetune_tabpfn_iterative.R).

A task is one species: its presence-background table is the context, its survey sites are the
query, and the survey labels are the targets. Everything here is numpy; draws use numpy's
generator, so they are not the R runs' draws, only the same procedure.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field

import numpy as np


# ---------------------------------------------------------------------------
# Task container and I/O
# ---------------------------------------------------------------------------
@dataclass
class Task:
    source: str
    species: str
    X_train: np.ndarray            # context predictors (rows: presences and background)
    y_train: np.ndarray            # 1 presence, 0 background
    X_test: np.ndarray             # survey sites
    y_test: np.ndarray             # 1 present, 0 absent
    features: list = field(default_factory=list)
    train_xy: np.ndarray | None = None   # lon, lat of context rows (block CV, blanking)
    test_xy: np.ndarray | None = None    # lon, lat of survey sites

    @property
    def key(self):
        return f"{self.source}::{self.species}"


def make_task(source, species, X_train, y_train, X_test, y_test, features=None,
              train_xy=None, test_xy=None):
    X_train = np.asarray(X_train, dtype=np.float64)
    X_test = np.asarray(X_test, dtype=np.float64)
    if X_train.ndim != 2 or X_test.ndim != 2 or X_train.shape[1] != X_test.shape[1]:
        raise ValueError(f"{source}::{species}: X_train and X_test must be matrices with the same columns")
    feats = list(features) if features is not None else [f"x{j}" for j in range(X_train.shape[1])]
    if len(feats) != X_train.shape[1]:
        raise ValueError(f"{source}::{species}: {len(feats)} feature names for {X_train.shape[1]} columns")
    return Task(str(source), str(species), X_train, np.asarray(y_train, dtype=np.int64),
                X_test, np.asarray(y_test, dtype=np.int64), feats,
                None if train_xy is None else np.asarray(train_xy, dtype=np.float64),
                None if test_xy is None else np.asarray(test_xy, dtype=np.float64))


def save_task(task, directory):
    """One .npz per task, written to a temporary name and renamed into place."""
    os.makedirs(directory, exist_ok=True)
    safe = "".join(c if c.isalnum() or c in "-_." else "_" for c in f"{task.source}__{task.species}")
    path = os.path.join(directory, safe + ".npz")
    tmp = path + ".tmp.npz"
    arrays = dict(source=np.array(task.source), species=np.array(task.species),
                  X_train=task.X_train, y_train=task.y_train, X_test=task.X_test,
                  y_test=task.y_test, features=np.array(task.features, dtype=str))
    if task.train_xy is not None:
        arrays["train_xy"] = task.train_xy
    if task.test_xy is not None:
        arrays["test_xy"] = task.test_xy
    np.savez(tmp, **arrays)
    if os.path.getsize(tmp) == 0:
        raise OSError(f"empty write: {tmp}")
    os.replace(tmp, path)
    return path


def load_tasks(directory):
    """Every .npz task in a directory, sorted by file name."""
    out = []
    for fn in sorted(os.listdir(directory)):
        if not fn.endswith(".npz") or fn.endswith(".tmp.npz"):
            continue
        z = np.load(os.path.join(directory, fn), allow_pickle=False)
        out.append(make_task(str(z["source"]), str(z["species"]), z["X_train"], z["y_train"],
                             z["X_test"], z["y_test"], [str(f) for f in z["features"]],
                             z["train_xy"] if "train_xy" in z.files else None,
                             z["test_xy"] if "test_xy" in z.files else None))
    if not out:
        raise FileNotFoundError(f"no .npz tasks in {directory}")
    return out


# ---------------------------------------------------------------------------
# Source weighting: per-dataset duplication and the all-datasets equal share
# ---------------------------------------------------------------------------
def epoch_slots(tasks, target_per_source, cap_sources=False):
    """The fixed list of task slots every epoch iterates over.

    Each source is weighted to about ``target_per_source`` tasks per epoch, as
    ``source_weights()`` in run_e4_combined.R: a source with fewer species is duplicated
    ``max(1, round(target / n_species))`` times. With ``cap_sources`` a source with MORE species
    than the target gets exactly ``target`` slots, refilled each epoch from a seeded permutation
    of its full pool (``slot_species()``), so every species is seen over the run while the
    number of tasks per epoch never changes.

    Returns a list of (source, index_or_None, slot_number) where index_or_None indexes the
    source's species list (None = a capped slot, filled per epoch).
    """
    by_src = {}
    for i, t in enumerate(tasks):
        by_src.setdefault(t.source, []).append(i)
    slots = []
    for src in sorted(by_src):
        idx = by_src[src]
        if cap_sources and len(idx) > target_per_source:
            slots += [(src, None, k) for k in range(int(target_per_source))]
            continue
        w = max(1, int(round(target_per_source / len(idx))))
        for _ in range(w):
            slots += [(src, i, None) for i in idx]
    return slots, by_src


def slot_species(by_src, src, k, epoch, seed, source_order):
    """The species a capped slot holds this epoch (permutation seeded on epoch and source)."""
    pool = by_src[src]
    rng = np.random.default_rng([seed, epoch, source_order.index(src)])
    perm = rng.permutation(len(pool))
    return pool[perm[k % len(pool)]]


# ---------------------------------------------------------------------------
# Spatial block CV over survey sites (R/survey_block_cv.R)
# ---------------------------------------------------------------------------
def _xyz_km(lonlat):
    a = np.radians(lonlat[:, 0])
    b = np.radians(lonlat[:, 1])
    return 6371.0 * np.column_stack([np.cos(b) * np.cos(a), np.cos(b) * np.sin(a), np.sin(b)])


def _block_ids(lonlat, lat0, block_km):
    bx = np.floor(lonlat[:, 0] * 111.32 * np.cos(np.radians(lat0)) / block_km).astype(np.int64)
    by = np.floor(lonlat[:, 1] * 110.57 / block_km).astype(np.int64)
    return np.array([f"{x} {y}" for x, y in zip(bx, by)])


def _nearest_km(sites, pts, chunk=4000):
    out = np.empty(len(pts))
    for st in range(0, len(pts), chunk):
        p = pts[st:st + chunk]
        d2 = ((p[:, None, :] - sites[None, :, :]) ** 2).sum(-1)
        out[st:st + chunk] = np.sqrt(d2.min(1))
    return out


_BLOCK_CACHE = {}


def _block_pre(train_xy, test_xy, block_km, gap_km):
    """What block_cv_folds() needs that does not depend on the random fold assignment, computed
    once per task (2026-11-17: recomputing it every epoch made block-CV finetuning ~10x slower).
    Exact: the same per-pair distances, compared with the same threshold."""
    key = (id(train_xy), id(test_xy), block_km, gap_km)
    hit = _BLOCK_CACHE.get(key)
    if hit is not None and hit["train_xy"] is train_xy and hit["test_xy"] is test_xy:
        return hit
    lat0 = float(np.median(np.concatenate([train_xy[:, 1], test_xy[:, 1]])))
    tb = _block_ids(train_xy, lat0, block_km)
    sb = _block_ids(test_xy, lat0, block_km)
    ub = list(dict.fromkeys(sb))
    pos = {b: i for i, b in enumerate(ub)}
    sb_idx = np.array([pos[b] for b in sb], dtype=np.int64)
    tb_idx = np.array([pos.get(b, -1) for b in tb], dtype=np.int64)
    ptr, pte = _xyz_km(train_xy), _xyz_km(test_xy)
    ci, cj = [], []          # (site, train row) pairs at most gap_km apart
    for st in range(0, len(ptr), 4000):
        d = np.sqrt(((ptr[st:st + 4000][:, None, :] - pte[None, :, :]) ** 2).sum(-1))
        jj, ii = np.nonzero(d <= gap_km)
        ci.append(ii)
        cj.append(jj + st)
    hit = dict(train_xy=train_xy, test_xy=test_xy, ub=ub, sb_idx=sb_idx, tb_idx=tb_idx,
               close_site=np.concatenate(ci) if ci else np.empty(0, np.int64),
               close_train=np.concatenate(cj) if cj else np.empty(0, np.int64))
    _BLOCK_CACHE[key] = hit
    return hit


def block_cv_folds(train_xy, test_xy, block_km=50.0, gap_km=10.0, k=5, rng=None):
    """Folds as survey_block_cv(): sites' 50 km blocks assigned at random to k folds; a fold's
    context is the rows outside its blocks and more than gap_km from every one of its sites.
    The fold-independent geometry is cached per task (_block_pre); the folds and the random
    draws are identical to _block_cv_folds_reference()."""
    rng = np.random.default_rng() if rng is None else rng
    pre = _block_pre(train_xy, test_xy, block_km, gap_km)
    assign = rng.permutation(np.resize(np.arange(1, k + 1), len(pre["ub"])))
    site_fold = assign[pre["sb_idx"]]
    tb_idx = pre["tb_idx"]
    train_fold = np.where(tb_idx >= 0, assign[np.maximum(tb_idx, 0)], 0)
    close_fold = site_fold[pre["close_site"]]
    folds = []
    for f in range(1, k + 1):
        ti = np.flatnonzero(site_fold == f)
        if not len(ti):
            continue
        keep = train_fold != f
        keep[pre["close_train"][close_fold == f]] = False
        folds.append(dict(fold=f, test=ti, train=np.flatnonzero(keep)))
    return folds


def _block_cv_folds_reference(train_xy, test_xy, block_km=50.0, gap_km=10.0, k=5, rng=None):
    """The uncached original of block_cv_folds(), kept for the equivalence test."""
    rng = np.random.default_rng() if rng is None else rng
    lat0 = float(np.median(np.concatenate([train_xy[:, 1], test_xy[:, 1]])))
    tb = _block_ids(train_xy, lat0, block_km)
    sb = _block_ids(test_xy, lat0, block_km)
    ub = list(dict.fromkeys(sb))
    assign = rng.permutation(np.resize(np.arange(1, k + 1), len(ub)))
    fold_of = dict(zip(ub, assign))
    fold = np.array([fold_of[b] for b in sb])
    ptr, pte = _xyz_km(train_xy), _xyz_km(test_xy)
    folds = []
    for f in range(1, k + 1):
        ti = np.flatnonzero(fold == f)
        if not len(ti):
            continue
        blocks = {b for b, v in fold_of.items() if v == f}
        d = _nearest_km(pte[ti], ptr)
        keep = np.array([b not in blocks for b in tb]) & (d > gap_km)
        folds.append(dict(fold=f, test=ti, train=np.flatnonzero(keep)))
    return folds


def pick_fold(folds, y_train, y_test, rng):
    """A fold with both classes in context and query, tried in random order (blk_pick())."""
    for j in rng.permutation(len(folds)):
        f = folds[j]
        if len(np.unique(y_train[f["train"]])) == 2 and len(np.unique(y_test[f["test"]])) == 2:
            return f
    return None


# ---------------------------------------------------------------------------
# Augmentation of the context (augment_training_tibble() in R/mixed_corpus.R)
# ---------------------------------------------------------------------------
AUGMENT_DEFAULTS = dict(p_var_drop=0.35, p_noise_var=0.30, p_prevalence=0.35, p_jitter=0.40,
                        p_blank=0.25, jitter_sd=0.10, p_subsample=0.35)


def augment_context(X, y, features, rng, xy=None, n_query=None, info=None, **p):
    """The six context augmentations, each applied with its own probability.

    1 drop predictors (never below 3), 2 add 1-3 pure-noise predictors, 3 resample prevalence
    (keep 40-100% of presences, 50-100% of background), 4 jitter every predictor by 10% of its
    SD, 5 blank contiguous spatial blocks (when the context has coordinates), 6 subsample rows
    to a log-uniform 5-100% (at least 40 rows). Steps that would leave one class are skipped.
    Returns (X, y, features, xy).

    Noise predictors are drawn from N(0, 1) for the context AND, given ``n_query``, for that
    many query rows (``info["query_noise"]``), so they reach the model on both sides and it
    learns to ignore an irrelevant predictor. They are independent of the labels, so nothing
    leaks. (In the paper's runs the noise went into the context only and was dropped by the
    shared-column step, so it never reached the model; fixed 2026-11-12, Russell.)

    ``info``, if a dict, receives what was done: ``query_noise`` and, when blanking ran,
    ``blank`` = dict(block_size, dropped, rows_in) for checking.
    """
    p = {**AUGMENT_DEFAULTS, **p}
    info = {} if info is None else info
    X = X.copy()
    features = list(features)
    if len(features) < 3:
        return X, y, features, xy
    # 1. variable dropout
    if rng.random() < p["p_var_drop"]:
        kdrop = int(rng.integers(1, max(1, len(features) - 3) + 1))
        drop = set(rng.choice(len(features), kdrop, replace=False).tolist())
        keep = [j for j in range(len(features)) if j not in drop]
        X = X[:, keep]
        features = [features[j] for j in keep]
    # 2. injected noise variables
    if rng.random() < p["p_noise_var"]:
        kn = int(rng.integers(1, 4))
        X = np.column_stack([X] + [rng.standard_normal(len(X)) for _ in range(kn)])
        features += [f"noise{j + 1:02d}" for j in range(kn)]
        if n_query is not None:
            info["query_noise"] = rng.standard_normal((int(n_query), kn))
    # 3. prevalence resampling
    if rng.random() < p["p_prevalence"]:
        ip, ia = np.flatnonzero(y == 1), np.flatnonzero(y != 1)
        if len(ip) > 10 and len(ia) > 10:
            kp = rng.choice(ip, max(5, int(round(len(ip) * rng.uniform(0.4, 1.0)))), replace=False)
            ka = rng.choice(ia, max(5, int(round(len(ia) * rng.uniform(0.5, 1.0)))), replace=False)
            o = np.sort(np.concatenate([kp, ka]))
            X, y = X[o], y[o]
            xy = None if xy is None else xy[o]
    # 4. jitter
    if rng.random() < p["p_jitter"]:
        sd = np.nanstd(X, axis=0, ddof=1) if len(X) > 1 else np.zeros(X.shape[1])
        ok = np.isfinite(sd) & (sd > 0)
        X[:, ok] = X[:, ok] + rng.standard_normal((len(X), ok.sum())) * (p["jitter_sd"] * sd[ok])
    # 5. spatial blanking
    if xy is not None and len(xy) == len(X) and rng.random() < p["p_blank"]:
        bs = rng.uniform(0.08, 0.25) * (np.nanmax(xy[:, 0]) - np.nanmin(xy[:, 0]))
        if np.isfinite(bs) and bs > 0:
            blk = np.array([f"{a} {b}" for a, b in zip(np.floor(xy[:, 0] / bs), np.floor(xy[:, 1] / bs))])
            ub = np.unique(blk)
            if len(ub) > 4:
                nb = max(1, int(round(len(ub) * rng.uniform(0.05, 0.25))))
                dropb = set(rng.choice(ub, nb, replace=False).tolist())
                keep = np.array([b not in dropb for b in blk])
                if keep.sum() > 30 and len(np.unique(y[keep])) == 2:
                    info["blank"] = dict(block_size=bs, dropped=sorted(dropb), rows_in=len(X), rows_out=int(keep.sum()))
                    X, y, xy = X[keep], y[keep], xy[keep]
    # 6. dataset-size subsampling
    if rng.random() < p["p_subsample"] and len(X) > 60:
        frac = np.exp(rng.uniform(np.log(0.05), 0.0))
        kk = max(40, int(round(len(X) * frac)))
        if kk < len(X):
            idx = rng.choice(len(X), kk, replace=False)
            if len(np.unique(y[idx])) == 2:
                X, y = X[idx], y[idx]
                xy = None if xy is None else xy[idx]
    return X, y, features, xy


# ---------------------------------------------------------------------------
# Balanced subsampling (create_balanced_cv_dataset())
# ---------------------------------------------------------------------------
def balanced_rows(y, cap, rng):
    """All presences plus as many absences (all absences if fewer), then capped at ``cap``
    rows by taking at most cap // 2 of each class; shuffled."""
    ip, ia = np.flatnonzero(y == 1), np.flatnonzero(y == 0)
    if len(ia) > len(ip) and len(ip) > 0:
        ia = rng.choice(ia, len(ip), replace=False)
    if cap is not None and len(ip) + len(ia) > cap:
        n = cap // 2
        if n < len(ip):
            ip = rng.choice(ip, n, replace=False)
        if n < len(ia):
            ia = rng.choice(ia, n, replace=False)
    idx = np.concatenate([ip, ia])
    return idx[rng.permutation(len(idx))]


def build_task_dataset(task, rng, augment=True, block_cv=False, max_context=1500, max_query=1500,
                       augment_args=None):
    """One task's (X_context, y_context, X_query, y_query) for one epoch, or None if unusable."""
    Xtr, ytr, Xte, yte = task.X_train, task.y_train, task.X_test, task.y_test
    xy = task.train_xy
    if block_cv:
        if task.train_xy is None or task.test_xy is None:
            raise ValueError(f"{task.key}: block_cv needs train_xy and test_xy")
        folds = block_cv_folds(task.train_xy, task.test_xy, rng=rng)
        f = pick_fold(folds, ytr, yte, rng) if folds else None
        if f is None:
            return None
        Xtr, ytr, xy = Xtr[f["train"]], ytr[f["train"]], xy[f["train"]]
        Xte, yte = Xte[f["test"]], yte[f["test"]]
    feats = list(task.features)
    aug = {}
    if augment:
        Xtr, ytr, feats, xy = augment_context(Xtr, ytr, feats, rng, xy=xy, n_query=len(Xte),
                                              info=aug, **(augment_args or {}))
    # The query gets the context's columns, in the same order: the surviving real predictors
    # and the noise predictors drawn for it (to_dataset()'s shared-column step, which in the
    # paper's runs removed the noise because the query had none).
    qn = aug.get("query_noise")
    cols = []
    for f in feats:
        if f in task.features:
            cols.append(Xte[:, task.features.index(f)])
        elif qn is not None and f.startswith("noise"):
            cols.append(qn[:, int(f[5:]) - 1])
        else:
            raise ValueError(f"{task.key}: no query values for predictor {f!r}")
    if sum(f in task.features for f in feats) < 2:
        return None
    Xte = np.column_stack(cols)
    if len(np.unique(ytr)) < 2 or len(np.unique(yte)) < 2:
        return None
    ci = balanced_rows(ytr, max_context, rng)
    qi = balanced_rows(yte, max_query, rng)
    Xc = Xtr[ci]
    # a context whose predictors are all constant breaks TabPFN's preprocessing
    if len(Xc) < 2 or not any(len(np.unique(c[~np.isnan(c)])) > 1 for c in Xc.T):
        return None
    return dict(X_train=Xc.astype(np.float32), y_train=ytr[ci], X_test=Xte[qi].astype(np.float32),
                y_test=yte[qi], key=task.key, features=feats, augmentation=aug)


def build_epoch(tasks, slots, by_src, epoch, seed, augment=True, block_cv=False,
                max_context=1500, max_query=1500, augment_args=None):
    """All datasets for one epoch, topped up by duplication to the fixed slot count."""
    source_order = sorted(by_src)
    out = []
    for s, (src, i, k) in enumerate(slots):
        ti = i if i is not None else slot_species(by_src, src, k, epoch, seed, source_order)
        rng = np.random.default_rng([seed, epoch, s])
        d = build_task_dataset(tasks[ti], rng, augment=augment, block_cv=block_cv,
                               max_context=max_context, max_query=max_query, augment_args=augment_args)
        if d is not None:
            out.append(d)
    if not out:
        raise ValueError(f"epoch {epoch}: no usable task")
    rng = np.random.default_rng([seed, epoch, 999983])
    while len(out) < len(slots):
        out.append(out[int(rng.integers(len(out)))])
    order = rng.permutation(len(out))
    return [out[j] for j in order]
