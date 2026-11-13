"""Default TabPFN for presence-background data: the balanced subsample ensemble.

Every ensemble member sees all presences and an equal number of background points. The
members are passed to TabPFN as index sets through its ``SUBSAMPLE_SAMPLES`` inference
option (one set per member), with ``average_before_softmax=True`` and
``balance_probabilities=True``. This is the configuration called "default TabPFN" in
"A Niche in the Machine".
"""

from __future__ import annotations

import numpy as np

from .variants import DEFAULT_CHECKPOINT, resolve_checkpoint

DEFAULT_SEED = 32639


def balanced_subsample_indices(y, n_estimators=16, n_background=None, seed=DEFAULT_SEED):
    """All presences plus ``n_background`` random background rows per member, shuffled.

    ``n_background=None`` uses as many background rows as there are presences. Indices are
    0-based. These draws use numpy's generator and are NOT the same rows as the R package's
    ``fit_tabpfn_sdm()``, which reproduces the R draws of the paper's code; use R's indices
    when the paper's exact subsamples matter.
    """
    y = np.asarray(y)
    presence_idx = np.flatnonzero(y == 1)
    absence_idx = np.flatnonzero(y == 0)
    n_bg = len(presence_idx) if n_background is None else int(n_background)
    n_bg = min(n_bg, len(absence_idx))
    rng = np.random.default_rng(seed)
    out = []
    for _ in range(int(n_estimators)):
        idx = np.concatenate([presence_idx, rng.choice(absence_idx, size=n_bg, replace=False)])
        rng.shuffle(idx)
        out.append(idx.astype(np.int64))
    return out


def make_classifier(subsample_indices, checkpoint=DEFAULT_CHECKPOINT, device="auto",
                    seed=DEFAULT_SEED, cat_indices=None):
    """The TabPFNClassifier with the paper's settings, one member per index set."""
    import torch
    from tabpfn import TabPFNClassifier

    idx = [np.asarray(i, dtype=np.int64).tolist() for i in subsample_indices]
    clf = TabPFNClassifier(
        model_path=resolve_checkpoint(checkpoint),
        n_estimators=len(idx),
        inference_config={"SUBSAMPLE_SAMPLES": idx},
        ignore_pretraining_limits=True,
        average_before_softmax=True,
        balance_probabilities=True,
        device=device,
        random_state=int(seed),
        inference_precision=torch.float32,
    )
    if cat_indices is not None and len(cat_indices) > 0:
        clf.categorical_features_indices = [int(i) for i in cat_indices]
    return clf


def make_unbalanced_classifier(n_estimators=8, checkpoint=DEFAULT_CHECKPOINT, device="auto",
                               seed=DEFAULT_SEED, cat_indices=None):
    """The paper's unbalanced sensitivity run (M5): TabPFN's own ensemble over the whole,
    unbalanced table, as run_tabpfn_local_variant() configured it: no subsample index sets,
    no averaging before the softmax, no probability balancing, softmax temperature 0.9,
    memory_saving_mode on, and TabPFN's automatic inference precision."""
    from tabpfn import TabPFNClassifier

    clf = TabPFNClassifier(
        model_path=resolve_checkpoint(checkpoint),
        n_estimators=int(n_estimators),
        softmax_temperature=0.9,
        balance_probabilities=False,
        average_before_softmax=False,
        ignore_pretraining_limits=True,
        memory_saving_mode=True,
        device=device,
        random_state=int(seed),
    )
    if cat_indices is not None and len(cat_indices) > 0:
        clf.categorical_features_indices = [int(i) for i in cat_indices]
    return clf


def fit_balanced_ensemble(X_train, y_train, subsample_indices, cat_indices=None,
                          checkpoint=DEFAULT_CHECKPOINT, device="auto", seed=DEFAULT_SEED,
                          weights=None, balanced=True, n_estimators=None):
    """Build and fit the classifier once, for many calls to ``predict_presence``.

    ``weights``: a finetuned weights file (from ``finetune()`` or the paper's runs); the
    ensemble is then exactly as for default TabPFN with the finetuned network in it, as
    ``run_tabpfn_ss_finetuned()`` did. ``checkpoint`` must be the base it was trained from.
    ``balanced=False`` builds the unbalanced variant instead (``make_unbalanced_classifier``,
    ``n_estimators`` estimators, default 8); ``subsample_indices`` is then ignored.
    """
    if weights is not None:
        from .finetuning import native_checkpoint

        checkpoint = native_checkpoint(weights, checkpoint)
    X_train = np.asarray(X_train, dtype=np.float32)
    y_train = np.asarray(y_train, dtype=np.int64)
    if set(np.unique(y_train).tolist()) != {0, 1}:
        raise ValueError("y_train must contain both 0 (background) and 1 (presence)")
    if balanced:
        clf = make_classifier(subsample_indices, checkpoint=checkpoint, device=device, seed=seed,
                              cat_indices=cat_indices)
    else:
        clf = make_unbalanced_classifier(n_estimators or 8, checkpoint=checkpoint, device=device,
                                         seed=seed, cat_indices=cat_indices)
    clf.fit(X_train, y_train)
    return clf


def predict_presence(clf, X_test):
    """Presence probability (class 1) for each row of ``X_test`` from a fitted classifier."""
    proba = clf.predict_proba(np.asarray(X_test, dtype=np.float32))
    col = list(clf.classes_).index(1)
    return np.asarray(proba[:, col], dtype=np.float64)


def predict_balanced_ensemble(X_train, y_train, X_test, subsample_indices, cat_indices=None,
                              checkpoint=DEFAULT_CHECKPOINT, device="auto", seed=DEFAULT_SEED,
                              weights=None):
    """Presence probabilities for ``X_test`` from the balanced ensemble.

    Parameters
    ----------
    X_train, y_train : training predictors and 0/1 labels (1 = presence).
    X_test : rows to predict.
    subsample_indices : list of 0-based index arrays, one per member.
    cat_indices : 0-based column indices of categorical predictors, or None.
    checkpoint : a name from ``MODEL_VARIANTS`` or a checkpoint path; never "auto".
    device : "auto", "cuda" or "cpu".
    seed : passed to TabPFN as ``random_state``.
    weights : optional finetuned weights file (see ``fit_balanced_ensemble``).

    Returns
    -------
    numpy.ndarray of shape (n_test,): probability of presence.
    """
    clf = fit_balanced_ensemble(X_train, y_train, subsample_indices, cat_indices=cat_indices,
                                checkpoint=checkpoint, device=device, seed=seed, weights=weights)
    out = predict_presence(clf, X_test)
    del clf
    _free_gpu()
    return out


def combine_member_logits(logits, class_counts, softmax_temperature=0.9):
    """What TabPFN does with the members' logits, written out in numpy.

    ``logits`` has shape (n_members, n_rows, n_classes). With ``average_before_softmax`` and
    ``balance_probabilities`` TabPFN divides by the softmax temperature (0.9 by default),
    averages over members, applies the softmax, divides each class probability by that
    class's share of the training labels, and renormalises. Kept as a readable reference and
    checked against tabpfn's own ``logits_to_probabilities`` in the tests.
    """
    z = np.asarray(logits, dtype=np.float64) / softmax_temperature
    z = z.mean(axis=0)
    z = z - z.max(axis=1, keepdims=True)
    p = np.exp(z)
    p = p / p.sum(axis=1, keepdims=True)
    share = np.asarray(class_counts, dtype=np.float64)
    share = share / share.sum()
    p = p / share
    return p / p.sum(axis=1, keepdims=True)


def _free_gpu():
    import gc

    gc.collect()
    try:
        import torch

        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except ImportError:  # pragma: no cover
        pass
