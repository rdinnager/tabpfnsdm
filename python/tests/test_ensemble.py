"""Fast tests for the Python side. Run with pytest, or as a script if pytest is absent.

Nothing here downloads weights or runs the network: the TabPFN forward pass is mocked, and
the post-processing reference is checked against tabpfn's own code only when tabpfn is
installed.
"""

import importlib.util
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import tabpfnsdm  # noqa: E402
from tabpfnsdm import ensemble  # noqa: E402

HAS_TABPFN = importlib.util.find_spec("tabpfn") is not None


def _y(n_pres=30, n_bg=200, seed=1):
    rng = np.random.default_rng(seed)
    y = np.array([1] * n_pres + [0] * n_bg)
    rng.shuffle(y)
    return y


def test_subsamples_hold_every_presence_and_balanced_background():
    y = _y()
    idx = tabpfnsdm.balanced_subsample_indices(y, n_estimators=16, seed=32639)
    assert len(idx) == 16
    pres = set(np.flatnonzero(y == 1).tolist())
    for i in idx:
        assert pres <= set(i.tolist())
        assert len(i) == 2 * len(pres)
        assert len(set(i.tolist())) == len(i)
        assert (y[i] == 0).sum() == len(pres)
    assert len({tuple(sorted(i.tolist())) for i in idx}) > 1


def test_subsamples_cap_background_at_what_exists():
    y = _y(n_pres=50, n_bg=20)
    idx = tabpfnsdm.balanced_subsample_indices(y, n_estimators=3)
    assert all(len(i) == 70 for i in idx)


def test_combine_member_logits_balances_by_training_shares():
    logits = np.zeros((4, 3, 2))  # members agree on 50:50
    p = tabpfnsdm.combine_member_logits(logits, class_counts=[800, 200])
    # odds of presence multiplied by 800/200 = 4: p = 4 / 5
    assert np.allclose(p[:, 1], 0.8)
    assert np.allclose(p.sum(axis=1), 1.0)


def test_combine_member_logits_averages_before_softmax():
    logits = np.array([[[0.0, 4.0]], [[0.0, -4.0]]])  # mean logit difference 0
    p = tabpfnsdm.combine_member_logits(logits, class_counts=[1, 1])
    assert np.allclose(p, 0.5)


def test_auto_checkpoint_is_refused():
    for bad in ("auto", "AUTO", None):
        try:
            tabpfnsdm.resolve_checkpoint(bad)
        except ValueError:
            continue
        raise AssertionError(f"{bad!r} was accepted")


def test_unknown_checkpoint_is_refused():
    try:
        tabpfnsdm.resolve_checkpoint("no_such_model")
    except FileNotFoundError:
        return
    raise AssertionError("unknown name accepted")


def test_predict_returns_presence_column_with_mocked_network(monkeypatch=None):
    class Fake:
        classes_ = np.array([0, 1])

        def fit(self, X, y):
            self.n = len(y)
            return self

        def predict_proba(self, X):
            p1 = 1 / (1 + np.exp(-X[:, 0]))
            return np.column_stack([1 - p1, p1])

    orig = ensemble.make_classifier
    ensemble.make_classifier = lambda *a, **k: Fake()
    try:
        X = np.linspace(-2, 2, 10).reshape(-1, 1)
        y = np.array([0, 1] * 5)
        out = tabpfnsdm.predict_balanced_ensemble(X, y, X, [np.arange(10)])
    finally:
        ensemble.make_classifier = orig
    assert out.shape == (10,)
    assert np.all(np.diff(out) > 0)


def test_reference_matches_tabpfn_postprocessing():
    if not HAS_TABPFN:
        return  # nothing to compare against
    from tabpfn import TabPFNClassifier

    rng = np.random.default_rng(3)
    logits = rng.normal(size=(16, 25, 2)).astype(np.float32)
    counts = np.array([700, 300])
    clf = TabPFNClassifier(average_before_softmax=True, balance_probabilities=True)
    clf.class_counts_ = counts
    clf.softmax_temperature_ = clf.softmax_temperature
    theirs = clf.logits_to_probabilities(logits).numpy()
    ours = tabpfnsdm.combine_member_logits(logits, counts, softmax_temperature=clf.softmax_temperature)
    assert np.allclose(theirs, ours, atol=1e-5)


def test_unbalanced_classifier_settings():
    if not HAS_TABPFN:
        return
    from tabpfnsdm.variants import MODEL_VARIANTS, _cache_dir

    if not (_cache_dir() / MODEL_VARIANTS["v3_default"]).exists():
        return
    clf = ensemble.make_unbalanced_classifier(device="cpu")
    assert clf.n_estimators == 8 and clf.softmax_temperature == 0.9
    assert clf.balance_probabilities is False and clf.average_before_softmax is False
    assert clf.memory_saving_mode is True and clf.inference_precision == "auto"
    assert getattr(clf, "inference_config", None) in (None, {})


if __name__ == "__main__":
    n = 0
    for name, fn in sorted(globals().items()):
        if name.startswith("test_") and callable(fn):
            fn()
            n += 1
            print("ok", name)
    print(f"{n} tests passed (tabpfn installed: {HAS_TABPFN})")
