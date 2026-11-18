"""Tests of the deep SDM trainer (tabpfnsdm.deep_sdm): tiny networks on a synthetic two-corpus export, CPU."""
import json
import os

import numpy as np
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("pandas")
from tabpfnsdm import deep_sdm  # noqa: E402

FEATS = ["v1", "v2", "v3", "v4", "v5"]


def write_corpus(root, name, n_species=4, n_cells=300, n_sites=80, seed=0, feats=FEATS):
    rng = np.random.default_rng(seed)
    d = os.path.join(root, "asis", name)
    os.makedirs(d)
    X = rng.normal(size=(n_cells, len(feats))).astype("<f4")
    XT = rng.normal(size=(n_sites, len(feats))).astype("<f4")
    w = rng.normal(size=(n_species, len(feats)))
    lab, tlab, rows = [], [], []
    for s in range(n_species):
        cells = rng.choice(n_cells, 150, replace=False)
        y = (X[cells] @ w[s] + rng.normal(size=150) > 0.5).astype(int)
        lab += [(s, c, v) for c, v in zip(cells, y)]
        yt = (XT @ w[s] + rng.normal(size=n_sites) > 0.5).astype(int)
        tlab += [(s, i, v) for i, v in enumerate(yt)]
        rows.append(f"{s},sp{s},{'TRUE' if s == n_species - 1 else 'FALSE'},{int(y.sum())},{int((1 - y).sum())},{n_sites},{int(yt.sum())}")
    X.tofile(os.path.join(d, "X_train.f32")); XT.tofile(os.path.join(d, "X_test.f32"))
    np.asarray(lab, "<i4").tofile(os.path.join(d, "train_lab.i32")); np.asarray(tlab, "<i4").tofile(os.path.join(d, "test_lab.i32"))
    open(os.path.join(d, "species.csv"), "w").write("idx,species,is_val,n_pos,n_neg,n_test,n_test_pos\n" + "\n".join(rows) + "\n")
    open(os.path.join(d, "feats.txt"), "w").write("\n".join(feats) + "\n")
    open(os.path.join(d, "dims.txt"), "w").write(
        f"n_species={n_species}\nn_cells={n_cells}\nn_sites={n_sites}\nn_train_lab={len(lab)}\nn_test_lab={len(tlab)}\n")
    return len(tlab)


TINY = dict(device="cpu", max_epochs=2, batch_size=32, warmup=3, threads=1)


def test_unlabelled_pairs_get_no_gradient():
    assert deep_sdm.masked_bce_check()


@pytest.mark.parametrize("model,arch", [("deepsdm", {"width": 16, "n_blocks": 1}),
                                        ("masksdm", {"d": 8, "n_blocks": 1, "h": 2})])
def test_fit_writes_predictions_for_every_test_pair(tmp_path, model, arch):
    n_a = write_corpus(tmp_path / "x", "a", seed=1)
    n_b = write_corpus(tmp_path / "x", "b", seed=2)
    run = deep_sdm.fit(tmp_path / "x", tmp_path / "runs", model=model, corpora=["a", "b"], arch=arch, **TINY)
    done = json.load(open(os.path.join(run, "done.json")))
    assert done["model"] == model and done["device"] == "cpu" and done["arch"] == arch
    for name, n in (("a", n_a), ("b", n_b)):
        p = np.fromfile(os.path.join(run, f"preds_{name}.f32"), dtype="<f4")
        assert p.shape == (n,) and np.all((p > 0) & (p < 1))
    # a finished run is returned without training again
    assert deep_sdm.fit(tmp_path / "x", tmp_path / "runs", model=model, corpora=["a", "b"], arch=arch, **TINY) == run


def test_collapse_restarts_with_the_next_attempt(tmp_path, monkeypatch):
    write_corpus(tmp_path / "x", "a", seed=1)
    real, seen = deep_sdm.main, []

    def fake(argv):
        seen.append(argv[argv.index("--attempt") + 1])
        if len(seen) == 1:
            raise SystemExit(3)                      # the collapse exit of attempt 0
        return real(argv)

    monkeypatch.setattr(deep_sdm, "main", fake)
    run = deep_sdm.fit(tmp_path / "x", tmp_path / "runs", corpora=["a"], arch={"width": 16, "n_blocks": 1}, **TINY)
    # attempt 0 collapsed; later attempts follow in order (a tiny net may also fail the real epoch-0 check)
    assert seen == [str(i) for i in range(len(seen))] and len(seen) >= 2
    assert json.load(open(os.path.join(run, "done.json")))["attempt"] == int(seen[-1])


def test_corpora_must_share_their_predictors(tmp_path):
    write_corpus(tmp_path / "x", "a", seed=1)
    write_corpus(tmp_path / "x", "b", seed=2, feats=["v1", "v2", "v3", "v4", "other"])
    with pytest.raises(SystemExit):
        deep_sdm.fit(tmp_path / "x", tmp_path / "runs", corpora=["a", "b"], arch={"width": 16, "n_blocks": 1}, **TINY)
