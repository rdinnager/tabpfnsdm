"""Tests for finetuning and scoring. Unit tests need numpy only (torch for the schedule); the
smoke test runs two real optimizer steps of TabPFN-3 on CPU on tiny tasks and needs tabpfn with
the v3_default weights cached; it is skipped otherwise. Run with pytest or as a script.
"""

import importlib.util
import os
import sys
import tempfile
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from tabpfnsdm import tasks as T  # noqa: E402

HAS_TORCH = importlib.util.find_spec("torch") is not None
HAS_TABPFN = importlib.util.find_spec("tabpfn") is not None


def toy_tasks(n_species=3, n_pres=40, n_bg=160, n_sites=120, p=5, seed=1, sources=("a",)):
    rng = np.random.default_rng(seed)
    out = []
    for src in sources:
        for s in range(n_species):
            w = rng.normal(size=p)
            Xtr = rng.normal(size=(n_pres + n_bg, p))
            ytr = np.r_[np.ones(n_pres), np.zeros(n_bg)].astype(int)
            Xtr[ytr == 1] += w * 0.8
            Xte = rng.normal(size=(n_sites, p))
            yte = (rng.random(n_sites) < 1 / (1 + np.exp(-(Xte @ w)))).astype(int)
            xy_tr = np.column_stack([rng.uniform(10, 14, len(ytr)), rng.uniform(45, 48, len(ytr))])
            xy_te = np.column_stack([rng.uniform(10, 14, n_sites), rng.uniform(45, 48, n_sites)])
            out.append(T.make_task(src, f"sp{s}", Xtr, ytr, Xte, yte, [f"bio{j}" for j in range(p)],
                                   xy_tr, xy_te))
    return out


def test_slots_duplicate_small_sources_and_cap_large_ones():
    ts = toy_tasks(n_species=4, sources=("small",)) + toy_tasks(n_species=12, sources=("big",), seed=2)
    slots, by_src = T.epoch_slots(ts, target_per_source=8)
    n = {s: sum(1 for x in slots if x[0] == s) for s in by_src}
    assert n == {"small": 8, "big": 12}            # small x2; big kept whole at weight 1
    slots, by_src = T.epoch_slots(ts, target_per_source=8, cap_sources=True)
    n = {s: sum(1 for x in slots if x[0] == s) for s in by_src}
    assert n == {"small": 8, "big": 8}             # big capped to 8 slots
    seen = {T.slot_species(by_src, "big", k, e, 1, sorted(by_src)) for e in range(1, 6) for k in range(8)}
    assert seen == set(by_src["big"])              # every pool species cycles through


def test_balanced_rows_cap_and_balance():
    rng = np.random.default_rng(0)
    y = np.r_[np.ones(900), np.zeros(5000)].astype(int)
    idx = T.balanced_rows(y, 1500, rng)
    assert len(idx) == 1500 and (y[idx] == 1).sum() == 750
    idx = T.balanced_rows(np.r_[np.ones(30), np.zeros(500)].astype(int), 1500, rng)
    assert len(idx) == 60


def test_augmentation_keeps_both_classes_and_aligned_columns():
    ts = toy_tasks()
    for s in range(50):
        d = T.build_task_dataset(ts[0], np.random.default_rng(s), augment=True)
        assert d is not None
        assert set(d["y_train"]) == {0, 1} and set(d["y_test"]) == {0, 1}
        assert d["X_train"].shape[1] == d["X_test"].shape[1] == len(d["features"]) >= 2


ONLY = dict(p_var_drop=0, p_noise_var=0, p_prevalence=0, p_jitter=0, p_blank=0, p_subsample=0)


def test_noise_predictors_reach_context_and_query():
    t = toy_tasks()[0]
    d = T.build_task_dataset(t, np.random.default_rng(4), augment=True,
                             augment_args={**ONLY, "p_noise_var": 1})
    noise = [j for j, f in enumerate(d["features"]) if f.startswith("noise")]
    assert noise and d["X_train"].shape[1] == d["X_test"].shape[1] == 5 + len(noise)
    for j in noise:
        c, q = d["X_train"][:, j], d["X_test"][:, j]
        assert np.std(c) > 0.5 and np.std(q) > 0.5          # N(0, 1) on both sides
        # independent of the labels: no real difference between the classes
        assert abs(q[d["y_test"] == 1].mean() - q[d["y_test"] == 0].mean()) < 0.6
    # the real predictors are the task's own values, in the same columns
    assert set(d["features"][:5]) == set(t.features)


def test_blanking_removes_whole_contiguous_blocks():
    t = toy_tasks()[0]
    info = {}
    X, y, f, xy = T.augment_context(t.X_train, t.y_train, t.features, np.random.default_rng(2),
                                    xy=t.train_xy, info=info, **{**ONLY, "p_blank": 1})
    b = info["blank"]
    assert b["rows_out"] < b["rows_in"] and len(X) == b["rows_out"]
    bs = b["block_size"]
    blk = np.array([f"{a} {c}" for a, c in zip(np.floor(t.train_xy[:, 0] / bs), np.floor(t.train_xy[:, 1] / bs))])
    removed = np.array([k in b["dropped"] for k in blk])
    assert removed.sum() == len(t.X_train) - len(X)          # exactly the rows of the dropped blocks
    kept_xy = {tuple(r) for r in np.round(xy, 9)}
    assert not any(tuple(r) in kept_xy for r in np.round(t.train_xy[removed], 9))


def test_blanking_only_with_coordinates():
    ts = toy_tasks()
    X, y = ts[0].X_train, ts[0].y_train
    always = dict(p_var_drop=0, p_noise_var=0, p_prevalence=0, p_jitter=0, p_subsample=0, p_blank=1)
    X2, *_ = T.augment_context(X, y, ts[0].features, np.random.default_rng(3), xy=None, **always)
    assert len(X2) == len(X)
    X3, *_ = T.augment_context(X, y, ts[0].features, np.random.default_rng(3), xy=ts[0].train_xy, **always)
    assert len(X3) < len(X)


def test_block_cv_fold_rule():
    t = toy_tasks()[0]
    folds = T.block_cv_folds(t.train_xy, t.test_xy, rng=np.random.default_rng(5))
    pte, ptr = T._xyz_km(t.test_xy), T._xyz_km(t.train_xy)
    for f in folds:
        d = T._nearest_km(pte[f["test"]], ptr[f["train"]])
        assert d.min() > 10
    d = T.build_task_dataset(t, np.random.default_rng(1), augment=False, block_cv=True)
    assert d is not None and len(d["y_test"]) < len(t.y_test)


def test_epoch_is_reproducible_and_full():
    ts = toy_tasks()
    slots, by_src = T.epoch_slots(ts, 6)
    a = T.build_epoch(ts, slots, by_src, 1, 32639)
    b = T.build_epoch(ts, slots, by_src, 1, 32639)
    c = T.build_epoch(ts, slots, by_src, 2, 32639)
    assert len(a) == len(slots) == 6
    assert all(np.array_equal(x["X_train"], y["X_train"]) for x, y in zip(a, b))
    assert not all(np.array_equal(x["X_train"], y["X_train"]) for x, y in zip(a, c))


def test_task_files_round_trip():
    ts = toy_tasks(n_species=2)
    with tempfile.TemporaryDirectory() as d:
        for t in ts:
            T.save_task(t, d)
        back = T.load_tasks(d)
    assert [t.key for t in back] == [t.key for t in ts]
    assert np.array_equal(back[1].X_test, ts[1].X_test) and back[1].features == ts[1].features


def test_lr_schedule_shape():
    if not HAS_TORCH:
        return
    import torch

    from tabpfnsdm.finetuning import FinetuneConfig, lr_schedule, peak_lr

    cfg = FinetuneConfig()
    assert abs(peak_lr(cfg) - 1e-6 * 8 ** 0.5) < 1e-15        # 2.83e-6, the Methods' 2.8e-6
    p = torch.nn.Parameter(torch.zeros(1))
    opt = torch.optim.AdamW([p], lr=1.0)
    sch = lr_schedule(opt, 1000, peak_lr(cfg), 0.05)
    lrs = []
    for _ in range(1000):
        lrs.append(opt.param_groups[0]["lr"])
        opt.step()
        sch.step()
    pk = peak_lr(cfg)
    assert abs(lrs[0] - pk / 25) / pk < 1e-9
    assert abs(max(lrs) - pk) / pk < 1e-6 and int(np.argmax(lrs)) == 50
    assert lrs[-1] < pk / 1000


def test_score_matches_hand_cases():
    from tabpfnsdm.finetuning import score

    s = score(np.array([0, 0, 1, 1]), np.array([0.1, 0.5, 0.5, 0.9]))
    assert abs(s["roc_auc"] - 3.5 / 4) < 1e-12
    s = score(np.array([1, 0, 1]), np.array([0.9, 0.8, 0.7]))
    assert abs(s["pr_auc"] - (0.5 + 0.5 * (0.5 + 2 / 3) / 2)) < 1e-12
    rng = np.random.default_rng(5)
    lp = rng.normal(size=5000)
    y = (rng.random(5000) < 1 / (1 + np.exp(-(0.3 + 0.5 * lp)))).astype(int)
    assert abs(score(y, 1 / (1 + np.exp(-lp)))["calibration_slope"] - 0.5) < 0.1


def _weights_cached():
    if not HAS_TABPFN:
        return False
    from tabpfnsdm.variants import MODEL_VARIANTS, _cache_dir

    return (_cache_dir() / MODEL_VARIANTS["v3_default"]).exists()


def test_cpu_finetune_two_steps_then_save_load_score():
    if not _weights_cached():
        return  # needs tabpfn and the cached TabPFN-3 weights
    import torch

    from tabpfnsdm.finetuning import FinetuneConfig, finetune, read_weights, score_tasks

    ts = toy_tasks(n_species=2, n_pres=30, n_bg=60, n_sites=60)
    cfg = FinetuneConfig(epochs=1, grad_accum=1, max_steps=2, max_context=40, max_query=40,
                         target_per_source=2, device="cpu", lr=1e-4)
    with tempfile.TemporaryDirectory() as d:
        out = os.path.join(d, "ft.pt")
        hist = finetune(ts, out, cfg, log=lambda *_: None)
        assert hist[-1]["steps"] == 2 and np.isfinite(hist[-1]["train_loss"])
        ck, base = read_weights(out)
        assert base == "v3_default" and ck["format"] == "tabpfnsdm-finetuned-1"
        # weights changed from the base
        from tabpfnsdm.finetuning import training_classifier

        ref = training_classifier("v3_default", "cpu").models_[0].state_dict()
        diff = sum(float((ck["model_state_dict"][k].float() - v.float()).abs().sum()) for k, v in ref.items())
        assert diff > 0
        _, s_ft = score_tasks(ts[:1], weights=out, device="cpu")
        _, s_ft2 = score_tasks(ts[:1], weights=out, device="cpu")
        assert s_ft[0]["roc_auc"] == s_ft2[0]["roc_auc"]          # load-score is deterministic
        try:
            score_tasks(ts[:1], weights=out, checkpoint="v3_binary", device="cpu")
        except ValueError:
            pass
        else:
            raise AssertionError("a mismatched base checkpoint was accepted")
        del torch


def test_cpu_finetune_resumes_after_interruption():
    """A run stopped after epoch 1 and started again continues from epoch 2 and ends where an
    uninterrupted run ends (same steps, same epochs; losses equal up to CPU kernel noise)."""
    if not _weights_cached():
        return
    from tabpfnsdm.finetuning import FinetuneConfig, finetune, read_weights

    ts = toy_tasks(n_species=2, n_pres=30, n_bg=60, n_sites=60)
    cfg = FinetuneConfig(epochs=3, grad_accum=1, max_context=40, max_query=40,
                         target_per_source=2, device="cpu", lr=1e-4)

    class Stop(Exception):
        pass

    def stop_in_epoch2(msg):
        if msg.startswith("[finetune] epoch 2:"):
            raise Stop()

    with tempfile.TemporaryDirectory() as d:
        ref = finetune(ts, os.path.join(d, "ref.pt"), cfg, log=lambda *_: None)
        out = os.path.join(d, "ft.pt")
        try:
            finetune(ts, out, cfg, log=stop_in_epoch2)
        except Stop:
            pass
        assert not os.path.exists(out) and os.path.exists(out + ".state")
        msgs = []
        hist = finetune(ts, out, cfg, log=msgs.append)
        assert any("resuming after epoch 1" in m for m in msgs)
        assert [h["epoch"] for h in hist] == [1, 2, 3]
        assert [h["steps"] for h in hist] == [h["steps"] for h in ref]
        assert np.allclose([h["train_loss"] for h in hist], [h["train_loss"] for h in ref], atol=0.02)
        assert os.path.exists(out) and not os.path.exists(out + ".state")
        assert read_weights(out)[0]["epoch"] == 3
        # a state from other settings is refused
        try:
            finetune(ts, os.path.join(d, "x.pt"), cfg, log=stop_in_epoch2)
        except Stop:
            pass
        import dataclasses

        try:
            finetune(ts, os.path.join(d, "x.pt"), dataclasses.replace(cfg, lr=2e-4), log=lambda *_: None)
        except ValueError:
            pass
        else:
            raise AssertionError("a state written with other settings was reused")


def test_cli_finetune_then_score():
    if not _weights_cached():
        return
    import csv
    import subprocess

    ts = toy_tasks(n_species=2, n_pres=30, n_bg=60, n_sites=60)
    root = str(Path(__file__).resolve().parents[1])
    env = {**os.environ, "PYTHONPATH": root}
    with tempfile.TemporaryDirectory() as d:
        td = os.path.join(d, "tasks")
        for t in ts:
            T.save_task(t, td)
        w = os.path.join(d, "w.pt")
        r = subprocess.run([sys.executable, "-m", "tabpfnsdm", "finetune", "--tasks", td, "--out", w,
                            "--epochs", "1", "--grad-accum", "1", "--max-steps", "1", "--max-context", "40",
                            "--max-query", "40", "--target-per-source", "2", "--device", "cpu"],
                           env=env, capture_output=True, text=True)
        assert r.returncode == 0, r.stderr[-2000:]
        assert os.path.exists(w) and os.path.exists(os.path.join(d, "w_history.csv"))
        od = os.path.join(d, "scores")
        r = subprocess.run([sys.executable, "-m", "tabpfnsdm", "score", "--tasks", td, "--weights", w,
                            "--out-dir", od, "--device", "cpu"], env=env, capture_output=True, text=True)
        assert r.returncode == 0, r.stderr[-2000:]
        with open(os.path.join(od, "scores.csv")) as fh:
            rows = list(csv.DictReader(fh))
        with open(os.path.join(od, "sites.csv")) as fh:
            sites = list(csv.DictReader(fh))
        assert len(rows) == 2 and set(rows[0]) >= {"roc_auc", "pr_auc", "calibration_slope"}
        assert len(sites) == 120


if __name__ == "__main__":
    n = 0
    for name, fn in sorted(globals().items()):
        if name.startswith("test_") and callable(fn):
            fn()
            n += 1
            print("ok", name)
    print(f"{n} tests passed (tabpfn weights cached: {_weights_cached()})")


def test_block_cv_folds_cached_equals_reference():
    rng0 = np.random.default_rng(11)
    for n_tr, n_te in [(3000, 200), (500, 40), (8000, 600)]:
        lon = rng0.uniform(140, 150, n_tr); lat = rng0.uniform(-30, -20, n_tr)
        tr = np.column_stack([lon, lat])
        te = np.column_stack([rng0.uniform(140, 150, n_te), rng0.uniform(-30, -20, n_te)])
        te[:20] = tr[:20] + 0.01          # some sites right next to context rows
        for seed in range(4):
            a = T.block_cv_folds(tr, te, rng=np.random.default_rng(seed))
            b = T._block_cv_folds_reference(tr, te, rng=np.random.default_rng(seed))
            assert [f["fold"] for f in a] == [f["fold"] for f in b]
            for fa, fb in zip(a, b):
                assert np.array_equal(fa["test"], fb["test"]) and np.array_equal(fa["train"], fb["train"])
