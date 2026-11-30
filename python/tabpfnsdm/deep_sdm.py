"""The paper's multi-species deep SDM comparators (M3): DeepSDM and MaskSDM trained jointly on many corpora.

The revision's trainer (TabPFN-SDM python/m3_deep_sdm.py, REANALYSIS_LOG §CX, 2026-11-10), moved into the package and
driven from R: tabpfnsdm::fit_deep_sdm() writes the export with write_deep_export() and calls fit() here through
reticulate. The training code is unchanged. The changes, all for running it from the package:
  * predictor names and count come from the export (feats.txt, the same in every corpus) instead of a fixed 23;
  * main(argv) takes an argument list; --device (default cuda), --threads, and --arch / --batch-size / --warmup
    overrides (for tests and the reduced pipeline twin; the defaults are the paper's recipe);
  * the fused AdamW kernel, TF32 and the CUDA random state are used only on a GPU;
  * fit() runs the collapse restarts itself (attempt 0, 1, ... until a fit does not collapse), which the revision did
    from a shell queue on exit code 3.

One network per regime (asis | block) trained jointly on all corpora, one output logit per species.
Reads the raw binaries of the export (numpy only):

  python -m tabpfnsdm.deep_sdm --model deepsdm|masksdm --regime asis|block --seed 32639 --export <dir> --runs <dir>

Models
  deepsdm : SAGE's optimized DeepSDM ResNet (Gorishniy et al. 2021 block), width 1024, 8 blocks, d_hidden x2,
            dropout1 0.1 / dropout2 0.0, no location. Re-implemented after earens/sage-sdm-benchmark
            src/models/resnet.py (MIT). AdamW lr 1e-4 wd 1e-4, ReduceLROnPlateau(max, x0.5, patience 5),
            batch 512 cells. NaN -> 0 after standardising.
  masksdm : FT-Transformer with periodic embeddings (48 frequencies, sigma 0.01), 7 blocks, width 192, 8 heads,
            dropout 0.1, average-pooled, LayerNorm-ReLU-Linear head (SAGE src/models/fftransformer.py, MIT, itself
            derived from rtdl and zbirobin/MaskSDM-MEE), plus a learned mask token that replaces the embedding of
            any NaN or deliberately hidden predictor. Training masking as in MaskSDM: per batch draw p ~ U(0,1) and
            keep each predictor with probability p. No location / SatCLIP token. The mask token and schedule are
            our own re-implementation of the idea (MaskSDM-MEE has no licence; no code copied).
            AdamW lr 1e-3 wd 0.01, 1,000-step linear warm-up, then the same plateau schedule; batch 256 cells.
  Both: torch fused AdamW kernel (same algorithm, faster), TF32 matmuls, fp32 weights.
Loss (identical for both): masked multi-label BCE. A (species, cell) pair contributes only if it is a training row
  of that species in the export (its own presences + target-group background, i.e. its accessible area; in the
  block regime only rows of its block1 fold's training set). Positives weighted by n_neg / n_pos of that species
  (negatives weight 1); batch loss = mean over the batch's labelled pairs of weight x BCE.
Standardisation: one global mean / sd per predictor over all training cells of all 15 corpora (NaN ignored).
Model selection: after every epoch, macro ROC-AUC over NON-validation species with both classes in their test rows
  (asis: all survey test sites; block: the block1 fold sites). Validation species never inform training or
  selection. Early stopping as SAGE's config: patience 10 epochs, min_delta 0.01 on that AUROC; best epoch kept.
Outputs (run dir): ckpt_last.pt (resume), ckpt_best.pt, log.txt, history.csv, preds_<corpus>.f32 aligned with the
  export's test_lab.i32 (probabilities, best epoch), done.json. Every file temp-then-os.replace.
"""
import argparse, json, math, os, sys, time
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

CORPORA = ["abmi", "ausplots", "czech", "fithian", "glc2023", "naamp", "neon", "nwca", "sebms", "snapshot_usa",
           "swiss", "taiwan", "uk", "wcbs", "wet_tropics"]
FEATS = [f"bio{i:02d}" for i in range(1, 20)] + ["elevation", "slope", "roughness", "tpi"]
# Column layout of the export's headerless label files (int32 triplets): train (species, cell, y), test
# (species, site, y); the R side names the same layout (.deep_lab_cols in R/deep_sdm_data.R). Every use indexes
# by these names, never by position.
LAB_SPECIES, LAB_CELL, LAB_Y = 0, 1, 2
LAB_SITE = LAB_CELL


# ------------------------------------------------------------------------------------------------ data
def read_csv_species(path):
    import csv
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def load_export(root, regime, corpora):
    Xs, trl, tel, sp_rows, info = [], [], [], [], []
    feat_names = None
    cell_off = 0; site_off = 0; sp_off = 0
    for c in corpora:
        d = os.path.join(root, regime, c)
        feats = open(os.path.join(d, "feats.txt"), encoding="utf-8").read().split()
        if feat_names is None:
            feat_names = feats
        if feats != feat_names:
            raise SystemExit(f"feature names differ in {d}: {feats}")
        nf = len(feats)
        dims = dict(l.strip().split("=", 1) for l in open(os.path.join(d, "dims.txt"), encoding="utf-8") if "=" in l)
        X = np.fromfile(os.path.join(d, "X_train.f32"), dtype="<f4").reshape(-1, nf)
        XT = np.fromfile(os.path.join(d, "X_test.f32"), dtype="<f4").reshape(-1, nf)
        L = np.fromfile(os.path.join(d, "train_lab.i32"), dtype="<i4").reshape(-1, 3)
        T = np.fromfile(os.path.join(d, "test_lab.i32"), dtype="<i4").reshape(-1, 3)
        S = read_csv_species(os.path.join(d, "species.csv"))
        assert X.shape[0] == int(dims["n_cells"]) and XT.shape[0] == int(dims["n_sites"]), d
        assert L.shape[0] == int(dims["n_train_lab"]) and T.shape[0] == int(dims["n_test_lab"]), d
        assert len(S) == int(dims["n_species"]) and L[:, LAB_SPECIES].max() < len(S) and L[:, LAB_CELL].max() < X.shape[0], d
        L = L.astype(np.int64); T = T.astype(np.int64)
        L[:, LAB_SPECIES] += sp_off; L[:, LAB_CELL] += cell_off; T[:, LAB_SPECIES] += sp_off; T[:, LAB_SITE] += site_off
        Xs.append((X, XT)); trl.append(L); tel.append(T)
        for r in S:
            sp_rows.append(dict(corpus=c, species=r["species"], is_val=r["is_val"] == "TRUE",
                                n_pos=int(r["n_pos"]), n_neg=int(r["n_neg"]), local_idx=int(r["idx"])))
        info.append(dict(corpus=c, sp_off=sp_off, n_sp=len(S), cell_off=cell_off, n_cells=X.shape[0],
                         site_off=site_off, n_sites=XT.shape[0], n_test_lab=T.shape[0], test_lab_local=None))
        cell_off += X.shape[0]; site_off += XT.shape[0]; sp_off += len(S)
    Xtr = np.concatenate([a for a, _ in Xs]); Xte = np.concatenate([b for _, b in Xs])
    return Xtr, Xte, np.concatenate(trl), tel, sp_rows, info, feat_names


def masked_bce_check():
    """Unit check: pairs not in the label set get no gradient."""
    logits = torch.zeros(4, 5, requires_grad=True)
    rows = torch.tensor([0, 2]); sps = torch.tensor([1, 3]); y = torch.tensor([1.0, 0.0]); w = torch.tensor([3.0, 1.0])
    loss = (w * F.binary_cross_entropy_with_logits(logits[rows, sps], y, reduction="none")).mean()
    loss.backward()
    g = logits.grad.clone(); g[0, 1] = 0; g[2, 3] = 0
    assert torch.all(g == 0) and logits.grad[0, 1] != 0 and logits.grad[2, 3] != 0
    return True


# ------------------------------------------------------------------------------------------------ models
class ResBlock(nn.Module):
    def __init__(self, d, dh, p1, p2):
        super().__init__()
        self.norm = nn.BatchNorm1d(d); self.fc1 = nn.Linear(d, dh); self.drop1 = nn.Dropout(p1)
        self.fc2 = nn.Linear(dh, d); self.drop2 = nn.Dropout(p2)

    def forward(self, x):
        return x + self.drop2(self.fc2(self.drop1(F.relu(self.fc1(self.norm(x))))))


class DeepSDM(nn.Module):
    def __init__(self, n_feat, n_out, width=1024, n_blocks=8, mult=2.0, p1=0.1, p2=0.0):
        super().__init__()
        self.proj = nn.Linear(n_feat, width)
        self.blocks = nn.Sequential(*[ResBlock(width, int(width * mult), p1, p2) for _ in range(n_blocks)])
        self.head_norm = nn.BatchNorm1d(width); self.head = nn.Linear(width, n_out)

    def embed(self, x, keep=None):
        return F.relu(self.head_norm(self.blocks(self.proj(torch.nan_to_num(x, nan=0.0)))))

    def forward(self, x, keep=None):
        return self.head(self.embed(x))


class Periodic(nn.Module):
    def __init__(self, n, k=48, sigma=0.01, d=192):
        super().__init__()
        self.w = nn.Parameter(torch.empty(n, k)); nn.init.trunc_normal_(self.w, 0.0, sigma, a=-3 * sigma, b=3 * sigma)
        self.lw = nn.Parameter(torch.empty(n, 2 * k, d)); self.lb = nn.Parameter(torch.empty(n, d))
        r = (2 * k) ** -0.5; nn.init.uniform_(self.lw, -r, r); nn.init.uniform_(self.lb, -r, r)

    def forward(self, x):                                   # x [B, n] -> [B, n, d]
        z = 2 * math.pi * self.w * x[..., None]
        z = torch.cat([torch.cos(z), torch.sin(z)], -1)     # [B, n, 2k]
        ## the per-feature linear map, written as a broadcast matmul rather than einsum("bnk,nkd->bnd"): inside an R
        ## process on Linux (reticulate) whose R links the system OpenBLAS, torch's batched-matmul path behind
        ## einsum/bmm segfaults, while this form does not (found on CI, 2026-11-30). The result is the same: identical
        ## at the paper's size (d = 192), within 3e-6 at toy sizes.
        return F.relu((z.unsqueeze(-2) @ self.lw).squeeze(-2) + self.lb)


class TBlock(nn.Module):
    def __init__(self, d, h, p):
        super().__init__()
        self.h = h; self.p = p
        self.n1 = nn.LayerNorm(d); self.q = nn.Linear(d, d); self.k = nn.Linear(d, d); self.v = nn.Linear(d, d)
        self.o = nn.Linear(d, d); self.d1 = nn.Dropout(p)
        self.n2 = nn.LayerNorm(d); dh = int(d * 4 / 3)
        self.f1 = nn.Linear(d, dh); self.f2 = nn.Linear(dh, d); self.fd = nn.Dropout(p); self.d2 = nn.Dropout(p)
        for m in (self.q, self.k, self.v, self.o):
            nn.init.zeros_(m.bias)

    def forward(self, x):
        B, N, D = x.shape
        z = self.n1(x)
        q, k, v = (m(z).view(B, N, self.h, D // self.h).transpose(1, 2) for m in (self.q, self.k, self.v))
        a = F.scaled_dot_product_attention(q, k, v, dropout_p=self.p if self.training else 0.0)
        x = x + self.d1(self.o(a.transpose(1, 2).reshape(B, N, D)))
        return x + self.d2(self.f2(self.fd(F.relu(self.f1(self.n2(x))))))


class MaskSDM(nn.Module):
    def __init__(self, n_feat, n_out, d=192, n_blocks=7, h=8, p=0.1):
        super().__init__()
        self.tok = Periodic(n_feat, d=d)
        self.mask_token = nn.Parameter(torch.empty(d)); nn.init.uniform_(self.mask_token, -d ** -0.5, d ** -0.5)
        self.blocks = nn.ModuleList([TBlock(d, h, p) for _ in range(n_blocks)])
        self.hn = nn.LayerNorm(d); self.head = nn.Linear(d, n_out)

    def embed(self, x, keep=None):
        avail = ~torch.isnan(x)
        keep = avail if keep is None else (keep & avail)
        t = self.tok(torch.nan_to_num(x, nan=0.0))
        t = torch.where(keep[..., None], t, self.mask_token.expand_as(t))
        for b in self.blocks:
            t = b(t)
        return F.relu(self.hn(t.mean(1)))

    def forward(self, x, keep=None):
        return self.head(self.embed(x, keep))


# ------------------------------------------------------------------------------------------------ helpers
def atomic_save(obj, path):
    tmp = path + ".tmp"
    torch.save(obj, tmp)
    if os.path.getsize(tmp) == 0:
        raise RuntimeError("empty write " + tmp)
    os.replace(tmp, path)


def atomic_bytes(b, path):
    tmp = path + ".tmp"
    with open(tmp, "wb") as f:
        f.write(b); f.flush(); os.fsync(f.fileno())
    if os.path.getsize(tmp) != len(b):
        raise RuntimeError("short write " + tmp)
    os.replace(tmp, path)


def auroc_by_species(sp, y, p):
    """Macro ROC-AUC (ties averaged) per species; returns dict sp -> auc for species with both classes."""
    import pandas as pd
    df = pd.DataFrame({"sp": sp, "y": y, "p": p})
    df["r"] = df.groupby("sp")["p"].rank(method="average")
    g = df.groupby("sp").agg(npos=("y", "sum"), n=("y", "size"))
    rp = df[df.y == 1].groupby("sp")["r"].sum()
    g = g.join(rp.rename("rp"), how="left").fillna({"rp": 0.0})
    g["nneg"] = g.n - g.npos
    g = g[(g.npos > 0) & (g.nneg > 0)]
    return ((g.rp - g.npos * (g.npos + 1) / 2) / (g.npos * g.nneg)).to_dict()


# ------------------------------------------------------------------------------------------------ main
def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, choices=["deepsdm", "masksdm"])
    ap.add_argument("--regime", required=True, choices=["asis", "block", "holdout_random", "holdout_spatial"])
    ap.add_argument("--seed", type=int, default=32639)
    ap.add_argument("--export", default=os.environ.get("TABPFNSDM_DEEP_EXPORT", "deep15/export"))
    ap.add_argument("--runs", default=os.environ.get("TABPFNSDM_DEEP_RUNS", "deep15/runs"))
    ap.add_argument("--corpora", default=",".join(CORPORA))
    ap.add_argument("--max-epochs", type=int, default=250)
    ap.add_argument("--max-steps-per-epoch", type=int, default=0, help="smoke tests only")
    ap.add_argument("--patience", type=int, default=10)
    ap.add_argument("--min-delta", type=float, default=0.01)
    ap.add_argument("--tag", default="")
    ## 2026-11-11: 3 of 6 MaskSDM fits (seeds 32640 asis/block, 32641 block) collapsed in epoch 0 to an
    ## input-independent embedding (selection AUROC exactly 0.5, loss flat at 1.163). A collapsed fit now exits
    ## with code 3 and is restarted by the queue with --attempt k, which changes only the torch/numpy seed
    ## (seed + 100000 * k); data, split and recipe are unchanged. The attempt is recorded in done.json.
    ap.add_argument("--attempt", type=int, default=0)
    ## package additions (the defaults are the revision's recipe)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--threads", type=int, default=0)
    ap.add_argument("--arch", default="", help="JSON dict of network size overrides (tests only)")
    ap.add_argument("--batch-size", type=int, default=0)
    ap.add_argument("--warmup", type=int, default=-1)
    ## 2026-11-26 diagnostics of the deep SDMs' gap (notes/2026-11-26_deep_sdm_audit.md); all off by default:
    ##   --max-pos N    keep at most N presence rows per species (seeded draw), as SAGE caps presences at 1,000;
    ##   --eval-every N select (and count early-stopping patience) every N training steps instead of every pass
    ##                  over the cells; each window draws a fresh permutation of the cells;
    ##   --dense        SAGE-style loss: every species is scored on every training cell of its own corpus, with
    ##                  the cells where it is not recorded as negatives (other species' records and background act
    ##                  as target-group negatives); presences weighted n_neg / n_pos over those dense pairs.
    ap.add_argument("--max-pos", type=int, default=0)
    ap.add_argument("--eval-every", type=int, default=0)
    ap.add_argument("--dense", action="store_true")
    a = ap.parse_args(argv)
    corpora = a.corpora.split(",")
    run = os.path.join(a.runs, f"{a.model}_{a.regime}_s{a.seed}{a.tag}")
    os.makedirs(run, exist_ok=True)
    logf = open(os.path.join(run, "log.txt"), "a", encoding="utf-8")

    def log(msg):
        s = f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] {msg}"
        print(s, flush=True); logf.write(s + "\n"); logf.flush()

    if os.path.exists(os.path.join(run, "done.json")):
        log("done.json exists; nothing to do"); logf.close(); return run
    assert masked_bce_check()
    torch.manual_seed(a.seed + 100000 * a.attempt); np.random.seed(a.seed + 100000 * a.attempt)
    log(f"attempt {a.attempt}: torch/numpy seed {a.seed + 100000 * a.attempt}")
    dev = torch.device(a.device)
    cuda = dev.type == "cuda"
    if cuda:
        torch.backends.cuda.matmul.allow_tf32 = True; torch.backends.cudnn.allow_tf32 = True
    if a.threads:
        torch.set_num_threads(a.threads)
    arch = json.loads(a.arch) if a.arch else {}

    t0 = time.time()
    Xtr, Xte, L, tel, sp_rows, info, feat_names = load_export(a.export, a.regime, corpora)
    n_feat = len(feat_names)
    n_sp = len(sp_rows)
    if a.max_pos:
        rng = np.random.default_rng(a.seed)
        pos = np.nonzero(L[:, LAB_Y] == 1)[0]
        pos = pos[rng.permutation(len(pos))]
        pos = pos[np.argsort(L[pos, LAB_SPECIES], kind="stable")]       # shuffled within species
        sp_p = L[pos, LAB_SPECIES]
        first = np.searchsorted(sp_p, sp_p)                              # rank of each presence within its species
        drop = pos[(np.arange(len(pos)) - first) >= a.max_pos]
        L = np.delete(L, drop, axis=0)
        npos_new = np.bincount(L[L[:, LAB_Y] == 1, LAB_SPECIES], minlength=n_sp)
        for i, r in enumerate(sp_rows):
            r["n_pos"] = int(npos_new[i])
        log(f"--max-pos {a.max_pos}: dropped {len(drop):,} presence rows; species capped "
            f"{int((np.bincount(sp_p, minlength=n_sp) > a.max_pos).sum())}")
    log(f"model={a.model} regime={a.regime} seed={a.seed} corpora={len(corpora)} species={n_sp} "
        f"cells={Xtr.shape[0]:,} sites={Xte.shape[0]:,} train_pairs={L.shape[0]:,} "
        f"test_pairs={sum(t.shape[0] for t in tel):,} load={time.time() - t0:.0f}s")
    # global standardisation over all training cells
    mu = np.nanmean(Xtr, 0, dtype=np.float64); sd = np.nanstd(Xtr, 0, dtype=np.float64); sd[sd == 0] = 1.0
    log("standardisation (global, training cells): mean " + " ".join(f"{m:.4g}" for m in mu))
    log("standardisation (global, training cells): sd   " + " ".join(f"{s:.4g}" for s in sd))
    Xtr = ((Xtr - mu) / sd).astype(np.float32); Xte = ((Xte - mu) / sd).astype(np.float32)
    log(f"NaN share: train cells {np.isnan(Xtr).any(1).mean():.4f}, test sites {np.isnan(Xte).any(1).mean():.4f}")

    # labels -> CSR by cell
    order = np.argsort(L[:, LAB_CELL], kind="stable")
    L = L[order]; del order
    counts = np.bincount(L[:, LAB_CELL], minlength=Xtr.shape[0])
    off = np.zeros(Xtr.shape[0] + 1, dtype=np.int64); np.cumsum(counts, out=off[1:])
    has_lab = np.nonzero(counts > 0)[0]
    n_pos = np.array([r["n_pos"] for r in sp_rows], dtype=np.float64)
    n_neg = np.array([r["n_neg"] for r in sp_rows], dtype=np.float64)
    wpos = np.where(n_pos > 0, n_neg / np.maximum(n_pos, 1), 1.0)
    log(f"cells with >=1 label: {len(has_lab):,} of {Xtr.shape[0]:,}; positive weight n_neg/n_pos: "
        f"median {np.median(wpos):.2f}, max {wpos.max():.1f}; species with 0 positives {int((n_pos == 0).sum())}")

    if a.dense:
        ## corpus of every cell and every species; dense negatives per species = its corpus's labelled cells that
        ## are not its presences
        cell_corp = np.zeros(Xtr.shape[0], dtype=np.int64); sp_corp = np.zeros(n_sp, dtype=np.int64)
        for k, inf in enumerate(info):
            cell_corp[inf["cell_off"]:inf["cell_off"] + inf["n_cells"]] = k
            sp_corp[inf["sp_off"]:inf["sp_off"] + inf["n_sp"]] = k
        ncell_k = np.bincount(cell_corp[has_lab], minlength=len(info)).astype(np.float64)
        pos_pairs = L[L[:, LAB_Y] == 1]
        key = np.unique(pos_pairs[:, LAB_SPECIES] * Xtr.shape[0] + pos_pairs[:, LAB_CELL])   # distinct presence cells
        npos_cells = np.bincount(key // Xtr.shape[0], minlength=n_sp).astype(np.float64)
        wdense = np.where(npos_cells > 0, (ncell_k[sp_corp] - npos_cells) / np.maximum(npos_cells, 1), 1.0)
        g_cell_corp = torch.from_numpy(cell_corp).to(dev); g_sp_corp = torch.from_numpy(sp_corp).to(dev)
        g_wd = torch.from_numpy(wdense.astype(np.float32)).to(dev)
        log(f"--dense: species x own-corpus cells; positive weight median {np.median(wdense):.1f}, max {wdense.max():.0f}")
    gX = torch.from_numpy(Xtr).to(dev)
    g_off = torch.from_numpy(off).to(dev)
    g_sp = torch.from_numpy(L[:, LAB_SPECIES].astype(np.int32)).to(dev)
    g_y = torch.from_numpy(L[:, LAB_Y].astype(np.int8)).to(dev)
    g_w = torch.from_numpy(wpos.astype(np.float32)).to(dev)
    g_cells = torch.from_numpy(has_lab).to(dev)
    del L

    # selection set: non-validation species' test pairs; scoring: all test pairs
    T_all = np.concatenate(tel)
    is_val = np.array([r["is_val"] for r in sp_rows])
    sel = ~is_val[T_all[:, LAB_SPECIES]]
    log(f"selection pairs (non-validation species): {sel.sum():,}; species {len(np.unique(T_all[sel, LAB_SPECIES])):,}; "
        f"validation species in data {int(is_val.sum())}")
    gXte = torch.from_numpy(Xte).to(dev)

    B = 512 if a.model == "deepsdm" else 256
    if a.model == "deepsdm":
        net = DeepSDM(n_feat, n_sp, **arch).to(dev)
        opt = torch.optim.AdamW(net.parameters(), lr=1e-4, weight_decay=1e-4, fused=cuda)
        warm = 0
    else:
        net = MaskSDM(n_feat, n_sp, **arch).to(dev)
        opt = torch.optim.AdamW(net.parameters(), lr=1e-3, weight_decay=0.01, fused=cuda)
        warm = 1000
    if a.batch_size:
        B = a.batch_size
    if a.warmup >= 0:
        warm = a.warmup
    base_lr = opt.param_groups[0]["lr"]
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, mode="max", factor=0.5, patience=5)
    log(f"parameters: {sum(p.numel() for p in net.parameters()):,}; batch {B} cells; base lr {base_lr}; warm-up {warm}")

    @torch.no_grad()
    def predict_pairs(T):
        """probabilities for (species, site) pairs T [n, 3] (global ids), site-chunked."""
        net.eval()
        out = np.empty(T.shape[0], dtype=np.float32)
        o = np.argsort(T[:, LAB_SITE], kind="stable"); Ts = T[o]
        sites = np.unique(Ts[:, LAB_SITE]); ch = 4096
        pos = np.searchsorted(Ts[:, LAB_SITE], sites)
        pos = np.append(pos, Ts.shape[0])
        for i in range(0, len(sites), ch):
            s = sites[i:i + ch]
            h = net.embed(gXte[torch.from_numpy(s).to(dev)])
            a0, a1 = pos[i], pos[min(i + ch, len(sites))]
            for b0 in range(a0, a1, 262144):   # pair sub-chunks bound the [pairs, width] gather (OOM guard)
                b1 = min(b0 + 262144, a1)
                rows = torch.from_numpy(np.searchsorted(s, Ts[b0:b1, LAB_SITE])).to(dev)
                spi = torch.from_numpy(Ts[b0:b1, LAB_SPECIES]).to(dev)
                lg = (h[rows] * net.head.weight[spi]).sum(1) + net.head.bias[spi]
                out[o[b0:b1]] = torch.sigmoid(lg).float().cpu().numpy()
        net.train()
        return out

    T_sel = T_all[sel]

    def select_metric():
        p = predict_pairs(T_sel)
        d = auroc_by_species(T_sel[:, LAB_SPECIES], T_sel[:, LAB_Y], p)
        return float(np.mean(list(d.values()))), len(d)

    # resume
    ck_last = os.path.join(run, "ckpt_last.pt"); ck_best = os.path.join(run, "ckpt_best.pt")
    ep0 = 0; best = -1.0; es_best = -1.0; best_ep = -1; bad = 0; step = 0; hist = []
    if os.path.exists(ck_last):
        ck = torch.load(ck_last, map_location=dev, weights_only=False)
        net.load_state_dict(ck["net"]); opt.load_state_dict(ck["opt"]); sched.load_state_dict(ck["sched"])
        ep0, best, best_ep, bad, step, hist = ck["epoch"] + 1, ck["best"], ck["best_ep"], ck["bad"], ck["step"], ck["hist"]
        es_best = ck["es_best"]
        torch.set_rng_state(ck["rng_cpu"].cpu())
        if cuda and ck.get("rng_cuda") is not None:
            torch.cuda.set_rng_state(ck["rng_cuda"].cpu())
        np.random.set_state(ck["rng_np"])
        log(f"resumed from epoch {ck['epoch']} (best {best:.4f} at epoch {best_ep}, bad {bad})")

    gen = torch.Generator(device=dev); gen.manual_seed(a.seed * 1000 + ep0)
    for ep in range(ep0, a.max_epochs):
        te = time.time(); net.train()
        perm = g_cells[torch.randperm(len(g_cells), device=dev, generator=gen)]
        nb = len(perm) // B
        if a.max_steps_per_epoch:
            nb = min(nb, a.max_steps_per_epoch)
        if a.eval_every:
            nb = min(nb, a.eval_every)
        tot = torch.zeros((), device=dev); npairs = 0
        for bi in range(nb):
            c = perm[bi * B:(bi + 1) * B]
            st = g_off[c]; cnt = g_off[c + 1] - st
            rows = torch.repeat_interleave(torch.arange(len(c), device=dev), cnt)
            idx = torch.repeat_interleave(st - torch.cumsum(cnt, 0) + cnt, cnt) + torch.arange(int(cnt.sum()), device=dev)
            spi = g_sp[idx].long(); y = g_y[idx].float()
            w = torch.where(y > 0, g_w[spi], torch.ones_like(y))
            x = gX[c]
            keep = None
            if a.model == "masksdm":
                pk = float(np.random.uniform(0.0, 1.0))
                keep = torch.rand(x.shape, device=dev, generator=gen) < pk
            if warm and step < warm:
                for g in opt.param_groups:
                    g["lr"] = base_lr * (step + 1) / warm
            h = net.embed(x, keep)
            if ep == 0 and step > 0 and step % 500 == 0:   # collapse check: embedding constant across the batch
                spread = float(h.detach().std(0).max())
                if spread < 1e-5:
                    log(f"COLLAPSED at step {step}: max embedding sd across batch {spread:.2e}; exiting for restart")
                    for f in (os.path.join(run, "ckpt_last.pt"), os.path.join(run, "ckpt_best.pt")):
                        if os.path.exists(f):
                            os.remove(f)
                    raise SystemExit(3)
            if a.dense:
                lg_all = h @ net.head.weight.T + net.head.bias                       # [cells, species]
                M = g_cell_corp[c][:, None] == g_sp_corp[None, :]                   # own-corpus pairs only
                Y = torch.zeros_like(lg_all); yp = y > 0
                Y[rows[yp], spi[yp]] = 1.0
                W = torch.where(Y > 0, g_wd[None, :].expand_as(Y), torch.ones_like(Y))
                loss = (W * F.binary_cross_entropy_with_logits(lg_all, Y, reduction="none"))[M].mean()
            else:
                lg = (h[rows] * net.head.weight[spi]).sum(1) + net.head.bias[spi]
                loss = (w * F.binary_cross_entropy_with_logits(lg, y, reduction="none")).mean()
            opt.zero_grad(set_to_none=True); loss.backward(); opt.step(); step += 1
            tot += loss.detach(); npairs += len(idx)
            if bi == 0 and ep == ep0 and not torch.isfinite(loss):
                raise SystemExit("non-finite loss at first step")
        trl = float(tot) / max(nb, 1)
        if not math.isfinite(trl):
            raise SystemExit(f"non-finite training loss at epoch {ep}")
        tsec = time.time() - te
        m, nsel = select_metric()
        if ep == 0 and m < 0.55:
            log(f"COLLAPSED: epoch-0 selection AUROC {m:.4f}; exiting for restart")
            for f in (ck_last, ck_best):
                if os.path.exists(f):
                    os.remove(f)
            raise SystemExit(3)
        sched.step(m)
        improved = m > es_best + a.min_delta   # Lightning EarlyStopping: its reference moves only on a real gain
        if improved:
            es_best = m
        if m > best:   # keep the best epoch's weights (checkpoint on best, as SAGE's ModelCheckpoint)
            best, best_ep = m, ep
            atomic_save({"net": net.state_dict(), "epoch": ep, "metric": m, "mu": mu, "sd": sd}, ck_best)
        bad = 0 if improved else bad + 1
        lr_now = opt.param_groups[0]["lr"]
        hist.append(dict(epoch=ep, train_loss=trl, sel_auroc=m, n_sel=nsel, lr=lr_now, steps=nb, pairs=npairs,
                         train_secs=tsec, total_secs=time.time() - te))
        log(f"epoch {ep}: loss {trl:.4f}  sel-AUROC {m:.4f} ({nsel} spp)  best {best:.4f}@{best_ep}  bad {bad}  "
            f"lr {lr_now:.2e}  steps {nb}  pairs/step {npairs / max(nb, 1):.0f}  {tsec:.0f}s train / {time.time() - te:.0f}s")
        atomic_save({"net": net.state_dict(), "opt": opt.state_dict(), "sched": sched.state_dict(), "epoch": ep,
                     "best": best, "es_best": es_best, "best_ep": best_ep, "bad": bad, "step": step, "hist": hist,
                     "rng_cpu": torch.get_rng_state(), "rng_cuda": torch.cuda.get_rng_state() if cuda else None,
                     "rng_np": np.random.get_state()}, ck_last)
        atomic_bytes(("\n".join([",".join(hist[0].keys())] + [",".join(str(v) for v in h.values()) for h in hist])
                      + "\n").encode(), os.path.join(run, "history.csv"))
        if bad >= a.patience:
            log(f"early stop at epoch {ep} (no gain > {a.min_delta} for {a.patience} epochs)")
            break

    # predictions from the best epoch, every corpus's test pairs
    ck = torch.load(ck_best, map_location=dev, weights_only=False); net.load_state_dict(ck["net"])
    log(f"best epoch {ck['epoch']} selection AUROC {ck['metric']:.4f}; predicting all test pairs")
    for inf, T in zip(info, tel):
        p = predict_pairs(T) if T.shape[0] else np.empty(0, dtype=np.float32)
        atomic_bytes(p.astype("<f4").tobytes(), os.path.join(run, f"preds_{inf['corpus']}.f32"))
    done = dict(model=a.model, regime=a.regime, seed=a.seed, attempt=a.attempt, best_epoch=int(ck["epoch"]), best_sel_auroc=float(ck["metric"]),
                epochs_run=len(hist), wall_secs=time.time() - t0, corpora=corpora, device=a.device, arch=arch,
                max_pos=a.max_pos, eval_every=a.eval_every, dense=a.dense)
    atomic_bytes(json.dumps(done, indent=1).encode(), os.path.join(run, "done.json"))
    log(f"DONE {json.dumps(done)}")
    logf.close()
    return run


def fit(export, runs, model="deepsdm", regime="asis", seed=32639, corpora=None, max_attempts=5, **kw):
    """Train one model; return its run directory (done.json, history.csv, preds_<corpus>.f32, log.txt).

    Calls main() with attempt 0, 1, ...: a collapsed fit (exit code 3) restarts with the next attempt, which changes only
    the torch / numpy seed, as the revision's queue did. Keyword arguments become command-line options
    (max_epochs=3 -> --max-epochs 3; a dict, e.g. arch, is passed as JSON). A finished run directory is returned as is.
    """
    argv = ["--model", model, "--regime", regime, "--seed", str(int(seed)), "--export", str(export), "--runs", str(runs)]
    if corpora:
        argv += ["--corpora", corpora if isinstance(corpora, str) else ",".join(corpora)]
    for k, v in kw.items():
        if v is None:
            continue
        argv += ["--" + k.replace("_", "-"), json.dumps(v) if isinstance(v, dict) else str(v)]
    for attempt in range(int(max_attempts) + 1):
        try:
            return main(argv + ["--attempt", str(attempt)])
        except SystemExit as e:
            if e.code != 3:
                raise
    raise RuntimeError(f"fit collapsed in {int(max_attempts) + 1} attempts")


if __name__ == "__main__":
    main()
