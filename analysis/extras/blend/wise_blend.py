"""Weight-space interpolation (WiSE-FT, Wortsman et al. 2022) between pretrained TabPFN and a finetune.

blend(alpha) = (1 - alpha) * pretrained + alpha * finetuned, for every floating-point tensor of the model's
state dict (others are copied from the finetune). alpha = 0 is the pretrained model, 1 the finetune.
Usage: python wise_blend.py <tabpfnsdm python dir> <finetune .pt> <out dir> <alpha> [<alpha> ...]
Writes <out dir>/<finetune stem>_wise<alpha*100>.pt, temp file then rename; existing outputs are skipped.
2026-11-18 tabpfn-rev-orch (Russell: test whether staying closer to the prior helps).
"""
import os
import sys
import tempfile

pkg, ft, out_dir, alphas = sys.argv[1], sys.argv[2], sys.argv[3], [float(a) for a in sys.argv[4:]]
sys.path.insert(0, pkg)
import torch
from tabpfn import TabPFNClassifier
from tabpfnsdm.finetuning import read_weights
from tabpfnsdm.variants import resolve_checkpoint

stem = os.path.splitext(os.path.basename(ft))[0]
todo = [a for a in alphas if not os.path.exists(os.path.join(out_dir, f"{stem}_wise{round(a * 100):03d}.pt"))]
if not todo:
    print("all blends exist for", stem); sys.exit(0)
ck, base = read_weights(ft)
base = base or "v3_default"
shell = TabPFNClassifier(model_path=resolve_checkpoint(base), n_estimators=2, ignore_pretraining_limits=True,
                         device="cpu")
shell._initialize_model_variables()
b = shell.models_[0].state_dict()
f = ck["model_state_dict"]
assert set(b) == set(f), "pretrained and finetuned state dicts have different keys"
dist = sum(float(((f[k].float() - b[k].float()) ** 2).sum()) for k in f if f[k].is_floating_point()) ** 0.5
print(f"{stem}: base {base}, {len(f)} tensors, L2 distance finetune - pretrained {dist:.4g}")
os.makedirs(out_dir, exist_ok=True)
for a in todo:
    sd = {k: (((1 - a) * b[k].float() + a * f[k].float()).to(f[k].dtype) if f[k].is_floating_point() else f[k].clone())
          for k in f}
    payload = {k: v for k, v in ck.items() if k not in ("model_state_dict", "history")}
    payload.update(model_state_dict=sd, base_checkpoint=base, wise_alpha=a, wise_source=os.path.abspath(ft),
                   wise_distance=dist)
    path = os.path.join(out_dir, f"{stem}_wise{round(a * 100):03d}.pt")
    fd, tmp = tempfile.mkstemp(dir=out_dir, suffix=".tmp")
    os.close(fd)
    torch.save(payload, tmp)
    if os.path.getsize(tmp) == 0:
        raise OSError(f"empty write: {tmp}")
    os.replace(tmp, path)
    print("wrote", path)
