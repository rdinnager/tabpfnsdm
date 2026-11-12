"""Named TabPFN checkpoints, resolved to files without ever using tabpfn's "auto".

Under tabpfn 8.x a bare ``TabPFNClassifier()`` or ``model_path="auto"`` means whatever the
installed release treats as its default model, which moved from TabPFN-2.5 to TabPFN-3
between releases. Every call in this package names its checkpoint.
"""

from __future__ import annotations

import os
from pathlib import Path

MODEL_VARIANTS = {
    # TabPFN-3: the revision's models. "v3_default" is default TabPFN in the paper.
    "v3_default": "tabpfn-v3-classifier-v3_default.ckpt",
    "v3_binary": "tabpfn-v3-classifier-v3_20260417_binary.ckpt",
    "v3_ood": "tabpfn-v3-classifier-v3_20260506_ood.ckpt",
    # TabPFN-2.5: what the submitted version used.
    "v25_default": "tabpfn-v2.5-classifier-v2.5_default.ckpt",
    "v25_real": "tabpfn-v2.5-classifier-v2.5_real.ckpt",
}

DEFAULT_CHECKPOINT = "v3_default"


def _cache_dir() -> Path:
    """Where tabpfn 8.x keeps downloaded weights unless told otherwise."""
    override = os.environ.get("TABPFN_MODEL_CACHE_DIR")
    if override:
        return Path(override)
    return Path(os.environ.get("APPDATA", Path.home())) / "tabpfn"


def resolve_checkpoint(checkpoint: str = DEFAULT_CHECKPOINT) -> str:
    """Return a checkpoint file path for a name or a path; download a named one if needed.

    A path is returned unchanged. A name from ``MODEL_VARIANTS`` resolves to the weight cache,
    and is downloaded on first use (the weights are gated: accept the licence on Hugging Face
    and set ``TABPFN_TOKEN``).
    """
    if checkpoint is None or str(checkpoint).lower() == "auto":
        raise ValueError(
            'checkpoint "auto" is not allowed: name one, e.g. "v3_default"'
        )
    checkpoint = str(checkpoint)
    if checkpoint not in MODEL_VARIANTS:
        if not Path(checkpoint).exists():
            raise FileNotFoundError(
                f"unknown checkpoint {checkpoint!r}: not a known name "
                f"({sorted(MODEL_VARIANTS)}) and no such file"
            )
        return checkpoint

    fname = MODEL_VARIANTS[checkpoint]
    path = _cache_dir() / fname
    if path.exists():
        return str(path)

    from tabpfn.constants import ModelVersion
    from tabpfn.model_loading import download_model

    version = ModelVersion.V3 if checkpoint.startswith("v3") else ModelVersion.V2_5
    res = download_model(path, version=version, which="classifier", model_name=fname)
    if res != "ok":
        raise RuntimeError(f"could not obtain {fname}: {res}")
    return str(path)
