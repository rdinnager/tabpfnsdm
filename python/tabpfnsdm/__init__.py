"""TabPFN for species distribution modelling: the Python side of the tabpfnsdm R package.

Importing this package does not import tabpfn or torch; they load on first prediction.
"""

from .ensemble import (
    balanced_subsample_indices,
    combine_member_logits,
    fit_balanced_ensemble,
    make_classifier,
    predict_balanced_ensemble,
    predict_presence,
)
from .variants import DEFAULT_CHECKPOINT, MODEL_VARIANTS, resolve_checkpoint

__all__ = [
    "DEFAULT_CHECKPOINT",
    "MODEL_VARIANTS",
    "balanced_subsample_indices",
    "combine_member_logits",
    "fit_balanced_ensemble",
    "make_classifier",
    "predict_balanced_ensemble",
    "predict_presence",
    "resolve_checkpoint",
]

__version__ = "0.0.0.dev0"
