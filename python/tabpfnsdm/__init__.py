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
from .tasks import Task, load_tasks, make_task, save_task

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
    "Task",
    "load_tasks",
    "make_task",
    "save_task",
    "FinetuneConfig",
    "finetune",
    "score_tasks",
]



def __getattr__(name):
    # the finetuning module imports torch lazily; expose it without importing at load
    if name in ("FinetuneConfig", "finetune", "score_tasks"):
        from . import finetuning as _ft

        return getattr(_ft, name)
    raise AttributeError(name)


__version__ = "0.0.0.dev0"
