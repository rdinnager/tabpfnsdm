# tabpfnsdm (Python)

The Python side of the `tabpfnsdm` R package: TabPFN run as a balanced subsample ensemble
for presence-background data. The R package calls it through reticulate; it can also be used
on its own.

```python
from tabpfnsdm import balanced_subsample_indices, predict_balanced_ensemble

idx = balanced_subsample_indices(y_train, n_estimators=16)
p = predict_balanced_ensemble(X_train, y_train, X_test, idx, checkpoint="v3_default")
```

Index draws made here use numpy and differ from the R package's, which reproduce the
paper's. Tests: `python -m pytest python/tests` (or `python python/tests/test_ensemble.py`).
