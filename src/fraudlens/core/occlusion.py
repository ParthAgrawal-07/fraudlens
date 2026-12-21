"""Direct explanations: occlusion on the served model itself (FL-76, ADR-0027).

The default reasons come from a linear surrogate fitted to the student (ADR-0013): cheap,
but an approximation that can disagree with the model on a given payment. Here each input
column of the current transaction is replaced in turn by a neutral value and the served
model is run again, all in one batch. A column's contribution is how much the model's own
log-odds fall without it:

    contribution_j = logit(p) - logit(p with column j neutralised)

Neutral is the training average for a number (scaled 0, not missing) and "missing" for a
category. History slots are left as they are, so the reasons describe the current
payment given its history. Contributions are exact for the model, though not additive:
features that only matter together each get their own effect.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np

from fraudlens.core.ports import TensorModel

_EPS = 1e-7


def _logit(p: np.ndarray[Any, Any]) -> np.ndarray[Any, Any]:
    clipped = np.clip(p.astype(np.float64), _EPS, 1 - _EPS)
    return np.asarray(np.log(clipped) - np.log1p(-clipped))


def occlusion_contributions(
    model: TensorModel,
    inputs: Mapping[str, np.ndarray[Any, Any]],
    *,
    numeric_columns: int,
    categorical_missing: Sequence[int],
) -> np.ndarray[Any, Any]:
    """Per-column log-odds contributions of the current (last) slot, numbers first.

    ``inputs`` are one request's tensors (batch 1). ``numeric`` holds ``numeric_columns``
    scaled values followed by as many missing flags; ``categorical_missing`` is each
    vocabulary's id for a missing value. Returns ``numeric_columns + len(categorical)``
    values.
    """
    numeric = np.asarray(inputs["numeric"])
    categorical = np.asarray(inputs["categorical"])
    if numeric.shape[0] != 1 or categorical.shape[0] != 1:
        raise ValueError("occlusion explains one request at a time")
    if numeric.shape[2] != 2 * numeric_columns:
        raise ValueError("numeric inputs must be the scaled values and their missing flags")
    n_cat = categorical.shape[2]
    if len(categorical_missing) != n_cat:
        raise ValueError("one missing id per categorical column is needed")
    rows = 1 + numeric_columns + n_cat
    batch = {name: np.repeat(np.asarray(value), rows, axis=0) for name, value in inputs.items()}
    for j in range(numeric_columns):
        batch["numeric"][1 + j, -1, j] = 0.0  # the training average
        batch["numeric"][1 + j, -1, numeric_columns + j] = 0.0  # and present
    for k, missing in enumerate(categorical_missing):
        batch["categorical"][1 + numeric_columns + k, -1, k] = missing
    scores = np.asarray(model.predict_tensors(batch), dtype=np.float64).reshape(-1)
    if scores.shape[0] != rows or not np.isfinite(scores).all():
        raise ValueError("the model returned unusable scores for the occluded batch")
    logits = _logit(scores)
    return np.asarray(logits[0] - logits[1:])
