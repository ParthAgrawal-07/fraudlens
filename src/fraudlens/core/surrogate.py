"""A linear surrogate of the student, for fast per-request reasons (FL-18, ADR-0013).

The student (FL-16) is a small GRU plus an MLP, so it has no exact, cheap per-feature
attribution. The scoring API instead explains each score with a ridge regression fitted
to the student's **logit** on the student's own encoded inputs for the current
transaction: the scaled numeric values, their missing flags and one weight per category
of every categorical column. The current transaction's inputs already carry the
point-in-time features (counts, sums, z-score, fraud rates, new device or address), so
the surrogate sees what the history says about the card in summary form.

A contribution is the weight times the input's distance from its training mean, so the
contributions of one transaction add up, with :attr:`LinearSurrogate.baseline`, to the
surrogate's logit. Per column, the value channel and the missing flag are added together.
How well the surrogate tracks the student is measured when the bundle is built (``r2``
on held-out rows) and shipped with it.
"""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field, replace

import numpy as np
import numpy.typing as npt

Float64Array = npt.NDArray[np.float64]


@dataclass(frozen=True)
class LinearSurrogate:
    """Weights over the student's current-transaction inputs; see the module docstring."""

    numeric_columns: tuple[str, ...]
    value_weights: tuple[float, ...]
    missing_weights: tuple[float, ...]
    value_means: tuple[float, ...]
    missing_means: tuple[float, ...]
    categorical_columns: tuple[str, ...]
    category_weights: tuple[tuple[float, ...], ...]  # per column, indexed by token id
    category_means: tuple[float, ...]  # mean contribution of each column over the fit rows
    baseline: float  # the mean student logit over the fit rows
    fidelity: Mapping[str, float] = field(default_factory=dict)

    def __post_init__(self) -> None:
        n = len(self.numeric_columns)
        if not (
            len(self.value_weights)
            == len(self.missing_weights)
            == len(self.value_means)
            == len(self.missing_means)
            == n
        ):
            msg = "numeric weights and means must have one entry per numeric column"
            raise ValueError(msg)
        c = len(self.categorical_columns)
        if not len(self.category_weights) == len(self.category_means) == c:
            msg = "category weights and means must have one entry per categorical column"
            raise ValueError(msg)

    @property
    def feature_names(self) -> tuple[str, ...]:
        return (*self.numeric_columns, *self.categorical_columns)

    def contributions(self, numeric: npt.ArrayLike, categorical: npt.ArrayLike) -> Float64Array:
        """Per-column contributions for one row; ``numeric`` is ``(2 * N,)``, ids ``(C,)``.

        Inputs are one token as the student reads it: the scaled values followed by the
        missing flags, and the vocabulary ids of the categorical columns.
        """
        values = np.asarray(numeric, dtype=np.float64).reshape(-1)
        ids = np.asarray(categorical, dtype=np.int64).reshape(-1)
        n, c = len(self.numeric_columns), len(self.categorical_columns)
        if values.size != 2 * n or ids.size != c:
            msg = f"expected {2 * n} numeric channels and {c} category ids"
            raise ValueError(msg)
        numeric_part = np.asarray(self.value_weights) * (
            values[:n] - np.asarray(self.value_means)
        ) + np.asarray(self.missing_weights) * (values[n:] - np.asarray(self.missing_means))
        categorical_part = np.array(
            [
                (weights[i] if 0 <= i < len(weights) else 0.0) - mean
                for weights, i, mean in zip(
                    self.category_weights, ids.tolist(), self.category_means, strict=True
                )
            ],
            dtype=np.float64,
        )
        return np.concatenate([numeric_part, categorical_part])

    def logit(self, numeric: npt.ArrayLike, categorical: npt.ArrayLike) -> float:
        return self.baseline + float(self.contributions(numeric, categorical).sum())

    def to_json(self) -> str:
        return json.dumps(
            {
                "numeric_columns": list(self.numeric_columns),
                "value_weights": list(self.value_weights),
                "missing_weights": list(self.missing_weights),
                "value_means": list(self.value_means),
                "missing_means": list(self.missing_means),
                "categorical_columns": list(self.categorical_columns),
                "category_weights": [list(w) for w in self.category_weights],
                "category_means": list(self.category_means),
                "baseline": self.baseline,
                "fidelity": dict(self.fidelity),
            },
            indent=2,
        )

    @classmethod
    def from_json(cls, text: str) -> LinearSurrogate:
        raw = json.loads(text)
        return cls(
            numeric_columns=tuple(raw["numeric_columns"]),
            value_weights=tuple(float(v) for v in raw["value_weights"]),
            missing_weights=tuple(float(v) for v in raw["missing_weights"]),
            value_means=tuple(float(v) for v in raw["value_means"]),
            missing_means=tuple(float(v) for v in raw["missing_means"]),
            categorical_columns=tuple(raw["categorical_columns"]),
            category_weights=tuple(
                tuple(float(v) for v in weights) for weights in raw["category_weights"]
            ),
            category_means=tuple(float(v) for v in raw["category_means"]),
            baseline=float(raw["baseline"]),
            fidelity={str(k): float(v) for k, v in raw.get("fidelity", {}).items()},
        )

    def batch_logits(self, numeric: npt.ArrayLike, categorical: npt.ArrayLike) -> Float64Array:
        """Surrogate logits for many rows: ``numeric`` ``(n, 2N)``, ``categorical`` ``(n, C)``."""
        values = np.asarray(numeric, dtype=np.float64)
        ids = np.asarray(categorical, dtype=np.int64)
        n = len(self.numeric_columns)
        out = np.full(values.shape[0], self.baseline, dtype=np.float64)
        out += (values[:, :n] - np.asarray(self.value_means)) @ np.asarray(self.value_weights)
        out += (values[:, n:] - np.asarray(self.missing_means)) @ np.asarray(self.missing_weights)
        for column, (weights, mean) in enumerate(
            zip(self.category_weights, self.category_means, strict=True)
        ):
            table = np.asarray(weights, dtype=np.float64)
            safe = np.clip(ids[:, column], 0, table.size - 1)
            out += np.where(ids[:, column] < table.size, table[safe], 0.0) - mean
        return out


def _design(
    numeric: Float64Array, categorical: npt.NDArray[np.int64], vocab_sizes: Sequence[int]
) -> Float64Array:
    blocks = [numeric]
    for column, size in enumerate(vocab_sizes):
        onehot = np.zeros((numeric.shape[0], size), dtype=np.float64)
        ids = np.clip(categorical[:, column], 0, size - 1)
        onehot[np.arange(numeric.shape[0]), ids] = 1.0
        blocks.append(onehot)
    return np.concatenate(blocks, axis=1)


def r2_score(target: npt.ArrayLike, predicted: npt.ArrayLike) -> float:
    """Coefficient of determination; nan when ``target`` has no spread."""
    y = np.asarray(target, dtype=np.float64)
    p = np.asarray(predicted, dtype=np.float64)
    total = float(((y - y.mean()) ** 2).sum())
    if total <= 0:
        return float("nan")
    return 1.0 - float(((y - p) ** 2).sum()) / total


def fit_surrogate(
    numeric: npt.ArrayLike,
    categorical: npt.ArrayLike,
    target_logit: npt.ArrayLike,
    *,
    numeric_columns: Sequence[str],
    categorical_columns: Sequence[str],
    vocab_sizes: Sequence[int],
    alpha: float = 1e-3,
) -> LinearSurrogate:
    """Ridge regression of ``target_logit`` on the encoded current-transaction inputs.

    ``alpha`` is the ridge penalty per row (it scales with the number of rows), so it
    regularises rare categories without depending on the sample size.
    """
    x_num = np.asarray(numeric, dtype=np.float64)
    ids = np.asarray(categorical, dtype=np.int64)
    if ids.size == 0:
        ids = np.zeros((x_num.shape[0], 0), dtype=np.int64)
    y = np.asarray(target_logit, dtype=np.float64).reshape(-1)
    n = len(numeric_columns)
    c = len(categorical_columns)
    if x_num.shape[1] != 2 * n or ids.shape != (x_num.shape[0], c) or len(vocab_sizes) != c:
        msg = "inputs do not match the column lists"
        raise ValueError(msg)
    if y.size != x_num.shape[0] or y.size < 2:
        msg = "need one target per row and at least two rows"
        raise ValueError(msg)
    if alpha <= 0:
        msg = f"alpha must be positive, got {alpha}"
        raise ValueError(msg)
    design = _design(x_num, ids, vocab_sizes)
    means = design.mean(axis=0)
    centred = design - means
    gram = centred.T @ centred + alpha * y.size * np.eye(design.shape[1])
    weights = np.linalg.solve(gram, centred.T @ (y - y.mean()))

    value_w, missing_w = weights[:n], weights[n : 2 * n]
    category_weights: list[tuple[float, ...]] = []
    category_means: list[float] = []
    start = 2 * n
    for size in vocab_sizes:
        block = weights[start : start + size]
        category_weights.append(tuple(float(v) for v in block))
        category_means.append(float(block @ means[start : start + size]))
        start += size
    surrogate = LinearSurrogate(
        numeric_columns=tuple(numeric_columns),
        value_weights=tuple(float(v) for v in value_w),
        missing_weights=tuple(float(v) for v in missing_w),
        value_means=tuple(float(v) for v in means[:n]),
        missing_means=tuple(float(v) for v in means[n : 2 * n]),
        categorical_columns=tuple(categorical_columns),
        category_weights=tuple(category_weights),
        category_means=tuple(category_means),
        baseline=float(y.mean()),
    )
    fitted = surrogate.batch_logits(x_num, ids)
    return replace(surrogate, fidelity={"r2_fit": r2_score(y, fitted), "rows_fit": float(y.size)})
