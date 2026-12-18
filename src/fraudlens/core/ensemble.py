"""The calibrated ensemble and its cost-based decision rule (FL-15), in NumPy only.

The pieces, in the order ``make ensemble`` uses them (design in ADR-0010):

1. :func:`time_halves` cuts the validation split at a point in time: the earlier half fits
   the stacking meta-model, the later half calibrates it and picks the threshold. No row
   of the second half is earlier than (or at the same instant as) a row of the first.
2. :class:`MetaModel` is a logistic regression over the base models' logits and a few raw
   signals. Training fits its weights; this module only applies them, so serving and tests
   need no scikit-learn.
3. :class:`PlattCalibrator` and :class:`IsotonicCalibrator` map the meta-model's logit to a
   probability. :func:`choose_calibrator` fits both and keeps the one with the lower Brier
   score in time-blocked cross-validation on the calibration half.
4. :func:`cost_threshold` sweeps every distinct calibrated score and keeps the threshold
   with the largest expected savings under the ADR-0004 cost matrix.
5. :class:`DecisionBands` turns a probability into approve, review or block.

The whole fitted ensemble is one :class:`EnsembleSpec`, written as JSON and registered as
``fraudlens-ensemble``.
"""

from __future__ import annotations

import json
import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from enum import StrEnum
from typing import Any, Literal

import numpy as np
from numpy.typing import ArrayLike, NDArray

from fraudlens.core.evaluation import CostMatrix, FloatArray, brier_score

#: Scores are clipped to [EPS, 1 - EPS] before taking logits, so 0 and 1 stay finite.
EPS = 1e-6
CalibrationMethod = Literal["platt", "isotonic"]


def logit(p: ArrayLike) -> FloatArray:
    clipped = np.clip(np.asarray(p, dtype=np.float64), EPS, 1 - EPS)
    out: FloatArray = np.log(clipped) - np.log1p(-clipped)
    return out


def sigmoid(z: ArrayLike) -> FloatArray:
    values = np.asarray(z, dtype=np.float64)
    out: FloatArray = 0.5 * (1.0 + np.tanh(0.5 * values))  # overflow-free logistic
    return out


# --- out-of-time halves ----------------------------------------------------------------


@dataclass(frozen=True)
class TimeHalves:
    """Boolean masks over the validation rows and the instant where the second half starts."""

    first: NDArray[np.bool_]
    second: NDArray[np.bool_]
    cut: int


def time_halves(times: ArrayLike) -> TimeHalves:
    """Split rows at the median time: ``first`` is strictly before ``cut``, ``second`` at or
    after it. Rows at the same instant always land in the same half."""
    t = np.asarray(times, dtype=np.int64)
    if t.ndim != 1 or t.size < 2:
        msg = "need at least two rows to split in time"
        raise ValueError(msg)
    cut = int(np.sort(t)[t.size // 2])
    first = t < cut
    if not first.any():
        msg = "every row is at the same instant as the median; cannot split in time"
        raise ValueError(msg)
    return TimeHalves(first=first, second=~first, cut=cut)


# --- the stacking meta-model -----------------------------------------------------------


@dataclass(frozen=True)
class MetaModel:
    """``intercept + sum(coef * (x - mean) / std)`` over named inputs, a logit.

    Base-model scores enter as logits (column names in ``logit_inputs``); raw signals enter
    as they are, with missing values replaced by the training mean, so they add nothing.
    """

    inputs: tuple[str, ...]
    logit_inputs: tuple[str, ...]
    mean: tuple[float, ...]
    std: tuple[float, ...]
    coef: tuple[float, ...]
    intercept: float

    def __post_init__(self) -> None:
        n = len(self.inputs)
        if not n or any(len(v) != n for v in (self.mean, self.std, self.coef)):
            msg = "inputs, mean, std and coef must have the same, non-zero length"
            raise ValueError(msg)
        unknown = set(self.logit_inputs) - set(self.inputs)
        if unknown:
            msg = f"logit inputs are not inputs: {sorted(unknown)}"
            raise ValueError(msg)
        if any(s <= 0 for s in self.std):
            msg = "std must be positive"
            raise ValueError(msg)

    def design(self, columns: Mapping[str, ArrayLike]) -> FloatArray:
        """The raw input matrix ``(n, inputs)``: logits for base scores, NaN where missing."""
        missing = [c for c in self.inputs if c not in columns]
        if missing:
            msg = f"missing meta-model inputs: {missing}"
            raise KeyError(msg)
        return design_matrix(columns, self.inputs, self.logit_inputs)

    def standardise(self, raw: FloatArray) -> FloatArray:
        mean, std = np.asarray(self.mean), np.asarray(self.std)
        filled = np.where(np.isnan(raw), mean, raw)
        out: FloatArray = (filled - mean) / std
        return out

    def decision(self, columns: Mapping[str, ArrayLike]) -> FloatArray:
        """The meta-model's logit for every row."""
        z = self.standardise(self.design(columns))
        out: FloatArray = z @ np.asarray(self.coef) + self.intercept
        return out


def design_matrix(
    columns: Mapping[str, ArrayLike], inputs: Sequence[str], logit_inputs: Sequence[str]
) -> FloatArray:
    as_logit = set(logit_inputs)
    parts = []
    for name in inputs:
        values = np.asarray(columns[name], dtype=np.float64)
        parts.append(logit(values) if name in as_logit else values)
    return np.stack(parts, axis=1)


def standardisation(raw: FloatArray) -> tuple[tuple[float, ...], tuple[float, ...]]:
    """Mean and standard deviation per column, ignoring NaN; a flat column gets std 1."""
    with np.errstate(invalid="ignore"):
        counts = (~np.isnan(raw)).sum(axis=0)
        mean = np.where(counts > 0, np.nansum(raw, axis=0) / np.maximum(counts, 1), 0.0)
        centred = np.where(np.isnan(raw), 0.0, raw - mean)
        std = np.sqrt((centred**2).sum(axis=0) / np.maximum(counts, 1))
    std = np.where(std > 1e-12, std, 1.0)
    return tuple(float(m) for m in mean), tuple(float(s) for s in std)


# --- calibration -----------------------------------------------------------------------


@dataclass(frozen=True)
class PlattCalibrator:
    """``sigmoid(a * z + b)`` on the meta-model's logit ``z``."""

    a: float
    b: float

    method: CalibrationMethod = field(default="platt", init=False)

    def __call__(self, z: ArrayLike) -> FloatArray:
        return sigmoid(self.a * np.asarray(z, dtype=np.float64) + self.b)

    def to_dict(self) -> dict[str, Any]:
        return {"method": self.method, "a": self.a, "b": self.b}


@dataclass(frozen=True)
class IsotonicCalibrator:
    """A non-decreasing step function of ``z``, linear between the fitted knots.

    ``x`` are the knots (increasing) and ``y`` their probabilities (non-decreasing). Below
    the first knot and above the last the value is held flat.
    """

    x: tuple[float, ...]
    y: tuple[float, ...]

    method: CalibrationMethod = field(default="isotonic", init=False)

    def __post_init__(self) -> None:
        if len(self.x) != len(self.y) or not self.x:
            msg = "isotonic knots need matching, non-empty x and y"
            raise ValueError(msg)
        if np.any(np.diff(self.x) <= 0) or np.any(np.diff(self.y) < -1e-12):
            msg = "isotonic knots must have increasing x and non-decreasing y"
            raise ValueError(msg)

    def __call__(self, z: ArrayLike) -> FloatArray:
        values = np.asarray(z, dtype=np.float64)
        out: FloatArray = np.interp(values, self.x, self.y)
        return out

    def to_dict(self) -> dict[str, Any]:
        return {"method": self.method, "x": list(self.x), "y": list(self.y)}


Calibrator = PlattCalibrator | IsotonicCalibrator


def fit_platt(z: ArrayLike, y: ArrayLike, *, iterations: int = 100) -> PlattCalibrator:
    """Maximum-likelihood ``a, b`` by Newton's method, with Platt's smoothed targets.

    Targets are ``(positives + 1) / (positives + 2)`` and ``1 / (negatives + 2)`` instead
    of 1 and 0, as in Platt (1999), so a separable set does not push ``a`` to infinity.
    """
    zs = np.asarray(z, dtype=np.float64)
    labels = np.asarray(y, dtype=np.float64)
    positives, negatives = labels.sum(), labels.size - labels.sum()
    target = np.where(labels == 1, (positives + 1) / (positives + 2), 1 / (negatives + 2))
    a, b = 1.0, 0.0
    for _ in range(iterations):
        p = sigmoid(a * zs + b)
        residual = p - target
        w = np.maximum(p * (1 - p), 1e-12)
        gradient = np.array([(residual * zs).sum(), residual.sum()])
        hessian = np.array(
            [[(w * zs * zs).sum() + 1e-9, (w * zs).sum()], [(w * zs).sum(), w.sum() + 1e-9]]
        )
        step = np.linalg.solve(hessian, gradient)
        a, b = a - float(step[0]), b - float(step[1])
        if np.abs(step).max() < 1e-10:
            break
    return PlattCalibrator(a=a, b=b)


def fit_isotonic(z: ArrayLike, y: ArrayLike) -> IsotonicCalibrator:
    """Pool-adjacent-violators over the rows sorted by ``z`` (ties pooled first).

    Each pooled block holds its fraud rate between its lowest and highest distinct ``z``
    (two knots, or one for a single value), and values are interpolated between blocks, as
    scikit-learn's ``IsotonicRegression`` does.
    """
    zs = np.asarray(z, dtype=np.float64)
    labels = np.asarray(y, dtype=np.float64)
    if zs.size == 0:
        msg = "cannot fit a calibrator on zero rows"
        raise ValueError(msg)
    order = np.argsort(zs, kind="mergesort")
    zs, labels = zs[order], labels[order]
    unique, start = np.unique(zs, return_index=True)
    counts = np.diff(np.r_[start, zs.size]).astype(np.float64)
    sums = np.add.reduceat(labels, start)
    blocks: list[list[float]] = []  # [sum of y, count, lowest z, highest z]
    for x_value, s, n in zip(unique, sums, counts, strict=True):
        blocks.append([float(s), float(n), float(x_value), float(x_value)])
        while len(blocks) > 1 and blocks[-2][0] / blocks[-2][1] > blocks[-1][0] / blocks[-1][1]:
            s2, n2, _, hi = blocks.pop()
            blocks[-1][0] += s2
            blocks[-1][1] += n2
            blocks[-1][3] = hi
    xs: list[float] = []
    values: list[float] = []
    for s, n, lo, hi in blocks:
        for knot in (lo, hi) if hi > lo else (lo,):
            xs.append(knot)
            values.append(s / n)
    x = tuple(xs)
    return IsotonicCalibrator(x=x, y=tuple(values))


def fit_calibrator(method: CalibrationMethod, z: ArrayLike, y: ArrayLike) -> Calibrator:
    return fit_platt(z, y) if method == "platt" else fit_isotonic(z, y)


@dataclass(frozen=True)
class CalibrationChoice:
    """The chosen calibrator (refit on every calibration row) and each method's CV Brier."""

    calibrator: Calibrator
    cv_brier: Mapping[str, float]
    folds: int


def choose_calibrator(
    z: ArrayLike, y: ArrayLike, times: ArrayLike, *, folds: int = 5
) -> CalibrationChoice:
    """Fit Platt and isotonic, keep the lower Brier score in time-blocked cross-validation.

    The calibration rows are cut into ``folds`` contiguous blocks of time; each evaluation block is
    scored by calibrators fitted only on strictly earlier instants. Ties go to Platt (two parameters
    overfit less than a step function).
    """
    zs = np.asarray(z, dtype=np.float64)
    labels = np.asarray(y, dtype=np.int64)
    time = np.asarray(times, dtype=np.int64)
    instants = np.unique(time)
    if instants.size < 2:
        raise ValueError("calibration needs at least two instants")
    folds = max(1, min(folds, instants.size - 1))
    blocks = np.array_split(instants, folds + 1)
    tested = time >= blocks[1][0]
    scores: dict[str, float] = {}
    for method in ("platt", "isotonic"):
        predictions = np.empty_like(zs)
        for block in blocks[1:]:
            past = time < block[0]
            current = (time >= block[0]) & (time <= block[-1])
            calibrator = fit_calibrator(method, zs[past], labels[past])
            predictions[current] = calibrator(zs[current])
        scores[method] = brier_score(labels[tested], predictions[tested])
    best: CalibrationMethod = "isotonic" if scores["isotonic"] < scores["platt"] else "platt"
    return CalibrationChoice(
        calibrator=fit_calibrator(best, zs, labels), cv_brier=scores, folds=folds
    )


# --- the cost-based threshold ------------------------------------------------------------


@dataclass(frozen=True)
class ThresholdChoice:
    """The rule ``probability >= threshold`` that maximises expected savings."""

    threshold: float
    expected_savings: float
    recall: float
    fpr: float
    flagged: int


def cost_threshold(
    y_true: ArrayLike,
    probabilities: ArrayLike,
    amounts: ArrayLike,
    costs: CostMatrix,
    max_fpr: float | None = None,
) -> ThresholdChoice:
    """Sweep every distinct probability as a threshold and keep the best expected savings.

    Savings are ``recovered_share * fraud amount flagged - false_alarm_cost * false alarms``
    (ADR-0004). Flagging nothing (threshold just above the top score, savings 0) is always a
    candidate. Ties in savings go to the higher threshold, which flags fewer customers.
    With ``max_fpr``, only thresholds whose false positive rate is at most that cap are
    candidates (ADR-0015); flagging nothing always qualifies.
    """
    if max_fpr is not None and not 0.0 < max_fpr < 1.0:
        msg = "max_fpr must be in (0, 1)"
        raise ValueError(msg)
    y = np.asarray(y_true, dtype=np.int64)
    p = np.asarray(probabilities, dtype=np.float64)
    a = np.asarray(amounts, dtype=np.float64)
    if not (y.shape == p.shape == a.shape) or y.ndim != 1 or y.size == 0:
        msg = "y_true, probabilities and amounts must be 1-D, non-empty and the same length"
        raise ValueError(msg)
    order = np.argsort(-p, kind="mergesort")
    ps, ys, amts = p[order], y[order], a[order]
    last = np.r_[np.flatnonzero(np.diff(ps)), ps.size - 1]  # last row of each distinct score
    caught = np.cumsum(amts * ys)[last] * costs.recovered_share
    tp = np.cumsum(ys)[last].astype(np.float64)
    fp = (last + 1 - tp).astype(np.float64)
    savings = np.r_[0.0, caught - costs.false_alarm_cost * fp]
    thresholds = np.r_[float(np.nextafter(ps[0], np.inf)), ps[last]]
    tps, fps = np.r_[0.0, tp], np.r_[0.0, fp]
    positives, negatives = float(y.sum()), float(y.size - y.sum())
    if max_fpr is not None and negatives:
        savings = np.where(fps / negatives <= max_fpr, savings, -np.inf)
    best = int(np.flatnonzero(savings == savings.max())[0])  # first = highest threshold
    return ThresholdChoice(
        threshold=float(thresholds[best]),
        expected_savings=float(savings[best]),
        recall=float(tps[best] / positives) if positives else math.nan,
        fpr=float(fps[best] / negatives) if negatives else math.nan,
        flagged=int(tps[best] + fps[best]),
    )


# --- decisions ---------------------------------------------------------------------------


class Decision(StrEnum):
    APPROVE = "approve"
    REVIEW = "review"
    BLOCK = "block"


@dataclass(frozen=True)
class DecisionBands:
    """``block`` at or above ``block_at``; ``review`` from ``review_at`` up to it."""

    review_at: float
    block_at: float

    def __post_init__(self) -> None:
        if not 0.0 <= self.review_at <= self.block_at:
            msg = "need 0 <= review_at <= block_at"
            raise ValueError(msg)

    def decide(self, probability: float) -> Decision:
        if probability >= self.block_at:
            return Decision.BLOCK
        if probability >= self.review_at:
            return Decision.REVIEW
        return Decision.APPROVE


def decision_bands(block_at: float, capacity_threshold: float) -> DecisionBands:
    """Block at the savings-optimal threshold (within the FPR cap, ADR-0015); review down to
    the analyst-capacity threshold (the one that keeps the false positive rate at 1%), when
    that is lower."""
    return DecisionBands(review_at=min(block_at, capacity_threshold), block_at=block_at)


# --- the fitted ensemble ------------------------------------------------------------------


@dataclass(frozen=True)
class EnsembleSpec:
    """Everything needed to turn base-model scores into a decision, as JSON."""

    meta: MetaModel
    calibrator: Calibrator
    bands: DecisionBands
    base_models: Mapping[str, str]  # input name -> source (registry version or checkpoints)
    costs: CostMatrix
    data_version: str

    def probability(self, columns: Mapping[str, ArrayLike]) -> FloatArray:
        return self.calibrator(self.meta.decision(columns))

    def to_json(self) -> str:
        meta = self.meta
        return json.dumps(
            {
                "meta": {
                    "inputs": list(meta.inputs),
                    "logit_inputs": list(meta.logit_inputs),
                    "mean": list(meta.mean),
                    "std": list(meta.std),
                    "coef": list(meta.coef),
                    "intercept": meta.intercept,
                },
                "calibrator": self.calibrator.to_dict(),
                "bands": {"review_at": self.bands.review_at, "block_at": self.bands.block_at},
                "base_models": dict(self.base_models),
                "costs": {
                    "false_alarm_cost": self.costs.false_alarm_cost,
                    "recovered_share": self.costs.recovered_share,
                },
                "data_version": self.data_version,
            },
            indent=2,
        )

    @classmethod
    def from_json(cls, text: str) -> EnsembleSpec:
        raw = json.loads(text)
        m = raw["meta"]
        calibration = raw["calibrator"]
        calibrator: Calibrator
        if calibration["method"] == "platt":
            calibrator = PlattCalibrator(a=float(calibration["a"]), b=float(calibration["b"]))
        else:
            calibrator = IsotonicCalibrator(
                x=tuple(float(v) for v in calibration["x"]),
                y=tuple(float(v) for v in calibration["y"]),
            )
        return cls(
            meta=MetaModel(
                inputs=tuple(m["inputs"]),
                logit_inputs=tuple(m["logit_inputs"]),
                mean=tuple(float(v) for v in m["mean"]),
                std=tuple(float(v) for v in m["std"]),
                coef=tuple(float(v) for v in m["coef"]),
                intercept=float(m["intercept"]),
            ),
            calibrator=calibrator,
            bands=DecisionBands(**{k: float(v) for k, v in raw["bands"].items()}),
            base_models={str(k): str(v) for k, v in raw["base_models"].items()},
            costs=CostMatrix(**{k: float(v) for k, v in raw["costs"].items()}),
            data_version=str(raw["data_version"]),
        )
