"""One evaluation harness so every model is judged the same way (FL-5).

Pure NumPy. Metric choice and the cost matrix are explained in ADR-0004:

* ``pr_auc``: average precision, the headline metric for a rare positive class.
* ``roc_auc``: reported for reference only; it looks good on imbalanced data.
* ``recall_at_fpr``: share of fraud caught when at most ``max_fpr`` of legitimate
  transactions are flagged (default 1%), the operating point an analyst team can staff.
* ``precision`` at that same threshold.
* ``expected_savings``: fraud amount caught minus the cost of false alarms at that threshold.
* ``brier`` and a reliability curve (``calibration``), because scores are used as risks.

Ties in scores are never split: a threshold either flags every row with a given score or
none of them, as a real decision rule would.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field

import numpy as np
from numpy.typing import ArrayLike, NDArray

FloatArray = NDArray[np.float64]


@dataclass(frozen=True)
class CostMatrix:
    """Money at stake per decision, in the same currency as ``amounts``.

    ``false_alarm_cost`` is the cost of flagging a legitimate transaction (review time,
    customer friction). ``recovered_share`` is the share of a caught fraud's amount that is
    actually saved (1.0 = the whole amount).
    """

    false_alarm_cost: float = 5.0
    recovered_share: float = 1.0

    def __post_init__(self) -> None:
        if not math.isfinite(self.false_alarm_cost) or self.false_alarm_cost < 0:
            msg = "false_alarm_cost must be finite and non-negative"
            raise ValueError(msg)
        if not 0 <= self.recovered_share <= 1:
            msg = "recovered_share must be between 0 and 1"
            raise ValueError(msg)


@dataclass(frozen=True)
class CalibrationBin:
    lower: float
    upper: float
    count: int
    mean_score: float
    fraud_rate: float


@dataclass(frozen=True)
class OperatingPoint:
    """The decision rule ``score >= threshold`` and what it does."""

    threshold: float
    recall: float
    precision: float
    fpr: float
    flagged: int


@dataclass(frozen=True)
class EvalResult:
    n: int
    positives: int
    pr_auc: float
    roc_auc: float
    max_fpr: float
    recall_at_fpr: float
    precision_at_fpr: float
    threshold: float
    fpr_at_threshold: float
    expected_savings: float
    fraud_amount: float
    savings_share: float
    brier: float
    calibration: tuple[CalibrationBin, ...] = field(repr=False)

    def metrics(self, prefix: str = "") -> dict[str, float]:
        """Numeric metrics for a tracker; NaN values (undefined metrics) are left out."""
        values = {
            "pr_auc": self.pr_auc,
            "roc_auc": self.roc_auc,
            "recall_at_fpr": self.recall_at_fpr,
            "precision_at_fpr": self.precision_at_fpr,
            "threshold": self.threshold,
            "fpr_at_threshold": self.fpr_at_threshold,
            "expected_savings": self.expected_savings,
            "savings_share": self.savings_share,
            "brier": self.brier,
            "n": float(self.n),
            "positives": float(self.positives),
        }
        return {f"{prefix}{k}": v for k, v in values.items() if not math.isnan(v)}


def labelled_scores(y_true: ArrayLike, scores: ArrayLike) -> tuple[NDArray[np.int8], FloatArray]:
    """Aligned binary labels and finite scores, including uncalibrated logits."""
    y = np.asarray(y_true)
    s = np.asarray(scores, dtype=np.float64)
    if y.ndim != 1 or s.shape != y.shape:
        msg = f"y_true and scores must be 1-D and the same length, got {y.shape} and {s.shape}"
        raise ValueError(msg)
    if y.size == 0:
        msg = "cannot evaluate zero rows"
        raise ValueError(msg)
    if not np.isin(y, (0, 1)).all():
        msg = "y_true must contain only 0 and 1"
        raise ValueError(msg)
    if not np.isfinite(s).all():
        msg = "scores must be finite (no NaN or inf)"
        raise ValueError(msg)
    return y.astype(np.int8), s


def _arrays(
    y_true: ArrayLike, scores: ArrayLike, amounts: ArrayLike
) -> tuple[NDArray[np.int8], FloatArray, FloatArray]:
    y, s = labelled_scores(y_true, scores)
    a = np.asarray(amounts, dtype=np.float64)
    if a.shape != y.shape:
        raise ValueError("amounts and y_true must be 1-D and the same length")
    if not np.isfinite(a).all() or (a < 0).any():
        msg = "amounts must be finite and not negative"
        raise ValueError(msg)
    return y, s, a


def probability_inputs(
    labels: ArrayLike, scores: ArrayLike, amounts: ArrayLike
) -> tuple[NDArray[np.int8], FloatArray, FloatArray]:
    """Validate policy and evaluation inputs before any integer conversion."""
    y, s, a = _arrays(labels, scores, amounts)
    _require_probabilities(s)
    return y, s, a


def _curve(y: NDArray[np.int8], s: FloatArray) -> tuple[FloatArray, FloatArray, FloatArray]:
    """Cumulative true and false positives at each distinct score, highest first."""
    order = np.argsort(-s, kind="mergesort")
    s_sorted, y_sorted = s[order], y[order]
    last_of_group = np.r_[np.flatnonzero(np.diff(s_sorted)), s_sorted.size - 1]
    tp = np.cumsum(y_sorted)[last_of_group].astype(np.float64)
    fp = (last_of_group + 1 - tp).astype(np.float64)
    return s_sorted[last_of_group], tp, fp


def average_precision(y_true: ArrayLike, scores: ArrayLike) -> float:
    """Area under the precision-recall curve as a step sum (same definition as sklearn)."""
    y, s = labelled_scores(y_true, scores)
    _, tp, fp = _curve(y, s)
    return _average_precision(tp, fp)


def _average_precision(tp: FloatArray, fp: FloatArray) -> float:
    positives = tp[-1]
    if positives == 0:
        return math.nan
    precision = tp / (tp + fp)
    recall = tp / positives
    return float(np.sum(np.diff(np.r_[0.0, recall]) * precision))


def roc_auc(y_true: ArrayLike, scores: ArrayLike) -> float:
    """Probability a random fraud scores above a random legitimate row (ties count half)."""
    y, s = labelled_scores(y_true, scores)
    _, tp, fp = _curve(y, s)
    return _roc_auc(tp, fp)


def _roc_auc(tp: FloatArray, fp: FloatArray) -> float:
    positives, negatives = tp[-1], fp[-1]
    if positives == 0 or negatives == 0:
        return math.nan
    tpr = np.r_[0.0, tp / positives]
    fpr = np.r_[0.0, fp / negatives]
    return float(np.trapezoid(tpr, fpr))


def operating_point(y_true: ArrayLike, scores: ArrayLike, max_fpr: float = 0.01) -> OperatingPoint:
    """The lowest threshold whose false positive rate is at most ``max_fpr``.

    If even the highest score would exceed ``max_fpr``, nothing is flagged: the threshold is
    just above the maximum score and recall is 0.
    """
    y, s = labelled_scores(y_true, scores)
    return _operating_point(*_curve(y, s), max_fpr)


def _operating_point(
    thresholds: FloatArray, tp: FloatArray, fp: FloatArray, max_fpr: float
) -> OperatingPoint:
    if not 0 <= max_fpr <= 1:
        msg = "max_fpr must be between 0 and 1"
        raise ValueError(msg)
    positives, negatives = tp[-1], fp[-1]
    fpr = fp / negatives if negatives else np.zeros_like(fp)
    allowed = np.flatnonzero(fpr <= max_fpr)
    if allowed.size == 0:
        return OperatingPoint(
            threshold=float(np.nextafter(thresholds[0], np.inf)),
            recall=0.0 if positives else math.nan,
            precision=math.nan,
            fpr=0.0 if negatives else math.nan,
            flagged=0,
        )
    i = int(allowed[-1])
    flagged = int(tp[i] + fp[i])
    return OperatingPoint(
        threshold=float(thresholds[i]),
        recall=float(tp[i] / positives) if positives else math.nan,
        precision=float(tp[i] / flagged),
        fpr=float(fpr[i]) if negatives else math.nan,
        flagged=flagged,
    )


def expected_savings(
    y_true: ArrayLike,
    scores: ArrayLike,
    amounts: ArrayLike,
    threshold: float,
    costs: CostMatrix | None = None,
) -> float:
    """Fraud amount caught (times ``recovered_share``) minus false alarms times their cost."""
    costs = costs or CostMatrix()
    y, s, a = _arrays(y_true, scores, amounts)
    return _savings(y, s, a, threshold, costs)


def _savings(
    y: NDArray[np.int8], s: FloatArray, a: FloatArray, threshold: float, costs: CostMatrix
) -> float:
    flagged = s >= threshold
    caught = float(a[flagged & (y == 1)].sum()) * costs.recovered_share
    false_alarms = int((flagged & (y == 0)).sum())
    return caught - false_alarms * costs.false_alarm_cost


def brier_score(y_true: ArrayLike, scores: ArrayLike) -> float:
    y, s = labelled_scores(y_true, scores)
    _require_probabilities(s)
    return float(np.mean((s - y) ** 2))


def calibration_bins(
    y_true: ArrayLike, scores: ArrayLike, n_bins: int = 10
) -> tuple[CalibrationBin, ...]:
    """Reliability curve on equal-width bins over [0, 1]; empty bins are left out."""
    y, s = labelled_scores(y_true, scores)
    _require_probabilities(s)
    return _bins(y, s, n_bins)


def _bins(y: NDArray[np.int8], s: FloatArray, n_bins: int) -> tuple[CalibrationBin, ...]:
    if n_bins < 1:
        msg = "n_bins must be at least 1"
        raise ValueError(msg)
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    index = np.clip(np.searchsorted(edges, s, side="right") - 1, 0, n_bins - 1)
    bins: list[CalibrationBin] = []
    for b in range(n_bins):
        mask = index == b
        count = int(mask.sum())
        if count:
            bins.append(
                CalibrationBin(
                    lower=float(edges[b]),
                    upper=float(edges[b + 1]),
                    count=count,
                    mean_score=float(s[mask].mean()),
                    fraud_rate=float(y[mask].mean()),
                )
            )
    return tuple(bins)


def expected_calibration_error(y_true: ArrayLike, scores: ArrayLike, n_bins: int = 10) -> float:
    """FL-74: the count-weighted mean gap between score and fraud rate over the reliability
    bins (equal-width over [0, 1]). 0 is perfectly calibrated."""
    y, s = labelled_scores(y_true, scores)
    _require_probabilities(s)
    bins = _bins(y, s, n_bins)
    total = sum(b.count for b in bins)
    return float(sum(b.count * abs(b.mean_score - b.fraud_rate) for b in bins) / total)


@dataclass(frozen=True)
class Interval:
    """A point estimate with a percentile bootstrap interval."""

    value: float
    low: float
    high: float
    resamples: int


def bootstrap_interval(
    y_true: ArrayLike,
    scores: ArrayLike,
    metric: Callable[[NDArray[np.int8], FloatArray], float],
    *,
    resamples: int = 1000,
    level: float = 0.95,
    seed: int = 42,
) -> Interval:
    """FL-74: ``metric`` with a stratified percentile bootstrap interval.

    Frauds and legitimate rows are resampled separately, so every resample keeps the
    observed fraud count (a resample with no fraud has no PR-AUC). With few frauds the
    interval is wide; that width is the point of reporting it.
    """
    y, s = labelled_scores(y_true, scores)
    if not 0 < level < 1 or resamples < 1:
        raise ValueError("level must be in (0, 1) and resamples at least 1")
    positives, negatives = np.flatnonzero(y == 1), np.flatnonzero(y == 0)
    if not len(positives) or not len(negatives):
        raise ValueError("bootstrap needs both frauds and legitimate rows")
    rng = np.random.default_rng(seed)
    values = np.empty(resamples)
    for i in range(resamples):
        rows = np.concatenate(
            [
                rng.choice(positives, len(positives), replace=True),
                rng.choice(negatives, len(negatives), replace=True),
            ]
        )
        values[i] = metric(y[rows], s[rows])
    tail = (1 - level) / 2
    low, high = np.quantile(values, [tail, 1 - tail])
    return Interval(float(metric(y, s)), float(low), float(high), resamples)


def _require_probabilities(s: FloatArray) -> None:
    if (s < 0).any() or (s > 1).any():
        msg = "Expected scores in [0, 1] (calibrated probabilities)"
        raise ValueError(msg)


def evaluate(
    y_true: ArrayLike,
    scores: ArrayLike,
    amounts: ArrayLike,
    costs: CostMatrix | None = None,
    *,
    max_fpr: float = 0.01,
    n_bins: int = 10,
) -> EvalResult:
    """Every FraudLens metric for one model on one labelled set."""
    costs = costs or CostMatrix()
    y, s, a = probability_inputs(y_true, scores, amounts)
    thresholds, tp, fp = _curve(y, s)
    point = _operating_point(thresholds, tp, fp, max_fpr)
    fraud_amount = float(a[y == 1].sum())
    savings = _savings(y, s, a, point.threshold, costs)
    return EvalResult(
        n=int(y.size),
        positives=int(y.sum()),
        pr_auc=_average_precision(tp, fp),
        roc_auc=_roc_auc(tp, fp),
        max_fpr=max_fpr,
        recall_at_fpr=point.recall,
        precision_at_fpr=point.precision,
        threshold=point.threshold,
        fpr_at_threshold=point.fpr,
        expected_savings=savings,
        fraud_amount=fraud_amount,
        savings_share=savings / fraud_amount if fraud_amount > 0 else math.nan,
        brier=float(np.mean((s - y) ** 2)),
        calibration=_bins(y, s, n_bins),
    )


def markdown_header() -> Sequence[str]:
    return (
        "| Model | Data version | PR-AUC | ROC-AUC | Recall @1% FPR | Precision there "
        "| Savings | Savings share | Brier | Run |",
        "|---|---|---|---|---|---|---|---|---|---|",
    )


def markdown_row(model: str, result: EvalResult, *, data_version: str, run_id: str = "") -> str:
    """One row of ``reports/model_comparison.md``."""

    def f(value: float, spec: str) -> str:
        return "n/a" if math.isnan(value) else format(value, spec)

    return (
        f"| {model} | `{data_version[:12]}` | {f(result.pr_auc, '.4f')} "
        f"| {f(result.roc_auc, '.4f')} | {f(result.recall_at_fpr, '.2%')} "
        f"| {f(result.precision_at_fpr, '.2%')} | {f(result.expected_savings, ',.0f')} "
        f"| {f(result.savings_share, '.1%')} | {f(result.brier, '.4f')} | {run_id[:8]} |"
    )
