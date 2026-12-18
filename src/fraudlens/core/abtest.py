"""Shadow scoring, A/B routing and the A/B analysis (FL-21, ADR-0017).

* :func:`assign_arm` routes a card (``user_key``) to ``control`` or ``treatment`` with a
  salted SHA-256 hash, so a card stays in one arm for the whole test and the split needs
  no state.
* :func:`recall_at_review_rate` compares models at the same workload: each arm flags its
  own top ``rate`` share of transactions by score, so a model cannot win by flagging more.
* :func:`compare_recall` is a two-proportion z-test on the share of frauds caught in each
  arm, with a 95% confidence interval on the difference and the minimum detectable effect
  at the sample size reached (two-sided alpha 0.05, power 0.8).
* :func:`decide` is the ADR-0017 decision rule.

Pure Python and NumPy, so the API can import the router and the job can import the rest.
"""

from __future__ import annotations

import hashlib
import math
from collections.abc import Sequence
from dataclasses import dataclass
from statistics import NormalDist
from typing import Final, Literal

import numpy as np
import numpy.typing as npt

Arm = Literal["control", "treatment"]
CONTROL: Final[Arm] = "control"
TREATMENT: Final[Arm] = "treatment"
_NORMAL = NormalDist()


def assign_arm(key: str | None, treatment_share: float, salt: str = "fraudlens-ab") -> Arm:
    """``treatment`` for a stable ``treatment_share`` of keys; a missing key is control."""
    if not 0.0 <= treatment_share <= 1.0:
        msg = f"treatment_share must be in [0, 1], got {treatment_share}"
        raise ValueError(msg)
    if key is None or treatment_share == 0.0:
        return CONTROL
    digest = hashlib.sha256(f"{salt}:{key}".encode()).digest()
    bucket = int.from_bytes(digest[:8], "big") / 2**64
    return TREATMENT if bucket < treatment_share else CONTROL


@dataclass(frozen=True)
class ArmRecall:
    arm: str
    transactions: int
    frauds: int
    caught: int
    threshold: float

    @property
    def recall(self) -> float:
        return self.caught / self.frauds if self.frauds else math.nan


def review_indices(scores: npt.ArrayLike, rate: float) -> npt.NDArray[np.int64]:
    """Allocate the exact same review slots to overall and slice metrics."""
    s = np.asarray(scores, dtype=np.float64)
    if not 0 < rate <= 1 or not np.isfinite(s).all():
        raise ValueError("invalid review rate or scores")
    return np.asarray(np.argsort(-s, kind="stable")[: math.ceil(rate * s.size)], dtype=np.int64)


def recall_at_review_rate(
    arm: str, scores: npt.ArrayLike, labels: npt.ArrayLike, rate: float
) -> ArmRecall:
    """Flag the top ``rate`` share of ``scores`` (at least one transaction); count frauds."""
    if not 0.0 < rate <= 1.0:
        msg = f"review rate must be in (0, 1], got {rate}"
        raise ValueError(msg)
    s = np.asarray(scores, dtype=np.float64)
    y = np.asarray(labels, dtype=bool)
    if s.shape != y.shape:
        msg = "scores and labels differ in length"
        raise ValueError(msg)
    if s.size == 0:
        return ArmRecall(arm, 0, 0, 0, math.nan)
    order = review_indices(s, rate)
    flagged = np.zeros(s.size, dtype=bool)
    flagged[order] = True
    return ArmRecall(
        arm=arm,
        transactions=int(s.size),
        frauds=int(y.sum()),
        caught=int((flagged & y).sum()),
        threshold=float(s[order[-1]]),
    )


@dataclass(frozen=True)
class Comparison:
    control: ArmRecall
    treatment: ArmRecall
    difference: float  # treatment recall - control recall
    ci_low: float
    ci_high: float
    z: float
    p_value: float
    mde: float  # smallest difference this sample detects with power 0.8

    @property
    def significant(self) -> bool:
        return self.p_value < 0.05


def compare_recall(
    control: ArmRecall, treatment: ArmRecall, *, alpha: float = 0.05, power: float = 0.8
) -> Comparison:
    """Two-proportion z-test on recall (pooled for the test, unpooled for the interval)."""
    n1, n2 = control.frauds, treatment.frauds
    if n1 == 0 or n2 == 0:
        msg = "each arm needs at least one labelled fraud"
        raise ValueError(msg)
    p1, p2 = control.caught / n1, treatment.caught / n2
    pooled = (control.caught + treatment.caught) / (n1 + n2)
    se_pooled = math.sqrt(pooled * (1 - pooled) * (1 / n1 + 1 / n2))
    diff = p2 - p1
    if se_pooled == 0:
        z, p_value = 0.0, 1.0
    else:
        z = diff / se_pooled
        p_value = 2 * (1 - _NORMAL.cdf(abs(z)))
    z_alpha = _NORMAL.inv_cdf(1 - alpha / 2)
    se = math.sqrt(p1 * (1 - p1) / n1 + p2 * (1 - p2) / n2)
    base = min(max(p1, 1 / (2 * n1)), 1 - 1 / (2 * n1))  # keep the variance off zero
    mde = (z_alpha + _NORMAL.inv_cdf(power)) * math.sqrt(base * (1 - base) * (1 / n1 + 1 / n2))
    lower, upper = diff - z_alpha * se, diff + z_alpha * se
    if min(n1, n2) < 30 or se == 0:
        # Conservative difference interval from two Wilson score intervals.
        def interval(p: float, n: int) -> tuple[float, float]:
            scale = 1 + z_alpha**2 / n
            centre = (p + z_alpha**2 / (2 * n)) / scale
            half = z_alpha * math.sqrt(p * (1 - p) / n + z_alpha**2 / (4 * n * n)) / scale
            return centre - half, centre + half

        left, right = interval(p1, n1), interval(p2, n2)
        lower, upper = right[0] - left[1], right[1] - left[0]
    if min(n1, n2) < 30:
        p_value = _fisher(n1, n2, control.caught, treatment.caught)
    return Comparison(
        control=control,
        treatment=treatment,
        difference=diff,
        ci_low=lower,
        ci_high=upper,
        z=z,
        p_value=p_value,
        mde=mde,
    )


def _fisher(n: int, m: int, x: int, y: int) -> float:
    """Two-sided Fisher exact test, enumerating at most 30 possible tables."""
    if n > m:
        return _fisher(m, n, y, x)
    total = x + y

    def weight(k: int) -> int:
        return math.comb(total, k) * math.comb(n + m - total, n - k)

    observed = weight(x)
    return sum(w for k in range(n + 1) if (w := weight(k)) <= observed) / math.comb(n + m, n)


def frauds_needed(
    p_control: float, difference: float, *, alpha: float = 0.05, power: float = 0.8
) -> int:
    """Frauds per arm to detect ``difference`` from ``p_control`` (equal arms)."""
    if difference == 0:
        return 0
    p_control = min(max(p_control, 1e-6), 1 - 1e-6)
    z = _NORMAL.inv_cdf(1 - alpha / 2) + _NORMAL.inv_cdf(power)
    return math.ceil(2 * p_control * (1 - p_control) * (z / difference) ** 2)


Verdict = Literal["promote", "keep champion", "inconclusive"]


def decide(comparison: Comparison, *, margin: float = 0.0) -> Verdict:
    """ADR-0017: promote only when the treatment is significantly better by more than
    ``margin``; keep the champion when it is significantly better; otherwise keep
    collecting (the champion keeps serving meanwhile)."""
    if min(comparison.control.frauds, comparison.treatment.frauds) < 30:
        return "inconclusive"
    if comparison.ci_low > margin and comparison.significant:
        return "promote"
    if comparison.ci_high < 0 and comparison.significant:
        return "keep champion"
    return "inconclusive"


def split_by_arm(arms: Sequence[str]) -> dict[str, npt.NDArray[np.bool_]]:
    values = np.asarray(arms, dtype=object)
    return {arm: values == arm for arm in (CONTROL, TREATMENT)}
