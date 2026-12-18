"""Select actions using the exported student's scores, preserving whole score ties."""

from __future__ import annotations

import math
from collections import deque
from typing import Any

import numpy as np
from numpy.typing import ArrayLike

from fraudlens.config import Settings
from fraudlens.core.ensemble import DecisionBands, fit_platt, logit, sigmoid
from fraudlens.core.evaluation import FloatArray
from fraudlens.core.policy import StudentPolicy


def fit_policy(
    raw: ArrayLike, labels: ArrayLike, amounts: ArrayLike, settings: Settings
) -> StudentPolicy:
    """Calibrate with positive slope. Optimise block and review utility jointly.

    A sliding maximum over the cumulative review utility gives the best review
    endpoint for each possible block endpoint in linear time after sorting.
    """

    y = np.asarray(labels, dtype=np.int64)
    money = np.asarray(amounts, dtype=np.float64)
    scores = np.asarray(raw, dtype=np.float64)
    legitimate = int((y == 0).sum())
    if (
        not legitimate
        or scores.shape != y.shape
        or money.shape != y.shape
        or not np.all((scores >= 0) & (scores <= 1))
    ):
        raise ValueError("policy needs aligned ONNX scores and legitimate validation rows")
    z = logit(scores)
    a, b = _calibrate(z, y)
    p = sigmoid(a * z + b)
    order = np.argsort(-p, kind="stable")
    ranked = p[order]
    ends = np.r_[0, np.flatnonzero(np.diff(ranked)) + 1, y.size]
    thresholds = np.r_[1.0, ranked[ends[1:] - 1]]
    pos = y[order]
    fp = np.r_[0, np.cumsum(1 - pos)][ends]
    caught = np.r_[0.0, np.cumsum(money[order] * pos)][ends]
    block = caught - settings.false_alarm_cost * fp
    review = caught * settings.review_recovery - settings.review_cost * ends
    capacity = math.floor(settings.review_capacity * y.size)
    queue: deque[int] = deque()
    last = 0
    best = -math.inf
    low, high = 0.0, 1.0
    for i, end in enumerate(ends):
        if fp[i] > settings.max_block_fpr * legitimate:
            break
        while last < len(ends) and ends[last] <= end + capacity:
            while queue and review[queue[-1]] < review[last]:
                queue.pop()
            queue.append(last)
            last += 1
        while queue[0] < i:
            queue.popleft()
        j = queue[0]
        utility = float(block[i] + review[j] - review[i])
        if utility > best:
            best = utility
            high = float(thresholds[i])
            # When no review is beneficial leave an open interval between score groups.
            low = float(thresholds[j]) if j > i else (high + float(thresholds[i + 1])) / 2
    blocked = p >= high
    reviewed = (p >= low) & ~blocked
    policy = StudentPolicy(
        float(a),
        float(b),
        DecisionBands(low, high),
        float(blocked[y == 0].mean()),
        float(reviewed.mean()),
        legitimate,
    )
    if policy.block_fpr > settings.max_block_fpr or policy.review_rate > settings.review_capacity:
        raise ValueError("student exceeds policy limits")
    return policy


def _calibrate(z: FloatArray, y: np.ndarray[Any, Any]) -> tuple[float, float]:
    fit = fit_platt(z, y)
    a, b = fit.a, fit.b
    # Tiny validation sets can have a negative or degenerate Platt slope.
    # Retain ranking and fit only the intercept in that case.
    if not (0.01 <= a <= 10 and math.isfinite(b) and abs(b) < 30):
        a = 1.0
        lo, hi = -30.0, 30.0
        for _ in range(60):
            mid = (lo + hi) / 2
            if sigmoid(z + mid).sum() < (y.sum() + 1) * len(y) / (len(y) + 2):
                lo = mid
            else:
                hi = mid
        b = (lo + hi) / 2
    return float(a), float(b)
