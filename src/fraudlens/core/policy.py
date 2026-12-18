"""The probability scale and action thresholds of a single exported model."""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from typing import Any

import numpy as np
from numpy.typing import ArrayLike

from fraudlens.core.ensemble import DecisionBands, logit, sigmoid
from fraudlens.core.evaluation import FloatArray


@dataclass(frozen=True)
class StudentPolicy:
    slope: float
    intercept: float
    bands: DecisionBands
    block_fpr: float
    review_rate: float
    legitimate: int

    def __post_init__(self) -> None:
        if not (
            math.isfinite(self.slope)
            and self.slope > 0
            and math.isfinite(self.intercept)
            and 0 < self.bands.review_at < self.bands.block_at <= 1
            and 0 <= self.block_fpr <= 1
            and 0 <= self.review_rate <= 1
            and self.legitimate > 0
        ):
            raise ValueError("invalid student policy")

    def apply(self, raw: ArrayLike) -> FloatArray:
        values = np.asarray(raw, dtype=np.float64)
        if not np.all((values >= 0) & (values <= 1)):
            raise ArithmeticError("invalid student probability")
        return sigmoid(self.slope * logit(values) + self.intercept)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def load(cls, data: dict[str, Any]) -> StudentPolicy:
        return cls(**{**data, "bands": DecisionBands(**data["bands"])})
