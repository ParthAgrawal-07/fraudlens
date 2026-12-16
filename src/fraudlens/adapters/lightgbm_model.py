"""Model adapter for a trained LightGBM booster (FL-8).

LightGBM reads pandas ``category`` columns natively. The category levels are fixed by the
training data and stored in a :class:`FeatureSchema` next to the booster, so a value never
seen in training scores as missing instead of shifting the codes of the others.
"""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field

import lightgbm as lgb
import numpy as np
import pandas as pd
import polars as pl

from fraudlens.core.model_inputs import ModelInputs
from fraudlens.core.ports import FeatureColumns
from fraudlens.core.ports.models import FloatArray


@dataclass(frozen=True)
class FeatureSchema:
    """Input columns and the category levels seen in training."""

    inputs: ModelInputs
    categories: Mapping[str, tuple[str, ...]] = field(default_factory=dict)

    @classmethod
    def from_training(cls, frame: pl.DataFrame, inputs: ModelInputs) -> FeatureSchema:
        levels = {
            c: tuple(sorted(frame[c].cast(pl.String).drop_nulls().unique().to_list()))
            for c in inputs.categorical
        }
        return cls(inputs=inputs, categories=levels)

    def to_json(self) -> str:
        return json.dumps(
            {
                "numeric": list(self.inputs.numeric),
                "categorical": list(self.inputs.categorical),
                "categories": {c: list(v) for c, v in self.categories.items()},
            },
            indent=2,
        )

    @classmethod
    def from_json(cls, text: str) -> FeatureSchema:
        raw = json.loads(text)
        inputs = ModelInputs(numeric=tuple(raw["numeric"]), categorical=tuple(raw["categorical"]))
        return cls(inputs=inputs, categories={c: tuple(v) for c, v in raw["categories"].items()})

    def encode(self, frame: pl.DataFrame) -> pd.DataFrame:
        """Model columns as pandas: float64 numerics, categoricals with the fixed levels."""
        missing = self.inputs.missing_from(frame.columns)
        if missing:
            msg = f"frame is missing model input columns: {missing}"
            raise KeyError(msg)
        numeric = frame.select([pl.col(c).cast(pl.Float64) for c in self.inputs.numeric])
        out = numeric.to_pandas()
        for c in self.inputs.categorical:
            levels = list(self.categories.get(c, ()))
            known = frame[c].cast(pl.String)
            values = known.zip_with(
                known.is_in(levels), pl.Series(c, [None] * frame.height, pl.String)
            )
            out[c] = pd.Categorical(values.to_list(), categories=levels)
        return out[list(self.inputs.columns)]


class LightgbmModel:
    """Implements :class:`fraudlens.core.ports.Model` (and per-row contributions for FL-9)."""

    def __init__(self, booster: lgb.Booster, schema: FeatureSchema) -> None:
        self._booster = booster
        self._schema = schema

    @property
    def booster(self) -> lgb.Booster:
        return self._booster

    @property
    def schema(self) -> FeatureSchema:
        return self._schema

    @property
    def feature_names(self) -> Sequence[str]:
        return self._schema.inputs.columns

    def predict_frame(self, frame: pl.DataFrame) -> FloatArray:
        scores = self._booster.predict(self._schema.encode(frame))
        return np.asarray(scores, dtype=np.float64)

    def predict_proba(self, features: FeatureColumns) -> FloatArray:
        return self.predict_frame(columns_to_frame(features, self._schema.inputs))

    def contributions(self, features: FeatureColumns) -> FloatArray:
        """TreeSHAP contributions in log-odds, one column per feature plus the bias last.

        Implements :class:`fraudlens.core.explain.Explainable`."""
        return self.contributions_frame(columns_to_frame(features, self._schema.inputs))

    def contributions_frame(self, frame: pl.DataFrame) -> FloatArray:
        values = self._booster.predict(self._schema.encode(frame), pred_contrib=True)
        return np.asarray(values, dtype=np.float64)


def columns_to_frame(features: FeatureColumns, inputs: ModelInputs) -> pl.DataFrame:
    missing = inputs.missing_from(features)
    if missing:
        msg = f"features are missing model input columns: {missing}"
        raise KeyError(msg)
    return pl.DataFrame(
        {
            **{c: pl.Series(c, features[c], dtype=pl.Float64) for c in inputs.numeric},
            **{c: pl.Series(c, features[c], dtype=pl.String) for c in inputs.categorical},
        }
    )
