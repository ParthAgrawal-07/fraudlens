"""A small model trained on a behaviour fixture, so behavioural tests run in CI.

The fixture plants the two patterns the directional tests look for, on purpose: fraud
comes in bursts of transactions within an hour, and as amounts far above the card's usual
spend. The model is trained with the real feature engine and the LightGBM adapter, with
fixed parameters (no tuning) so it is fast and deterministic.
"""

from __future__ import annotations

from datetime import UTC, datetime, timedelta

import lightgbm as lgb
import numpy as np
import polars as pl
import pytest

from fraudlens.adapters.lightgbm_model import FeatureSchema, LightgbmModel
from fraudlens.core.features import compute_features
from fraudlens.core.model_inputs import add_row_features
from fraudlens.training.lgbm import base_params, make_dataset
from fraudlens.training.model_run import labels, model_inputs_for

START = datetime(2018, 1, 1, tzinfo=UTC)
SCHEMA = {
    "transaction_id": pl.Int64,
    "event_time": pl.Datetime("us", "UTC"),
    "is_fraud": pl.Int8,
    "amount": pl.Float64,
    "user_key": pl.String,
    "device_key": pl.String,
    "address_key": pl.String,
    "product_key": pl.String,
    "product_cd": pl.String,
    "card4": pl.String,
    "v258": pl.Float64,
}


def behaviour_history(n_users: int = 400, seed: int = 11) -> pl.DataFrame:
    rng = np.random.default_rng(seed)
    rows: list[dict[str, object]] = []
    next_id = 1
    for u in range(n_users):
        usual = float(rng.lognormal(3.8, 0.5))
        times = sorted(rng.uniform(0, 60 * 86_400, 30))
        for t in times:
            amount, fraud = usual * float(rng.lognormal(0, 0.3)), rng.random() < 0.005
            if rng.random() < 0.05:  # far above the card's usual spend
                amount, fraud = usual * float(rng.uniform(6, 15)), rng.random() < 0.7
            rows.append(_row(next_id, u, t, amount=amount, fraud=fraud, rng=rng))
            next_id += 1
        if rng.random() < 0.3:  # a burst within one hour
            t0 = float(rng.uniform(5 * 86_400, 60 * 86_400))
            for k in range(int(rng.integers(8, 25))):
                amount = usual * float(rng.lognormal(0, 0.3))
                rows.append(
                    _row(
                        next_id,
                        u,
                        t0 + k * 120,
                        amount=amount,
                        fraud=k >= 4 and rng.random() < 0.8,
                        rng=rng,
                    )
                )
                next_id += 1
    return pl.DataFrame(rows, schema=SCHEMA)


def _row(
    tid: int,
    user: int,
    seconds: float,
    *,
    amount: float,
    fraud: bool,
    rng: np.random.Generator,
) -> dict[str, object]:
    return {
        "transaction_id": tid,
        "event_time": START + timedelta(seconds=round(seconds)),
        "is_fraud": int(fraud),
        "amount": round(amount, 2),
        "user_key": f"u{user}",
        "device_key": f"dev{user}",
        "address_key": f"addr{user}",
        "product_key": "W|visa|debit",
        "product_cd": "W",
        "card4": "visa",
        "v258": float(rng.integers(0, 3)),
    }


def train_behaviour_model(history: pl.DataFrame, seed: int = 42) -> LightgbmModel:
    frame = add_row_features(
        history.join(compute_features(history), on="transaction_id", how="left")
    )
    inputs = model_inputs_for(frame)
    schema = FeatureSchema.from_training(frame, inputs)
    params = {
        **base_params(seed, num_threads=2),
        "num_leaves": 15,
        "learning_rate": 0.1,
        "min_child_samples": 20,
        "feature_fraction": 1.0,
        "bagging_fraction": 1.0,
    }
    booster = lgb.train(params, make_dataset(frame, schema), num_boost_round=150)
    assert sum(labels(frame)) > 50
    return LightgbmModel(booster, schema)


@pytest.fixture(scope="session")
def behaviour_data() -> pl.DataFrame:
    return behaviour_history()


@pytest.fixture(scope="session")
def behaviour_model(behaviour_data: pl.DataFrame) -> LightgbmModel:
    return train_behaviour_model(behaviour_data)
