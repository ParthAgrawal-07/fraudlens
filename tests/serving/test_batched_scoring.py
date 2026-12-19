"""FL-26: scoring through the micro-batcher gives the same answers as scoring directly."""

from __future__ import annotations

import time
from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime, timedelta
from typing import Any

import fakeredis
import numpy as np
import pytest

from fraudlens.adapters.onnx_model import OnnxModel
from fraudlens.bootstrap import build_student_model
from fraudlens.config import Settings
from fraudlens.core.batching import MicroBatcher
from fraudlens.core.ports import TensorInputs
from fraudlens.core.scoring import ScoringService
from fraudlens.core.serving import ServingBundle
from tests.serving.conftest import FixedClock, engine_for

START = datetime(2026, 12, 16, 9, tzinfo=UTC)


def _transactions(n: int) -> list[dict[str, Any]]:
    """One transaction per user, so concurrent scoring never races one user's history."""
    return [
        {
            "transaction_id": i,
            "amount": 10.0 + 7 * i,
            "event_time": START + timedelta(seconds=i),
            "user_key": f"user-{i}",
            "device_key": f"device-{i % 5}",
            "card1": 1000 + i,
            "card4": "visa" if i % 2 else "mastercard",
            "p_email_domain": "gmail.com",
        }
        for i in range(1, n + 1)
    ]


class SlowModel:
    """The real model, 2 ms slower per call, so concurrent scores overlap in the model."""

    def __init__(self, model: OnnxModel) -> None:
        self.model = model

    @property
    def input_names(self) -> Sequence[str]:
        return self.model.input_names

    def predict_tensors(self, inputs: TensorInputs) -> np.ndarray[Any, Any]:
        time.sleep(0.002)
        return self.model.predict_tensors(inputs)


def _service(bundle: ServingBundle, model: Any) -> ScoringService:
    engine = engine_for(bundle, fakeredis.FakeRedis(decode_responses=True))
    return ScoringService(bundle, model, engine, FixedClock())


def test_microbatch_mode_wraps_the_served_model(bundle: ServingBundle) -> None:
    settings = Settings(bundle_dir=bundle.directory, optimizations="microbatch")  # type: ignore[arg-type]
    model = build_student_model(settings, bundle)
    assert isinstance(model, MicroBatcher)
    assert isinstance(model.model, OnnxModel)
    assert model.size_bytes == bundle.onnx_path.stat().st_size
    model.close()


@pytest.mark.parametrize("workers", [1, 16])
def test_batched_scores_equal_direct_scores(
    bundle: ServingBundle, onnx_model: OnnxModel, workers: int
) -> None:
    transactions = _transactions(64)
    direct = _service(bundle, onnx_model)
    expected = {t["transaction_id"]: direct.score(t) for t in transactions}

    batcher = MicroBatcher(SlowModel(onnx_model), max_wait_ms=5, max_batch=16)
    batched = _service(bundle, batcher)
    with ThreadPoolExecutor(workers) as pool:
        results = list(pool.map(batched.score, transactions))
    for result in results:
        want = expected[result.transaction_id]
        assert result.fraud_probability == pytest.approx(want.fraud_probability, abs=1e-6)
        assert result.decision == want.decision
    if workers > 1:
        assert batcher.stats.batches > 0  # the concurrent run really batched
    batcher.close()
