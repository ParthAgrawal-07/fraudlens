"""The score log the drift job reads (FL-20): Redis Stream adapter and the service side."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from datetime import UTC, datetime, timedelta
from typing import Any

import fakeredis
import pytest

from fraudlens.adapters.onnx_model import OnnxModel
from fraudlens.adapters.redis_score_log import RedisScoreLog
from fraudlens.core.ports import ScoreLog
from fraudlens.core.scoring import ScoringService
from fraudlens.core.serving import ServingBundle
from tests.serving.conftest import FixedClock, engine_for

T0 = datetime(2026, 12, 18, 9, 0, tzinfo=UTC)


def txn(transaction_id: int, minutes: float = 0) -> dict[str, Any]:
    return {
        "transaction_id": transaction_id,
        "amount": 25.0,
        "event_time": T0 + timedelta(minutes=minutes),
        "user_key": "user-1",
        "device_key": "device-1",
        "card4": "visa",
    }


def test_stream_keeps_the_newest_entries_oldest_first() -> None:
    log = RedisScoreLog(fakeredis.FakeRedis(decode_responses=True), key="test:scores", maxlen=5)
    as_port: ScoreLog = log  # type-checked against the port
    assert as_port is log
    for i in range(3):
        log.record({"transaction_id": i, "fraud_probability": i / 10})
    assert [e["transaction_id"] for e in log.recent(2)] == [1, 2]
    assert [e["transaction_id"] for e in log.recent(10)] == [0, 1, 2]
    assert log.recent(0) == []
    log.clear()
    assert log.recent(5) == []


def test_stream_is_capped() -> None:
    client = fakeredis.FakeRedis(decode_responses=True)
    log = RedisScoreLog(client, key="test:scores", maxlen=10)
    for i in range(200):
        log.record({"transaction_id": i})
    # MAXLEN ~ trims in whole nodes, so allow some slack above the cap
    assert int(client.xlen("test:scores")) < 200
    assert log.recent(1)[0]["transaction_id"] == 199


def test_maxlen_must_be_positive() -> None:
    with pytest.raises(ValueError, match="maxlen"):
        RedisScoreLog(fakeredis.FakeRedis(), maxlen=0)


def make(bundle: ServingBundle, model: OnnxModel, log: ScoreLog | None) -> ScoringService:
    engine = engine_for(bundle, fakeredis.FakeRedis(decode_responses=True))
    return ScoringService(bundle, model, engine, FixedClock(), score_log=log)


def test_each_score_lands_in_the_log_with_its_model_inputs(
    bundle: ServingBundle, onnx_model: OnnxModel
) -> None:
    log = RedisScoreLog(fakeredis.FakeRedis(decode_responses=True))
    service = make(bundle, onnx_model, log)
    first = service.score(txn(1))
    second = service.score(txn(2, minutes=5))
    assert "monitor" in second.timings_ms
    entries = log.recent(10)
    assert [e["transaction_id"] for e in entries] == [1, 2]
    entry = entries[1]
    assert entry["fraud_probability"] == pytest.approx(second.fraud_probability)
    assert entry["decision"] == second.decision.value
    assert entry["model_version"] == first.model_version
    assert entry["event_time"].startswith("2026-12-18T09:05")
    assert entry["amount"] == 25.0
    assert entry["user_txn_count_1h"] == 1.0  # the first transaction, seen before this one
    for column in bundle.categorical:
        assert column in entry


class _Broken:
    def record(self, _entry: Mapping[str, Any]) -> None:
        raise ConnectionError("redis went away")

    def recent(self, _count: int) -> Sequence[Mapping[str, Any]]:
        return []


def test_a_broken_log_never_fails_a_score(bundle: ServingBundle, onnx_model: OnnxModel) -> None:
    service = make(bundle, onnx_model, _Broken())
    result = service.score(txn(1))
    assert 0.0 <= result.fraud_probability <= 1.0
    assert service.score_log_failures == 1


def test_without_a_log_nothing_is_timed_for_it(
    bundle: ServingBundle, onnx_model: OnnxModel
) -> None:
    assert "monitor" not in make(bundle, onnx_model, None).score(txn(1)).timings_ms
