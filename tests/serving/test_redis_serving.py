"""What serving adds to the Redis feature engine (FL-18)."""

from __future__ import annotations

from datetime import UTC, datetime

import fakeredis
import pytest

from fraudlens.adapters.redis_features import RedisOnlineFeatureEngine
from fraudlens.core.features import FeatureStoreUnavailableError, UnknownTransactionError

EVENT = {
    "transaction_id": 7,
    "event_time": datetime(2026, 12, 16, 9, 0, tzinfo=UTC),
    "amount": 10.0,
    "user_key": "u",
}


def test_is_observed_ping_and_label_outcomes() -> None:
    engine = RedisOnlineFeatureEngine(fakeredis.FakeRedis(decode_responses=True))
    assert engine.ping()
    assert not engine.is_observed(7)
    engine.observe(EVENT)
    assert engine.is_observed(7)
    assert engine.observe_label(7, True) is True
    assert engine.observe_label(7, False) is False
    with pytest.raises(UnknownTransactionError):
        engine.observe_label(8, True)
    with pytest.raises(KeyError):  # still a KeyError for FL-17 callers
        engine.observe_label(8, True)


def test_an_unreachable_redis_is_a_feature_store_error_not_a_hang() -> None:
    engine = RedisOnlineFeatureEngine.from_url("redis://127.0.0.1:1/0", socket_timeout=0.2)
    assert not engine.ping()
    with pytest.raises(FeatureStoreUnavailableError):
        engine.features(EVENT)
    with pytest.raises(FeatureStoreUnavailableError):
        engine.is_observed(7)
    with pytest.raises(FeatureStoreUnavailableError):
        engine.observe_label(7, True)
