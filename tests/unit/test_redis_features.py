"""Behaviour of the Redis online feature engine (FL-17), on an in-process fakeredis."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from typing import Any

import fakeredis
import pytest

from fraudlens.adapters.redis_features import (
    OutOfOrderEventError,
    RedisOnlineFeatureEngine,
    to_micros,
)
from fraudlens.core.features import FEATURE_SPECS, FeatureConfig, OnlineFeatureEngine

T0 = datetime(2018, 1, 1, tzinfo=UTC)
CONFIG = FeatureConfig(label_delay=timedelta(hours=1), prior_strength=2.0)


def _event(txn: int, minutes: float, **extra: Any) -> dict[str, Any]:
    event: dict[str, Any] = {
        "transaction_id": txn,
        "event_time": T0 + timedelta(minutes=minutes),
        "user_key": "u1",
        "amount": 10.0 * txn,
        "device_key": "ios",
        "address_key": "a1",
        "product_key": "W",
    }
    event.update(extra)
    return event


@pytest.fixture
def client() -> fakeredis.FakeRedis:
    return fakeredis.FakeRedis(decode_responses=True)


@pytest.fixture
def engine(client: fakeredis.FakeRedis) -> RedisOnlineFeatureEngine:
    return RedisOnlineFeatureEngine(client, FEATURE_SPECS, CONFIG, prefix="t", history=3)


def _score(engine: RedisOnlineFeatureEngine, event: dict[str, Any]) -> dict[str, float | None]:
    values = engine.features(event)
    engine.observe(event)
    return values


def test_implements_the_protocol(engine: RedisOnlineFeatureEngine) -> None:
    protocol: OnlineFeatureEngine = engine
    assert [s.name for s in protocol.specs] == [s.name for s in FEATURE_SPECS]
    assert protocol.config == CONFIG


def test_first_event_and_reads_change_nothing(
    engine: RedisOnlineFeatureEngine, client: fakeredis.FakeRedis
) -> None:
    first = engine.features(_event(1, 0))
    assert first["user_txn_count_1h"] == 0.0
    assert first["user_amount_sum_7d"] == 0.0
    assert first["user_amount_zscore"] is None
    assert first["user_seconds_since_last"] is None
    assert first["device_fraud_rate"] is None  # no label known anywhere yet
    assert first["new_device"] == first["new_address"] == 1.0
    assert engine.features(_event(1, 0)) == first
    assert client.dbsize() == 0


def test_events_at_the_same_instant_never_see_each_other(engine: RedisOnlineFeatureEngine) -> None:
    _score(engine, _event(1, 0))
    a = _score(engine, _event(2, 10))
    b = _score(engine, _event(3, 10, device_key="win"))
    assert a["user_txn_count_1h"] == b["user_txn_count_1h"] == 1.0
    assert a["user_amount_sum_1h"] == b["user_amount_sum_1h"] == 10.0
    assert a["user_seconds_since_last"] == b["user_seconds_since_last"] == 600.0
    assert a["user_amount_zscore"] is None  # only one earlier value
    assert b["user_amount_zscore"] is None
    # a device first used at this instant is new for every event at this instant
    c = _score(engine, _event(4, 10, device_key="win"))
    assert c["new_device"] == 1.0
    later = engine.features(_event(5, 20, device_key="win", amount=100.0))
    assert later["user_txn_count_1h"] == 4.0
    assert later["user_amount_sum_1h"] == 10.0 + 20.0 + 30.0 + 40.0
    assert later["user_seconds_since_last"] == 600.0
    assert later["new_device"] == 0.0
    past = [10.0, 20.0, 30.0, 40.0]
    mean = sum(past) / 4
    std = (sum((x - mean) ** 2 for x in past) / 3) ** 0.5
    assert later["user_amount_zscore"] == pytest.approx((100.0 - mean) / std)


def test_windows_are_closed_left_and_trimmed(
    engine: RedisOnlineFeatureEngine, client: fakeredis.FakeRedis
) -> None:
    _score(engine, _event(1, 0))
    assert engine.features(_event(2, 60))["user_txn_count_1h"] == 1.0  # t - 1h is inside
    assert engine.features(_event(2, 60.5))["user_txn_count_1h"] == 0.0
    for i, day in enumerate(range(1, 10), start=2):
        _score(engine, _event(i, day * 24 * 60))
    # only the last 7 days are kept for the windows
    assert client.zcard("t:win:user_key:u1") == 8
    assert engine.features(_event(20, 10 * 24 * 60))["user_txn_count_7d"] == 7.0


def test_labels_count_only_after_the_delay(engine: RedisOnlineFeatureEngine) -> None:
    _score(engine, _event(1, 0))
    engine.observe_label(1, is_fraud=True)
    # known at 0 + 1h, strictly before t only
    assert engine.features(_event(2, 60))["device_fraud_rate"] is None
    after = engine.features(_event(2, 61))
    # prior 1/1; device: (1 + 2 * 1) / (1 + 2)
    assert after["device_fraud_rate"] == pytest.approx(1.0)
    _score(engine, _event(2, 61, device_key="win"))
    engine.observe_label(2, is_fraud=False)
    later = engine.features(_event(3, 200, device_key="win"))
    prior = 1 / 2
    assert later["device_fraud_rate"] == pytest.approx((0 + 2 * prior) / (1 + 2))
    assert later["product_fraud_rate"] == pytest.approx((1 + 2 * prior) / (2 + 2))
    # pending labels are folded into counts as time moves on; values do not change
    _score(engine, _event(3, 200, device_key="win"))
    assert engine.features(_event(4, 201, device_key="win"))["device_fraud_rate"] == (
        pytest.approx((0 + 2 * prior) / (1 + 2))
    )


def test_labels_are_recorded_once_and_must_be_known(engine: RedisOnlineFeatureEngine) -> None:
    _score(engine, _event(1, 0))
    engine.observe_label(1, is_fraud=True)
    engine.observe_label(1, is_fraud=False)  # ignored
    assert engine.features(_event(2, 120))["device_fraud_rate"] == pytest.approx(1.0)
    with pytest.raises(KeyError, match="no observed transaction 99"):
        engine.observe_label(99, is_fraud=True)


def test_out_of_order_event_is_rejected_without_partial_state(
    engine: RedisOnlineFeatureEngine, client: fakeredis.FakeRedis
) -> None:
    _score(engine, _event(1, 10))
    before = {key: client.type(key) for key in client.keys("*")}
    with pytest.raises(OutOfOrderEventError, match="older than the latest"):
        engine.observe(_event(2, 5, device_key="new"))
    assert {key: client.type(key) for key in client.keys("*")} == before
    assert client.zcard("t:win:user_key:u1") == 1


def test_null_entities_and_sources(engine: RedisOnlineFeatureEngine) -> None:
    values = _score(engine, _event(1, 0, user_key=None, device_key=None, product_key=None))
    assert all(v is None for k, v in values.items() if k.startswith(("user_", "new_")))
    assert values["device_fraud_rate"] is None
    assert values["product_fraud_rate"] is None
    _score(engine, _event(2, 1))
    no_amount = _score(engine, _event(3, 2, amount=None, address_key=None))
    assert no_amount["new_address"] is None
    assert no_amount["user_amount_zscore"] is None
    assert engine.features(_event(4, 3))["user_amount_sum_1h"] == 20.0  # null adds 0
    assert engine.features(_event(4, 3))["user_txn_count_1h"] == 2.0


def test_history_buffer_for_the_student(engine: RedisOnlineFeatureEngine) -> None:
    for txn, minute in [(1, 0), (2, 1), (3, 2), (4, 3), (6, 4), (5, 4)]:
        _score(engine, _event(txn, minute))
    items = engine.history(_event(9, 4))
    # strictly earlier than minute 4, last three, oldest first
    assert [i.transaction_id for i in items] == [2, 3, 4]
    assert items[0].event["amount"] == 20.0
    assert items[0].event["event_time"] == (T0 + timedelta(minutes=1)).isoformat()
    assert items[0].event_time_us == to_micros(T0 + timedelta(minutes=1))
    assert items[-1].features["user_txn_count_1h"] == 3.0
    later = engine.history(_event(9, 5))
    assert [i.transaction_id for i in later] == [4, 5, 6]  # ties ordered by id
    assert engine.history(_event(9, 5, user_key=None)) == []


def test_observe_reuses_features_it_just_computed(
    engine: RedisOnlineFeatureEngine, monkeypatch: pytest.MonkeyPatch
) -> None:
    event = _event(1, 0)
    engine.features(event)
    calls: list[object] = []
    monkeypatch.setattr(engine, "features", lambda e: calls.append(e) or {})
    engine.observe(event)
    assert calls == []
    engine.observe(_event(2, 1))
    assert len(calls) == 1


def test_configuration_is_checked(client: fakeredis.FakeRedis) -> None:
    with pytest.raises(ValueError, match="decode_responses"):
        RedisOnlineFeatureEngine(fakeredis.FakeRedis())
    with pytest.raises(ValueError, match="history"):
        RedisOnlineFeatureEngine(client, history=0)
    with pytest.raises(ValueError, match="duplicate"):
        RedisOnlineFeatureEngine(client, specs=FEATURE_SPECS + FEATURE_SPECS[:1])
    engine = RedisOnlineFeatureEngine(client)
    with pytest.raises(TypeError, match="event_time"):
        engine.features({"transaction_id": 1, "event_time": "2018-01-01"})
    with pytest.raises(TypeError, match="transaction_id"):
        engine.observe({"transaction_id": "1", "event_time": T0})


def test_flush_deletes_only_its_own_prefix(client: fakeredis.FakeRedis) -> None:
    mine = RedisOnlineFeatureEngine(client, prefix="mine")
    other = RedisOnlineFeatureEngine(client, prefix="other")
    for txn in range(1, 4):
        mine.observe(_event(txn, txn))
    other.observe(_event(1, 0))
    kept = set(client.keys("other:*"))
    assert mine.flush() > 0
    assert client.keys("mine:*") == []
    assert set(client.keys("other:*")) == kept


def test_naive_times_are_utc() -> None:
    assert to_micros(datetime(1970, 1, 1, 0, 0, 1))  # noqa: DTZ001 - naive on purpose == 1_000_000
    assert to_micros(T0) == int(T0.timestamp()) * 1_000_000


def test_scoring_snapshot_uses_no_script_preflight(engine, client, monkeypatch):
    pipe = client.pipeline(transaction=True)

    def unexpected_preflight():
        pytest.fail("the read pipeline requested an extra Redis round trip")

    monkeypatch.setattr(pipe, "load_scripts", unexpected_preflight)
    monkeypatch.setattr(client, "pipeline", lambda **_kwargs: pipe)
    snapshot, history = engine.snapshot(_event(1, 0))
    assert snapshot["user_txn_count_1h"] == 0
    assert history == []


def test_large_history_keeps_exact_window_totals(engine, client):
    now = to_micros(T0)
    client.zadd("t:win:user_key:u1", {f"{i:020d}|[1.5]": now - i - 1 for i in range(10_001)})
    values, _ = engine.snapshot(_event(11_000, 0))
    assert values["user_txn_count_1h"] == 10_001
    assert values["user_amount_sum_7d"] == 15_001.5
