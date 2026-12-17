"""The core scoring use case on fakeredis and the fixture student (FL-18)."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from typing import Any

import numpy as np
import pytest

from fraudlens.core.ensemble import Decision
from fraudlens.core.features import OutOfOrderEventError, UnknownTransactionError
from fraudlens.core.scoring import (
    DuplicateTransactionError,
    InvalidTransactionError,
    ScoringService,
)
from fraudlens.core.serving import ServingBundle
from tests.serving.conftest import ServiceFactory

T0 = datetime(2026, 12, 16, 9, 0, tzinfo=UTC)


def txn(transaction_id: int, minutes: float = 0, **extra: Any) -> dict[str, Any]:
    return {
        "transaction_id": transaction_id,
        "amount": 49.99,
        "event_time": T0 + timedelta(minutes=minutes),
        "user_key": "user-1",
        "device_key": "device-1",
        "card4": "visa",
        **extra,
    }


def test_scores_with_a_decision_reasons_and_timings(
    make_service: ServiceFactory, bundle: ServingBundle
) -> None:
    service = make_service()
    result = service.score(txn(1))
    assert 0.0 <= result.fraud_probability <= 1.0
    assert result.decision == bundle.bands.decide(result.fraud_probability)
    assert result.model_version == f"{bundle.model_name}:{bundle.model_version}"
    assert set(result.timings_ms) == {"features", "model", "explain", "record"}
    assert len(result.reasons) <= 3
    assert all(r.contribution > 0 for r in result.reasons)
    contributions = [r.contribution for r in result.reasons]
    assert contributions == sorted(contributions, reverse=True)
    assert all(r.text for r in result.reasons)


def test_a_transaction_is_recorded_after_it_is_scored(make_service: ServiceFactory) -> None:
    service = make_service()
    service.score(txn(1))
    assert len(service.engine.history(txn(2, minutes=1))) == 1
    with pytest.raises(DuplicateTransactionError):
        service.score(txn(1))


def test_history_changes_the_score(make_service: ServiceFactory) -> None:
    alone = make_service().score(txn(10, minutes=30, amount=900.0)).fraud_probability
    busy = make_service()
    for i in range(6):
        busy.score(txn(i + 1, minutes=i, amount=1.0, device_key=f"d{i}"))
    after = busy.score(txn(10, minutes=30, amount=900.0)).fraud_probability
    assert after != pytest.approx(alone, abs=1e-7)


def test_event_time_defaults_to_the_clock(make_service: ServiceFactory) -> None:
    service = make_service()
    event = txn(1)
    del event["event_time"]
    result = service.score(event)
    assert result.event_time == service.clock.now()


def test_naive_times_are_read_as_utc(make_service: ServiceFactory) -> None:
    result = make_service().score(txn(1, event_time=datetime(2026, 12, 16, 9, 0)))  # noqa: DTZ001
    assert result.event_time == T0


@pytest.mark.parametrize(
    ("change", "message"),
    [
        ({"transaction_id": None}, "transaction_id is required"),
        ({"amount": None}, "amount is required"),
        ({"transaction_id": -1}, "non-negative integer"),
        ({"transaction_id": True}, "non-negative integer"),
        ({"amount": -5.0}, "must not be negative"),
        ({"amount": float("inf")}, "finite"),
        ({"card1": "abc"}, "card1 must be a number"),
        ({"card4": 7}, "card4 must be a string"),
        ({"event_time": "yesterday"}, "must be a datetime"),
    ],
)
def test_rejects_invalid_transactions(
    make_service: ServiceFactory, change: dict[str, Any], message: str
) -> None:
    service = make_service()
    with pytest.raises(InvalidTransactionError, match=message):
        service.score({**txn(1), **change})
    assert not service.engine.is_observed(1)


def test_an_older_transaction_than_the_users_last_is_refused(
    make_service: ServiceFactory,
) -> None:
    service = make_service()
    service.score(txn(1, minutes=10))
    with pytest.raises(OutOfOrderEventError):
        service.score(txn(2, minutes=5))


def test_labels(make_service: ServiceFactory) -> None:
    service = make_service()
    service.score(txn(1))
    assert service.label(1, True) is True
    assert service.label(1, True) is False
    with pytest.raises(UnknownTransactionError):
        service.label(999, False)


def test_a_label_counts_only_after_the_label_delay(make_service: ServiceFactory) -> None:
    """The rule training used: a label is visible ``label_delay`` after its transaction."""
    service = make_service()
    service.score(txn(1))
    service.label(1, True)
    soon = service.engine.features(txn(2, minutes=60))
    later = service.engine.features(txn(3, minutes=60 * 24 * 8))
    assert soon != later


def test_refuses_a_model_without_the_student_inputs(
    make_service: ServiceFactory, bundle: ServingBundle
) -> None:
    class NotAStudent:
        input_names = ("x",)

        def predict_tensors(self, _inputs: Any) -> np.ndarray:
            return np.zeros(1)

    engine = make_service().engine
    with pytest.raises(ValueError, match="student inputs"):
        ScoringService(bundle, NotAStudent(), engine, make_service().clock)


def test_refuses_online_features_with_another_config(
    make_service: ServiceFactory, bundle: ServingBundle
) -> None:
    import fakeredis  # noqa: PLC0415

    from fraudlens.adapters.redis_features import RedisOnlineFeatureEngine  # noqa: PLC0415
    from fraudlens.core.features import FeatureConfig  # noqa: PLC0415

    service = make_service()
    other = RedisOnlineFeatureEngine(
        fakeredis.FakeRedis(decode_responses=True),
        config=FeatureConfig(label_delay=timedelta(days=1)),
    )
    with pytest.raises(ValueError, match="trained with"):
        ScoringService(bundle, service.model, other, service.clock)


def test_decision_bands(bundle: ServingBundle) -> None:
    assert bundle.bands.decide(0.0) == Decision.APPROVE
    assert bundle.bands.decide(1.0) == Decision.BLOCK
