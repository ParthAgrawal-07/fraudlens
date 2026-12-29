"""Records tried again while Redis is away and set aside when refused (FL-101, ADR-0041)."""

from __future__ import annotations

import time
from collections.abc import Callable, Mapping
from datetime import datetime
from typing import Any

import fakeredis
import pytest
from fastapi.testclient import TestClient

from fraudlens.adapters.redis_audit_log import RedisAuditLog
from fraudlens.adapters.redis_dead_letters import RedisDeadLetters
from fraudlens.adapters.redis_score_log import RedisScoreLog
from fraudlens.api.app import create_app
from fraudlens.api.outbox import TRIES, Outbox, ScoreBuffer
from fraudlens.core.access import AccessPolicy, KeyRing
from fraudlens.core.features import FeatureStoreUnavailableError
from tests.serving.conftest import ServiceFactory
from tests.serving.test_api import BODY
from tests.serving.test_flag_routes import SPEC, _auth

LABEL = {"transaction_id": 1, "is_fraud": True, "labelled_at": "2026-12-17T09:30:00Z"}


def _until(true: Callable[[], bool]) -> None:
    end = time.monotonic() + 5
    while not true():
        assert time.monotonic() < end, "it did not happen in 5 seconds"
        time.sleep(0.01)


class Store:
    """Takes a record once ``failures`` calls have failed."""

    def __init__(self, failures: int = 0, error: Exception | None = None) -> None:
        self.failures = failures
        self.error = error or FeatureStoreUnavailableError("away")
        self.calls = 0
        self.kept: list[Mapping[str, Any]] = []

    def record(self, entry: Mapping[str, Any]) -> None:
        self.calls += 1
        if self.calls <= self.failures:
            raise self.error
        self.kept.append(entry)


@pytest.fixture
def dead() -> RedisDeadLetters:
    return RedisDeadLetters(fakeredis.FakeRedis(decode_responses=True), "t", maxlen=3)


def _outbox(store: Store, lost: list[int], **more: Any) -> Outbox:
    box = Outbox("score", store.record, on_lost=lambda: lost.append(1), first_wait=0.001, **more)
    box.start()
    return box


def test_a_record_waits_for_redis_to_come_back() -> None:
    """Longer than the tries after which a refused one is set aside: both stores are away."""
    store, lost = Store(failures=TRIES + 2), []
    away = Store(failures=10_000)

    class DeadAway:
        def add(self, *_: object) -> None:
            away.record({})

    box = _outbox(store, lost, dead=DeadAway())
    box.put({"transaction_id": 1})
    box.put({"transaction_id": 2})
    _until(lambda: len(store.kept) == 2)
    box.close()
    assert [e["transaction_id"] for e in store.kept] == [1, 2]
    assert away.calls == 3
    assert lost == []


def test_a_refused_record_is_set_aside_and_the_next_goes_on(dead: RedisDeadLetters) -> None:
    store, lost = Store(failures=1, error=ValueError("no such field")), []
    box = _outbox(store, lost, dead=dead)
    box.put({"transaction_id": 1})
    box.put({"transaction_id": 2})
    _until(lambda: len(store.kept) == 1)
    box.close()
    (letter,) = dead.recent(10)
    assert (letter.kind, letter.reason) == ("score", "ValueError: no such field")
    assert letter.entry == {"transaction_id": 1}
    assert lost == []


def test_what_cannot_be_kept_anywhere_is_counted() -> None:
    store, lost = Store(failures=10_000), []
    box = _outbox(store, lost, capacity=2)
    for i in range(5):
        box.put({"transaction_id": i})
    box.close()
    assert len(lost) == 5


def test_a_write_that_timed_out_but_was_done_is_not_repeated() -> None:
    log = RedisScoreLog(fakeredis.FakeRedis(decode_responses=True), "scores")

    class TimesOut:
        matching = staticmethod(log.matching)
        calls = 0

        def record(self, entry: Mapping[str, Any]) -> None:
            self.calls += 1
            log.record(entry)
            raise FeatureStoreUnavailableError("timed out")

    sink, lost = TimesOut(), []
    buffer = ScoreBuffer(sink, lambda: lost.append(1))  # type: ignore[arg-type]
    buffer.record({"transaction_id": 7})
    _until(lambda: buffer.outbox.queue.empty() and sink.calls == 1)
    time.sleep(0.3)  # the second look, a tenth of a second later
    buffer.close()
    assert sink.calls == 1
    assert [e["transaction_id"] for e in log.recent(10)] == [7]
    assert lost == []


def test_an_audit_entry_from_an_outage_arrives_with_its_own_time(
    make_service: ServiceFactory,
) -> None:
    redis = fakeredis.FakeRedis(decode_responses=True)
    audit = RedisAuditLog(redis, "audit")
    record, failures = audit.record, [FeatureStoreUnavailableError("away")]

    def flaky(entry: Mapping[str, Any]) -> None:
        if failures:
            raise failures.pop()
        record(entry)

    audit.record = flaky  # type: ignore[method-assign]
    with TestClient(create_app(make_service, audit=audit)) as client:
        assert client.post("/v1/score", json=BODY).is_success
        assert client.post("/v1/labels", json=LABEL).is_success
        _until(lambda: bool(audit.recent(1)))
        (entry,) = client.get("/v1/audit").json()["entries"]
        assert entry["action"] == "label"
        happened, stored = (datetime.fromisoformat(entry[k]) for k in ("occurred_at", "at"))
        assert happened <= stored
        metrics = client.get("/metrics").text
        assert "fraudlens_audit_failures_total 1.0" in metrics
        assert "fraudlens_audit_lost_total 0.0" in metrics


def test_an_admin_sees_dead_letters_and_sends_them_again(
    make_service: ServiceFactory, dead: RedisDeadLetters
) -> None:
    redis = fakeredis.FakeRedis(decode_responses=True)
    audit = RedisAuditLog(redis, "audit")

    def with_log() -> Any:
        service = make_service()
        service.score_log = RedisScoreLog(redis, "scores")
        return service

    dead.add("audit", "OSError: full", {"action": "label", "transaction_id": 1})
    dead.add("score", "OSError: full", {"transaction_id": 2})
    dead.add("unknown", "?", {})
    with TestClient(create_app(with_log, audit=audit, dead_letters=dead)) as client:
        body = client.get("/v1/dead-letters").json()
        assert body["enabled"] is True
        assert [d["kind"] for d in body["dead_letters"]] == ["unknown", "score", "audit"]
        assert client.post("/v1/dead-letters/replay").json() == {"stored": 2, "left": 1}
        assert [d.kind for d in dead.recent(10)] == ["unknown"]
        assert [e["action"] for e in audit.recent(10)] == ["dead_letters_replayed", "label"]
        assert [e["transaction_id"] for e in RedisScoreLog(redis, "scores").recent(9)] == [2]
    with TestClient(create_app(make_service)) as client:
        assert client.get("/v1/dead-letters").json() == {"enabled": False, "dead_letters": []}
        assert client.post("/v1/dead-letters/replay").json() == {"stored": 0, "left": 0}


def test_only_an_admin_may_see_or_send_them(
    make_service: ServiceFactory, dead: RedisDeadLetters
) -> None:
    access = AccessPolicy(required=True, keyring=KeyRing.parse(SPEC))
    with TestClient(create_app(make_service, access=access, dead_letters=dead)) as client:
        for who, status in (("ops", 200), ("alice", 403), ("pay", 403)):
            assert client.get("/v1/dead-letters", headers=_auth(who)).status_code == status
            sent = client.post("/v1/dead-letters/replay", headers=_auth(who))
            assert sent.status_code == status


def test_dead_letters_are_capped_and_take_what_json_would_not(dead: RedisDeadLetters) -> None:
    for i in range(5):
        dead.add("score", "x", {"transaction_id": i, "odd": {1, 2}})
    assert [d.entry["transaction_id"] for d in dead.recent(10)] == [4, 3, 2]
    with pytest.raises(ValueError, match="positive"):
        RedisDeadLetters(dead.client, maxlen=0)
