"""Redis failover, circuit breaking, wipe recovery, audit trail and retention (FL-73)."""

from __future__ import annotations

import time
from collections.abc import AsyncIterator
from datetime import UTC, datetime
from typing import Any

import fakeredis
import httpx
import pytest
from fastapi import FastAPI
from redis.exceptions import ConnectionError as RedisConnectionError

from fraudlens.adapters import redis_connection
from fraudlens.adapters.redis_audit_log import RedisAuditLog
from fraudlens.adapters.redis_cases import RedisCaseStore
from fraudlens.adapters.redis_connection import connect
from fraudlens.adapters.redis_score_log import RedisScoreLog
from fraudlens.api.app import create_app
from fraudlens.core.access import AccessPolicy, KeyRing, generate_key, hash_key
from fraudlens.core.breaker import BreakerState, CircuitBreaker
from fraudlens.core.cases import CaseExistsError, UnknownCaseError, open_case
from fraudlens.core.features import FeatureStoreUnavailableError
from fraudlens.core.scoring import ScoringService
from fraudlens.core.serving import ServingBundle
from tests.serving.conftest import ServiceFactory, engine_for
from tests.serving.test_api import BODY

DAY_MS = 86_400_000


@pytest.fixture
def server() -> fakeredis.FakeServer:
    return fakeredis.FakeServer()


def _event(txn: int) -> dict[str, Any]:
    return {
        "transaction_id": txn,
        "amount": 10.0,
        "event_time": datetime(2026, 12, 16, 9, 30, txn % 60, tzinfo=UTC),
        "user_key": f"u{txn}",
    }


def test_an_open_circuit_fails_fast_and_a_ping_closes_it(
    bundle: ServingBundle, server: fakeredis.FakeServer
) -> None:
    engine = engine_for(bundle, fakeredis.FakeRedis(server=server, decode_responses=True))
    engine.breaker = CircuitBreaker(failures=2, reset_after_s=60)
    server.connected = False
    for _ in range(2):
        with pytest.raises(FeatureStoreUnavailableError, match="Redis operation failed"):
            engine.features(_event(1))
    assert engine.breaker.state is BreakerState.OPEN
    server.connected = True  # Redis is back, but the open circuit does not call it yet
    with pytest.raises(FeatureStoreUnavailableError, match="circuit is open"):
        engine.features(_event(1))
    server.connected = False
    assert not engine.ping()
    server.connected = True
    assert engine.ping()  # the readiness probe closes the circuit
    assert engine.breaker.state is BreakerState.CLOSED
    engine.features(_event(1))


def test_the_store_reports_a_wipe_once(bundle: ServingBundle) -> None:
    client = fakeredis.FakeRedis(decode_responses=True)
    engine = engine_for(bundle, client)
    assert not engine.check_reset()  # first use marks the epoch
    assert not engine.check_reset()
    client.flushall()
    assert engine.check_reset()
    assert not engine.check_reset()
    other = engine_for(bundle, client)  # a second worker adopts the epoch, sees no reset
    assert not other.check_reset()


def test_ready_reseeds_after_a_wipe(bundle: ServingBundle, make_service: ServiceFactory) -> None:
    client = fakeredis.FakeRedis(decode_responses=True)
    service = make_service()
    service.engine = engine_for(bundle, client)
    calls: list[int] = []
    service.on_store_reset = lambda: calls.append(1)
    assert service.ready()
    client.flushall()
    assert service.ready()
    assert service.ready()
    assert calls == [1]
    assert service.store_resets == 1


def test_a_failing_recovery_does_not_break_readiness(
    bundle: ServingBundle, make_service: ServiceFactory
) -> None:
    client = fakeredis.FakeRedis(decode_responses=True)
    service = make_service()
    service.engine = engine_for(bundle, client)

    def boom() -> None:
        raise RuntimeError("seed failed")

    service.on_store_reset = boom
    service.ready()
    client.flushall()
    assert service.ready()


def test_audit_log_keeps_newest_first_and_drops_entries_past_retention() -> None:
    client = fakeredis.FakeRedis(decode_responses=True)
    now = int(time.time() * 1000)
    client.xadd("audit", {"v": '{"action": "old"}'}, id=f"{now - 40 * DAY_MS}-0")
    log = RedisAuditLog(client, "audit", retention_days=30)
    log.record({"action": "label", "actor": "a"})
    log.record({"action": "access_denied", "actor": None})
    entries = log.recent(10)
    assert [e["action"] for e in entries] == ["access_denied", "label"]
    assert entries[0]["at"].endswith("+00:00")
    later = RedisAuditLog(client, "audit", retention_days=30, now_ms=lambda: now + 31 * DAY_MS)
    assert later.purge() == 2
    with pytest.raises(ValueError, match="positive"):
        RedisAuditLog(client, retention_days=0)


def test_score_log_retention_by_age() -> None:
    client = fakeredis.FakeRedis(decode_responses=True)
    now = int(time.time() * 1000)
    client.xadd("scores", {"v": '{"transaction_id": 0}'}, id=f"{now - 3 * DAY_MS}-0")
    log = RedisScoreLog(client, "scores", maxlen=100, retention_days=1)
    log.record({"transaction_id": 1})
    assert [e["transaction_id"] for e in log.recent(10)] == [1]
    by_count = RedisScoreLog(client, "other", maxlen=100)
    by_count.record({"transaction_id": 2})
    assert by_count.retention_ms == 0


def test_connect_builds_retrying_clients() -> None:
    client = connect("redis://localhost:6390/3", socket_timeout=0.2, retries=3)
    kwargs = client.get_connection_kwargs()
    assert kwargs["decode_responses"] is True
    assert kwargs["socket_timeout"] == 0.2
    assert kwargs["db"] == 3
    with pytest.raises(ValueError, match="retries"):
        connect("redis://localhost", retries=-1)


def test_connect_reads_a_sentinel_url(monkeypatch: pytest.MonkeyPatch) -> None:
    seen: dict[str, Any] = {}

    class FakeSentinel:
        def __init__(self, hosts: list[tuple[str, int]], **kwargs: Any) -> None:
            seen["hosts"] = hosts
            seen["sentinel_kwargs"] = kwargs["sentinel_kwargs"]

        def master_for(self, name: str, **kwargs: Any) -> fakeredis.FakeRedis:
            seen["master"] = name
            seen.update(kwargs)
            return fakeredis.FakeRedis(decode_responses=True)

    monkeypatch.setattr(redis_connection, "Sentinel", FakeSentinel)
    connect("redis+sentinel://:pw@s1:26379,s2:26380,s3/primary/2?sentinel_password=sp")
    assert seen["hosts"] == [("s1", 26379), ("s2", 26380), ("s3", 26379)]
    assert (seen["master"], seen["db"], seen["ssl"]) == ("primary", 2, False)
    assert seen["password"] == "pw"  # noqa: S105 - a test value
    assert seen["sentinel_kwargs"]["password"] == "sp"  # noqa: S105
    connect("rediss+sentinel://s1/primary")
    assert seen["ssl"] is True
    with pytest.raises(ValueError, match="names the master"):
        connect("redis+sentinel://s1:26379")


# ----------------------------------------------------------------- API audit trail

KEYS = {"chargebacks": generate_key(), "payments": generate_key(), "ops": generate_key()}
ROLES = {"chargebacks": "labeller", "payments": "scorer", "ops": "admin"}
SPEC = ",".join(f"{k}:{ROLES[k]}:{hash_key(v)}" for k, v in KEYS.items())


@pytest.fixture
def anyio_backend() -> str:
    return "asyncio"


async def _client(app: FastAPI) -> AsyncIterator[httpx.AsyncClient]:
    async with app.router.lifespan_context(app):
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
            yield client


def _auth(name: str) -> dict[str, str]:
    return {"authorization": f"Bearer {KEYS[name]}"}


@pytest.mark.anyio
async def test_labels_and_refusals_are_audited(make_service: ServiceFactory) -> None:
    audit = RedisAuditLog(fakeredis.FakeRedis(decode_responses=True), "audit")
    policy = AccessPolicy(required=True, keyring=KeyRing.parse(SPEC))
    async for client in _client(create_app(make_service, access=policy, audit=audit)):
        assert (await client.post("/v1/score", json=BODY, headers=_auth("payments"))).is_success
        label = {"transaction_id": 1, "is_fraud": True, "labelled_at": "2026-12-17T09:30:00Z"}
        assert (
            await client.post("/v1/labels", json=label, headers=_auth("payments"))
        ).status_code == 403
        assert (
            await client.post("/v1/labels", json=label, headers=_auth("chargebacks"))
        ).is_success
        bad = {"x-api-key": "flk_guess"}
        assert (await client.post("/v1/score", json=BODY, headers=bad)).status_code == 401
        assert (await client.get("/v1/audit", headers=_auth("chargebacks"))).status_code == 403

        trail = await client.get("/v1/audit", headers=_auth("ops"))
        assert trail.is_success
        body = trail.json()
        assert body["enabled"] is True
        actions = [(e["action"], e.get("actor"), e.get("reason")) for e in body["entries"]]
        assert actions == [
            ("access_denied", "chargebacks", "forbidden"),  # the audit read itself
            ("access_denied", None, "unauthorized"),
            ("label", "chargebacks", None),
            ("access_denied", "payments", "forbidden"),
        ]
        labels = await client.get("/v1/audit?action=label&limit=5", headers=_auth("ops"))
        (entry,) = labels.json()["entries"]
        assert entry["transaction_id"] == 1
        assert entry["is_fraud"] is True
        assert entry["recorded"] is True
        metrics = (await client.get("/metrics", headers=_auth("ops"))).text
        assert 'fraudlens_access_denied_total{reason="forbidden"} 2.0' in metrics
        assert 'fraudlens_access_denied_total{reason="unauthorized"} 1.0' in metrics


@pytest.mark.anyio
async def test_an_audit_outage_does_not_fail_the_label(make_service: ServiceFactory) -> None:
    class Broken:
        def record(self, entry: object) -> None:  # noqa: ARG002
            raise RedisConnectionError("down")

        def recent(self, count: int) -> list[dict[str, Any]]:  # noqa: ARG002
            return []

    async for client in _client(create_app(make_service, audit=Broken())):
        assert (await client.post("/v1/score", json=BODY)).is_success
        label = {"transaction_id": 1, "is_fraud": False, "labelled_at": "2026-12-17T09:30:00Z"}
        assert (await client.post("/v1/labels", json=label)).is_success
        assert "fraudlens_audit_failures_total 1.0" in (await client.get("/metrics")).text


@pytest.mark.anyio
async def test_audit_reports_disabled_without_a_log(make_service: ServiceFactory) -> None:
    async for client in _client(create_app(make_service)):
        assert (await client.get("/v1/audit")).json() == {
            "enabled": False,
            "entries": [],
            "next_cursor": None,
        }


def test_an_engine_without_reset_support_is_still_ready(make_service: ServiceFactory) -> None:
    service: ScoringService = make_service()

    class PingOnly:
        def ping(self) -> bool:
            return True

    service.engine = PingOnly()  # type: ignore[assignment]
    assert service.ready()
    assert service.store_resets == 0


@pytest.mark.anyio
async def test_analyst_routes_answer_503_when_redis_is_down(
    make_service: ServiceFactory, server: fakeredis.FakeServer
) -> None:
    """FL-82: an outage on the case, audit or search path is a retryable 503, not a 500."""
    redis = fakeredis.FakeRedis(server=server, decode_responses=True)

    def factory() -> ScoringService:
        service = make_service()
        service.score_log = RedisScoreLog(redis, "scores")
        return service

    app = create_app(factory, audit=RedisAuditLog(redis, "audit"), cases=RedisCaseStore(redis, "t"))
    async for client in _client(app):
        server.connected = False
        for path in ("/v1/cases", "/v1/cases/abc", "/v1/transactions", "/v1/trends", "/v1/audit"):
            response = await client.get(path)
            assert response.status_code == 503, path
            assert response.json()["type"] == "/problems/feature-store-unavailable"
            assert response.headers["retry-after"] == "1"
        # Scoring keeps its own store and circuit, so it is not affected.
        assert (await client.post("/v1/score", json=BODY)).is_success
        server.connected = True


def test_a_refusal_closes_a_half_open_circuit(server: fakeredis.FakeServer) -> None:
    """An unknown id is an answer from Redis: the trial call must not leave it open."""
    now = [0.0]
    breaker = CircuitBreaker(failures=1, reset_after_s=5, clock=lambda: now[0])
    client = fakeredis.FakeRedis(server=server, decode_responses=True)
    store = RedisCaseStore(client, "t", breaker=breaker)
    server.connected = False
    with pytest.raises(FeatureStoreUnavailableError):
        store.get("x")
    server.connected = True
    now[0] = 6.0
    with pytest.raises(UnknownCaseError):
        store.get("x")
    assert breaker.state is BreakerState.CLOSED
    assert list(store.list()) == []


def test_a_case_is_stored_with_its_pointer_or_not_at_all() -> None:
    client = fakeredis.FakeRedis(decode_responses=True)
    store = RedisCaseStore(client, "t")
    now = datetime(2026, 12, 25, tzinfo=UTC)
    case = store.create(open_case(5, by="alice", now=now))
    assert client.get("t:case-txn:5") == case.case_id
    with pytest.raises(CaseExistsError, match=case.case_id):
        store.create(open_case(5, by="bob", now=now))
    assert [c.opened_by for c in store.list()] == ["alice"]
