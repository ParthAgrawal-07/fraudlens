"""Idempotency keys on the writing routes (FL-83, ADR-0029)."""

from __future__ import annotations

from collections.abc import AsyncIterator

import fakeredis
import httpx
import pytest

from fraudlens.adapters.redis_cases import RedisCaseStore
from fraudlens.adapters.redis_idempotency import RedisIdempotencyStore
from fraudlens.api.app import create_app
from fraudlens.bootstrap import build_idempotency_store
from fraudlens.config import Settings
from fraudlens.core.access import AccessPolicy, KeyRing, generate_key, hash_key
from fraudlens.core.features import FeatureStoreUnavailableError
from fraudlens.core.idempotency import (
    IdempotencyInProgressError,
    IdempotencyKeyReusedError,
    Reservation,
    StoredResponse,
    request_hash,
    scoped_key,
)
from tests.serving.conftest import ServiceFactory
from tests.serving.test_api import BODY

KEYS = {"alice": generate_key(), "bob": generate_key()}
SPEC = ",".join(f"{k}:admin:{hash_key(v)}" for k, v in KEYS.items())


@pytest.fixture
def anyio_backend() -> str:
    return "asyncio"


@pytest.fixture
def server() -> fakeredis.FakeServer:
    return fakeredis.FakeServer()


@pytest.fixture
async def client(
    make_service: ServiceFactory, server: fakeredis.FakeServer
) -> AsyncIterator[httpx.AsyncClient]:
    redis = fakeredis.FakeRedis(server=server, decode_responses=True)
    app = create_app(
        make_service,
        access=AccessPolicy(required=True, keyring=KeyRing.parse(SPEC)),
        cases=RedisCaseStore(redis, "t"),
        idempotency=RedisIdempotencyStore(redis, "t"),
    )
    async with (
        app.router.lifespan_context(app),
        httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as c,
    ):
        yield c


def _headers(key: str | None, who: str = "alice") -> dict[str, str]:
    headers = {"authorization": f"Bearer {KEYS[who]}"}
    return headers if key is None else {**headers, "idempotency-key": key}


@pytest.mark.anyio
async def test_a_retry_gets_the_first_decision_back(client: httpx.AsyncClient) -> None:
    first = await client.post("/v1/score", json=BODY, headers=_headers("k1"))
    assert first.status_code == 200, first.text
    assert "idempotency-replayed" not in first.headers
    again = await client.post(
        "/v1/score", json=dict(reversed(BODY.items())), headers=_headers("k1")
    )
    assert again.status_code == 200
    assert again.headers["idempotency-replayed"] == "true"
    assert again.json() == first.json()
    assert again.headers["x-request-id"] != first.headers["x-request-id"]
    # Without the key the same payment is still a duplicate.
    assert (await client.post("/v1/score", json=BODY, headers=_headers(None))).status_code == 409
    metrics = (await client.get("/metrics", headers=_headers(None))).text
    assert 'fraudlens_idempotency_total{outcome="replayed"} 1.0' in metrics
    assert "fraudlens_score_count 1.0" in metrics


@pytest.mark.anyio
async def test_a_keyed_answer_has_the_same_shape_as_an_unkeyed_one(
    client: httpx.AsyncClient,
) -> None:
    keyed = await client.post("/v1/score", json=BODY, headers=_headers("k"))
    other = {**BODY, "transaction_id": 2, "user_key": "user-2"}
    plain = await client.post("/v1/score", json=other, headers=_headers(None))
    assert {k: type(v) for k, v in keyed.json().items()} == {
        k: type(v) for k, v in plain.json().items()
    }
    assert keyed.json()["event_time"] == plain.json()["event_time"]
    assert keyed.headers["content-type"] == plain.headers["content-type"]


@pytest.mark.anyio
async def test_the_same_key_with_another_body_is_refused(client: httpx.AsyncClient) -> None:
    await client.post("/v1/score", json=BODY, headers=_headers("k1"))
    other = {**BODY, "transaction_id": 2}
    response = await client.post("/v1/score", json=other, headers=_headers("k1"))
    assert response.status_code == 422
    assert response.json()["type"] == "/problems/idempotency-key-reused"


@pytest.mark.anyio
async def test_keys_are_private_to_a_client_and_a_route(client: httpx.AsyncClient) -> None:
    await client.post("/v1/score", json=BODY, headers=_headers("k1"))
    # Another client's identical request runs on its own, so it finds a duplicate payment.
    bob = await client.post("/v1/score", json=BODY, headers=_headers("k1", "bob"))
    assert bob.status_code == 409
    assert bob.json()["type"] == "/problems/duplicate-transaction"
    label = {"transaction_id": 1, "is_fraud": True, "labelled_at": "2026-12-17T09:30:00Z"}
    first = await client.post("/v1/labels", json=label, headers=_headers("k1"))
    again = await client.post("/v1/labels", json=label, headers=_headers("k1"))
    assert first.json()["recorded"] is True
    assert again.json() == first.json()  # not "recorded: false", as a second label would be


@pytest.mark.anyio
async def test_a_failed_request_frees_its_key(client: httpx.AsyncClient) -> None:
    label = {"transaction_id": 1, "is_fraud": True, "labelled_at": "2026-12-17T09:30:00Z"}
    assert (await client.post("/v1/labels", json=label, headers=_headers("k"))).status_code == 404
    await client.post("/v1/score", json=BODY, headers=_headers(None))
    assert (await client.post("/v1/labels", json=label, headers=_headers("k"))).status_code == 200


@pytest.mark.anyio
async def test_cases_replay_with_their_status_and_store_a_note_once(
    client: httpx.AsyncClient,
) -> None:
    body = {"transaction_id": 9, "note": "call the customer"}
    first = await client.post("/v1/cases", json=body, headers=_headers("c"))
    again = await client.post("/v1/cases", json=body, headers=_headers("c"))
    assert (first.status_code, again.status_code) == (201, 201)
    assert again.json() == first.json()
    path = f"/v1/cases/{first.json()['case_id']}"
    for _ in range(2):
        change = await client.patch(path, json={"note": "called"}, headers=_headers("n"))
        assert change.is_success
    assert [n["text"] for n in change.json()["notes"]] == ["call the customer", "called"]


@pytest.mark.anyio
async def test_an_unusable_key_is_422(client: httpx.AsyncClient) -> None:
    for bad in ("has space", "x" * 256):
        response = await client.post("/v1/score", json=BODY, headers=_headers(bad))
        assert response.status_code == 422, bad


@pytest.mark.anyio
async def test_the_answer_stands_when_it_cannot_be_stored(
    make_service: ServiceFactory,
) -> None:
    class Forgetful:
        def begin(self, key: str, request_hash: str) -> Reservation:
            return Reservation(key, "t", request_hash)

        def complete(self, reservation: object, response: object) -> None:  # noqa: ARG002
            raise FeatureStoreUnavailableError("down")

        release = complete

    app = create_app(make_service, idempotency=Forgetful())
    async with (
        app.router.lifespan_context(app),
        httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as c,
    ):
        headers = {"idempotency-key": "k"}
        assert (await c.post("/v1/score", json=BODY, headers=headers)).status_code == 200
        assert 'outcome="not_stored"} 1.0' in (await c.get("/metrics")).text


def test_the_store_holds_one_reservation_at_a_time() -> None:
    client = fakeredis.FakeRedis(decode_responses=True)
    store = RedisIdempotencyStore(client, "t", ttl_s=100, pending_ttl_s=5)
    held = store.begin("k", "h1")
    assert isinstance(held, Reservation)
    assert 0 < client.ttl("t:idem:k") <= 5
    with pytest.raises(IdempotencyInProgressError):
        store.begin("k", "h1")
    with pytest.raises(IdempotencyKeyReusedError):
        store.begin("k", "h2")
    client.delete("t:idem:k")  # the reservation expired while the request was still running
    second = store.begin("k", "h1")
    assert isinstance(second, Reservation)
    store.complete(held, StoredResponse(200, "late"))  # must not touch the second one
    store.release(held)
    with pytest.raises(IdempotencyInProgressError):
        store.begin("k", "h1")
    store.complete(second, StoredResponse(201, "{}"))
    assert store.begin("k", "h1") == StoredResponse(201, "{}")
    assert 5 < client.ttl("t:idem:k") <= 100


def test_scope_and_hash() -> None:
    assert scoped_key("a", "POST /x", "k") != scoped_key("b", "POST /x", "k")
    assert scoped_key("a", "b", "c") != scoped_key("a", "bc", "")
    assert request_hash({"a": 1, "b": 2}) == request_hash({"b": 2, "a": 1})
    assert request_hash({"a": 1}) != request_hash({"a": 1.5})


def test_a_zero_ttl_turns_the_header_off() -> None:
    assert build_idempotency_store(Settings(idempotency_ttl_seconds=0)) is None
    built = build_idempotency_store(Settings(idempotency_ttl_seconds=10))
    assert built is not None
    assert built.ttl_s == 10
    with pytest.raises(ValueError, match="positive"):
        RedisIdempotencyStore(fakeredis.FakeRedis(decode_responses=True), ttl_s=0)
