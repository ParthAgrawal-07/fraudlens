"""The analyst routes and dashboard over a real service on fakeredis (FL-75)."""

from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator
from typing import Any

import fakeredis
import httpx
import pytest
from fastapi import FastAPI

from fraudlens.adapters.redis_audit_log import RedisAuditLog
from fraudlens.adapters.redis_cases import RedisCaseStore
from fraudlens.adapters.redis_score_log import RedisScoreLog
from fraudlens.api.app import create_app
from fraudlens.core.access import AccessPolicy, KeyRing, generate_key, hash_key
from fraudlens.core.scoring import ScoringService
from tests.serving.conftest import ServiceFactory
from tests.serving.test_api import BODY

pytestmark = pytest.mark.anyio

KEYS = {"alice": generate_key(), "payments": generate_key(), "ops": generate_key()}
ROLES = {"alice": "analyst", "payments": "scorer", "ops": "admin"}
SPEC = ",".join(f"{k}:{ROLES[k]}:{hash_key(v)}" for k, v in KEYS.items())


@pytest.fixture
def anyio_backend() -> str:
    return "asyncio"


def _auth(name: str) -> dict[str, str]:
    return {"authorization": f"Bearer {KEYS[name]}"}


async def _client(app: FastAPI) -> AsyncIterator[httpx.AsyncClient]:
    async with app.router.lifespan_context(app):
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
            yield client


@pytest.fixture
async def analyst(make_service: ServiceFactory) -> AsyncIterator[httpx.AsyncClient]:
    redis = fakeredis.FakeRedis(decode_responses=True)

    def factory() -> ScoringService:
        service = make_service()
        service.score_log = RedisScoreLog(redis, "scores")
        return service

    app = create_app(
        factory,
        access=AccessPolicy(required=True, keyring=KeyRing.parse(SPEC)),
        audit=RedisAuditLog(redis, "audit"),
        cases=RedisCaseStore(redis, "t"),
    )
    async for client in _client(app):
        for i in range(1, 6):
            body = {
                **BODY,
                "transaction_id": i,
                "amount": 50.0 * i,
                "event_time": f"2026-12-16T09:2{i}:00Z",
            }
            assert (await client.post("/v1/score", json=body, headers=_auth("payments"))).is_success
        for _ in range(50):  # the score buffer writes in the background
            if redis.xlen("scores") == 5:
                break
            await asyncio.sleep(0.02)
        yield client


async def test_search_lists_scored_transactions_with_keys_and_reasons(
    analyst: httpx.AsyncClient,
) -> None:
    response = await analyst.get("/v1/transactions?user_key=user-1", headers=_auth("alice"))
    assert response.is_success, response.text
    data = response.json()
    assert data["scanned"] == 5
    assert [e["transaction_id"] for e in data["entries"]] == [5, 4, 3, 2, 1]
    first = data["entries"][0]
    assert first["device_key"] == "device-1"
    assert isinstance(first["top_reasons"], str)
    one = await analyst.get("/v1/transactions?transaction_id=3", headers=_auth("alice"))
    assert [e["transaction_id"] for e in one.json()["entries"]] == [3]


async def test_trends_cover_the_window(analyst: httpx.AsyncClient) -> None:
    response = await analyst.get("/v1/trends?hours=1&bucket_minutes=15", headers=_auth("alice"))
    assert response.is_success, response.text
    buckets = response.json()["buckets"]
    assert len(buckets) == 4
    assert sum(b["total"] for b in buckets) == 5  # the fixed clock is 09:30, scores 09:21-09:25


async def test_case_flow_records_the_label_and_audits_it(analyst: httpx.AsyncClient) -> None:
    created = await analyst.post(
        "/v1/cases", json={"transaction_id": 4, "note": "new device"}, headers=_auth("alice")
    )
    assert created.status_code == 201, created.text
    case: dict[str, Any] = created.json()
    assert case["status"] == "open"
    assert case["fraud_probability"] is not None
    again = await analyst.post("/v1/cases", json={"transaction_id": 4}, headers=_auth("alice"))
    assert again.status_code == 409
    assert again.json()["type"] == "/problems/case-exists"

    path = f"/v1/cases/{case['case_id']}"
    assigned = await analyst.patch(path, json={"assignee": "alice"}, headers=_auth("alice"))
    assert assigned.json()["status"] == "investigating"
    resolved = await analyst.patch(
        path, json={"resolution": "fraud", "note": "cardholder confirmed"}, headers=_auth("alice")
    )
    assert resolved.is_success, resolved.text
    body = resolved.json()
    assert (body["status"], body["resolution"], body["label_recorded"]) == ("closed", "fraud", True)
    assert [n["text"] for n in body["notes"]] == ["new device", "cardholder confirmed"]
    closed_again = await analyst.patch(path, json={"note": "late"}, headers=_auth("alice"))
    assert closed_again.status_code == 409

    # The label is the transaction's: a chargeback afterwards does not replace it.
    label = {"transaction_id": 4, "is_fraud": False, "labelled_at": "2026-12-30T00:00:00Z"}
    later = await analyst.post("/v1/labels", json=label, headers=_auth("alice"))
    assert later.json()["recorded"] is False

    listed = await analyst.get("/v1/cases?status=closed", headers=_auth("alice"))
    assert [c["case_id"] for c in listed.json()["cases"]] == [case["case_id"]]
    trail = (await analyst.get("/v1/audit?limit=20", headers=_auth("ops"))).json()["entries"]
    actions = [(e["action"], e.get("source")) for e in trail]
    assert ("label", "case") in actions
    assert ("case_opened", None) in actions
    assert actions.count(("case_updated", None)) == 2


async def test_roles_guard_the_analyst_routes(analyst: httpx.AsyncClient) -> None:
    for path in ("/v1/transactions", "/v1/trends", "/v1/cases"):
        assert (await analyst.get(path, headers=_auth("payments"))).status_code == 403
        assert (await analyst.get(path)).status_code == 401
    assert (await analyst.get("/v1/cases/nope", headers=_auth("alice"))).status_code == 404


async def test_the_dashboard_page_is_served(analyst: httpx.AsyncClient) -> None:
    page = await analyst.get("/dashboard")
    assert page.is_success
    assert "Investigations" in page.text
    assert '<div id="key-field" class="panel" >' in page.text
    assert "__ASSETS__" not in page.text


async def test_without_a_case_store_the_routes_say_so(make_service: ServiceFactory) -> None:
    async for client in _client(create_app(make_service)):
        response = await client.get("/v1/cases")
        assert response.status_code == 503
        assert (await client.get("/v1/transactions")).status_code == 503  # score log off


async def test_many_cases_change_at_once(analyst: httpx.AsyncClient) -> None:
    """FL-108: each case by itself, one that cannot change does not stop the others."""
    ids = []
    for i in range(1, 5):
        opened = await analyst.post("/v1/cases", json={"transaction_id": i}, headers=_auth("alice"))
        ids.append(opened.json()["case_id"])
    closed = {"resolution": "inconclusive"}
    await analyst.patch(f"/v1/cases/{ids[3]}", json=closed, headers=_auth("alice"))

    body = {"case_ids": [*ids, ids[0], "abc"], "assignee": "bob", "note": "same device"}
    answer = await analyst.post("/v1/cases/bulk", json=body, headers=_auth("alice"))
    assert answer.status_code == 200, answer.text
    assert answer.json()["changed"] == 3
    found = {r["case_id"]: r for r in answer.json()["results"]}
    assert len(found) == 5  # the one named twice was changed once
    assert found[ids[0]]["case"]["assignee"] == "bob"
    assert len(found[ids[0]]["case"]["notes"]) == 1
    assert found[ids[3]]["problem"] == "the case is closed"
    assert found["abc"]["problem"] == "no case abc"

    fraud = {"case_ids": ids[:2], "resolution": "fraud"}
    answer = await analyst.post("/v1/cases/bulk", json=fraud, headers=_auth("alice"))
    assert [r["case"]["label_recorded"] for r in answer.json()["results"]] == [True, True]
    trail = (await analyst.get("/v1/audit?action=label", headers=_auth("ops"))).json()["entries"]
    assert sorted(e["case_id"] for e in trail) == sorted(ids[:2])


async def test_a_bulk_change_is_checked_first(analyst: httpx.AsyncClient) -> None:
    async def status(body: dict[str, Any], key: str = "alice") -> int:
        return (await analyst.post("/v1/cases/bulk", json=body, headers=_auth(key))).status_code

    assert await status({"case_ids": [], "note": "x"}) == 422
    assert await status({"case_ids": ["a"] * 51, "note": "x"}) == 422
    assert await status({"case_ids": ["a"]}) == 422
    assert await status({"case_ids": ["a"], "note": "x"}, "payments") == 403
