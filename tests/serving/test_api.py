"""The HTTP API, through httpx's AsyncClient on the ASGI app (FL-18).

The service is real (fixture student in ONNX Runtime) on fakeredis; error paths use
small fakes.
"""

from __future__ import annotations

import json
import logging
from collections.abc import AsyncIterator, Callable
from typing import Any

import httpx
import pytest
from fastapi import FastAPI

from fraudlens.api.app import create_app
from fraudlens.api.logs import JsonFormatter
from fraudlens.core.features import FeatureStoreUnavailableError
from fraudlens.core.scoring import ScoringService
from tests.serving.conftest import ServiceFactory

pytestmark = pytest.mark.anyio

BODY = {
    "transaction_id": 1,
    "amount": 117.5,
    "event_time": "2026-12-16T09:30:00Z",
    "user_key": "user-1",
    "device_key": "device-1",
    "card1": 13926,
    "card4": "visa",
    "p_email_domain": "gmail.com",
}


@pytest.fixture
def anyio_backend() -> str:
    return "asyncio"


async def _client(app: FastAPI) -> AsyncIterator[httpx.AsyncClient]:
    async with app.router.lifespan_context(app):
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
            yield client


@pytest.fixture
async def client(make_service: ServiceFactory) -> AsyncIterator[httpx.AsyncClient]:
    async for c in _client(create_app(make_service)):
        yield c


def _problem(response: httpx.Response, status: int) -> dict[str, Any]:
    assert response.status_code == status, response.text
    assert response.headers["content-type"] == "application/problem+json"
    body: dict[str, Any] = response.json()
    assert body["status"] == status
    assert body["title"]
    assert body["request_id"] == response.headers["x-request-id"]
    return body


async def test_score_returns_probability_decision_reasons_and_ids(
    client: httpx.AsyncClient,
) -> None:
    response = await client.post("/v1/score", json=BODY)
    assert response.status_code == 200, response.text
    body = response.json()
    assert set(body) == {
        "request_id",
        "transaction_id",
        "fraud_probability",
        "decision",
        "reasons",
        "model_version",
        "event_time",
        "arm",
        "shadow_probability",
        "explanation_model",
        "candidate_failed",
    }
    assert body["explanation_model"] == body["model_version"]
    assert body["candidate_failed"] is False
    assert body["arm"] == "control"
    assert body["shadow_probability"] is None
    assert 0 <= body["fraud_probability"] <= 1
    assert body["decision"] in {"approve", "review", "block"}
    assert body["model_version"] == "fraudlens-student:1"
    assert len(body["reasons"]) <= 3
    for reason in body["reasons"]:
        assert set(reason) == {"feature", "value", "contribution", "text"}
        assert reason["contribution"] > 0
    assert body["request_id"] == response.headers["x-request-id"]
    assert body["event_time"].startswith("2026-12-16T09:30:00")


async def test_a_clean_client_request_id_is_kept(client: httpx.AsyncClient) -> None:
    response = await client.post("/v1/score", json=BODY, headers={"X-Request-ID": "abc-123"})
    assert response.json()["request_id"] == "abc-123"
    assert response.headers["x-request-id"] == "abc-123"
    odd = await client.get("/health", headers={"X-Request-ID": "has spaces\nand more"})
    assert odd.headers["x-request-id"] != "has spaces\nand more"
    assert len(odd.headers["x-request-id"]) == 32


async def test_scoring_the_same_transaction_twice_is_a_conflict(
    client: httpx.AsyncClient,
) -> None:
    assert (await client.post("/v1/score", json=BODY)).status_code == 200
    body = _problem(await client.post("/v1/score", json=BODY), 409)
    assert body["type"] == "/problems/duplicate-transaction"


async def test_an_older_transaction_for_the_user_is_a_conflict(
    client: httpx.AsyncClient,
) -> None:
    await client.post("/v1/score", json=BODY)
    older = {**BODY, "transaction_id": 2, "event_time": "2026-12-16T09:00:00Z"}
    body = _problem(await client.post("/v1/score", json=older), 409)
    assert body["type"] == "/problems/out-of-order"


@pytest.mark.parametrize(
    ("change", "where"),
    [
        ({"amount": -1}, "amount"),
        ({"amount": 1e250}, None),
        ({"card1": 10**350}, None),
        ({"card1\n": 100}, None),
        ({"amount": "12"}, None),
        ({"transaction_id": "7"}, "transaction_id"),
        ({"transaction_id": 1.5}, "transaction_id"),
        ({"event_time": "not a time"}, "event_time"),
        ({"Card1": 5}, None),
        ({"card2": [1, 2]}, None),
        ({"card2": True}, None),
    ],
)
async def test_invalid_bodies_are_422_problems(
    client: httpx.AsyncClient, change: dict[str, Any], where: str | None
) -> None:
    body = _problem(await client.post("/v1/score", json={**BODY, **change}), 422)
    assert body["type"] in {"/problems/invalid-request", "/problems/invalid-transaction"}
    if where and body["type"] == "/problems/invalid-request":
        assert any(where in e["loc"] for e in body["errors"])


async def test_a_column_of_the_wrong_type_is_a_422(client: httpx.AsyncClient) -> None:
    body = _problem(await client.post("/v1/score", json={**BODY, "card1": "abc"}), 422)
    assert body["type"] == "/problems/invalid-transaction"
    assert "card1" in body["detail"]


async def test_missing_body_and_unknown_route(client: httpx.AsyncClient) -> None:
    _problem(await client.post("/v1/score"), 422)
    body = _problem(await client.get("/v2/nothing"), 404)
    assert body["type"] == "about:blank"
    _problem(await client.get("/v1/score"), 405)


async def test_labels(client: httpx.AsyncClient) -> None:
    await client.post("/v1/score", json=BODY)
    label = {"transaction_id": 1, "is_fraud": True, "labelled_at": "2026-12-20T10:00:00Z"}
    first = await client.post("/v1/labels", json=label)
    assert first.status_code == 200, first.text
    assert first.json() == {
        "request_id": first.headers["x-request-id"],
        "transaction_id": 1,
        "recorded": True,
    }
    again = await client.post("/v1/labels", json=label)
    assert again.json()["recorded"] is False
    unknown = _problem(await client.post("/v1/labels", json={**label, "transaction_id": 9}), 404)
    assert unknown["type"] == "/problems/unknown-transaction"
    _problem(await client.post("/v1/labels", json={**label, "is_fraud": "yes"}), 422)
    _problem(await client.post("/v1/labels", json={"transaction_id": 1, "is_fraud": True}), 422)


async def test_health_ready_and_metrics(client: httpx.AsyncClient) -> None:
    assert (await client.get("/health")).json() == {"status": "ok"}
    ready = await client.get("/ready")
    assert ready.status_code == 200
    assert ready.json() == {
        "status": "ready",
        "model": True,
        "redis": True,
        "model_version": "fraudlens-student:1",
        "optimizations": [],
    }
    await client.post("/v1/score", json=BODY)
    metrics = (await client.get("/metrics")).text
    assert 'fraudlens_requests_total{method="POST",route="/v1/score",status="200"} 1.0' in (metrics)
    assert "fraudlens_decisions_total" in metrics
    assert 'fraudlens_latency_seconds_count{method="POST",route="/v1/score"} 1.0' in metrics
    assert "fraudlens_score_count 1.0" in metrics
    assert 'fraudlens_score_stage_seconds_count{stage="model"} 1.0' in metrics
    assert 'fraudlens_model_info{data_version="' in metrics


async def test_health_reports_the_build_commit(make_service: ServiceFactory) -> None:
    """FL-79: the deploy workflow reads /health to see which commit is live."""
    async for client in _client(create_app(make_service, build="4df444e")):
        assert (await client.get("/health")).json() == {"status": "ok", "build": "4df444e"}


class _Down:
    """Wraps a service whose feature store has gone away."""

    def __init__(self, service: ScoringService) -> None:
        self.inner = service

    def __getattr__(self, name: str) -> Any:
        return getattr(self.inner, name)

    def ready(self) -> bool:
        return False

    def score(self, _transaction: Any) -> Any:
        raise FeatureStoreUnavailableError("Redis is unavailable: connection refused")


async def test_redis_down_is_503_with_retry_after(make_service: ServiceFactory) -> None:
    app = create_app(lambda: _Down(make_service()))  # type: ignore[arg-type,return-value]
    async for client in _client(app):
        body = _problem(await client.post("/v1/score", json=BODY), 503)
        assert body["type"] == "/problems/feature-store-unavailable"
        assert "refused" not in body["detail"]
        ready = await client.get("/ready")
        assert ready.status_code == 503
        assert ready.json()["redis"] is False
        assert (await client.get("/health")).status_code == 200


async def test_an_unexpected_error_is_a_500_problem_without_internals(
    make_service: ServiceFactory, caplog: pytest.LogCaptureFixture
) -> None:
    class Broken(_Down):
        def score(self, _transaction: Any) -> Any:
            raise RuntimeError("secret internal detail")

    app = create_app(lambda: Broken(make_service()))  # type: ignore[arg-type,return-value]
    async for client in _client(app):
        with caplog.at_level(logging.ERROR, logger="fraudlens.api"):
            body = _problem(await client.post("/v1/score", json=BODY), 500)
        assert "secret" not in json.dumps(body)
        assert any("unhandled error" in r.getMessage() for r in caplog.records)
        metrics = (await client.get("/metrics")).text
        assert 'route="/v1/score",status="500"' in metrics


async def test_the_model_is_loaded_once_at_startup(make_service: ServiceFactory) -> None:
    calls: list[int] = []

    def factory() -> ScoringService:
        calls.append(1)
        return make_service()

    app = create_app(factory)
    assert calls == []
    async for client in _client(app):
        assert calls == [1]
        for i in range(3):
            await client.post("/v1/score", json={**BODY, "transaction_id": 100 + i})
        assert calls == [1]


def test_json_logs_carry_the_request_id() -> None:
    record = logging.LogRecord("fraudlens.api", logging.INFO, __file__, 1, "scored", None, None)
    record.request_id = "abc"
    record.decision = "approve"
    entry = json.loads(JsonFormatter().format(record))
    assert entry["message"] == "scored"
    assert entry["request_id"] == "abc"
    assert entry["decision"] == "approve"
    assert entry["level"] == "info"


def test_openapi_lists_the_routes(make_service: Callable[[], ScoringService]) -> None:
    paths = create_app(make_service).openapi()["paths"]
    assert {"/v1/score", "/v1/labels", "/health", "/ready"} <= set(paths)


async def test_logs_inside_a_route_carry_the_request_id(
    client: httpx.AsyncClient, caplog: pytest.LogCaptureFixture
) -> None:
    with caplog.at_level(logging.INFO, logger="fraudlens.api"):
        response = await client.post("/v1/score", json=BODY, headers={"X-Request-ID": "r-42"})
    assert response.status_code == 200
    lines = [json.loads(JsonFormatter().format(r)) for r in caplog.records]
    scored = next(line for line in lines if line["message"] == "scored")
    assert scored["request_id"] == "r-42"
    assert scored["decision"] == response.json()["decision"]
    access = next(line for line in lines if line["logger"] == "fraudlens.api.access")
    assert access["request_id"] == "r-42"
    assert access["status"] == 200
    assert access["route"] == "/v1/score"
