"""Request and body timeouts of the API (FL-84)."""

from __future__ import annotations

import asyncio
import socket
import threading
import time
from collections.abc import AsyncIterator

import fakeredis
import httpx
import pytest
import uvicorn

from fraudlens.adapters.redis_idempotency import RedisIdempotencyStore
from fraudlens.api.app import Timeouts, create_app
from fraudlens.core.scoring import ScoreResult, ScoringService
from tests.serving.conftest import ServiceFactory
from tests.serving.test_api import BODY

SLOW_S = 1.5


@pytest.fixture
def anyio_backend() -> str:
    return "asyncio"


def _slow(make_service: ServiceFactory) -> ServiceFactory:
    def make() -> ScoringService:
        service = make_service()
        score = service.score

        def slow(transaction: object) -> ScoreResult:
            time.sleep(SLOW_S)
            return score(transaction)  # type: ignore[arg-type]

        service.score = slow  # type: ignore[assignment, method-assign]
        return service

    return make


def test_a_slow_request_gets_504_on_time_and_its_answer_on_retry(
    make_service: ServiceFactory,
) -> None:
    """Through a real server: the client is answered while the work still runs."""
    redis = fakeredis.FakeRedis(decode_responses=True)
    app = create_app(
        _slow(make_service),
        idempotency=RedisIdempotencyStore(redis, "t"),
        timeouts=Timeouts(request=0.3),
    )
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    server = uvicorn.Server(uvicorn.Config(app, host="127.0.0.1", port=port, log_level="warning"))
    thread = threading.Thread(target=server.run, daemon=True)
    thread.start()
    while not server.started:
        time.sleep(0.02)
    headers = {"idempotency-key": "k"}
    try:
        with httpx.Client(base_url=f"http://127.0.0.1:{port}") as client:
            began = time.perf_counter()
            timed_out = client.post("/v1/score", json=BODY, headers=headers)
            assert time.perf_counter() - began < SLOW_S
            assert timed_out.status_code == 504
            assert timed_out.json()["type"] == "/problems/request-timeout"
            assert timed_out.json()["request_id"] == timed_out.headers["x-request-id"]
            assert timed_out.headers["retry-after"] == "1"
            running = client.post("/v1/score", json=BODY, headers=headers)  # same connection
            assert running.json()["type"] == "/problems/idempotency-in-progress"
            time.sleep(SLOW_S)
            late = client.post("/v1/score", json=BODY, headers=headers)
            assert late.status_code == 200
            assert late.headers["idempotency-replayed"] == "true"
            assert client.get("/health").is_success
    finally:
        server.should_exit = True
        thread.join(10)


@pytest.mark.anyio
async def test_a_timeout_is_counted_as_504(make_service: ServiceFactory) -> None:
    app = create_app(_slow(make_service), timeouts=Timeouts(request=0.1))
    async with (
        app.router.lifespan_context(app),
        httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as c,
    ):
        assert (await c.post("/v1/score", json=BODY)).status_code == 504
        metrics = (await c.get("/metrics")).text
        assert (
            'fraudlens_requests_total{method="POST",route="/v1/score",status="504"} 1.0' in metrics
        )


@pytest.mark.anyio
async def test_a_body_that_never_arrives_is_408(make_service: ServiceFactory) -> None:
    async def drip() -> AsyncIterator[bytes]:
        yield b'{"transaction_id":'
        await asyncio.sleep(5)
        yield b"1}"

    app = create_app(make_service, timeouts=Timeouts(body=0.1))
    async with (
        app.router.lifespan_context(app),
        httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as c,
    ):
        response = await c.post("/v1/score", content=drip())
        assert response.status_code == 408
        assert response.json()["type"] == "/problems/body-timeout"
        assert response.headers["x-request-id"]
        assert (await c.post("/v1/score", json=BODY)).is_success
