"""The cap on requests worked on at a time (FL-100, ADR-0040)."""

from __future__ import annotations

import asyncio
import threading

import httpx
import pytest

from fraudlens.api.app import create_app
from fraudlens.api.middleware import RequestCapMiddleware
from fraudlens.config import Settings
from tests.serving.conftest import ServiceFactory

pytestmark = pytest.mark.anyio


@pytest.fixture
def anyio_backend() -> str:
    return "asyncio"


async def test_a_full_instance_refuses_at_once_and_recovers(make_service: ServiceFactory) -> None:
    app = create_app(make_service, max_requests=2)
    release = threading.Event()

    @app.get("/slow")
    def slow() -> dict[str, bool]:
        return {"done": release.wait(10)}

    transport = httpx.ASGITransport(app=app)
    async with (
        app.router.lifespan_context(app),
        httpx.AsyncClient(transport=transport, base_url="http://test") as client,
    ):
        busy = [asyncio.create_task(client.get("/slow")) for _ in range(2)]
        await asyncio.sleep(0.1)
        refused = await client.get("/slow")
        assert refused.status_code == 503
        assert refused.headers["retry-after"] == "1"
        assert refused.json()["type"] == "/problems/overloaded"
        assert refused.json()["request_id"] == refused.headers["x-request-id"]
        for probe in ("/health", "/ready", "/metrics"):
            answer = await client.get(probe)
            assert answer.status_code == 200, probe
        assert "fraudlens_overloaded_total 1.0" in answer.text
        release.set()
        assert [r.status_code for r in await asyncio.gather(*busy)] == [200, 200]
        assert (await client.get("/slow")).status_code == 200


async def test_an_error_gives_the_place_back() -> None:
    async def broken(*_: object) -> None:
        raise RuntimeError("boom")

    cap = RequestCapMiddleware(broken, 1, lambda: None)
    for _ in range(3):
        with pytest.raises(RuntimeError, match="boom"):
            await cap({"type": "http", "path": "/"}, None, None)  # type: ignore[arg-type]
    assert cap.running == 0


def test_zero_sets_no_limit(make_service: ServiceFactory) -> None:
    kinds = [m.cls for m in create_app(make_service, max_requests=0).user_middleware]
    assert RequestCapMiddleware not in kinds
    assert Settings(max_concurrent_requests=0).max_concurrent_requests == 0
    with pytest.raises(ValueError, match="at least 1"):
        RequestCapMiddleware(kinds[0], 0, lambda: None)  # type: ignore[arg-type]
