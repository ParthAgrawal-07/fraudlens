"""Payments first, one refresh at a time and limits per key (FL-106, ADR-0044)."""

from __future__ import annotations

import asyncio
import threading
import time
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor

import fakeredis
import httpx
import pytest
from fastapi.testclient import TestClient

from fraudlens.adapters.redis_cache import RedisCache
from fraudlens.api.app import create_app
from fraudlens.api.middleware import DashboardLaneMiddleware
from fraudlens.api.refresh import OnceCache
from fraudlens.bootstrap import build_access_policy, build_limiters
from fraudlens.config import Settings
from fraudlens.core.access import KeyRing, generate_key, hash_key
from tests.serving.conftest import ServiceFactory
from tests.serving.test_api import BODY


@pytest.fixture
def anyio_backend() -> str:
    return "asyncio"


# ------------------------------------------------------------------ payments first


@pytest.mark.anyio
async def test_a_busy_dashboard_does_not_hold_up_payments(make_service: ServiceFactory) -> None:
    app = create_app(make_service, dashboard_requests=2)
    release = threading.Event()
    running: list[int] = []

    @app.get("/v1/cases/slow/work")
    def slow() -> dict[str, bool]:
        running.append(1)
        return {"done": release.wait(10)}

    transport = httpx.ASGITransport(app=app)
    async with (
        app.router.lifespan_context(app),
        httpx.AsyncClient(transport=transport, base_url="http://test") as client,
    ):
        # More slow requests than there are threads for all routes together.
        busy = [asyncio.create_task(client.get("/v1/cases/slow/work")) for _ in range(60)]
        await asyncio.sleep(0.2)
        assert len(running) == 2
        scored = await asyncio.wait_for(client.post("/v1/score", json=BODY), 5)
        assert scored.status_code == 200
        release.set()
        answers = [r.status_code for r in await asyncio.gather(*busy)]
        # Two at work and eight waiting are answered; the others are told to come back.
        assert sorted(set(answers)) == [200, 503]
        assert answers.count(200) == 10


@pytest.mark.anyio
async def test_nobody_waits_long_and_an_error_gives_the_place_back() -> None:
    gate = asyncio.Event()
    sent: list[dict[str, object]] = []

    async def app(scope: dict[str, str], *_: object) -> None:
        if scope["path"].endswith("broken"):
            raise RuntimeError("boom")
        await gate.wait()

    async def send(message: dict[str, object]) -> None:
        sent.append(message)

    lane = DashboardLaneMiddleware(app, 1, lambda: None, patience_s=0.05)  # type: ignore[arg-type]
    for _ in range(3):
        with pytest.raises(RuntimeError, match="boom"):
            await lane({"type": "http", "path": "/v1/cases/broken"}, None, send)  # type: ignore[arg-type]
    first = asyncio.create_task(lane({"type": "http", "path": "/v1/trends"}, None, send))  # type: ignore[arg-type]
    await asyncio.sleep(0)
    await lane({"type": "http", "path": "/v1/trends"}, None, send)  # type: ignore[arg-type]
    assert sent[0]["status"] == 503
    gate.set()
    await first
    assert lane.waiting == 0


# ------------------------------------------------------------------ one refresh at a time


class Work:
    def __init__(self) -> None:
        self.done = 0
        self._lock = threading.Lock()

    def __call__(self) -> str:
        with self._lock:
            self.done += 1
            number = self.done
        time.sleep(0.05)
        return f"answer {number}"


def _caches(now: Callable[[], float], count: int = 2) -> list[OnceCache]:
    """Instances of the API that share one Redis."""
    redis = fakeredis.FakeRedis(decode_responses=True)
    return [OnceCache(RedisCache(redis, "t"), 15, now) for _ in range(count)]


def test_many_askers_cause_one_piece_of_work() -> None:
    clock = [1000.0]
    one, two = _caches(lambda: clock[0])
    work = Work()
    with ThreadPoolExecutor(20) as pool:
        first = list(pool.map(lambda _: one.get("k", work), range(20)))
        assert (work.done, set(first)) == (1, {"answer 1"})
        assert two.get("k", work) == "answer 1"
        clock[0] += 16  # stale for everyone at the same moment
        then = list(pool.map(lambda i: (one, two)[i % 2].get("k", work), range(20)))
    assert work.done == 2
    assert set(then) <= {"answer 1", "answer 2"}
    assert one.get("k", work) == "answer 2"


def test_without_a_cache_the_work_is_done_each_time() -> None:
    work = Work()
    off = OnceCache(None, 15)
    assert [off.get("k", work), off.get("k", work)] == ["answer 1", "answer 2"]
    server = fakeredis.FakeServer()
    down = OnceCache(RedisCache(fakeredis.FakeRedis(server=server, decode_responses=True)), 15)
    server.connected = False
    assert down.get("k", work) == "answer 3"
    assert RedisCache(fakeredis.FakeRedis(server=server)).claim("k", 1)


# ------------------------------------------------------------------ a limit per key

KEYS = {name: generate_key() for name in ("big", "small", "other")}
SPEC = (
    f"big:scorer:{hash_key(KEYS['big'])}:6000, small:analyst:{hash_key(KEYS['small'])}:2,"
    f"other:analyst:{hash_key(KEYS['other'])}"
)


@pytest.mark.parametrize("store", ["redis", "memory"])
def test_a_key_can_have_its_own_limit(
    make_service: ServiceFactory, store: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    redis = fakeredis.FakeRedis(decode_responses=True)
    monkeypatch.setattr("fraudlens.bootstrap.connect", lambda *_, **__: redis)
    settings = Settings(
        auth_required=True, api_keys=SPEC, rate_limit_store=store, rate_limit_burst=5
    )
    access = build_access_policy(settings)
    assert access.own_limits() == {"big": (6000.0, 50), "small": (2.0, 1)}
    app = create_app(make_service, access=access, limiters=build_limiters(settings, None, access))

    def answers(client: TestClient, key: str) -> list[int]:
        headers = {"authorization": f"Bearer {KEYS[key]}"}
        return [client.get("/v1/me", headers=headers).status_code for _ in range(8)]

    with TestClient(app) as client:
        assert answers(client, "big") == [200] * 8
        assert answers(client, "small") == [200] + [429] * 7
        assert answers(client, "other") == [200] * 5 + [429] * 3


def test_a_wrong_limit_is_refused_at_start() -> None:
    digest = hash_key("k")
    for bad, problem in (("0", "positive"), ("lots", "a number"), ("nan", "positive")):
        with pytest.raises(ValueError, match=problem):
            KeyRing.parse(f"a:scorer:{digest}:{bad}")
