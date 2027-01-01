"""Brotli and gzip responses, paging and the trends cache over HTTP (FL-88)."""

from __future__ import annotations

import gzip
from collections.abc import AsyncIterator

import brotli
import fakeredis
import httpx
import pytest

from fraudlens.adapters.redis_audit_log import RedisAuditLog
from fraudlens.adapters.redis_cache import RedisCache
from fraudlens.adapters.redis_cases import RedisCaseStore
from fraudlens.adapters.redis_score_log import RedisScoreLog
from fraudlens.api.app import create_app
from fraudlens.api.compression import choose_encoding
from fraudlens.core.breaker import CircuitBreaker
from fraudlens.core.scoring import ScoringService
from tests.serving.conftest import ServiceFactory
from tests.serving.test_api import BODY

pytestmark = pytest.mark.anyio
SCORES = 12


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
    log = RedisScoreLog(redis, "scores")
    for i in range(SCORES):
        log.record(
            {
                "transaction_id": i,
                "event_time": f"2026-12-16T09:{i:02d}:00+00:00",
                "fraud_probability": 0.1,
                "decision": "review" if i % 2 else "approve",
                "user_key": "u" * 200,
            }
        )

    def factory() -> ScoringService:
        service = make_service()
        service.score_log = log
        return service

    app = create_app(
        factory,
        audit=RedisAuditLog(redis, "audit"),
        cases=RedisCaseStore(redis, "t"),
        cache=RedisCache(redis, "t", breaker=CircuitBreaker(failures=50)),
        trends_cache_s=15,
    )
    async with (
        app.router.lifespan_context(app),
        httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as c,
    ):
        yield c


async def _raw(client: httpx.AsyncClient, path: str, accept: str) -> tuple[httpx.Response, bytes]:
    async with client.stream("GET", path, headers={"accept-encoding": accept}) as response:
        return response, b"".join([part async for part in response.aiter_raw()])


@pytest.mark.parametrize(
    ("accept", "expected"),
    [
        ("gzip, deflate, br, zstd", "br"),
        ("gzip", "gzip"),
        ("br;q=0, gzip", "gzip"),
        ("gzip;q=1.0, br;q=0.5", "gzip"),
        ("*", "br"),
        ("identity", None),
        ("", None),
        ("br;q=nonsense", None),
    ],
)
async def test_the_client_chooses_the_encoding(accept: str, expected: str | None) -> None:
    assert choose_encoding(accept) == expected


async def test_pages_and_lists_are_compressed(client: httpx.AsyncClient) -> None:
    for path in ("/", "/dashboard", "/v1/transactions", "/metrics"):
        plain, body = await _raw(client, path, "identity")
        assert "content-encoding" not in plain.headers
        assert plain.headers["vary"] == "Accept-Encoding"
        for encoding, unpack in (("br", brotli.decompress), ("gzip", gzip.decompress)):
            packed, wire = await _raw(client, path, encoding)
            assert packed.headers["content-encoding"] == encoding
            assert int(packed.headers["content-length"]) == len(wire)
            assert len(wire) < len(body) / 2
            if path != "/metrics":  # the counters move with every request
                assert unpack(wire) == body


async def test_small_answers_are_left_alone(client: httpx.AsyncClient) -> None:
    response = await client.post("/v1/score", json=BODY, headers={"accept-encoding": "br"})
    assert response.is_success
    assert "content-encoding" not in response.headers
    assert "content-encoding" not in (await client.get("/health")).headers


async def test_search_pages_with_a_cursor(client: httpx.AsyncClient) -> None:
    seen: list[int] = []
    cursor = ""
    while True:
        page = (await client.get(f"/v1/transactions?limit=5{cursor}")).json()
        seen += [e["transaction_id"] for e in page["entries"]]
        if page["next_cursor"] is None:
            break
        cursor = f"&cursor={page['next_cursor']}"
    assert seen == list(range(SCORES - 1, -1, -1))
    reviews = (await client.get("/v1/transactions?decision=review&limit=2&scan=3")).json()
    assert [e["transaction_id"] for e in reviews["entries"]] == [11, 9]
    assert reviews["scanned"] == 3
    assert reviews["next_cursor"]


async def test_cases_and_audit_page_with_a_cursor(client: httpx.AsyncClient) -> None:
    for i in range(3):
        assert (await client.post("/v1/cases", json={"transaction_id": i})).status_code == 201
    first = (await client.get("/v1/cases?limit=2")).json()
    rest = await client.get("/v1/cases", params={"cursor": first["next_cursor"]})
    pages = [[c["transaction_id"] for c in page["cases"]] for page in (first, rest.json())]
    # The test clock stands still, so the three share one score and their order is by id.
    assert [len(page) for page in pages] == [2, 1]
    assert sorted(pages[0] + pages[1]) == [0, 1, 2]
    assert rest.json()["next_cursor"] is None
    trail = (await client.get("/v1/audit?action=case_opened&limit=2")).json()
    older = await client.get(
        "/v1/audit", params={"action": "case_opened", "cursor": trail["next_cursor"]}
    )
    assert [e["transaction_id"] for e in trail["entries"]] == [2, 1]
    assert [e["transaction_id"] for e in older.json()["entries"]] == [0]


@pytest.mark.parametrize("path", ["/v1/transactions", "/v1/cases", "/v1/audit"])
async def test_a_made_up_cursor_is_422(client: httpx.AsyncClient, path: str) -> None:
    assert (await client.get(path, params={"cursor": "+inf (1"})).status_code == 422


async def test_trends_are_worked_out_once_per_window(
    client: httpx.AsyncClient, server: fakeredis.FakeServer
) -> None:
    redis = fakeredis.FakeRedis(server=server, decode_responses=True)
    first = (await client.get("/v1/trends?hours=1&bucket_minutes=30")).json()
    assert sum(b["total"] for b in first["buckets"]) == SCORES
    # Fresh for 15 seconds, and kept four times as long to have one during a refresh (FL-106).
    assert 0 < redis.ttl("t:cache:trends2:1:30:50000") <= 60
    redis.delete("scores")
    assert (await client.get("/v1/trends?hours=1&bucket_minutes=30")).json() == first
    other = (await client.get("/v1/trends?hours=2&bucket_minutes=30")).json()  # another view
    assert sum(b["total"] for b in other["buckets"]) == 0


async def test_a_broken_cache_is_only_a_miss() -> None:
    server = fakeredis.FakeServer()
    cache = RedisCache(fakeredis.FakeRedis(server=server, decode_responses=True), "t")
    server.connected = False
    cache.set("k", "v", 5)
    assert cache.get("k") is None
    server.connected = True
    cache.set("k", "v", 5)
    assert cache.get("k") == "v"
