"""Rate limits that several API instances count together (FL-90)."""

from __future__ import annotations

import time
from collections.abc import AsyncIterator

import fakeredis
import httpx
import pytest

from fraudlens.adapters.redis_ratelimit import RedisTokenBucketLimiter
from fraudlens.api.app import create_app
from fraudlens.bootstrap import build_limiters
from fraudlens.config import Settings
from fraudlens.core.access import AccessPolicy, KeyRing, generate_key, hash_key
from fraudlens.core.breaker import CircuitBreaker
from fraudlens.core.features import FeatureStoreUnavailableError
from fraudlens.core.ratelimit import FallbackLimiter, Limiters, TokenBucketLimiter
from tests.serving.conftest import ServiceFactory
from tests.serving.test_api import BODY

KEY = generate_key()


@pytest.fixture
def anyio_backend() -> str:
    return "asyncio"


@pytest.fixture
def server() -> fakeredis.FakeServer:
    return fakeredis.FakeServer()


def _shared(
    server: fakeredis.FakeServer, rate: float = 60, burst: int = 3, scope: str = "requests"
) -> RedisTokenBucketLimiter:
    client = fakeredis.FakeRedis(server=server, decode_responses=True)
    return RedisTokenBucketLimiter(client, rate, burst, scope=scope, prefix="t")


def test_two_instances_spend_one_bucket(server: fakeredis.FakeServer) -> None:
    one, two = _shared(server), _shared(server)
    assert [limiter.hit("a").allowed for limiter in (one, two, one, two)] == [
        True,
        True,
        True,
        False,
    ]
    denied = one.hit("a")
    assert denied.remaining == 0
    assert 0 < denied.retry_after_s <= 1
    assert two.hit("b").allowed  # another caller
    assert _shared(server, scope="failures").hit("a").allowed  # another limit


def test_a_bucket_refills_and_then_leaves_redis(server: fakeredis.FakeServer) -> None:
    limiter = _shared(server, rate=6000, burst=1)  # a token every 10 ms
    assert limiter.hit("a").allowed
    time.sleep(0.03)
    assert limiter.hit("a").allowed
    assert 0 < limiter.client.pttl("t:rate:requests:a") <= 1010


def test_looking_spends_nothing(server: fakeredis.FakeServer) -> None:
    limiter = _shared(server, burst=1)
    assert not limiter.blocked("a")
    assert not limiter.blocked("a")
    assert limiter.client.keys() == []
    limiter.hit("a")
    assert limiter.blocked("a")


def test_without_redis_each_instance_still_limits(
    server: fakeredis.FakeServer, caplog: pytest.LogCaptureFixture
) -> None:
    shared = _shared(server)
    shared.breaker = CircuitBreaker(failures=1, reset_after_s=60)
    limiter = FallbackLimiter(shared, TokenBucketLimiter(60, 2))
    server.connected = False
    assert [limiter.hit("a").allowed for _ in range(3)] == [True, True, False]
    assert limiter.blocked("a")
    assert [r.name for r in caplog.records].count("fraudlens.ratelimit") == 1  # per outage
    with pytest.raises(FeatureStoreUnavailableError):
        shared.hit("a")


def test_the_store_is_a_setting() -> None:
    assert build_limiters(Settings(rate_limit_store="memory")) is None
    limiters = build_limiters(Settings(rate_limit_per_minute=0))
    assert limiters is not None
    assert limiters.requests is None
    assert limiters.failures is not None


async def _instances(
    make_service: ServiceFactory, server: fakeredis.FakeServer
) -> AsyncIterator[list[httpx.AsyncClient]]:
    policy = AccessPolicy(
        required=True, keyring=KeyRing.parse(f"pay:scorer:{hash_key(KEY)}"), burst=4
    )
    apps = [
        create_app(
            make_service,
            access=policy,
            limiters=Limiters(
                _shared(server, rate=6, burst=4), _shared(server, 1, 2, scope="failures")
            ),
        )
        for _ in range(2)
    ]
    async with (
        apps[0].router.lifespan_context(apps[0]),
        apps[1].router.lifespan_context(apps[1]),
        httpx.AsyncClient(transport=httpx.ASGITransport(apps[0]), base_url="http://one") as one,
        httpx.AsyncClient(transport=httpx.ASGITransport(apps[1]), base_url="http://two") as two,
    ):
        yield [one, two]


@pytest.mark.anyio
async def test_the_api_limits_a_key_across_instances(
    make_service: ServiceFactory, server: fakeredis.FakeServer
) -> None:
    async for clients in _instances(make_service, server):
        seen = []
        for i in range(6):
            response = await clients[i % 2].post(
                "/v1/score",
                json={**BODY, "transaction_id": 100 + i},
                headers={"x-api-key": KEY},
            )
            seen.append(response.status_code)
        assert seen == [200, 200, 200, 200, 429, 429]


@pytest.mark.anyio
async def test_a_guesser_is_locked_out_of_every_instance(
    make_service: ServiceFactory, server: fakeredis.FakeServer
) -> None:
    async for clients in _instances(make_service, server):
        seen = [
            (await clients[i % 2].post("/v1/score", json=BODY, headers={"x-api-key": "flk_x"}))
            for i in range(4)
        ]
        assert [r.status_code for r in seen] == [401, 401, 429, 429]
