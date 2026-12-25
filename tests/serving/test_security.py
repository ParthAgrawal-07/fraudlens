"""Authentication, roles, rate limits and body limits on the HTTP API (FL-72)."""

from __future__ import annotations

from collections.abc import AsyncIterator
from itertools import count

import httpx
import pytest
from fastapi import FastAPI

from fraudlens.api.app import create_app
from fraudlens.bootstrap import build_access_policy
from fraudlens.config import Settings
from fraudlens.core.access import AccessPolicy, KeyRing, generate_key, hash_key
from tests.serving.conftest import ServiceFactory
from tests.serving.test_api import BODY

pytestmark = pytest.mark.anyio

KEYS = {name: generate_key() for name in ("payments", "chargebacks", "analyst", "prom", "ops")}
ROLES = {
    "payments": "scorer",
    "chargebacks": "labeller",
    "analyst": "analyst",
    "prom": "monitor",
    "ops": "admin",
}
SPEC = ",".join(f"{k}:{ROLES[k]}:{hash_key(v)}" for k, v in KEYS.items())
_ids = count(1000)


@pytest.fixture
def anyio_backend() -> str:
    return "asyncio"


async def _client(app: FastAPI) -> AsyncIterator[httpx.AsyncClient]:
    async with app.router.lifespan_context(app):
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
            yield client


def _policy(**overrides: object) -> AccessPolicy:
    values: dict[str, object] = {"required": True, "keyring": KeyRing.parse(SPEC)}
    values.update(overrides)
    return AccessPolicy(**values)  # type: ignore[arg-type]


@pytest.fixture
async def secured(make_service: ServiceFactory) -> AsyncIterator[httpx.AsyncClient]:
    async for c in _client(create_app(make_service, access=_policy())):
        yield c


def _auth(name: str) -> dict[str, str]:
    return {"authorization": f"Bearer {KEYS[name]}"}


def _body() -> dict[str, object]:
    return {**BODY, "transaction_id": next(_ids)}


def _problem(response: httpx.Response, status: int, slug: str) -> None:
    assert response.status_code == status, response.text
    assert response.headers["content-type"] == "application/problem+json"
    assert response.json()["type"] == f"/problems/{slug}"


async def test_no_key_is_401_with_a_challenge(secured: httpx.AsyncClient) -> None:
    response = await secured.post("/v1/score", json=_body())
    _problem(response, 401, "unauthorized")
    assert response.headers["www-authenticate"].startswith("Bearer")


async def test_a_wrong_key_is_401(secured: httpx.AsyncClient) -> None:
    response = await secured.post("/v1/score", json=_body(), headers={"x-api-key": "flk_nope"})
    _problem(response, 401, "unauthorized")


async def test_bearer_and_x_api_key_both_work(secured: httpx.AsyncClient) -> None:
    assert (await secured.post("/v1/score", json=_body(), headers=_auth("payments"))).is_success
    by_header = {"x-api-key": KEYS["payments"]}
    assert (await secured.post("/v1/score", json=_body(), headers=by_header)).is_success


async def test_roles_are_enforced(secured: httpx.AsyncClient) -> None:
    body = _body()
    assert (await secured.post("/v1/score", json=body, headers=_auth("payments"))).is_success
    label = {
        "transaction_id": body["transaction_id"],
        "is_fraud": True,
        "labelled_at": "2026-12-17T09:30:00Z",
    }
    _problem(
        await secured.post("/v1/labels", json=label, headers=_auth("payments")), 403, "forbidden"
    )
    _problem(
        await secured.post("/v1/score", json=_body(), headers=_auth("chargebacks")),
        403,
        "forbidden",
    )
    assert (await secured.post("/v1/labels", json=label, headers=_auth("chargebacks"))).is_success
    assert (await secured.post("/v1/score", json=_body(), headers=_auth("ops"))).is_success


async def test_metrics_need_the_monitor_role_unless_public(
    secured: httpx.AsyncClient, make_service: ServiceFactory
) -> None:
    _problem(await secured.get("/metrics"), 401, "unauthorized")
    _problem(await secured.get("/metrics", headers=_auth("payments")), 403, "forbidden")
    assert (await secured.get("/metrics", headers=_auth("prom"))).is_success
    async for open_client in _client(create_app(make_service, access=_policy(public_metrics=True))):
        assert (await open_client.get("/metrics")).is_success


async def test_health_ready_and_the_page_stay_public(secured: httpx.AsyncClient) -> None:
    assert (await secured.get("/health")).is_success
    assert (await secured.get("/ready")).status_code in {200, 503}
    page = await secured.get("/")
    assert page.is_success
    assert '<div id="key-field" >' in page.text


async def test_the_page_hides_the_key_field_when_auth_is_off(
    make_service: ServiceFactory,
) -> None:
    async for client in _client(create_app(make_service)):
        assert '<div id="key-field" hidden>' in (await client.get("/")).text


async def test_rate_limit_is_per_key_with_retry_after(make_service: ServiceFactory) -> None:
    app = create_app(make_service, access=_policy(rate_per_minute=6, burst=2))
    async for client in _client(app):
        for _ in range(2):
            ok = await client.post("/v1/score", json=_body(), headers=_auth("payments"))
            assert ok.is_success
        limited = await client.post("/v1/score", json=_body(), headers=_auth("payments"))
        _problem(limited, 429, "rate-limited")
        assert int(limited.headers["retry-after"]) >= 1
        assert limited.headers["ratelimit-remaining"] == "0"
        # Another key is not affected.
        assert (await client.post("/v1/score", json=_body(), headers=_auth("ops"))).is_success


async def test_anonymous_callers_are_limited_by_address(make_service: ServiceFactory) -> None:
    app = create_app(make_service, access=AccessPolicy(rate_per_minute=6, burst=1))
    async for client in _client(app):
        assert (await client.post("/v1/score", json=_body())).is_success
        _problem(await client.post("/v1/score", json=_body()), 429, "rate-limited")


async def test_forwarded_address_is_used_only_when_trusted(make_service: ServiceFactory) -> None:
    for trusted, second_status in ((True, 200), (False, 429)):
        policy = AccessPolicy(rate_per_minute=6, burst=1, trust_proxy_headers=trusted)
        async for client in _client(create_app(make_service, access=policy)):
            first = {"x-forwarded-for": "203.0.113.1"}
            second = {"x-forwarded-for": "203.0.113.2, 10.0.0.1"}
            assert (await client.post("/v1/score", json=_body(), headers=first)).is_success
            response = await client.post("/v1/score", json=_body(), headers=second)
            assert response.status_code == second_status


async def test_a_forged_forwarded_address_does_not_dodge_the_limit(
    make_service: ServiceFactory,
) -> None:
    """FL-82: a proxy appends to X-Forwarded-For, so what the caller put first is ignored."""
    policy = AccessPolicy(rate_per_minute=6, burst=1, trust_proxy_headers=True)
    async for client in _client(create_app(make_service, access=policy)):
        statuses = []
        for forged in ("198.51.100.1", "198.51.100.2"):
            headers = {"x-forwarded-for": f"{forged}, 203.0.113.9"}
            response = await client.post("/v1/score", json=_body(), headers=headers)
            statuses.append(response.status_code)
        assert statuses == [200, 429]


async def test_the_client_address_can_come_from_the_edge_header(
    make_service: ServiceFactory,
) -> None:
    policy = AccessPolicy(
        rate_per_minute=6, burst=1, trust_proxy_headers=True, client_ip_header="cf-connecting-ip"
    )
    async for client in _client(create_app(make_service, access=policy)):
        for address, forwarded, expected in (
            ("203.0.113.1", "198.51.100.1", 200),
            ("203.0.113.1", "198.51.100.2", 429),  # same caller, another forged list
            ("203.0.113.2", "198.51.100.2", 200),
        ):
            headers = {"cf-connecting-ip": address, "x-forwarded-for": forwarded}
            response = await client.post("/v1/score", json=_body(), headers=headers)
            assert response.status_code == expected


async def test_repeated_bad_keys_lock_the_address_out(make_service: ServiceFactory) -> None:
    app = create_app(make_service, access=_policy(auth_failures_per_minute=1))
    async for client in _client(app):
        for _ in range(10):  # the failure burst
            bad = await client.post("/v1/score", json=_body(), headers={"x-api-key": "flk_x"})
            assert bad.status_code == 401
        locked = await client.post("/v1/score", json=_body(), headers={"x-api-key": "flk_x"})
        _problem(locked, 429, "too-many-failed-keys")


async def test_oversized_bodies_are_413(make_service: ServiceFactory) -> None:
    async for client in _client(create_app(make_service, max_body_bytes=2048)):
        big = {**_body(), "note": "x" * 200, **{f"c{i}": i for i in range(200)}}
        response = await client.post("/v1/score", json=big)
        assert response.status_code == 413
        assert response.json()["type"] == "/problems/payload-too-large"
        assert response.headers["x-request-id"]

        async def chunks() -> AsyncIterator[bytes]:
            for _ in range(10):
                yield b"x" * 512

        streamed = await client.post(
            "/v1/score", content=chunks(), headers={"content-type": "application/json"}
        )
        assert streamed.status_code == 413
        assert (await client.post("/v1/score", json=_body())).is_success


async def test_security_headers_on_every_response(secured: httpx.AsyncClient) -> None:
    for response in (await secured.get("/health"), await secured.post("/v1/score", json={})):
        assert response.headers["x-content-type-options"] == "nosniff"
        assert response.headers["x-frame-options"] == "DENY"
        assert response.headers["referrer-policy"] == "no-referrer"


def test_settings_build_the_policy() -> None:
    settings = Settings(auth_required=True, api_keys=SPEC, rate_limit_per_minute=0)
    policy = build_access_policy(settings)
    assert policy.required
    assert len(policy.keyring) == len(KEYS)
    edge = build_access_policy(Settings(client_ip_header="cf-connecting-ip", trusted_proxy_hops=2))
    assert (edge.client_ip_header, edge.trusted_proxy_hops) == ("cf-connecting-ip", 2)
    with pytest.raises(ValueError, match="no API keys"):
        build_access_policy(Settings(auth_required=True))


def test_openapi_offers_bearer_and_api_key_schemes(make_service: ServiceFactory) -> None:
    schemes = create_app(make_service).openapi()["components"]["securitySchemes"]
    assert {"HTTPBearer", "APIKeyHeader"} <= set(schemes)
