"""Sessions over HTTP: a key with a second factor (FL-94)."""

from __future__ import annotations

import time
from collections.abc import Iterator

import fakeredis
import pytest
from fastapi.testclient import TestClient
from pydantic import SecretStr

from fraudlens.adapters.redis_audit_log import RedisAuditLog
from fraudlens.adapters.redis_cases import RedisCaseStore
from fraudlens.adapters.redis_sessions import RedisSessionStore
from fraudlens.api.app import create_app
from fraudlens.bootstrap import build_access_policy, build_two_step
from fraudlens.config import Settings
from fraudlens.core.access import FAILURE_BURST, generate_key, hash_key
from fraudlens.core.twostep import code_at, new_secret
from tests.serving.conftest import ServiceFactory
from tests.serving.test_api import BODY

KEYS = {"alice": generate_key(), "payments": generate_key(), "ops": generate_key()}
ROLES = {"alice": "analyst", "payments": "scorer", "ops": "admin"}
SPEC = ",".join(f"{k}:{ROLES[k]}:{hash_key(v)}" for k, v in KEYS.items())
SECRET = new_secret()
SETTINGS = Settings(
    auth_required=True, api_keys=SPEC, totp_secrets=SecretStr(f"alice:{SECRET}"), session_hours=1
)


def _auth(value: str) -> dict[str, str]:
    return {"authorization": f"Bearer {KEYS.get(value, value)}"}


def _code(offset: int = 0) -> str:
    return code_at(SECRET, int(time.time() // 30) + offset)


@pytest.fixture
def server() -> fakeredis.FakeServer:
    return fakeredis.FakeServer()


@pytest.fixture
def client(make_service: ServiceFactory, server: fakeredis.FakeServer) -> Iterator[TestClient]:
    redis = fakeredis.FakeRedis(server=server, decode_responses=True)
    access = build_access_policy(SETTINGS)
    app = create_app(
        make_service,
        access=access,
        audit=RedisAuditLog(redis, "audit"),
        cases=RedisCaseStore(redis, "t"),
        two_step=build_two_step(SETTINGS, access, redis),
    )
    with TestClient(app) as test_client:
        yield test_client


def test_the_key_alone_opens_nothing_and_a_session_does(client: TestClient) -> None:
    refused = client.get("/v1/cases", headers=_auth("alice"))
    assert refused.status_code == 401
    assert refused.json()["type"] == "/problems/second-factor-required"

    opened = client.post("/v1/sessions", json={"code": _code()}, headers=_auth("alice"))
    assert opened.status_code == 201, opened.text
    assert opened.headers["cache-control"] == "no-store"
    session = opened.json()
    assert (session["key_id"], session["role"], session["expires_in"]) == ("alice", "analyst", 3600)
    assert client.get("/v1/cases", headers=_auth(session["token"])).status_code == 200
    # The session has the key's role and nothing more.
    assert client.post("/v1/score", json=BODY, headers=_auth(session["token"])).status_code == 403
    assert client.get("/v1/audit", headers=_auth(session["token"])).status_code == 403

    assert client.delete("/v1/sessions", headers=_auth(session["token"])).status_code == 204
    over = client.get("/v1/cases", headers=_auth(session["token"]))
    assert (over.status_code, over.json()["type"]) == (401, "/problems/session-over")

    trail = client.get("/v1/audit", headers=_auth("ops")).json()["entries"]
    assert ("session_opened", "alice") in {(e["action"], e.get("actor")) for e in trail}


def test_keys_without_a_second_factor_work_as_before(client: TestClient) -> None:
    assert client.post("/v1/score", json=BODY, headers=_auth("payments")).status_code == 200
    assert client.get("/v1/cases", headers=_auth("ops")).status_code == 200
    refused = client.post("/v1/sessions", json={"code": "123456"}, headers=_auth("ops"))
    assert (refused.status_code, refused.json()["type"]) == (409, "/problems/no-second-factor")


def test_a_code_works_once_and_only_with_its_key(client: TestClient) -> None:
    code = _code()
    assert client.post("/v1/sessions", json={"code": code}).status_code == 401
    assert (
        client.post("/v1/sessions", json={"code": code}, headers=_auth("flk_no")).status_code == 401
    )
    assert (
        client.post("/v1/sessions", json={"code": code}, headers=_auth("alice")).status_code == 201
    )
    again = client.post("/v1/sessions", json={"code": code}, headers=_auth("alice"))
    assert (again.status_code, again.json()["type"]) == (401, "/problems/wrong-code")
    for bad in ("12345", "abcdef", "\u0661\u0662\u0663\u0664\u0665\u0666"):
        answer = client.post("/v1/sessions", json={"code": bad}, headers=_auth("alice"))
        assert answer.status_code == 422, bad


def test_guessing_codes_is_stopped(client: TestClient) -> None:
    right = {_code(i) for i in (-2, -1, 0, 1, 2)}
    wrong = next(c for c in ("000000", "111111", "222222") if c not in right)
    answers = [
        client.post("/v1/sessions", json={"code": wrong}, headers=_auth("alice")).status_code
        for _ in range(FAILURE_BURST + 2)
    ]
    assert answers[0] == 401
    assert answers[-1] == 429
    # Even the right code has to wait now.
    assert (
        client.post("/v1/sessions", json={"code": _code()}, headers=_auth("alice")).status_code
        == 429
    )


def test_an_outage_is_not_a_way_in(client: TestClient, server: fakeredis.FakeServer) -> None:
    server.connected = False
    assert (
        client.post("/v1/sessions", json={"code": _code()}, headers=_auth("alice")).status_code
        == 503
    )
    assert client.get("/v1/cases", headers=_auth("fls_made-up")).status_code == 503
    assert client.get("/v1/cases", headers=_auth("alice")).status_code == 401
    server.connected = True


def test_the_settings_are_checked_at_start() -> None:
    assert build_two_step(Settings(), build_access_policy(Settings())) is None
    unknown = SETTINGS.model_copy(update={"totp_secrets": SecretStr(f"bob:{SECRET}")})
    with pytest.raises(ValueError, match="unknown key"):
        build_two_step(unknown, build_access_policy(unknown))
    assert SECRET not in repr(SETTINGS)
    assert RedisSessionStore(fakeredis.FakeRedis(), "p:").prefix == "p"
