"""Sessions over HTTP: a key with a second factor (FL-94)."""

from __future__ import annotations

import time
from collections.abc import Iterator
from typing import Any

import fakeredis
import pytest
from fastapi.testclient import TestClient
from pydantic import SecretStr

from fraudlens.adapters.redis_audit_log import RedisAuditLog
from fraudlens.adapters.redis_cases import RedisCaseStore
from fraudlens.adapters.redis_sessions import RedisSessionStore
from fraudlens.api.app import create_app
from fraudlens.api.security import describe_device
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
    assert refused.json()["type"] == "/problems/key-or-code"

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
    assert (again.status_code, again.json()["type"]) == (401, "/problems/sign-in-failed")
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


def _same(answer: Any) -> tuple[Any, ...]:
    """What a caller can compare; the request id differs every time."""
    body = {k: v for k, v in answer.json().items() if k != "request_id"}
    return answer.status_code, body, answer.headers.get("www-authenticate")


def test_a_failed_sign_in_does_not_say_which_part_was_wrong(client: TestClient) -> None:
    right = {_code(i) for i in (-1, 0, 1)}
    wrong = next(c for c in ("000000", "111111") if c not in right)
    answers = [
        client.post("/v1/sessions", json={"code": wrong}, headers=_auth(key))
        for key in ("alice", "flk_made-up")
    ]
    assert _same(answers[0]) == _same(answers[1])
    # Nor does a data route tell a wrong key from a right one without its code.
    answers = [client.get("/v1/cases", headers=_auth(key)) for key in ("alice", "flk_made-up")]
    assert _same(answers[0]) == _same(answers[1])
    # The trail says which it was, for whoever looks into it.
    trail = client.get("/v1/audit", headers=_auth("ops")).json()["entries"]
    assert {("wrong-code", "alice"), ("wrong-key", None)} <= {
        (e.get("reason"), e.get("actor")) for e in trail
    }


def _sign_in(client: TestClient, offset: int, agent: str) -> str:
    opened = client.post(
        "/v1/sessions",
        json={"code": _code(offset)},
        headers={**_auth("alice"), "user-agent": agent},
    )
    assert opened.status_code == 201, opened.text
    return str(opened.json()["token"])


PHONE = "Mozilla/5.0 (iPhone; CPU iPhone OS 19_0 like Mac OS X) Version/19.0 Safari/604.1"
LAPTOP = "Mozilla/5.0 (Windows NT 10.0; Win64; x64) Chrome/143.0 Safari/537.36"


def test_the_owner_sees_and_ends_the_devices_signed_in(client: TestClient) -> None:
    phone, laptop = _sign_in(client, 0, PHONE), _sign_in(client, 1, LAPTOP)
    listed = client.get("/v1/sessions", headers=_auth(laptop)).json()["sessions"]
    assert {s["device"]: s["current"] for s in listed} == {
        "Safari on iPhone": False,
        "Chrome on Windows": True,
    }
    assert phone not in str(listed)
    assert laptop not in str(listed)

    assert client.get("/v1/sessions", headers=_auth("ops")).json() == {"sessions": []}
    other = next(s["id"] for s in listed if not s["current"])
    # Another key cannot end it, and an id that is none of its own is a 404.
    assert client.delete(f"/v1/sessions/{other}", headers=_auth("ops")).status_code == 404
    assert client.delete(f"/v1/sessions/{other}", headers=_auth(laptop)).status_code == 204
    assert client.get("/v1/cases", headers=_auth(phone)).status_code == 401
    assert client.get("/v1/cases", headers=_auth(laptop)).status_code == 200
    assert len(client.get("/v1/sessions", headers=_auth(laptop)).json()["sessions"]) == 1

    again = _sign_in(client, -1, PHONE)
    ended = client.post("/v1/sessions/end-others", headers=_auth(laptop))
    assert ended.json() == {"ended": 1}
    assert client.get("/v1/cases", headers=_auth(again)).status_code == 401
    trail = client.get("/v1/audit?action=sessions_ended", headers=_auth("ops")).json()["entries"]
    assert [e["actor"] for e in trail] == ["alice", "alice"]


def test_a_key_can_ask_who_it_is(client: TestClient) -> None:
    scorer = client.get("/v1/me", headers=_auth("payments")).json()
    assert scorer == {
        "key_id": "payments",
        "role": "scorer",
        "permissions": ["score"],
        "session": False,
    }
    assert client.get("/v1/me", headers=_auth(_sign_in(client, 0, PHONE))).json()["session"]
    assert client.get("/v1/me").status_code == 401


@pytest.mark.parametrize(
    ("agent", "device"),
    [
        (PHONE, "Safari on iPhone"),
        (LAPTOP, "Chrome on Windows"),
        (LAPTOP + " Edg/143.0", "Edge on Windows"),
        ("curl/8.9.1", "curl"),
        ("", "Unknown device"),
    ],
)
def test_a_device_has_a_name_people_know(agent: str, device: str) -> None:
    assert describe_device(agent) == device


def _gated(make_service: ServiceFactory, **changes: Any) -> TestClient:
    settings = SETTINGS.model_copy(
        update={"totp_secrets": SecretStr(f"alice:{SECRET},ops:{SECRET}"), **changes}
    )
    access = build_access_policy(settings)
    redis = fakeredis.FakeRedis(decode_responses=True)
    app = create_app(
        make_service,
        access=access,
        audit=RedisAuditLog(redis, "audit"),
        two_step=build_two_step(settings, access, redis),
    )
    return TestClient(app, client=("203.0.113.7", 1234))


def test_the_admin_routes_can_be_kept_to_a_network(make_service: ServiceFactory) -> None:
    keys = {"totp_secrets": SecretStr("")}
    with _gated(make_service, admin_networks="10.0.0.0/8", **keys) as client:
        refused = client.get("/v1/audit", headers=_auth("ops"))
        assert (refused.status_code, refused.json()["type"]) == (403, "/problems/admin-network")
        assert client.post("/v1/score", json=BODY, headers=_auth("payments")).status_code == 200
    with _gated(make_service, admin_networks="10.0.0.0/8, 203.0.113.0/24", **keys) as client:
        assert client.get("/v1/audit", headers=_auth("ops")).status_code == 200


def test_the_admin_routes_can_need_a_code(make_service: ServiceFactory) -> None:
    # A second admin key that has no second factor would otherwise be the way around it.
    spec = f"{SPEC},spare:admin:{hash_key('flk_spare')}"
    with _gated(make_service, admin_second_factor=True, api_keys=spec) as client:
        refused = client.get("/v1/audit", headers=_auth("flk_spare"))
        assert (refused.status_code, refused.json()["type"]) == (403, "/problems/admin-code")
        opened = client.post("/v1/sessions", json={"code": _code()}, headers=_auth("ops"))
        token = opened.json()["token"]
        assert client.get("/v1/audit", headers=_auth(token)).status_code == 200


def test_a_gate_nobody_could_pass_is_refused_at_start() -> None:
    lonely = SETTINGS.model_copy(update={"admin_second_factor": True})  # only alice has one
    with pytest.raises(ValueError, match="admin key"):
        build_two_step(lonely, build_access_policy(lonely))
    with pytest.raises(ValueError, match="FRAUDLENS_ADMIN_NETWORKS"):
        build_access_policy(SETTINGS.model_copy(update={"admin_networks": "home"}))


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
