"""Authentication-only HTTP regression tests, without training or loading a model."""

from __future__ import annotations

from collections.abc import Iterator
from typing import NoReturn

import fakeredis
import pytest
from fastapi.testclient import TestClient

from fraudlens.adapters.redis_sessions import RedisSessionStore
from fraudlens.api.app import create_app
from fraudlens.core.access import FAILURE_BURST, AccessPolicy, KeyRing, generate_key, hash_key
from fraudlens.core.twostep import TwoStep, code_at, new_secret

NOW = 1_800_000_000.0
KEY = generate_key()
SECRET = new_secret()
SPARE_KEY = generate_key()


@pytest.fixture
def client() -> Iterator[TestClient]:
    ring = KeyRing.parse(f"ops:admin:{hash_key(KEY)},spare:admin:{hash_key(SPARE_KEY)}")
    store = RedisSessionStore(fakeredis.FakeRedis(decode_responses=True))
    two_step = TwoStep(ring, {"ops": SECRET}, store, now=lambda: NOW)

    def no_model() -> NoReturn:
        raise AssertionError("authentication routes must not need the model")

    app = create_app(
        no_model,
        access=AccessPolicy(
            required=True,
            keyring=ring,
            admin_second_factor=True,
            auth_failures_per_minute=0.01,
        ),
        two_step=two_step,
    )
    # These routes need no model. Deliberately don't enter TestClient's lifespan.
    test_client = TestClient(app)
    try:
        yield test_client
    finally:
        test_client.close()


def _open(client: TestClient, offset: int = 0) -> str:
    answer = client.post(
        "/v1/sessions",
        headers={"X-API-Key": KEY},
        json={"code": code_at(SECRET, int(NOW // 30) + offset)},
    )
    assert answer.status_code == 201, answer.text
    return str(answer.json()["token"])


def test_session_header_works_across_me_admin_and_logout(client: TestClient) -> None:
    token = _open(client)
    headers = {"X-API-Key": token}
    assert client.get("/v1/me", headers=headers).json()["session"] is True
    assert client.get("/v1/audit", headers=headers).status_code == 200
    assert client.delete("/v1/sessions", headers=headers).status_code == 204
    assert client.get("/v1/me", headers=headers).status_code == 401


def test_end_others_preserves_current_session_from_api_key_header(client: TestClient) -> None:
    active, other = _open(client), _open(client, 1)
    headers = {"X-API-Key": active}
    sessions = client.get("/v1/sessions", headers=headers).json()["sessions"]
    assert sum(session["current"] for session in sessions) == 1
    assert client.post("/v1/sessions/end-others", headers=headers).json() == {"ended": 1}
    assert client.get("/v1/me", headers=headers).status_code == 200
    assert client.get("/v1/me", headers={"X-API-Key": other}).status_code == 401


def test_bearer_credentials_take_precedence_over_api_key_header(client: TestClient) -> None:
    headers = {"Authorization": f"Bearer {SPARE_KEY}", "X-API-Key": _open(client)}
    result = client.get("/v1/me", headers=headers)
    assert result.json()["key_id"] == "spare"
    assert result.json()["session"] is False
    assert client.get("/v1/audit", headers=headers).status_code == 403


def test_invalid_sessions_count_toward_failed_authentication_limit(client: TestClient) -> None:
    headers = {"X-API-Key": "fls_unknown"}
    for _ in range(FAILURE_BURST):
        assert client.get("/v1/me", headers=headers).status_code == 401
    assert client.get("/v1/me", headers=headers).status_code == 429
