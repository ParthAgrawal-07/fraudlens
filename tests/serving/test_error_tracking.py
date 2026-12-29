"""Unexpected errors end up in one list an admin can read (FL-96)."""

from __future__ import annotations

import logging
import time
from collections.abc import Iterator
from typing import Any

import fakeredis
import pytest
from fastapi.testclient import TestClient

from fraudlens.adapters.redis_audit_log import RedisAuditLog
from fraudlens.adapters.redis_errors import RedisErrorTracker
from fraudlens.api.app import create_app
from fraudlens.core.access import AccessPolicy, KeyRing, generate_key, hash_key
from fraudlens.core.scoring import ScoringService
from tests.serving.conftest import ServiceFactory
from tests.serving.test_api import BODY

KEYS = {"alice": generate_key(), "ops": generate_key()}
SPEC = f"alice:analyst:{hash_key(KEYS['alice'])},ops:admin:{hash_key(KEYS['ops'])}"
OURS = {"sec-fetch-site": "same-origin"}


def _auth(name: str) -> dict[str, str]:
    return {"authorization": f"Bearer {KEYS[name]}"}


@pytest.fixture
def server() -> fakeredis.FakeServer:
    return fakeredis.FakeServer()


@pytest.fixture
def client(make_service: ServiceFactory, server: fakeredis.FakeServer) -> Iterator[TestClient]:
    redis = fakeredis.FakeRedis(server=server, decode_responses=True)

    def factory() -> ScoringService:
        service = make_service()

        def broken(_: object) -> None:
            raise ZeroDivisionError("a bug")

        service.score = broken  # type: ignore[assignment, method-assign]
        return service

    app = create_app(
        factory,
        access=AccessPolicy(required=True, keyring=KeyRing.parse(SPEC)),
        audit=RedisAuditLog(redis, "audit"),
        errors=RedisErrorTracker(redis, "t"),
        build="abc123",
    )
    with TestClient(app, raise_server_exceptions=False) as test_client:
        yield test_client


def _errors(client: TestClient, count: int) -> list[dict[str, Any]]:
    """The list, once the background thread has stored ``count`` groups."""
    deadline = time.monotonic() + 5
    while True:
        answer = client.get("/v1/errors", headers=_auth("ops"))
        assert answer.status_code == 200, answer.text
        errors: list[dict[str, Any]] = answer.json()["errors"]
        if len(errors) == count or time.monotonic() > deadline:
            return errors
        time.sleep(0.02)


def test_a_failed_request_is_reported_once_with_a_count(client: TestClient) -> None:
    for i in (1, 2):
        answer = client.post(
            "/v1/score", json=BODY, headers={**_auth("ops"), "x-request-id": f"req-{i}"}
        )
        assert answer.status_code == 500
        assert "a bug" not in answer.text
    deadline = time.monotonic() + 5
    while (error := _errors(client, 1)[0])["count"] < 2 and time.monotonic() < deadline:
        time.sleep(0.02)
    assert (error["type"], error["message"], error["count"]) == ("ZeroDivisionError", "a bug", 2)
    assert (error["path"], error["request_id"]) == ("/v1/score", "req-2")
    assert error["last_build"] == "abc123"
    assert "ZeroDivisionError: a bug" in error["trace"]
    metrics = client.get("/metrics", headers=_auth("ops")).text
    assert 'fraudlens_errors_total{kind="server"} 2.0' in metrics

    path = f"/v1/errors/{error['fingerprint']}"
    assert client.delete(path, headers=_auth("alice")).status_code == 403
    assert client.delete(path, headers=_auth("ops")).status_code == 204
    assert client.delete(path, headers=_auth("ops")).status_code == 404
    assert _errors(client, 0) == []
    trail = client.get("/v1/audit?action=error_resolved", headers=_auth("ops")).json()["entries"]
    assert [e["actor"] for e in trail] == ["ops"]


def test_expected_refusals_are_not_errors(client: TestClient) -> None:
    assert client.post("/v1/score", json={}, headers=_auth("ops")).status_code == 422
    assert client.get("/nothing").status_code == 404
    assert client.get("/v1/errors", headers=_auth("alice")).status_code == 403
    assert client.get("/v1/errors").status_code == 401
    assert 'fraudlens_errors_total{kind="server"} 0.0' in (
        client.get("/metrics", headers=_auth("ops")).text
    )


def test_background_failures_are_reported_too(client: TestClient) -> None:
    try:
        raise LookupError("no such candidate")
    except LookupError:
        logging.getLogger("fraudlens.core.scoring").exception("candidate unavailable")
    (error,) = _errors(client, 1)
    assert error["type"] == "LookupError"
    assert error["request_id"] == ""


def test_pages_report_their_script_errors(client: TestClient) -> None:
    body = {"type": "TypeError", "message": "x is null", "where": "ui.js:10", "page": "/"}
    assert client.post("/v1/client-errors", json=body).status_code == 403
    other = {"sec-fetch-site": "cross-site"}
    assert client.post("/v1/client-errors", json=body, headers=other).status_code == 403
    assert client.post("/v1/client-errors", json=body, headers=OURS).status_code == 204
    (error,) = _errors(client, 1)
    assert (error["kind"], error["where"], error["path"]) == ("browser", "ui.js:10", "/")
    long = {"message": "x" * 2001}
    assert client.post("/v1/client-errors", json=long, headers=OURS).status_code == 422


def test_reports_are_limited_per_address(make_service: ServiceFactory) -> None:
    app = create_app(make_service, access=AccessPolicy(rate_per_minute=1, burst=2))
    with TestClient(app) as client:
        answers = [
            client.post("/v1/client-errors", json={"message": "x"}, headers=OURS).status_code
            for _ in range(3)
        ]
        assert answers == [204, 204, 429]
        assert client.get("/metrics").text.count('fraudlens_errors_total{kind="browser"} 2.0') == 1


def test_a_store_that_is_down_costs_nothing_but_the_report(
    client: TestClient, server: fakeredis.FakeServer, caplog: pytest.LogCaptureFixture
) -> None:
    server.connected = False
    with caplog.at_level(logging.WARNING, "fraudlens.api.errors"):
        answer = client.post("/v1/client-errors", json={"message": "x"}, headers=OURS)
        assert answer.status_code == 204
        deadline = time.monotonic() + 5
        while "not stored" not in caplog.text and time.monotonic() < deadline:
            time.sleep(0.02)
    assert "error report not stored" in caplog.text
    server.connected = True
    assert _errors(client, 0) == []


def test_a_failed_start_is_reported() -> None:
    redis = fakeredis.FakeRedis(decode_responses=True)

    def factory() -> ScoringService:
        raise FileNotFoundError("no bundle")

    tracker = RedisErrorTracker(redis, "t")
    with pytest.raises(FileNotFoundError), TestClient(create_app(factory, errors=tracker)):
        pass
    assert [g.latest.type for g in tracker.recent(5)] == ["FileNotFoundError"]
    assert not [
        h for h in logging.getLogger("fraudlens").handlers if type(h).__name__ == "ErrorCollector"
    ]


def test_without_a_tracker_the_list_says_so(make_service: ServiceFactory) -> None:
    with TestClient(create_app(make_service)) as client:
        assert client.get("/v1/errors").json() == {"enabled": False, "errors": []}
