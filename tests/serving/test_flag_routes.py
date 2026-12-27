"""Admins turn feature flags, and the API follows (FL-97)."""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass
from typing import Any

import fakeredis
import pytest
from fastapi.testclient import TestClient

from fraudlens.adapters.redis_audit_log import RedisAuditLog
from fraudlens.adapters.redis_errors import RedisErrorTracker
from fraudlens.adapters.redis_flags import RedisFlagStore
from fraudlens.api.app import create_app
from fraudlens.bootstrap import build_flags
from fraudlens.config import Settings
from fraudlens.core.access import AccessPolicy, KeyRing, generate_key, hash_key
from fraudlens.core.flags import (
    CANDIDATE,
    DIRECT_REASONS,
    PAGE_ERRORS,
    WEBHOOKS,
    FeatureFlags,
    catalogue,
)
from fraudlens.core.scoring import ScoringService
from tests.serving.conftest import ServiceFactory
from tests.serving.test_api import BODY

KEYS = {"alice": generate_key(), "ops": generate_key(), "pay": generate_key()}
SPEC = ",".join(
    f"{name}:{role}:{hash_key(KEYS[name])}"
    for name, role in (("alice", "analyst"), ("ops", "admin"), ("pay", "scorer"))
)


def _auth(name: str) -> dict[str, str]:
    return {"authorization": f"Bearer {KEYS[name]}"}


@dataclass
class Api:
    client: TestClient
    redis: fakeredis.FakeRedis

    def turn(self, flag: str, percentage: float, status: int = 200) -> Any:
        answer = self.client.put(
            f"/v1/flags/{flag}", json={"percentage": percentage}, headers=_auth("ops")
        )
        assert answer.status_code == status, answer.text
        return answer.json()


@pytest.fixture
def api(make_service: ServiceFactory) -> Iterator[Api]:
    redis = fakeredis.FakeRedis(server=fakeredis.FakeServer(), decode_responses=True)
    flags = FeatureFlags(catalogue(direct_reasons=False), RedisFlagStore(redis, "t"))

    def factory() -> ScoringService:
        service = make_service()
        service.flags = flags
        return service

    app = create_app(
        factory,
        access=AccessPolicy(required=True, keyring=KeyRing.parse(SPEC)),
        audit=RedisAuditLog(redis, "audit"),
        errors=RedisErrorTracker(redis, "t"),
        flags=flags,
    )
    with TestClient(app) as client:
        yield Api(client, redis)


def test_an_admin_turns_a_flag_and_takes_it_back(api: Api) -> None:
    listed = api.client.get("/v1/flags", headers=_auth("ops")).json()["flags"]
    assert [flag["name"] for flag in listed] == [DIRECT_REASONS, PAGE_ERRORS]
    assert listed[0]["percentage"] == 0
    assert listed[0]["changed_by"] is None

    turned = api.turn(DIRECT_REASONS, 25)
    assert (turned["percentage"], turned["default"], turned["changed_by"]) == (25, 0, "ops")
    back = api.client.delete(f"/v1/flags/{DIRECT_REASONS}", headers=_auth("ops")).json()
    assert (back["percentage"], back["changed_by"]) == (0, None)

    trail = api.client.get("/v1/audit?action=flag_changed", headers=_auth("ops")).json()["entries"]
    assert [(e["actor"], e["flag"], float(e["from"]), float(e["to"])) for e in trail] == [
        ("ops", DIRECT_REASONS, 25, 0),
        ("ops", DIRECT_REASONS, 0, 25),
    ]


@pytest.mark.parametrize("name", ["alice", "pay"])
def test_only_an_admin_may(api: Api, name: str) -> None:
    path = f"/v1/flags/{PAGE_ERRORS}"
    assert api.client.get("/v1/flags", headers=_auth(name)).status_code == 403
    assert api.client.put(path, json={"percentage": 0}, headers=_auth(name)).status_code == 403
    assert api.client.delete(path, headers=_auth(name)).status_code == 403
    assert api.redis.hgetall("t:flags") == {}


def test_what_a_flag_cannot_be(api: Api) -> None:
    assert "either off" in api.turn(PAGE_ERRORS, 50, status=422)["detail"]
    api.turn(PAGE_ERRORS, 101, status=422)
    api.turn(CANDIDATE, 50, status=404)


def test_scoring_follows_the_flag(api: Api) -> None:
    def score(number: int) -> Any:
        body = {**BODY, "transaction_id": number, "user_key": f"card-{number}"}
        answer = api.client.post("/v1/score", json=body, headers=_auth("pay"))
        assert answer.status_code == 200, answer.text
        return answer.json()

    assert "occlusion" not in score(1)["explanation_model"]
    api.turn(DIRECT_REASONS, 100)
    assert "occlusion" in score(2)["explanation_model"]


def test_page_errors_can_be_switched_off(api: Api) -> None:
    api.turn(PAGE_ERRORS, 0)
    headers = {"sec-fetch-site": "same-origin"}
    sent = api.client.post("/v1/client-errors", json={"message": "x"}, headers=headers)
    assert sent.status_code == 204
    counted = api.client.app.state.metrics.errors.labels("browser")._value.get()  # type: ignore[attr-defined]
    assert counted == 0


def test_the_settings_decide_which_flags_there_are() -> None:
    redis = fakeredis.FakeRedis(decode_responses=True)

    def names(**settings: Any) -> dict[str, float]:
        flags = build_flags(Settings(_env_file=None, **settings), redis)  # type: ignore[call-arg]
        return {name: flag.default for name, flag in flags.flags.items()}

    assert names() == {DIRECT_REASONS: 0, PAGE_ERRORS: 100}
    assert names(optimizations="microbatch") == {PAGE_ERRORS: 100}
    assert names(
        explanations="direct",
        candidate_dir="somewhere",
        ab_treatment_share=0.25,
        webhook_secrets="whatever",
    ) == {CANDIDATE: 25, DIRECT_REASONS: 100, PAGE_ERRORS: 100, WEBHOOKS: 100}
