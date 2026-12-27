"""Signed chargeback webhooks (FL-95)."""

from __future__ import annotations

import base64
import json
import time
from collections.abc import Iterator
from typing import Any

import fakeredis
import httpx
import pytest
from fastapi.testclient import TestClient

from fraudlens.adapters.redis_audit_log import RedisAuditLog
from fraudlens.adapters.redis_idempotency import RedisIdempotencyStore
from fraudlens.api.app import create_app
from fraudlens.api.webhook_secret import main
from fraudlens.core.access import FAILURE_BURST, AccessPolicy, KeyRing, generate_key, hash_key
from fraudlens.core.flags import WEBHOOKS
from fraudlens.core.webhooks import InvalidSignatureError, WebhookVerifier, new_secret, sign
from tests.serving.conftest import ServiceFactory
from tests.serving.test_api import BODY

PATH = "/v1/webhooks/chargebacks"
KEY = generate_key()
OLD, NEW = new_secret(), new_secret()
EVENT: dict[str, Any] = {
    "type": "chargeback.resolved",
    "data": {"transaction_id": 1, "is_fraud": True, "labelled_at": "2026-12-17T09:30:00Z"},
}


def _send(
    client: TestClient,
    event: object = EVENT,
    *,
    secret: str = NEW,
    message_id: str = "msg_1",
    at: int | None = None,
    tamper: bytes = b"",
) -> httpx.Response:
    body = json.dumps(event).encode()
    sent_at = int(time.time()) if at is None else at
    headers = {
        "content-type": "application/json",
        "webhook-id": message_id,
        "webhook-timestamp": str(sent_at),
        "webhook-signature": sign(secret, message_id, sent_at, body),
    }
    answer: httpx.Response = client.post(PATH, content=body + tamper, headers=headers)
    return answer


@pytest.fixture
def client(make_service: ServiceFactory) -> Iterator[TestClient]:
    redis = fakeredis.FakeRedis(decode_responses=True)
    app = create_app(
        make_service,
        access=AccessPolicy(required=True, keyring=KeyRing.parse(f"ops:admin:{hash_key(KEY)}")),
        audit=RedisAuditLog(redis, "audit"),
        idempotency=RedisIdempotencyStore(redis, "t"),
        webhooks=WebhookVerifier.parse(f"{NEW}, {OLD}"),
    )
    with TestClient(app) as test_client:
        auth = {"authorization": f"Bearer {KEY}"}
        assert test_client.post("/v1/score", json=BODY, headers=auth).status_code == 200
        yield test_client


def test_while_switched_off_the_provider_is_told_to_send_it_again(client: TestClient) -> None:
    auth = {"authorization": f"Bearer {KEY}"}
    flag = f"/v1/flags/{WEBHOOKS}"
    assert client.put(flag, json={"percentage": 0}, headers=auth).status_code == 200
    refused = _send(client)
    assert (refused.status_code, refused.headers["retry-after"]) == (503, "3600")
    assert client.delete(flag, headers=auth).status_code == 200
    assert _send(client).json()["status"] == "recorded"


def _trail(client: TestClient) -> list[dict[str, Any]]:
    answer = client.get("/v1/audit", headers={"authorization": f"Bearer {KEY}"}).json()
    entries: list[dict[str, Any]] = answer["entries"]
    return entries


def test_the_signature_is_the_one_of_standard_webhooks() -> None:
    """The example of the Standard Webhooks specification."""
    secret = "MfKQ9r8GKYqrTwjUPD8ILPZIo2LaLaSw"  # noqa: S105 - published in the spec
    body = b'{"test": 2432232314}'
    signature = sign(secret, "msg_p5jXN8AQM9LWM0D4loKWxJek", 1614265330, body)
    assert signature == "v1,g0hM9SsE+OTPJTGt/tmIKtSyZlE3uFJELVlNIOLJ1OE="


def test_a_signed_chargeback_records_the_label_once(client: TestClient) -> None:
    first = _send(client)
    assert first.status_code == 200, first.text
    assert first.json()["status"] == "recorded"
    again = _send(client)  # the provider did not see our answer
    assert again.json() == first.json()
    assert again.headers["idempotency-replayed"] == "true"
    assert _send(client, message_id="msg_2").json()["status"] == "already_labelled"
    labels = [e for e in _trail(client) if e["action"] == "label"]
    assert [(e["actor"], e["source"], e["recorded"]) for e in labels] == [
        ("webhook", "webhook", False),
        ("webhook", "webhook", True),
    ]


def test_what_is_not_signed_by_the_provider_is_refused(client: TestClient) -> None:
    now = int(time.time())
    for answer in (
        client.post(PATH, json=EVENT),
        client.post(PATH, json=EVENT, headers={"authorization": f"Bearer {KEY}"}),
        _send(client, secret=new_secret()),
        _send(client, tamper=b" "),
        _send(client, at=now - 600),
        _send(client, at=now + 600),
        _send(client, message_id="msg 1"),
    ):
        assert answer.status_code == 401, answer.text
        assert answer.json()["type"] == "/problems/invalid-signature"
    trail = _trail(client)
    assert {e["reason"] for e in trail} == {"invalid-signature"}
    assert _send(client).json()["status"] == "recorded"  # nothing was recorded before


def test_a_secret_can_be_replaced_without_a_gap(client: TestClient) -> None:
    assert _send(client, secret=OLD).status_code == 200
    assert _send(client, secret=NEW, message_id="msg_2").status_code == 200


def test_other_events_and_unknown_payments(client: TestClient) -> None:
    assert _send(client, {"type": "payout.paid", "data": {"x": 1}}).json()["status"] == "ignored"
    unknown = {**EVENT, "data": {**EVENT["data"], "transaction_id": 404}}
    assert _send(client, unknown, message_id="msg_2").status_code == 404
    wrong = {**EVENT, "data": {"transaction_id": "1"}}
    refused = _send(client, wrong, message_id="msg_3")
    assert refused.status_code == 422
    assert ["body", "data", "is_fraud"] in [e["loc"] for e in refused.json()["errors"]]
    assert _send(client, [1], message_id="msg_4").status_code == 422


def test_forgers_are_locked_out(client: TestClient) -> None:
    answers = [_send(client, secret=new_secret()).status_code for _ in range(FAILURE_BURST + 2)]
    assert answers[0] == 401
    assert answers[-1] == 429


def test_webhooks_are_off_without_a_secret(make_service: ServiceFactory) -> None:
    with TestClient(create_app(make_service)) as client:
        assert _send(client).status_code == 404


def test_secrets_are_checked_when_they_are_read(capsys: pytest.CaptureFixture[str]) -> None:
    assert WebhookVerifier.parse(" ,\n") is None
    with pytest.raises(ValueError, match="base64"):
        WebhookVerifier.parse("whsec_???")
    with pytest.raises(ValueError, match="at least 24 bytes"):
        WebhookVerifier.parse("whsec_" + base64.b64encode(b"short").decode())
    assert main() == 0
    made = capsys.readouterr().out.strip().splitlines()[-1].strip()
    verifier = WebhookVerifier.parse(made)
    assert verifier is not None
    assert "keys" not in repr(verifier)
    with pytest.raises(InvalidSignatureError, match="does not match"):
        verifier.verify(b"", message_id="a", timestamp="1", signature="v1,é v2,x", now=1)
