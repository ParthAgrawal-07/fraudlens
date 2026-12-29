"""Signed webhooks (FL-95, ADR-0035): is this really from the payment provider?

The signature follows Standard Webhooks (standardwebhooks.com), which many providers and
libraries speak: HMAC-SHA256 over ``<id>.<timestamp>.<body>`` with a shared secret, sent as
``webhook-signature: v1,<base64>``. The body is the exact bytes received, before parsing.
"""

from __future__ import annotations

import base64
import binascii
import hashlib
import hmac
import re
import secrets
from collections.abc import Sequence
from dataclasses import dataclass, field

SECRET_PREFIX = "whsec_"  # noqa: S105 - the prefix secret scanners look for, not a secret
#: Seconds a webhook's timestamp may be off, so a recorded one cannot be sent again later.
TOLERANCE_S = 300
MIN_SECRET_BYTES = 24
_ID = re.compile(r"^[\x21-\x7e]{1,255}$")


class InvalidSignatureError(ValueError):
    """The webhook cannot be trusted; the message says why, without helping a forger."""


def new_secret() -> str:
    return SECRET_PREFIX + base64.b64encode(secrets.token_bytes(32)).decode("ascii")


def _key(secret: str) -> bytes:
    try:
        key = base64.b64decode(secret.removeprefix(SECRET_PREFIX), validate=True)
    except binascii.Error:
        raise ValueError("a webhook secret must be whsec_ and base64") from None
    if len(key) < MIN_SECRET_BYTES:
        raise ValueError(f"a webhook secret must be at least {MIN_SECRET_BYTES} bytes")
    return key


def sign(secret: str, message_id: str, timestamp: int, body: bytes) -> str:
    """The ``webhook-signature`` value a sender puts on a message."""
    return "v1," + _digest(_key(secret), message_id, timestamp, body)


def _digest(key: bytes, message_id: str, timestamp: int, body: bytes) -> str:
    signed = f"{message_id}.{timestamp}.".encode() + body
    return base64.b64encode(hmac.new(key, signed, hashlib.sha256).digest()).decode("ascii")


@dataclass(frozen=True)
class WebhookVerifier:
    """Checks webhooks against every configured secret, so one can replace another without
    a gap: configure both, change the sender, take the old one out."""

    keys: Sequence[bytes] = field(repr=False)
    tolerance_s: int = TOLERANCE_S

    @classmethod
    def parse(cls, spec: str) -> WebhookVerifier | None:
        """From secrets separated by commas or new lines; None when there are none."""
        keys = [_key(raw.strip()) for raw in re.split(r"[,\n]", spec) if raw.strip()]
        return cls(tuple(keys)) if keys else None

    def verify(
        self,
        body: bytes,
        *,
        message_id: str | None,
        timestamp: str | None,
        signature: str | None,
        now: float,
    ) -> None:
        """Raise :class:`InvalidSignatureError` unless the message is signed and recent."""
        if not message_id or not timestamp or not signature:
            raise InvalidSignatureError(
                "Send webhook-id, webhook-timestamp and webhook-signature headers."
            )
        if not _ID.fullmatch(message_id) or not re.fullmatch(r"[0-9]{1,12}", timestamp):
            raise InvalidSignatureError("The webhook-id or webhook-timestamp is malformed.")
        sent_at = int(timestamp)
        offered = [part[3:] for part in signature.split(" ") if part.startswith("v1,")]
        # Every pair is compared, so the time taken does not say which secret matched.
        genuine = False
        for key in self.keys:
            expected = _digest(key, message_id, sent_at, body).encode()
            for value in offered:
                genuine |= hmac.compare_digest(expected, value.encode("utf-8", "replace"))
        if not genuine:
            raise InvalidSignatureError("The signature does not match the body.")
        if abs(now - sent_at) > self.tolerance_s:
            raise InvalidSignatureError(
                f"The timestamp is more than {self.tolerance_s} seconds away from now."
            )
