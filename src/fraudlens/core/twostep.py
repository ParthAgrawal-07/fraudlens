"""A second factor for the keys people use: one-time codes and sessions (FL-94, ADR-0034).

An API key alone opens the analyst dashboard, so a copied key is enough to read payments
and record labels. A key with a TOTP secret (RFC 6238, what authenticator apps speak) only
opens a session, together with the code its owner's phone shows right now. Requests then
carry the session's token. Framework-free: the store is a port and the time is passed in.
"""

from __future__ import annotations

import base64
import binascii
import hashlib
import hmac
import re
import secrets
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Protocol
from urllib.parse import quote

from fraudlens.core.access import KeyRing, Principal

STEP_S = 30
DIGITS = 6
#: Codes accepted before and after the current one, for a phone whose clock is a bit off.
DRIFT = 1
MIN_SECRET_BYTES = 16
SESSION_PREFIX = "fls_"
#: Characters of a session's name that name it to its owner.
PUBLIC_ID = 16


@dataclass(frozen=True, slots=True)
class Session:
    """One signed-in device, as its owner sees it in the list (FL-104). Times are Unix
    seconds; ``client`` is the network address it signed in from."""

    name: str
    device: str
    client: str
    opened_at: float
    seen_at: float
    ends_at: float

    @property
    def public_id(self) -> str:
        """Enough of the name to point at one session. The name is a hash of the token, so
        neither opens anything."""
        return self.name[:PUBLIC_ID]


class SessionStore(Protocol):
    def open(self, owner: str, session: Session, ttl_s: int) -> None:
        """Remember a session for ``ttl_s`` seconds."""
        ...

    def owner(self, name: str) -> str | None:
        """The session's owner, or None when it is unknown or over."""
        ...

    def close(self, name: str) -> None: ...

    def seen(self, key_id: str, name: str, now: float) -> None:
        """Note that a session was used (at most once a minute is enough)."""
        ...

    def sessions(self, key_id: str) -> Sequence[Session]:
        """The sessions of one key that are still open."""
        ...

    def spend(self, code: str, ttl_s: int) -> bool:
        """Mark a one-time code as used; False if it already was."""
        ...


def new_secret() -> str:
    """A random 160-bit secret in base32, the length RFC 4226 recommends."""
    return base64.b32encode(secrets.token_bytes(20)).decode("ascii")


def enrolment_uri(key_id: str, secret: str, issuer: str = "FraudLens") -> str:
    """What an authenticator app reads (as a link or a QR code) to add the account."""
    return (
        f"otpauth://totp/{quote(issuer)}:{quote(key_id)}?secret={secret}"
        f"&issuer={quote(issuer)}&digits={DIGITS}&period={STEP_S}"
    )


def _decode(secret: str) -> bytes:
    clean = re.sub(r"[\s-]", "", secret).upper().rstrip("=")
    try:
        return base64.b32decode(clean + "=" * (-len(clean) % 8))
    except binascii.Error:
        raise ValueError("a second-factor secret must be base32") from None


def code_at(secret: str, counter: int) -> str:
    """The code for one 30-second step (RFC 4226, HMAC-SHA1)."""
    digest = hmac.new(_decode(secret), counter.to_bytes(8, "big"), hashlib.sha1).digest()
    offset = digest[-1] & 0x0F
    number = int.from_bytes(digest[offset : offset + 4], "big") & 0x7FFFFFFF
    return str(number % 10**DIGITS).zfill(DIGITS)


def matching_step(secret: str, code: str, now: float) -> int | None:
    """The step whose code this is, near ``now``, or None. Every step is compared, so the
    time taken does not say which one matched."""
    current = int(now // STEP_S)
    found = None
    for counter in range(current - DRIFT, current + DRIFT + 1):
        if hmac.compare_digest(code_at(secret, counter), code):
            found = counter
    return found


def parse_secrets(spec: str) -> dict[str, str]:
    """Read ``id:secret`` entries separated by commas or new lines."""
    found: dict[str, str] = {}
    for raw in re.split(r"[,\n]", spec):
        entry = raw.strip()
        if not entry:
            continue
        key_id, separator, secret = (p.strip() for p in entry.partition(":"))
        if not separator or not key_id:
            raise ValueError("each second-factor entry must be id:secret")
        if key_id in found:
            raise ValueError(f"key {key_id!r} has two second-factor secrets")
        if len(_decode(secret)) < MIN_SECRET_BYTES:
            raise ValueError(f"key {key_id!r}: the second-factor secret is too short")
        found[key_id] = secret
    return found


@dataclass(frozen=True)
class TwoStep:
    """The keys that need a second factor, and the sessions they opened."""

    keyring: KeyRing
    secrets: Mapping[str, str] = field(repr=False)
    store: SessionStore
    ttl_s: int = 8 * 3600
    now: Callable[[], float] = time.time

    def __post_init__(self) -> None:
        for key_id in self.secrets:
            if self.keyring.principal(key_id) is None:
                raise ValueError(f"the second factor names an unknown key {key_id!r}")
        if self.ttl_s < 1:
            raise ValueError("a session must last at least a second")

    def covers(self, principal: Principal) -> bool:
        return principal.key_id in self.secrets

    def open(
        self, principal: Principal, code: str, *, device: str = "", client: str = ""
    ) -> str | None:
        """A new session's token, or None when the code is wrong or was used before."""
        now = self.now()
        step = matching_step(self.secrets[principal.key_id], code, now)
        if step is None or not self.store.spend(
            f"{principal.key_id}:{step}", STEP_S * (2 * DRIFT + 1)
        ):
            return None
        token = SESSION_PREFIX + secrets.token_urlsafe(32)
        session = Session(_name(token), device, client, now, now, now + self.ttl_s)
        self.store.open(self._owner(principal.key_id), session, self.ttl_s)
        return token

    def resume(self, token: str) -> Principal | None:
        """Who a session belongs to, or None when it is over. Changing a key, its role or its
        secret ends its sessions, because they are part of what the store remembers."""
        name = _name(token)
        owner = self.store.owner(name)
        if owner is None:
            return None
        key_id = owner.partition(":")[0]
        if key_id not in self.secrets or not hmac.compare_digest(owner, self._owner(key_id)):
            return None
        self.store.seen(key_id, name, self.now())
        return self.keyring.principal(key_id)

    def close(self, token: str) -> None:
        self.store.close(_name(token))

    def devices(self, principal: Principal, token: str | None) -> list[tuple[Session, bool]]:
        """The key's open sessions, the last used first, and whether each is ``token``'s."""
        current = _name(token) if token else None
        found = sorted(self.store.sessions(principal.key_id), key=lambda s: -s.seen_at)
        return [(session, session.name == current) for session in found]

    def close_devices(
        self, principal: Principal, token: str | None, public_id: str | None = None
    ) -> int:
        """End the session called ``public_id``, or without one every session but
        ``token``'s. Only the principal's own sessions are looked at."""
        ended = 0
        for session, current in self.devices(principal, token):
            if session.public_id == public_id if public_id else not current:
                self.store.close(session.name)
                ended += 1
        return ended

    def _owner(self, key_id: str) -> str:
        key = self.keyring.get(key_id)
        if key is None:
            return ""
        print_of = hashlib.sha256(
            f"{key.role.value}:{key.sha256}:{self.secrets[key_id]}".encode()
        ).hexdigest()
        return f"{key_id}:{print_of}"


def _name(token: str) -> str:
    """Sessions are stored under the hash of their token, like keys are configured."""
    return hashlib.sha256(token.encode()).hexdigest()
