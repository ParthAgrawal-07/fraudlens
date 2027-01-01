"""API keys, roles and permissions (FL-72, ADR-0023).

Framework-free: the API layer reads the key from a header and asks a :class:`KeyRing`
who it belongs to and what that principal may do. Only SHA-256 hashes of the keys are
configured, so the environment, logs and this module never hold a usable secret.
"""

from __future__ import annotations

import hashlib
import hmac
import ipaddress
import re
import secrets
from collections.abc import Sequence
from dataclasses import dataclass, field
from enum import StrEnum

Network = ipaddress.IPv4Network | ipaddress.IPv6Network


def parse_networks(spec: str) -> tuple[Network, ...]:
    """Read addresses and CIDR ranges separated by commas or new lines (FL-104)."""
    entries = [part.strip() for part in re.split(r"[,\n]", spec) if part.strip()]
    try:
        return tuple(ipaddress.ip_network(entry) for entry in entries)
    except ValueError as error:
        raise ValueError(f"FRAUDLENS_ADMIN_NETWORKS: {error}") from None


class Permission(StrEnum):
    SCORE = "score"  # POST /v1/score
    LABEL = "label"  # POST /v1/labels
    INVESTIGATE = "investigate"  # read scored transactions, cases and trends
    METRICS = "metrics"  # GET /metrics
    AUDIT = "audit"  # GET /v1/audit (FL-73)
    CONFIGURE = "configure"  # read and turn feature flags (FL-97)


class Role(StrEnum):
    SCORER = "scorer"  # a payment system: scores, nothing else
    LABELLER = "labeller"  # a chargeback feed: confirms labels, nothing else
    ANALYST = "analyst"  # a fraud analyst: investigates and labels
    MONITOR = "monitor"  # Prometheus: reads metrics
    ADMIN = "admin"  # everything


ROLE_PERMISSIONS: dict[Role, frozenset[Permission]] = {
    Role.SCORER: frozenset({Permission.SCORE}),
    Role.LABELLER: frozenset({Permission.LABEL}),
    Role.ANALYST: frozenset({Permission.INVESTIGATE, Permission.LABEL}),
    Role.MONITOR: frozenset({Permission.METRICS}),
    Role.ADMIN: frozenset(Permission),
}

#: FL-104: what only an administrator does: the audit trail, errors, dead letters and flags.
#: Metrics are not among them, because a monitor reads those from its own address.
ADMIN_PERMISSIONS = frozenset({Permission.AUDIT, Permission.CONFIGURE})

#: Key ids are logged and used as rate-limit buckets, so they are short and plain.
KEY_ID = re.compile(r"^[a-z0-9][a-z0-9_-]{0,31}$")
_HASH = re.compile(r"^[0-9a-f]{64}$")
#: Generated keys carry this prefix so secret scanners and people recognise them.
KEY_PREFIX = "flk_"
#: Wrong keys an address may send at once, before auth_failures_per_minute applies.
FAILURE_BURST = 10


def hash_key(key: str) -> str:
    """The SHA-256 hex digest that is configured in place of ``key``."""
    return hashlib.sha256(key.encode("utf-8")).hexdigest()


def generate_key() -> str:
    """A new random API key (256 bits)."""
    return KEY_PREFIX + secrets.token_urlsafe(32)


@dataclass(frozen=True, slots=True)
class Principal:
    """Who made a request. ``key_id`` is ``anonymous`` when authentication is off."""

    key_id: str
    role: Role
    authenticated: bool

    @property
    def permissions(self) -> frozenset[Permission]:
        return ROLE_PERMISSIONS[self.role]

    def may(self, permission: Permission) -> bool:
        return permission in self.permissions


ANONYMOUS = Principal("anonymous", Role.ADMIN, authenticated=False)


@dataclass(frozen=True, slots=True)
class ApiKey:
    key_id: str
    role: Role
    sha256: str
    #: FL-106: this key's own requests a minute; None is the limit every other key has.
    per_minute: float | None = None

    def __post_init__(self) -> None:
        if self.per_minute is not None and not 0 < self.per_minute < float("inf"):
            raise ValueError(f"key {self.key_id!r}: its requests a minute must be positive")
        if not KEY_ID.fullmatch(self.key_id):
            msg = f"key id {self.key_id!r} must be 1-32 lower-case letters, digits, - or _"
            raise ValueError(msg)
        if not _HASH.fullmatch(self.sha256):
            msg = f"key {self.key_id!r}: the hash must be 64 lower-case hex characters"
            raise ValueError(msg)


@dataclass(frozen=True)
class KeyRing:
    """The configured keys. Lookups compare every hash in constant time."""

    keys: tuple[ApiKey, ...] = ()
    _by_id: dict[str, ApiKey] = field(init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        by_id: dict[str, ApiKey] = {}
        hashes: set[str] = set()
        for key in self.keys:
            if key.key_id in by_id:
                msg = f"key id {key.key_id!r} is configured twice"
                raise ValueError(msg)
            if key.sha256 in hashes:
                msg = f"key {key.key_id!r} has the same hash as another key"
                raise ValueError(msg)
            by_id[key.key_id] = key
            hashes.add(key.sha256)
        object.__setattr__(self, "_by_id", by_id)

    @classmethod
    def parse(cls, spec: str) -> KeyRing:
        """Read ``id:role:sha256`` entries separated by commas or new lines. A fourth part
        is the key's own requests a minute (FL-106)."""
        keys: list[ApiKey] = []
        for raw in re.split(r"[,\n]", spec):
            entry = raw.strip()
            if not entry:
                continue
            parts = entry.split(":")
            if len(parts) not in (3, 4):
                msg = "each API key entry must be id:role:sha256 or id:role:sha256:per-minute"
                raise ValueError(msg)
            key_id, role, digest, *own = (p.strip() for p in parts)
            try:
                per_minute = float(own[0]) if own else None
            except ValueError:
                raise ValueError(f"key {key_id!r}: requests a minute must be a number") from None
            try:
                parsed_role = Role(role.lower())
            except ValueError:
                known = ", ".join(r.value for r in Role)
                msg = f"key {key_id!r}: unknown role {role!r}; known: {known}"
                raise ValueError(msg) from None
            keys.append(ApiKey(key_id, parsed_role, digest.lower(), per_minute))
        return cls(tuple(keys))

    def __len__(self) -> int:
        return len(self.keys)

    def get(self, key_id: str) -> ApiKey | None:
        return self._by_id.get(key_id)

    def principal(self, key_id: str) -> Principal | None:
        """The principal of a configured key, for a session it opened (FL-94)."""
        key = self.get(key_id)
        return None if key is None else Principal(key.key_id, key.role, authenticated=True)

    def authenticate(self, presented: str) -> Principal | None:
        """The principal for ``presented``, or None when no configured key matches."""
        if not presented or len(presented) > 512:
            return None
        digest = hash_key(presented)
        found: ApiKey | None = None
        for key in self.keys:  # no early exit: timing does not reveal which key matched
            if hmac.compare_digest(digest, key.sha256):
                found = key
        if found is None:
            return None
        return Principal(found.key_id, found.role, authenticated=True)


@dataclass(frozen=True, slots=True)
class AccessPolicy:
    """What the API enforces: authentication on or off, the keys, and the rate limits.

    With ``required`` False every request is the anonymous admin (local development and
    the public demo); the rate limits still apply, by client address.
    """

    required: bool = False
    keyring: KeyRing = field(default_factory=KeyRing)
    rate_per_minute: float = 600.0
    burst: int = 60
    auth_failures_per_minute: float = 20.0
    trust_proxy_headers: bool = False
    client_ip_header: str = "x-forwarded-for"
    trusted_proxy_hops: int = 1
    public_metrics: bool = False
    #: FL-104: the only networks the admin routes answer to; empty is every address.
    admin_networks: tuple[Network, ...] = ()
    #: FL-104: the admin routes need a session opened with a one-time code, not a key alone.
    admin_second_factor: bool = False

    def __post_init__(self) -> None:
        if self.required and not len(self.keyring):
            msg = "authentication is required but no API keys are configured"
            raise ValueError(msg)
        if self.rate_per_minute < 0 or self.burst < 1 or self.auth_failures_per_minute <= 0:
            raise ValueError("rate limits must be positive (rate_per_minute 0 turns it off)")
        if self.trusted_proxy_hops < 1:
            raise ValueError("trusted_proxy_hops must be at least 1")

    def own_limits(self) -> dict[str, tuple[float, int]]:
        """Requests a minute and burst of the keys with a limit of their own (FL-106). The
        burst grows and shrinks with the limit."""
        shared = self.rate_per_minute or 600.0
        return {
            key.key_id: (key.per_minute, max(1, round(self.burst * key.per_minute / shared)))
            for key in self.keyring.keys
            if key.per_minute is not None
        }

    def admits_admin(self, address: str) -> bool:
        """Whether the admin routes answer to ``address``."""
        if not self.admin_networks:
            return True
        try:
            found = ipaddress.ip_address(address)
        except ValueError:
            return False
        mapped = getattr(found, "ipv4_mapped", None)
        return any((mapped or found) in network for network in self.admin_networks)

    def forwarded_client(self, values: Sequence[str]) -> str | None:
        """The client address in ``client_ip_header``'s values, or None if there is none to
        trust. In a list such as X-Forwarded-For every proxy appends the address that
        called it, so only the last ``trusted_proxy_hops`` entries are ours; the client can
        write anything before them (FL-82)."""
        entries = [part.strip() for value in values for part in value.split(",")]
        if len(entries) < self.trusted_proxy_hops:
            return None
        try:
            return str(ipaddress.ip_address(entries[-self.trusted_proxy_hops]))
        except ValueError:
            return None
