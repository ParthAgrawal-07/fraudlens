"""Dashboard sessions and used one-time codes in Redis (FL-94), for every API instance.

``<prefix>:session:<hash of the token>`` names the session's owner and expires with it;
``<prefix>:otp:<key id>:<step>`` marks a code as used until it would be refused anyway.
"""

from __future__ import annotations

from typing import cast

from redis import Redis

from fraudlens.adapters.redis_connection import reachable
from fraudlens.core.breaker import CircuitBreaker


class RedisSessionStore:
    """Implements :class:`fraudlens.core.twostep.SessionStore`."""

    def __init__(
        self,
        client: Redis,
        prefix: str = "fraudlens:v2",
        *,
        breaker: CircuitBreaker | None = None,
    ) -> None:
        self.client = client
        self.prefix = prefix.rstrip(":")
        self.breaker = breaker

    def _session(self, name: str) -> str:
        return f"{self.prefix}:session:{name}"

    @reachable
    def open(self, name: str, owner: str, ttl_s: int) -> None:
        self.client.set(self._session(name), owner, ex=ttl_s)

    @reachable
    def owner(self, name: str) -> str | None:
        return cast("str | None", self.client.get(self._session(name)))

    @reachable
    def close(self, name: str) -> None:
        self.client.delete(self._session(name))

    @reachable
    def spend(self, code: str, ttl_s: int) -> bool:
        return bool(self.client.set(f"{self.prefix}:otp:{code}", "1", nx=True, ex=ttl_s))
