"""A small cache in Redis, shared by every API instance (FL-88).

A cache may only make things faster: any Redis trouble is a miss, never an error.
"""

from __future__ import annotations

import logging
from typing import cast

from redis import Redis

from fraudlens.adapters.redis_connection import reachable
from fraudlens.core.breaker import CircuitBreaker
from fraudlens.core.features.online import FeatureStoreUnavailableError

log = logging.getLogger("fraudlens.cache")


class RedisCache:
    """Implements :class:`fraudlens.core.ports.Cache` under ``<prefix>:cache:``."""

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

    def get(self, key: str) -> str | None:
        try:
            return self._get(key)
        except FeatureStoreUnavailableError:
            log.warning("cache read failed; treating it as a miss", exc_info=True)
            return None

    def set(self, key: str, value: str, ttl_s: int) -> None:
        try:
            self._set(key, value, ttl_s)
        except FeatureStoreUnavailableError:
            log.warning("cache write failed", exc_info=True)

    def claim(self, key: str, ttl_s: int) -> bool:
        try:
            return self._claim(key, ttl_s)
        except FeatureStoreUnavailableError:
            return True

    @reachable
    def _claim(self, key: str, ttl_s: int) -> bool:
        return bool(self.client.set(f"{self.prefix}:cache:{key}", "1", nx=True, ex=ttl_s))

    @reachable
    def _get(self, key: str) -> str | None:
        return cast("str | None", self.client.get(f"{self.prefix}:cache:{key}"))

    @reachable
    def _set(self, key: str, value: str, ttl_s: int) -> None:
        self.client.set(f"{self.prefix}:cache:{key}", value, ex=ttl_s)
