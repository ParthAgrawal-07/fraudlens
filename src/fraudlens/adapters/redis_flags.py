"""Changed feature flags in Redis (FL-97): the hash ``<prefix>:flags``, a JSON value each."""

from __future__ import annotations

import json
import logging
from collections.abc import Mapping
from dataclasses import asdict
from typing import cast

from redis import Redis

from fraudlens.adapters.redis_connection import reachable
from fraudlens.core.breaker import CircuitBreaker
from fraudlens.core.flags import FlagChange

log = logging.getLogger("fraudlens.flags")


class RedisFlagStore:
    """Implements :class:`fraudlens.core.flags.FlagStore`."""

    def __init__(
        self,
        client: Redis,
        prefix: str = "fraudlens:v2",
        *,
        breaker: CircuitBreaker | None = None,
    ) -> None:
        self.client = client
        self.key = f"{prefix.rstrip(':')}:flags"
        self.breaker = breaker

    @reachable
    def load(self) -> Mapping[str, FlagChange]:
        stored = cast("dict[str, str]", self.client.hgetall(self.key))
        changes: dict[str, FlagChange] = {}
        for name, value in stored.items():
            try:
                changes[name] = FlagChange(**json.loads(value))
            except (TypeError, ValueError):  # edited by hand: the default is safer than a crash
                log.warning("the stored value of a feature flag is not valid: %s", name)
        return changes

    @reachable
    def save(self, name: str, change: FlagChange) -> None:
        self.client.hset(self.key, name, json.dumps(asdict(change)))

    @reachable
    def clear(self, name: str) -> None:
        self.client.hdel(self.key, name)
