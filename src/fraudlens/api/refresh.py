"""Answers that are costly to work out, worked out once (FL-88, FL-106, ADR-0044).

A plain cache lets everyone through at the moment an answer goes stale: ten open dashboards
then read the score log ten times. Here one caller works out the new answer while the others
get the one before, and when there is none yet they wait for that one caller.
"""

from __future__ import annotations

import json
import threading
import time
from collections.abc import Callable

from fraudlens.core.ports import Cache

#: An answer is kept this many times longer than it is fresh, to have one to give meanwhile.
KEPT = 4
#: The longest one caller has the turn, if it never comes back.
TURN_S = 10


class OnceCache:
    """Texts by key, fresh for ``ttl_s`` seconds; without a store or a time nothing is kept."""

    def __init__(
        self, store: Cache | None, ttl_s: int, clock: Callable[[], float] = time.time
    ) -> None:
        self.store = store
        self.ttl_s = ttl_s
        self._clock = clock
        self._first = tuple(threading.Lock() for _ in range(16))

    def get(self, key: str, compute: Callable[[], str]) -> str:
        if self.store is None or self.ttl_s < 1:
            return compute()
        found = self._read(self.store, key)
        if found is None:
            with self._first[hash(key) % len(self._first)]:
                found = self._read(self.store, key)  # by whoever had the lock before
                if found is None:
                    return self._refresh(self.store, key, compute)
        text, fresh = found
        if fresh or not self.store.claim(f"{key}:turn", TURN_S):
            return text
        return self._refresh(self.store, key, compute)

    def _read(self, store: Cache, key: str) -> tuple[str, bool] | None:
        stored = store.get(key)
        if stored is None:
            return None
        until, _, text = stored.partition(" ")
        return text, self._clock() < json.loads(until)

    def _refresh(self, store: Cache, key: str, compute: Callable[[], str]) -> str:
        text = compute()
        store.set(key, f"{self._clock() + self.ttl_s} {text}", self.ttl_s * KEPT)
        return text
