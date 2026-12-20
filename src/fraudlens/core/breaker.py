"""A circuit breaker for the feature store (FL-73, ADR-0024).

After ``failures`` consecutive failures the circuit opens: calls fail at once for
``reset_after_s`` instead of each waiting for a socket timeout. Then one trial call is let
through (half open); its success closes the circuit, its failure opens it again.
"""

from __future__ import annotations

import logging
import threading
import time
from collections.abc import Callable
from enum import StrEnum

log = logging.getLogger("fraudlens.breaker")


class BreakerState(StrEnum):
    CLOSED = "closed"
    OPEN = "open"
    HALF_OPEN = "half_open"


class CircuitBreaker:
    def __init__(
        self,
        failures: int = 5,
        reset_after_s: float = 5.0,
        *,
        name: str = "feature store",
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        if failures < 1 or reset_after_s <= 0:
            raise ValueError("failures and reset_after_s must be positive")
        self.threshold = failures
        self.reset_after_s = reset_after_s
        self.name = name
        self._clock = clock
        self._lock = threading.Lock()
        self._failures = 0
        self._opened_at: float | None = None
        self._trial = False
        self.opened = 0  # times the circuit opened, for metrics

    @property
    def state(self) -> BreakerState:
        with self._lock:
            return self._state()

    def _state(self) -> BreakerState:
        if self._opened_at is None:
            return BreakerState.CLOSED
        if self._clock() - self._opened_at >= self.reset_after_s:
            return BreakerState.HALF_OPEN
        return BreakerState.OPEN

    def allow(self) -> bool:
        """Whether a call may go through now (one trial call when half open)."""
        with self._lock:
            state = self._state()
            if state is BreakerState.CLOSED:
                return True
            if state is BreakerState.HALF_OPEN and not self._trial:
                self._trial = True
                return True
            return False

    def success(self) -> None:
        with self._lock:
            if self._opened_at is not None:
                log.warning("%s circuit closed: calls succeed again", self.name)
            self._failures = 0
            self._opened_at = None
            self._trial = False

    def failure(self) -> None:
        with self._lock:
            self._failures += 1
            reopen = self._trial or self._opened_at is not None
            if reopen or self._failures >= self.threshold:
                if self._opened_at is None or self._trial:
                    self.opened += 0 if self._trial else 1
                    log.warning(
                        "%s circuit open for %.1f s after %d failures",
                        self.name,
                        self.reset_after_s,
                        self._failures,
                    )
                self._opened_at = self._clock()
                self._trial = False
