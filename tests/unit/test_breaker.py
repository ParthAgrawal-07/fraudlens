"""The feature store circuit breaker (FL-73)."""

from __future__ import annotations

import pytest

from fraudlens.core.breaker import BreakerState, CircuitBreaker


class _Clock:
    def __init__(self) -> None:
        self.t = 0.0

    def __call__(self) -> float:
        return self.t


def test_opens_after_consecutive_failures_and_fails_fast() -> None:
    clock = _Clock()
    breaker = CircuitBreaker(failures=3, reset_after_s=5, clock=clock)
    for _ in range(2):
        assert breaker.allow()
        breaker.failure()
    assert breaker.state is BreakerState.CLOSED
    breaker.failure()
    assert breaker.state is BreakerState.OPEN
    assert not breaker.allow()
    assert breaker.opened == 1


def test_a_success_resets_the_failure_count() -> None:
    breaker = CircuitBreaker(failures=2, clock=_Clock())
    breaker.failure()
    breaker.success()
    breaker.failure()
    assert breaker.state is BreakerState.CLOSED


def test_half_open_lets_one_trial_through() -> None:
    clock = _Clock()
    breaker = CircuitBreaker(failures=1, reset_after_s=5, clock=clock)
    breaker.failure()
    clock.t = 5.0
    assert breaker.state is BreakerState.HALF_OPEN
    assert breaker.allow()
    assert not breaker.allow()  # only one trial at a time
    breaker.failure()  # the trial failed: open again for another period
    assert breaker.state is BreakerState.OPEN
    clock.t = 10.0
    assert breaker.allow()
    breaker.success()
    assert breaker.state is BreakerState.CLOSED
    assert breaker.allow()


def test_bad_settings_are_rejected() -> None:
    with pytest.raises(ValueError, match="positive"):
        CircuitBreaker(failures=0)
