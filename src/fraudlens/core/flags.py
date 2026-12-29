"""Feature flags (FL-97, ADR-0037): switches an admin turns without a deploy.

A flag has a percentage: 0 is off, 100 is on, and a gradual flag can be on for a share of
cards in between, always the same cards. What a deployment starts with comes from its
settings; a change made while it runs is kept in a :class:`FlagStore` and wins over that.
"""

from __future__ import annotations

import logging
import time
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass
from threading import Lock
from typing import Final, Protocol

from fraudlens.core.abtest import TREATMENT, assign_arm
from fraudlens.core.features import FeatureStoreUnavailableError

log = logging.getLogger("fraudlens.flags")

CANDIDATE: Final = "candidate-model"
DIRECT_REASONS: Final = "direct-explanations"
WEBHOOKS: Final = "chargeback-webhooks"
PAGE_ERRORS: Final = "page-error-reports"


class UnknownFlagError(LookupError):
    """There is no such flag, or it would do nothing in this deployment."""


@dataclass(frozen=True, slots=True)
class Flag:
    name: str
    description: str
    default: float  # percent
    gradual: bool = False

    def check(self, percentage: float) -> None:
        if not 0 <= percentage <= 100:
            raise ValueError("percentage must be from 0 to 100")
        if not self.gradual and percentage not in (0, 100):
            raise ValueError(f"{self.name} is either off (0) or on (100)")


@dataclass(frozen=True, slots=True)
class FlagChange:
    percentage: float
    by: str
    at: str  # RFC 3339


class FlagStore(Protocol):
    def load(self) -> Mapping[str, FlagChange]: ...

    def save(self, name: str, change: FlagChange) -> None: ...

    def clear(self, name: str) -> None: ...


def catalogue(
    *,
    candidate_share: float | None = None,
    direct_reasons: bool | None = None,
    webhooks: bool = False,
) -> list[Flag]:
    """The flags of a deployment. One that would do nothing there (None or False: no
    candidate model, micro-batching, no webhook secret) is left out."""
    flags = [Flag(PAGE_ERRORS, "Keep the script errors that our pages report.", 100)]
    if webhooks:
        flags.append(
            Flag(
                WEBHOOKS,
                "Take signed chargebacks. While off, providers are told to try again later.",
                100,
            )
        )
    if direct_reasons is not None:
        flags.append(
            Flag(
                DIRECT_REASONS,
                "Explain a score with the served model itself: exact, but slower.",
                100 if direct_reasons else 0,
                gradual=True,
            )
        )
    if candidate_share is not None:
        flags.append(
            Flag(
                CANDIDATE,
                "Decide with the candidate model instead of the champion.",
                candidate_share * 100,
                gradual=True,
            )
        )
    return sorted(flags, key=lambda flag: flag.name)


class FeatureFlags:
    """The flags with their current values. Reading one costs nothing: the changes are kept
    in memory and read again every ``refresh_s``. While the store cannot be reached, the last
    known values stay."""

    def __init__(
        self,
        flags: Iterable[Flag],
        store: FlagStore | None = None,
        *,
        refresh_s: float = 5.0,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self.flags = {flag.name: flag for flag in flags}
        self.store = store
        self.refresh_s = refresh_s
        self._clock = clock
        self._changes: dict[str, FlagChange] = {}
        self._next = float("-inf")
        self._refreshing = Lock()
        self._stale = False

    def __contains__(self, name: str) -> bool:
        return name in self.flags

    def flag(self, name: str) -> Flag:
        try:
            return self.flags[name]
        except KeyError:
            raise UnknownFlagError(f"no flag {name} here") from None

    def change(self, name: str) -> FlagChange | None:
        """The change that replaced the default of ``name``, if there is one."""
        if self.store is not None and self._clock() >= self._next:
            self._refresh(self.store)
        return self._changes.get(name)

    def share(self, name: str) -> float:
        flag, change = self.flag(name), self.change(name)
        return (change.percentage if change else flag.default) / 100

    def on(self, name: str, key: str | None = None) -> bool:
        """Is ``name`` on, for the card ``key`` if it is partly on?"""
        share = self.share(name)
        return share >= 1 or assign_arm(key, share, salt=name) == TREATMENT

    def set(self, name: str, change: FlagChange) -> None:
        self.flag(name).check(change.percentage)
        with self._refreshing:
            if self.store is not None:
                self.store.save(name, change)
            self._changes = {**self._changes, name: change}

    def reset(self, name: str) -> None:
        """Back to what the settings say."""
        self.flag(name)
        with self._refreshing:
            if self.store is not None:
                self.store.clear(name)
            self._changes = {k: v for k, v in self._changes.items() if k != name}

    def _refresh(self, store: FlagStore) -> None:
        if not self._refreshing.acquire(blocking=False):
            return  # another request is already at it; the last known values do
        try:
            self._next = self._clock() + self.refresh_s
            self._changes = dict(store.load())
            self._stale = False
        except FeatureStoreUnavailableError:
            if not self._stale:
                log.warning("feature flags cannot be read; the last known values stay")
            self._stale = True
        finally:
            self._refreshing.release()
