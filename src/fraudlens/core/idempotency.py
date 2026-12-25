"""Idempotency keys: a retried request gets the first answer again (FL-83, ADR-0029).

A client that times out cannot know whether its payment was scored. With a key, the first
request reserves it, and its answer is kept: a retry with the same key and the same body
gets that answer instead of running again. The same key with another body is refused.

Pure: the store is a port, and the API layer decides what a request's scope and
fingerprint are.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any, Protocol


class IdempotencyInProgressError(RuntimeError):
    """The first request with this key has not finished."""


class IdempotencyKeyReusedError(ValueError):
    """The key was already used for a different request."""


@dataclass(frozen=True, slots=True)
class StoredResponse:
    status: int
    body: str  # the JSON text sent to the client


@dataclass(frozen=True, slots=True)
class Reservation:
    """The right to run a request once. ``token`` proves the reservation is still ours."""

    key: str
    token: str
    request_hash: str


class IdempotencyStore(Protocol):
    def begin(self, key: str, request_hash: str) -> Reservation | StoredResponse:
        """Reserve ``key``, or return the answer already stored for it.

        Raises :class:`IdempotencyInProgressError` while the first request runs and
        :class:`IdempotencyKeyReusedError` when ``request_hash`` differs from the first.
        """
        ...

    def complete(self, reservation: Reservation, response: StoredResponse) -> None:
        """Keep the answer for later retries."""
        ...

    def release(self, reservation: Reservation) -> None:
        """Forget the key: the request failed, so a retry should run."""
        ...


def scoped_key(principal: str, operation: str, key: str) -> str:
    """One client's key for one operation, as a fixed-length name safe for any store."""
    return hashlib.sha256("\x00".join((principal, operation, key)).encode()).hexdigest()


def request_hash(payload: Mapping[str, Any]) -> str:
    """A hash of the request's meaning: field order and spacing do not change it."""
    canonical = json.dumps(payload, sort_keys=True, separators=(",", ":"), default=str)
    return hashlib.sha256(canonical.encode()).hexdigest()
