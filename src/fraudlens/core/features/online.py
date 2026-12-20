"""The online feature engine interface. FL-17 implements it with Redis.

It computes the same ``FEATURE_SPECS`` as the offline engine, one event at a time, from
state built by earlier events. The contract that keeps training and serving consistent:

1. ``features(event)`` returns values for ``event`` using only events observed with an
   event time strictly before its own, and only labels whose ``event_time + label_delay``
   is strictly before it, exactly as ``compute_features`` does offline.
2. ``observe(event)`` is called after the event is scored, so an event never sees itself.
3. ``observe_label`` records a confirmed label; it counts once ``label_delay`` has passed
   after the labelled event's time and any later confirmation has passed.

FL-17 adds a training-serving skew test that replays a table through an implementation and
compares the result with ``compute_features`` on the same table.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime
from typing import Any, Protocol

from fraudlens.core.features.definitions import FeatureConfig, FeatureSpec
from fraudlens.core.ports.models import FeatureValue

Event = Mapping[str, FeatureValue | datetime]


class OutOfOrderEventError(ValueError):
    """An event is older than the latest event already observed for one of its entities."""


class FeatureStoreUnavailableError(RuntimeError):
    """The online feature store cannot be reached (the request can be retried later)."""


class UnknownTransactionError(KeyError):
    """A label names a transaction that was never observed (or whose record expired)."""


@dataclass(frozen=True)
class HistoryItem:
    """One earlier transaction of an entity, as stored for the sequence student.

    ``event`` holds the transaction's fields as JSON values (``event_time`` as ISO text)
    and ``features`` the point-in-time features it was scored with.
    """

    transaction_id: int
    event_time_us: int
    event: dict[str, Any]
    features: dict[str, float | None]


class DuplicateTransactionError(ValueError):
    """Another request has already committed this transaction."""


class ConcurrentUpdateError(RuntimeError):
    """A later commit invalidated the feature snapshot. Retry from the read."""


class OnlineFeatureEngine(Protocol):
    """Serving-time feature computation over the shared ``FeatureSpec`` list."""

    @property
    def specs(self) -> Sequence[FeatureSpec]:
        """The specs this engine computes (``FEATURE_SPECS`` in production)."""
        ...

    @property
    def config(self) -> FeatureConfig:
        """Label delay and smoothing; must equal the config used for training."""
        ...

    def features(self, event: Event) -> Mapping[str, float | None]:
        """Feature values for ``event`` as of its ``event_time``, one per spec name."""
        ...

    def observe(self, event: Event) -> None:
        """Add a scored event to the entity state."""
        ...

    def observe_label(
        self, transaction_id: int, is_fraud: bool, *, labelled_at: datetime | None = None
    ) -> bool:
        """Record the confirmed label of an observed transaction.

        Returns False when the transaction already had a label (the new one is ignored).
        """
        ...


class ServingFeatureEngine(OnlineFeatureEngine, Protocol):
    """What the scoring service needs on top of the skew-tested protocol (FL-18).

    ``observe`` takes the features the event was scored with, so concurrent requests never
    share state through the engine, and ``history`` returns the short per-user history the
    FL-16 student reads.
    """

    def observe(self, event: Event, features: Mapping[str, float | None] | None = None) -> None:
        """Add a scored event to the entity state (with the features it was scored with)."""
        ...

    def snapshot(self, event: Event) -> tuple[Mapping[str, float | None], list[HistoryItem]]:
        """Read duplicate status, features and history at one point in time."""
        ...

    def history(self, event: Event) -> list[HistoryItem]:
        """The sequence entity's latest transactions strictly before ``event``, oldest first."""
        ...

    def is_observed(self, transaction_id: int) -> bool:
        """Whether ``transaction_id`` was already observed (and its record is still kept)."""
        ...

    def ping(self) -> bool:
        """Whether the backing store answers."""
        ...
