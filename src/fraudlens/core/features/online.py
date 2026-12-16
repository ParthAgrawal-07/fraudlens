"""The online feature engine interface. FL-17 implements it with Redis.

It computes the same ``FEATURE_SPECS`` as the offline engine, one event at a time, from
state built by earlier events. The contract that keeps training and serving consistent:

1. ``features(event)`` returns values for ``event`` using only events observed with an
   event time strictly before its own, and only labels whose ``event_time + label_delay``
   is strictly before it, exactly as ``compute_features`` does offline.
2. ``observe(event)`` is called after the event is scored, so an event never sees itself.
3. ``observe_label`` records a confirmed label; it counts once ``label_delay`` has passed
   after the labelled event's time.

FL-17 adds a training-serving skew test that replays a table through an implementation and
compares the result with ``compute_features`` on the same table.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from datetime import datetime
from typing import Protocol

from fraudlens.core.features.definitions import FeatureConfig, FeatureSpec
from fraudlens.core.ports.models import FeatureValue

Event = Mapping[str, FeatureValue | datetime]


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

    def observe_label(self, transaction_id: int, is_fraud: bool) -> None:
        """Record the confirmed label of an observed transaction."""
        ...
