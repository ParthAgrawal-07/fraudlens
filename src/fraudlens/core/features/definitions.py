"""Declarative feature definitions: each feature is defined once, here (FL-7).

The offline engine (``core.features.offline``, Polars over Parquet) and the online engine
(``core.features.online``, Redis in FL-17) both compute exactly these specs. Every feature
is **point-in-time correct**: the value for a transaction at time ``t`` uses only rows with
an event time strictly before ``t`` (rows at the same instant are excluded too), and target
encodings use only labels that were already known, ``label_delay`` after their event.
Why one module instead of a feature store: ADR-0005.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import timedelta
from enum import StrEnum


class Aggregation(StrEnum):
    COUNT = "count"
    """Number of the entity's earlier transactions within ``window``."""
    SUM = "sum"
    """Sum of ``source`` over the entity's earlier transactions within ``window``."""
    ZSCORE = "zscore"
    """``(source - mean) / std`` against all of the entity's earlier transactions."""
    SECONDS_SINCE_LAST = "seconds_since_last"
    """Seconds since the entity's latest earlier transaction."""
    TARGET_RATE = "target_rate"
    """Smoothed fraud rate of the entity from labels known before the transaction."""
    IS_NEW = "is_new"
    """1 if the entity has never been seen before with this ``source`` value, else 0."""


_NEEDS_WINDOW = {Aggregation.COUNT, Aggregation.SUM}
_NEEDS_SOURCE = {Aggregation.SUM, Aggregation.ZSCORE, Aggregation.IS_NEW}


@dataclass(frozen=True)
class FeatureSpec:
    """One feature: what entity's history it reads, over which window, and how.

    ``reason`` is a plain-words template used by explanations (FL-9); ``{value}`` is
    replaced by the formatted feature value.
    """

    name: str
    entity: str
    aggregation: Aggregation
    reason: str
    source: str | None = None
    window: timedelta | None = None

    def __post_init__(self) -> None:
        if not self.name.isidentifier():
            msg = f"feature name {self.name!r} must be a valid identifier"
            raise ValueError(msg)
        if self.aggregation in _NEEDS_WINDOW and self.window is None:
            msg = f"{self.name}: {self.aggregation} needs a window"
            raise ValueError(msg)
        if self.window is not None and self.window <= timedelta(0):
            msg = f"{self.name}: window must be positive"
            raise ValueError(msg)
        if self.aggregation in _NEEDS_SOURCE and self.source is None:
            msg = f"{self.name}: {self.aggregation} needs a source column"
            raise ValueError(msg)


@dataclass(frozen=True)
class FeatureConfig:
    """Settings shared by both engines.

    ``label_delay``: how long after a transaction its fraud label becomes known
    (chargebacks take days to weeks). A label is usable for a transaction at ``t`` only if
    ``event_time + label_delay < t``. 7 days matches the split gap (ADR-0003).

    ``prior_strength``: pseudo-count for smoothing target encodings towards the overall
    fraud rate known at that time, so an entity seen twice does not get a rate of 0 or 1.
    """

    label_delay: timedelta = timedelta(days=7)
    prior_strength: float = 20.0

    def __post_init__(self) -> None:
        if self.label_delay < timedelta(0):
            msg = "label_delay must not be negative"
            raise ValueError(msg)
        if self.prior_strength <= 0:
            msg = "prior_strength must be positive"
            raise ValueError(msg)


_HOUR, _DAY, _WEEK = timedelta(hours=1), timedelta(days=1), timedelta(days=7)
_WINDOWS = (("1h", _HOUR, "hour"), ("24h", _DAY, "24 hours"), ("7d", _WEEK, "7 days"))

FEATURE_SPECS: tuple[FeatureSpec, ...] = (
    *(
        FeatureSpec(
            name=f"user_txn_count_{label}",
            entity="user_key",
            aggregation=Aggregation.COUNT,
            window=window,
            reason=f"{{value}} earlier transactions on this card in the last {words}",
        )
        for label, window, words in _WINDOWS
    ),
    *(
        FeatureSpec(
            name=f"user_amount_sum_{label}",
            entity="user_key",
            aggregation=Aggregation.SUM,
            source="amount",
            window=window,
            reason=f"{{value}} already spent on this card in the last {words}",
        )
        for label, window, words in _WINDOWS
    ),
    FeatureSpec(
        name="user_amount_zscore",
        entity="user_key",
        aggregation=Aggregation.ZSCORE,
        source="amount",
        reason="amount is {value} standard deviations from this card's usual spend",
    ),
    FeatureSpec(
        name="user_seconds_since_last",
        entity="user_key",
        aggregation=Aggregation.SECONDS_SINCE_LAST,
        reason="{value} seconds since this card's previous transaction",
    ),
    FeatureSpec(
        name="device_fraud_rate",
        entity="device_key",
        aggregation=Aggregation.TARGET_RATE,
        reason="this device has a past fraud rate of {value}",
    ),
    FeatureSpec(
        name="product_fraud_rate",
        entity="product_key",
        aggregation=Aggregation.TARGET_RATE,
        reason="this product and card type have a past fraud rate of {value}",
    ),
    FeatureSpec(
        name="new_device",
        entity="user_key",
        aggregation=Aggregation.IS_NEW,
        source="device_key",
        reason="first transaction from this device for this card",
    ),
    FeatureSpec(
        name="new_address",
        entity="user_key",
        aggregation=Aggregation.IS_NEW,
        source="address_key",
        reason="first transaction with this billing address for this card",
    ),
)


def feature_names(specs: tuple[FeatureSpec, ...] = FEATURE_SPECS) -> tuple[str, ...]:
    names = tuple(s.name for s in specs)
    duplicates = sorted({n for n in names if names.count(n) > 1})
    if duplicates:
        msg = f"duplicate feature names: {duplicates}"
        raise ValueError(msg)
    return names


def spec_by_name(name: str, specs: tuple[FeatureSpec, ...] = FEATURE_SPECS) -> FeatureSpec:
    for spec in specs:
        if spec.name == name:
            return spec
    msg = f"no feature named {name!r}"
    raise KeyError(msg)
