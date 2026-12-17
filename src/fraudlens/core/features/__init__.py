"""The one shared feature module (FL-7).

Offline training (Polars over Parquet) and online serving (Redis, FL-17) both compute
features from the same ``FeatureSpec`` definitions here, so there is a single source of
truth and no training-serving skew. Point-in-time rules and the label delay: ADR-0005.
"""

from fraudlens.core.features.definitions import (
    FEATURE_SPECS,
    Aggregation,
    FeatureConfig,
    FeatureSpec,
    feature_names,
    spec_by_name,
)
from fraudlens.core.features.offline import compute_features, required_columns
from fraudlens.core.features.online import (
    FeatureStoreUnavailableError,
    HistoryItem,
    OnlineFeatureEngine,
    OutOfOrderEventError,
    ServingFeatureEngine,
    UnknownTransactionError,
)

__all__ = [
    "FEATURE_SPECS",
    "Aggregation",
    "FeatureConfig",
    "FeatureSpec",
    "FeatureStoreUnavailableError",
    "HistoryItem",
    "OnlineFeatureEngine",
    "OutOfOrderEventError",
    "ServingFeatureEngine",
    "UnknownTransactionError",
    "compute_features",
    "feature_names",
    "required_columns",
    "spec_by_name",
]
