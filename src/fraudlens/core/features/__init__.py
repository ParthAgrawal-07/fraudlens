"""The one shared feature module (FL-7).

Offline training (Polars over Parquet) and online serving (Redis) both compute features
from the same ``FeatureSpec`` definitions here, so there is a single source of truth and
no training-serving skew.
"""
