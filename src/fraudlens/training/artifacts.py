"""Fingerprints for reusable point-in-time features and model inputs."""

from __future__ import annotations

import json
from datetime import timedelta
from pathlib import Path
from typing import Any

import polars as pl

from fraudlens.core.features import FEATURE_SPECS, FeatureConfig, compute_features
from fraudlens.core.features.offline import required_columns
from fraudlens.core.layout import DataLayout
from fraudlens.core.versioning import file_sha256, read_version


def feature_settings(config: FeatureConfig) -> dict[str, float]:
    return {
        "label_delay_seconds": config.label_delay.total_seconds(),
        "prior_strength": config.prior_strength,
    }


def parse_settings(settings: dict[str, float]) -> FeatureConfig:
    return FeatureConfig(
        label_delay=timedelta(seconds=settings["label_delay_seconds"]),
        prior_strength=settings["prior_strength"],
    )


def split_signature(layout: DataLayout, name: str) -> dict[str, str]:
    version = read_version(layout.version_file)
    manifest = layout.gold_dir / "manifest.json"
    if (
        manifest.exists()
        and json.loads(manifest.read_text(encoding="utf-8"))["data_version"] != version
    ):
        raise ValueError("stale splits; run make splits")
    return {"data_version": version, "split": file_sha256(layout.gold_split(name))}


def feature_path(layout: DataLayout, name: str) -> Path:
    return layout.gold_dir / f"features_{name}.parquet"


def validate_features(layout: DataLayout, name: str) -> dict[str, Any]:
    path = feature_path(layout, name)
    info = path.with_suffix(".json")
    if info.is_file():
        data: dict[str, Any] = json.loads(info.read_text(encoding="utf-8"))
        if data["source"] == split_signature(layout, name) and data["digest"] == file_sha256(path):
            return data
    raise ValueError(f"stale features for {name}; run make features")


def cached_features(
    layout: DataLayout, silver: pl.DataFrame | pl.LazyFrame, config: FeatureConfig
) -> pl.DataFrame:
    """The FL-7 features of every silver row, from the cache when it matches.

    ``silver`` may be a lazy scan (FL-27): then only the columns the features read are
    loaded, and nothing at all when the cache is used.
    """
    # Keep gap rows too. Both tabular and sequence builders need their history.
    path = layout.gold_dir / "timeline_features.parquet"
    info = path.with_suffix(".json")
    source = {
        "data": read_version(layout.version_file),
        "config": feature_settings(config),
        "specs": repr(FEATURE_SPECS),
        "format": 2,  # exact prior for unseen entities, pending labels excluded
    }
    if info.is_file() and path.is_file():
        # An interrupted write can leave a truncated manifest. This cache is
        # disposable, so rebuild from silver if its integrity cannot be verified.
        try:
            meta = json.loads(info.read_text(encoding="utf-8"))
        except (json.JSONDecodeError, UnicodeDecodeError):
            meta = None
        if (
            isinstance(meta, dict)
            and meta.get("source") == source
            and meta.get("digest") == file_sha256(path)
        ):
            return pl.read_parquet(path)
    if isinstance(silver, pl.LazyFrame):
        silver = silver.select(required_columns(FEATURE_SPECS)).collect()
    result = compute_features(silver, FEATURE_SPECS, config)
    result.write_parquet(path)
    info.write_text(json.dumps({"source": source, "digest": file_sha256(path)}), encoding="utf-8")
    return result
