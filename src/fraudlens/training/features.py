"""Command line for ``make features``: silver + gold splits -> gold feature tables.

Features are computed once over the whole silver timeline with the point-in-time engine,
so a validation transaction can use the history of the same card from the training
period, exactly as it would in production, and never anything later than itself. The rows
of each split are then taken by ``transaction_id``.

Writes ``gold/features_{train,val,test}.parquet``: each split's columns plus one column per
``FeatureSpec``. Usage: ``python -m fraudlens.training.features [--label-delay-days 7]
[--prior-strength 20] [--no-mlflow]``
"""

from __future__ import annotations

import argparse
import json
from collections.abc import Sequence
from datetime import timedelta
from pathlib import Path

import polars as pl

from fraudlens.bootstrap import build_metrics_sink
from fraudlens.config import Settings
from fraudlens.core.features import FEATURE_SPECS, FeatureConfig
from fraudlens.core.layout import DataLayout
from fraudlens.core.versioning import file_sha256
from fraudlens.training.artifacts import cached_features, feature_settings, split_signature
from fraudlens.training.provenance import run_tags
from fraudlens.training.splits import SPLITS


def features_path(layout: DataLayout, split: str) -> Path:
    return layout.gold_dir / f"features_{split}.parquet"


def build_feature_tables(layout: DataLayout, config: FeatureConfig) -> dict[str, pl.DataFrame]:
    silver = pl.read_parquet(layout.silver_transactions)
    features = cached_features(layout, silver, config)
    tables: dict[str, pl.DataFrame] = {}
    for split in SPLITS:
        rows = pl.read_parquet(layout.gold_split(split))
        clash = [c for c in features.columns[1:] if c in rows.columns]
        if clash:
            msg = f"gold/{split}.parquet already has feature columns {clash}"
            raise ValueError(msg)
        tables[split] = rows.join(features, on="transaction_id", how="left", maintain_order="left")
    return tables


def null_shares(tables: dict[str, pl.DataFrame]) -> dict[str, float]:
    train = tables["train"]
    if train.is_empty():
        return {}
    return {
        f"null_share_{spec.name}": train[spec.name].null_count() / train.height
        for spec in FEATURE_SPECS
    }


def run(settings: Settings, config: FeatureConfig, *, use_mlflow: bool = True) -> dict[str, object]:
    layout = DataLayout(settings.data_dir)
    tables = build_feature_tables(layout, config)
    for split, table in tables.items():
        path = features_path(layout, split)
        source = split_signature(layout, split)
        table.write_parquet(path)
        path.with_suffix(".json").write_text(
            json.dumps(
                {"source": source, "config": feature_settings(config), "digest": file_sha256(path)}
            ),
            encoding="utf-8",
        )
    summary: dict[str, object] = {
        "features": [spec.name for spec in FEATURE_SPECS],
        "label_delay_days": config.label_delay / timedelta(days=1),
        "prior_strength": config.prior_strength,
        "rows": {split: table.height for split, table in tables.items()},
        "null_shares_train": null_shares(tables),
    }
    if use_mlflow:
        with build_metrics_sink(settings, run_name="features") as sink:
            sink.set_tags({**run_tags(layout.version_file), "stage": "features"})
            sink.log_params(
                {
                    "label_delay_days": config.label_delay / timedelta(days=1),
                    "prior_strength": config.prior_strength,
                    "n_features": len(FEATURE_SPECS),
                }
            )
            sink.log_metrics(null_shares(tables))
    return summary


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--label-delay-days", type=float, default=7.0)
    parser.add_argument("--prior-strength", type=float, default=20.0)
    parser.add_argument("--no-mlflow", action="store_true")
    args = parser.parse_args(argv)
    config = FeatureConfig(
        label_delay=timedelta(days=args.label_delay_days), prior_strength=args.prior_strength
    )
    summary = run(Settings(), config, use_mlflow=not args.no_mlflow)
    print(json.dumps(summary, indent=2))  # CLI output
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
