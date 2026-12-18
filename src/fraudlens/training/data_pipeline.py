"""``make data``: raw download -> validated bronze Parquet -> validated silver -> VERSION.

Every step is idempotent and every table is validated before anything downstream reads it.
"""

from __future__ import annotations

import json
import logging
from dataclasses import asdict, dataclass
from pathlib import Path

import polars as pl

from fraudlens.core.datasets import SILVER_SCHEMA, DatasetSpec
from fraudlens.core.layout import DataLayout
from fraudlens.core.ports import RawDataDownloader
from fraudlens.core.validation import validate
from fraudlens.core.versioning import data_version

log = logging.getLogger(__name__)


@dataclass(frozen=True)
class SilverSummary:
    """What ``make data`` produced; also written to ``silver/manifest.json``."""

    dataset: str
    data_version: str
    rows: int
    fraud_rows: int
    fraud_rate: float
    users: int
    start: str
    end: str


def ensure_raw(
    spec: DatasetSpec, layout: DataLayout, downloader: RawDataDownloader, *, force: bool
) -> dict[str, Path]:
    """Download the raw files unless they are already present."""
    raw_dir = layout.raw_dir(spec.name)
    paths = {table: raw_dir / name for table, name in spec.raw_files.items()}
    missing = [p for p in paths.values() if not p.exists()]
    if force or missing:
        log.info("downloading %s into %s", spec.source.handle, raw_dir)
        downloader.download(spec.source, raw_dir)
    still_missing = [p.name for p in paths.values() if not p.exists()]
    if still_missing:
        msg = f"download finished but these files are missing in {raw_dir}: {still_missing}"
        raise FileNotFoundError(msg)
    return paths


def _key_columns(spec: DatasetSpec, table: str) -> list[str]:
    return list(spec.raw_schemas[table].columns)


def build_bronze(
    spec: DatasetSpec, layout: DataLayout, raw_paths: dict[str, Path]
) -> dict[str, Path]:
    """Validate each raw table's key columns, then store it unchanged as typed Parquet."""
    bronze_paths: dict[str, Path] = {}
    for table, raw_path in raw_paths.items():
        frame = spec.scan_raw(table, raw_path)
        validate(
            frame.select(_key_columns(spec, table)).collect(),
            spec.raw_schemas[table],
            table=f"raw {spec.name}/{raw_path.name}",
        )
        target = layout.bronze_table(spec.name, table)
        target.parent.mkdir(parents=True, exist_ok=True)
        frame.sink_parquet(target)
        bronze_paths[table] = target
        log.info("bronze %s -> %s", raw_path.name, target)
    return bronze_paths


def publish_silver(
    silver: pl.LazyFrame | pl.DataFrame, layout: DataLayout, *, dataset: str
) -> SilverSummary:
    """Write silver Parquet, validate it, and record its version and manifest.

    The schema (all columns, dtypes) is checked on the whole table; value checks run on the
    core columns, which is where every rule lives, so the 400-column table never has to be
    held in memory at once.
    """
    layout.silver_dir.mkdir(parents=True, exist_ok=True)
    target = layout.silver_transactions
    if isinstance(silver, pl.DataFrame):
        silver.write_parquet(target)
    else:
        silver.sink_parquet(target)

    stored = pl.scan_parquet(target)
    schema_only = pl.DataFrame(schema=stored.collect_schema())
    validate(schema_only, SILVER_SCHEMA, table="silver (columns and types)")
    core_cols = [c for c in SILVER_SCHEMA.columns if c in schema_only.columns]
    core = stored.select(core_cols).collect()
    validate(core, SILVER_SCHEMA, table="silver (values)")

    version = data_version([target])
    layout.version_file.write_text(version + "\n", encoding="utf-8")
    fraud_rows = int(core["is_fraud"].sum())
    summary = SilverSummary(
        dataset=dataset,
        data_version=version,
        rows=core.height,
        fraud_rows=fraud_rows,
        fraud_rate=fraud_rows / core.height if core.height else 0.0,
        users=core["user_key"].n_unique(),
        start=str(core["event_time"].min()),
        end=str(core["event_time"].max()),
    )
    layout.silver_manifest.write_text(
        json.dumps(asdict(summary), indent=2) + "\n", encoding="utf-8"
    )
    return summary


def run(
    spec: DatasetSpec,
    layout: DataLayout,
    downloader: RawDataDownloader,
    *,
    force_download: bool = False,
) -> SilverSummary:
    raw_paths = ensure_raw(spec, layout, downloader, force=force_download)
    bronze_paths = build_bronze(spec, layout, raw_paths)
    tables = {table: pl.scan_parquet(path) for table, path in bronze_paths.items()}
    return publish_silver(spec.to_silver(tables), layout, dataset=spec.name)
