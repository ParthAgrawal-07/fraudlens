"""Command line for ``make skew``: replay historical rows through Redis, compare with offline.

Takes the first ``--rows`` silver transactions in event-time order, computes their
features with the offline Polars engine, replays the same rows through the Redis engine
(score, observe, label) and checks that every feature matches: counts and new-entity flags
exactly, everything else within ``--tolerance``. Writes ``reports/skew.md`` and exits 1 on
any mismatch. Uses its own key prefix and deletes its keys afterwards, so it never touches
serving state. Usage: ``python -m fraudlens.training.skew [--rows 5000] [--tolerance 1e-6]
[--redis-url URL] [--keep-keys]``. Why: ADR-0012.
"""

from __future__ import annotations

import argparse
import time
import uuid
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import timedelta
from pathlib import Path

import polars as pl

from fraudlens.adapters.redis_features import RedisOnlineFeatureEngine
from fraudlens.config import Settings
from fraudlens.core.features import FEATURE_SPECS, FeatureConfig, compute_features
from fraudlens.core.features.skew import (
    TOLERANCE,
    SkewReport,
    compare,
    ordered_events,
    render,
    replay,
)
from fraudlens.core.layout import DataLayout
from fraudlens.core.splits import EVENT_TIME

REPORT_FILE = "skew.md"


@dataclass(frozen=True)
class SkewOutcome:
    report: SkewReport
    seconds: float
    report_path: Path

    @property
    def per_event_ms(self) -> float:
        return 1000 * self.seconds / max(self.report.rows, 1)


def first_rows(frame: pl.DataFrame, rows: int | None) -> pl.DataFrame:
    """The earliest ``rows`` transactions (all of them when ``rows`` is None)."""
    ordered = frame.sort([EVENT_TIME, "transaction_id"])
    return ordered if rows is None else ordered.head(rows)


def check(
    frame: pl.DataFrame,
    engine: RedisOnlineFeatureEngine,
    *,
    tolerance: float = TOLERANCE,
) -> tuple[SkewReport, float]:
    """Replay ``frame`` through ``engine`` and compare with the offline engine."""
    offline = compute_features(frame, engine.specs, engine.config)
    start = time.perf_counter()
    online = replay(ordered_events(frame), engine)
    seconds = time.perf_counter() - start
    return compare(online, offline, engine.specs, tolerance=tolerance), seconds


def run(
    settings: Settings,
    *,
    rows: int | None = 5000,
    tolerance: float = TOLERANCE,
    config: FeatureConfig | None = None,
    engine: RedisOnlineFeatureEngine | None = None,
    keep_keys: bool = False,
) -> SkewOutcome:
    layout = DataLayout(settings.data_dir)
    if not layout.silver_transactions.exists():
        msg = f"{layout.silver_transactions} not found; run make data (or make data-fixture)"
        raise FileNotFoundError(msg)
    frame = first_rows(pl.read_parquet(layout.silver_transactions), rows)
    if engine is None:
        prefix = f"{settings.redis_prefix}-skew-{uuid.uuid4().hex[:8]}"
        engine = RedisOnlineFeatureEngine.from_url(
            settings.redis_url, specs=FEATURE_SPECS, config=config, prefix=prefix
        )
    try:
        report, seconds = check(frame, engine, tolerance=tolerance)
    finally:
        if not keep_keys:
            engine.flush()
    settings.reports_dir.mkdir(parents=True, exist_ok=True)
    path = settings.reports_dir / REPORT_FILE
    text = render(report)
    text += (
        f"\nReplay took {seconds:.1f} s ({1000 * seconds / max(report.rows, 1):.2f} ms per "
        "event for read, write and label, one client, no pipelining across events).\n"
    )
    path.write_text(text, encoding="utf-8")
    return SkewOutcome(report=report, seconds=seconds, report_path=path)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rows", type=int, default=5000, help="0 replays every silver row")
    parser.add_argument("--tolerance", type=float, default=TOLERANCE)
    parser.add_argument("--label-delay-days", type=float, default=7.0)
    parser.add_argument("--prior-strength", type=float, default=20.0)
    parser.add_argument("--redis-url", default=None, help="default: FRAUDLENS_REDIS_URL")
    parser.add_argument("--keep-keys", action="store_true", help="leave the replay's keys")
    args = parser.parse_args(argv)
    settings = Settings()
    if args.redis_url:
        settings = settings.model_copy(update={"redis_url": args.redis_url})
    config = FeatureConfig(
        label_delay=timedelta(days=args.label_delay_days), prior_strength=args.prior_strength
    )
    outcome = run(
        settings,
        rows=args.rows or None,
        tolerance=args.tolerance,
        config=config,
        keep_keys=args.keep_keys,
    )
    report = outcome.report
    print(
        f"{'PASS' if report.ok else 'FAIL'}: {report.rows:,} rows, {report.mismatches} "
        f"mismatching values, {outcome.per_event_ms:.2f} ms per event; "
        f"report at {outcome.report_path}"
    )
    return 0 if report.ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
