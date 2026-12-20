"""Fresh-data replay through the real serving stack on fakeredis (FL-74)."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import polars as pl
import pytest

from fraudlens.config import Settings
from fraudlens.core.fresh import evaluate, replay
from fraudlens.training import fresh_eval
from tests.serving.conftest import ServiceFactory

T0 = datetime(2026, 12, 1, tzinfo=UTC)


def _rows(n: int) -> list[dict[str, Any]]:
    return [
        {
            "transaction_id": 10_000 + i,
            "event_time": T0 + timedelta(hours=i),
            "amount": 900.0 if i % 10 == 0 else 20.0 + i,
            "user_key": f"u{i % 7}",
            "device_key": f"d{i % 3}",
            "is_fraud": i % 10 == 0,
        }
        for i in range(120)
    ][:n]


def test_replay_through_the_scoring_service(make_service: ServiceFactory) -> None:
    service = make_service()
    scored, warmup, skipped = replay(
        service,
        _rows(120),
        label_delay=service.bundle.feature_config.label_delay,
        warmup_until=T0 + timedelta(hours=24),
    )
    assert (warmup, skipped) == (24, 0)
    assert len(scored) == 96
    assert all(0 <= s.probability <= 1 for s in scored)
    assert {s.decision for s in scored} <= {"approve", "review", "block"}
    # Every scored row was labelled, so replaying it again is a refused duplicate.
    again = replay(service, _rows(1), label_delay=timedelta(days=7))
    assert again[2] == 1
    result = evaluate(scored, source="fixture", resamples=50)
    assert result.frauds == 9  # i = 30, 40, ..., 110 after the warm-up


def test_read_rows_checks_columns_and_sorts(tmp_path: Path) -> None:
    rows = _rows(5)
    frame = pl.DataFrame(rows).reverse()
    path = tmp_path / "fresh.parquet"
    frame.write_parquet(path)
    read = fresh_eval.read_rows(path)
    assert read["transaction_id"].to_list() == sorted(read["transaction_id"].to_list())
    frame.drop("is_fraud").write_parquet(path)
    with pytest.raises(ValueError, match="is_fraud"):
        fresh_eval.read_rows(path)
    csv = tmp_path / "fresh.csv"
    pl.DataFrame(rows).with_columns(
        pl.col("event_time").dt.strftime("%Y-%m-%dT%H:%M:%S")
    ).write_csv(csv)
    assert str(fresh_eval.read_rows(csv).schema["event_time"].time_zone) == "UTC"  # type: ignore[union-attr]


def test_report_files_are_written(tmp_path: Path) -> None:
    from fraudlens.core.fresh import Scored  # noqa: PLC0415

    scored = [Scored(i, T0, 0.2 if i % 2 else 0.8, "approve", i % 2 == 0) for i in range(40)]
    result = evaluate(scored, source="x", resamples=20)
    path = fresh_eval.write_report(Settings(reports_dir=tmp_path), result, "m:1")
    assert path.read_text(encoding="utf-8").startswith("# Fresh-data evaluation")
    assert (tmp_path / "fresh_evaluation.json").exists()
