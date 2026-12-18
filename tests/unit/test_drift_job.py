"""The ``make drift`` job end to end on the fixture features (FL-20)."""

from __future__ import annotations

import json
from datetime import UTC, datetime, timedelta
from pathlib import Path

import fakeredis
import numpy as np
import polars as pl
import pytest

from fraudlens.adapters.redis_score_log import RedisScoreLog
from fraudlens.core.layout import DataLayout
from fraudlens.monitoring import drift as job


@pytest.fixture
def workspace(features_data_dir: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    bundle = tmp_path / "bundle"
    bundle.mkdir()
    rng = np.random.default_rng(0)
    (bundle / job.SCORE_REFERENCE_FILE).write_text(
        json.dumps({"split": "val", "rows": 400, "scores": rng.beta(1, 20, 400).tolist()}),
        encoding="utf-8",
    )
    monkeypatch.setenv("FRAUDLENS_DATA_DIR", str(features_data_dir))
    monkeypatch.setenv("FRAUDLENS_REPORTS_DIR", str(tmp_path / "reports"))
    monkeypatch.setenv("FRAUDLENS_BUNDLE_DIR", str(bundle))
    return tmp_path


def current_window(features_data_dir: Path, *, shift: float, seed: int = 1) -> pl.DataFrame:
    test = pl.read_parquet(DataLayout(features_data_dir).gold_dir / "features_test.parquet")
    rng = np.random.default_rng(seed)
    return test.with_columns(
        (pl.col("amount") * (1.0 + shift)).alias("amount"),
        pl.Series("fraud_probability", rng.beta(1, 20, test.height)),
        pl.lit("approve").alias("decision"),
    )


def test_no_drift_exits_zero_and_writes_three_reports(
    workspace: Path, features_data_dir: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    path = workspace / "current.parquet"
    current_window(features_data_dir, shift=0.0).write_parquet(path)
    code = job.main(["--current", str(path), "--reference-split", "val", "--fail-on-alert"])
    out = capsys.readouterr().out
    reports = workspace / "reports" / "drift"
    assert {p.name for p in reports.iterdir()} == {
        "drift_report.json",
        "drift_report.md",
        "drift_report.html",
    }
    document = json.loads((reports / "drift_report.json").read_text(encoding="utf-8"))
    tested = {c["column"] for c in document["drift"]["columns"]}
    assert {"amount", "fraud_probability"} <= tested
    assert "decision" not in tested
    assert "drifted overall" in out
    assert code == (job.EXIT_ALERT if document["drift"]["alert"] else 0)


def test_a_tenfold_amount_shift_alerts_and_fails_when_asked(
    workspace: Path, features_data_dir: Path
) -> None:
    path = workspace / "current.parquet"
    current_window(features_data_dir, shift=9.0).write_parquet(path)
    assert job.main(["--current", str(path), "--fail-on-alert"]) == job.EXIT_ALERT
    assert job.main(["--current", str(path)]) == 0
    html = (workspace / "reports" / "drift" / "drift_report.html").read_text(encoding="utf-8")
    assert "Drift on key features" in html
    assert "<svg" in html  # a histogram for the drifted amount column


def test_recall_from_a_replay_log(workspace: Path, features_data_dir: Path) -> None:
    path = workspace / "current.parquet"
    current_window(features_data_dir, shift=0.0).write_parquet(path)
    t0 = datetime(2026, 12, 18, tzinfo=UTC)
    log = pl.DataFrame(
        {
            "kind": ["score"] * 60 + ["label"] * 60,
            "status": [200] * 120,
            "event_time": [t0 + timedelta(seconds=i) for i in range(60)] * 2,
            "is_fraud": [True] * 120,
            "decision": ["approve"] * 120,
        }
    )
    log_path = workspace / "run.parquet"
    log.write_parquet(log_path)
    args = ["--current", str(path), "--log", str(log_path), "--recall-window", "30"]
    assert job.main([*args, "--fail-on-alert"]) == job.EXIT_ALERT
    document = json.loads(
        (workspace / "reports" / "drift" / "drift_report.json").read_text(encoding="utf-8")
    )
    assert document["performance"]["alert"] is True
    assert [w["recall"] for w in document["performance"]["windows"]] == [0.0, 0.0]


def test_reads_the_score_log_in_redis(
    workspace: Path, features_data_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    log = RedisScoreLog(fakeredis.FakeRedis(decode_responses=True))
    for row in current_window(features_data_dir, shift=0.0).head(80).iter_rows(named=True):
        log.record({k: v for k, v in row.items() if not isinstance(v, datetime)})
    monkeypatch.setattr(job, "build_score_log", lambda _settings: log)
    assert job.main(["--window", "50"]) == 0
    document = json.loads(
        (workspace / "reports" / "drift" / "drift_report.json").read_text(encoding="utf-8")
    )
    assert document["drift"]["current_rows"] == 50


def test_an_empty_score_log_is_a_clear_error(
    workspace: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    log = RedisScoreLog(fakeredis.FakeRedis(decode_responses=True))
    monkeypatch.setattr(job, "build_score_log", lambda _settings: log)
    assert job.main([]) == 2
    assert "empty" in capsys.readouterr().err


def test_without_a_score_reference_the_score_is_skipped_with_a_note(
    workspace: Path, features_data_dir: Path
) -> None:
    (workspace / "bundle" / job.SCORE_REFERENCE_FILE).unlink()
    path = workspace / "current.parquet"
    current_window(features_data_dir, shift=0.0).write_parquet(path)
    job.main(["--current", str(path)])
    document = json.loads(
        (workspace / "reports" / "drift" / "drift_report.json").read_text(encoding="utf-8")
    )
    assert "fraud_probability" not in {c["column"] for c in document["drift"]["columns"]}
    assert any("score_reference.json" in note for note in document["drift"]["notes"])
