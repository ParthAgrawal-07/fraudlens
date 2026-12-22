"""FL-81: ``scripts/replay.py`` reports refused requests and can fail on them."""

from __future__ import annotations

import argparse
import importlib.util
from datetime import UTC, datetime
from pathlib import Path
from types import ModuleType

import polars as pl
import pytest

from fraudlens.core.replay import ReplayRecord

ROOT = Path(__file__).resolve().parents[2]


@pytest.fixture
def script() -> ModuleType:
    spec = importlib.util.spec_from_file_location("replay", ROOT / "scripts" / "replay.py")
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _record(status: int) -> ReplayRecord:
    return ReplayRecord(
        kind="score",
        transaction_id=1,
        scenario="replay",
        event_time=datetime(2018, 5, 1, tzinfo=UTC),
        is_fraud=False,
        scheduled_s=0.0,
        sent_s=0.0,
        latency_ms=1.0,
        status=status,
        decision="approve" if status == 200 else None,
    )


def _replay_with(monkeypatch: pytest.MonkeyPatch, script: ModuleType, statuses: list[int]) -> None:
    async def fake(_args: argparse.Namespace) -> list[ReplayRecord]:
        return [_record(status) for status in statuses]

    monkeypatch.setattr(script, "_replay", fake)


@pytest.mark.parametrize("status", [0, 404, 429, 503])
def test_fail_on_error_exits_after_writing_the_log(
    script: ModuleType, monkeypatch: pytest.MonkeyPatch, tmp_path: Path, status: int
) -> None:
    _replay_with(monkeypatch, script, [200, status])
    log = tmp_path / "run.parquet"
    with pytest.raises(SystemExit, match="1 of 2 requests were not answered 200"):
        script.main(["--fail-on-error", "--log", str(log)])
    assert pl.read_parquet(log)["status"].sort().to_list() == sorted([200, status])


def test_fail_on_error_passes_when_every_request_is_answered(
    script: ModuleType, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    _replay_with(monkeypatch, script, [200, 200])
    script.main(["--fail-on-error", "--log", str(tmp_path / "run.parquet")])


def test_refused_requests_are_explained_but_not_fatal_by_default(
    script: ModuleType,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    _replay_with(monkeypatch, script, [200, 429])
    script.main(["--log", str(tmp_path / "run.parquet")])
    out = capsys.readouterr().out
    assert "non-200 answers by status: {429: 1}" in out
    assert "FRAUDLENS_RATE_LIMIT_PER_MINUTE=0" in out
