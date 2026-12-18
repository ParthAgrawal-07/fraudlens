"""Training-serving skew test (FL-17): Redis online features equal offline features."""

from __future__ import annotations

import shutil
import uuid
from pathlib import Path

import fakeredis
import polars as pl
import pytest
from hypothesis import HealthCheck, given, settings

from fraudlens.adapters.redis_features import RedisOnlineFeatureEngine
from fraudlens.config import Settings
from fraudlens.core.datasets import IeeeCisSpec
from fraudlens.core.features import FEATURE_SPECS, compute_features
from fraudlens.core.features.skew import compare, ordered_events, replay
from fraudlens.core.layout import DataLayout
from fraudlens.training import data_pipeline, skew
from tests.unit.test_features_properties import CONFIG, transactions

SKEW_ROWS = 5000


def _silver(root: Path) -> pl.DataFrame:
    return pl.read_parquet(DataLayout(root).silver_transactions)


def test_fixture_replay_matches_offline_exactly(
    gold_data_dir: Path, fake_redis: fakeredis.FakeRedis
) -> None:
    frame = _silver(gold_data_dir)
    engine = RedisOnlineFeatureEngine(fake_redis)
    report, _ = skew.check(frame, engine)
    assert report.rows == frame.height == 2000
    assert report.ok, [f for f in report.features if f.mismatches]
    counts = [f for f in report.features if f.exact]
    assert counts
    assert all(f.max_abs_diff == 0 for f in counts)


@settings(
    max_examples=40, deadline=None, suppress_health_check=[HealthCheck.function_scoped_fixture]
)
@given(frame=transactions())
def test_random_tables_with_ties_match_offline(frame: pl.DataFrame) -> None:
    """Many events at the same instant, short label delay, null entities and sources."""
    engine = RedisOnlineFeatureEngine(
        fakeredis.FakeRedis(decode_responses=True), FEATURE_SPECS, CONFIG
    )
    online = replay(ordered_events(frame), engine)
    offline = compute_features(frame, FEATURE_SPECS, CONFIG)
    report = compare(online, offline, FEATURE_SPECS)
    assert report.ok, [f.examples for f in report.features if f.mismatches]


@pytest.fixture(scope="session")
def skew_data_dir(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """Silver built by the real pipeline from a 5,000-row synthetic IEEE-CIS table."""
    from tests.fixtures.make_fixture import write_raw_ieee  # noqa: PLC0415

    class NoDownload:
        def download(self, *_args: object) -> None:
            raise AssertionError

    layout = DataLayout(tmp_path_factory.mktemp("skew") / "data")
    write_raw_ieee(layout.raw_dir("ieee-cis"), rows=SKEW_ROWS, seed=11)
    data_pipeline.run(IeeeCisSpec(), layout, NoDownload())
    return layout.root


@pytest.mark.slow  # FL-23: a Redis container per run; nightly.yml runs it
def test_5000_historical_rows_through_real_redis(
    skew_data_dir: Path, redis_url: str, tmp_path: Path
) -> None:
    settings_ = Settings(
        data_dir=skew_data_dir, reports_dir=tmp_path / "reports", redis_url=redis_url
    )
    outcome = skew.run(settings_, rows=SKEW_ROWS)
    assert outcome.report.rows == SKEW_ROWS
    assert outcome.report.ok, [f for f in outcome.report.features if f.mismatches]
    assert "Training-serving skew: PASS" in outcome.report_path.read_text(encoding="utf-8")
    # the replay used its own prefix and cleaned up after itself
    engine = RedisOnlineFeatureEngine.from_url(redis_url, prefix=f"probe-{uuid.uuid4().hex}")
    assert not list(engine.client.scan_iter(match=f"{settings_.redis_prefix}-skew-*"))


def test_cli_reports_and_fails_on_skew(
    gold_data_dir: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    data = tmp_path / "data"
    shutil.copytree(gold_data_dir, data)
    monkeypatch.setenv("FRAUDLENS_DATA_DIR", str(data))
    monkeypatch.setenv("FRAUDLENS_REPORTS_DIR", str(tmp_path / "reports"))
    server = fakeredis.FakeServer()

    def fake_from_url(_url: str, **kwargs: object) -> RedisOnlineFeatureEngine:
        client = fakeredis.FakeRedis(server=server, decode_responses=True)
        return RedisOnlineFeatureEngine(client, **kwargs)  # type: ignore[arg-type]

    monkeypatch.setattr(RedisOnlineFeatureEngine, "from_url", fake_from_url)
    assert skew.main(["--rows", "300"]) == 0
    assert "PASS" in (tmp_path / "reports" / skew.REPORT_FILE).read_text(encoding="utf-8")
    assert not fakeredis.FakeRedis(server=server).keys("*")  # keys deleted afterwards

    # a different prior strength online than offline is skew, and the CLI says so
    original = skew.compute_features
    monkeypatch.setattr(
        skew,
        "compute_features",
        lambda frame, specs, config: original(
            frame, specs, type(config)(label_delay=config.label_delay, prior_strength=1.0)
        ),
    )
    assert skew.main(["--rows", "300"]) == 1
    report = (tmp_path / "reports" / skew.REPORT_FILE).read_text(encoding="utf-8")
    assert "FAIL" in report
    assert "device_fraud_rate" in report


def test_missing_silver_is_explained(tmp_path: Path, fake_redis: fakeredis.FakeRedis) -> None:
    settings_ = Settings(data_dir=tmp_path / "nothing", reports_dir=tmp_path / "reports")
    with pytest.raises(FileNotFoundError, match="make data"):
        skew.run(settings_, engine=RedisOnlineFeatureEngine(fake_redis))
