import json
import shutil
from pathlib import Path

import polars as pl
import pytest

from fraudlens.core.datasets import IeeeCisSpec, PaySimSpec
from fraudlens.core.datasets.base import KaggleSource
from fraudlens.core.layout import DataLayout
from fraudlens.core.validation import DataValidationError
from fraudlens.core.versioning import read_version
from fraudlens.training import data_pipeline
from fraudlens.training.data import main
from tests.fixtures.make_fixture import build_raw_paysim


class CopyDownloader:
    """Fake RawDataDownloader: copies fixture files instead of calling Kaggle."""

    def __init__(self, source_dir: Path) -> None:
        self.source_dir = source_dir
        self.calls: list[KaggleSource] = []

    def download(self, source: KaggleSource, destination: Path) -> None:
        self.calls.append(source)
        destination.mkdir(parents=True, exist_ok=True)
        for path in self.source_dir.iterdir():
            shutil.copy(path, destination / path.name)


class NoDownload:
    def download(self, source: KaggleSource, destination: Path) -> None:
        msg = f"unexpected download of {source.handle} to {destination}"
        raise AssertionError(msg)


def test_pipeline_end_to_end(tmp_path: Path, raw_ieee_dir: Path) -> None:
    layout = DataLayout(tmp_path / "data")
    downloader = CopyDownloader(raw_ieee_dir)
    summary = data_pipeline.run(IeeeCisSpec(), layout, downloader)

    assert [s.handle for s in downloader.calls] == ["ieee-fraud-detection"]
    assert layout.bronze_table("ieee-cis", "transaction").exists()
    assert layout.bronze_table("ieee-cis", "identity").exists()
    silver = pl.read_parquet(layout.silver_transactions)
    assert summary.rows == silver.height == 2_000
    assert 0 < summary.fraud_rows < summary.rows
    assert read_version(layout.version_file) == summary.data_version
    manifest = json.loads(layout.silver_manifest.read_text(encoding="utf-8"))
    assert manifest["data_version"] == summary.data_version


def test_pipeline_is_idempotent_and_skips_download(tmp_path: Path, raw_ieee_dir: Path) -> None:
    layout = DataLayout(tmp_path / "data")
    first = data_pipeline.run(IeeeCisSpec(), layout, CopyDownloader(raw_ieee_dir))
    second = data_pipeline.run(IeeeCisSpec(), layout, NoDownload())
    assert first.data_version == second.data_version


def test_force_download_downloads_again(tmp_path: Path, raw_ieee_dir: Path) -> None:
    layout = DataLayout(tmp_path / "data")
    downloader = CopyDownloader(raw_ieee_dir)
    data_pipeline.run(IeeeCisSpec(), layout, downloader)
    data_pipeline.run(IeeeCisSpec(), layout, downloader, force_download=True)
    assert len(downloader.calls) == 2


def test_missing_files_after_download_is_explained(tmp_path: Path) -> None:
    empty = tmp_path / "empty"
    empty.mkdir()
    with pytest.raises(FileNotFoundError, match=r"train_transaction\.csv"):
        data_pipeline.run(IeeeCisSpec(), DataLayout(tmp_path / "data"), CopyDownloader(empty))


def test_bad_raw_data_stops_before_silver(tmp_path: Path, raw_ieee_dir: Path) -> None:
    broken = tmp_path / "broken"
    shutil.copytree(raw_ieee_dir, broken)
    csv = broken / "train_transaction.csv"
    frame = pl.read_csv(csv)
    frame.with_columns(pl.lit(-1.0).alias("TransactionAmt")).write_csv(csv)
    layout = DataLayout(tmp_path / "data")
    with pytest.raises(DataValidationError, match="TransactionAmt"):
        data_pipeline.run(IeeeCisSpec(), layout, CopyDownloader(broken))
    assert not layout.silver_transactions.exists()
    assert not layout.version_file.exists()


def test_paysim_pipeline(tmp_path: Path) -> None:
    source = tmp_path / "paysim"
    source.mkdir()
    spec = PaySimSpec()
    build_raw_paysim().write_csv(source / spec.raw_files["log"])
    summary = data_pipeline.run(spec, DataLayout(tmp_path / "data"), CopyDownloader(source))
    assert summary.dataset == "paysim"
    assert summary.rows == 500


def test_cli_logs_to_mlflow(
    tmp_path: Path,
    raw_ieee_dir: Path,
    mlflow_store: tuple[str, Path],
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    import mlflow  # noqa: PLC0415

    data_dir = tmp_path / "data"
    shutil.copytree(raw_ieee_dir, data_dir / "raw" / "ieee-cis")
    uri, artifacts = mlflow_store
    monkeypatch.setenv("FRAUDLENS_DATA_DIR", str(data_dir))
    monkeypatch.setenv("FRAUDLENS_MLFLOW_TRACKING_URI", uri)
    monkeypatch.setenv("FRAUDLENS_MLFLOW_ARTIFACT_ROOT", str(artifacts))
    assert main(["--dataset", "ieee-cis"]) == 0
    assert "data_version" in capsys.readouterr().out

    client = mlflow.MlflowClient(tracking_uri=uri)
    experiment = client.get_experiment_by_name("fraudlens")
    assert experiment is not None
    (run,) = client.search_runs([experiment.experiment_id])
    assert run.data.tags["data_version"] == read_version(data_dir / "VERSION")
    assert run.data.tags["stage"] == "data"
    assert "git_sha" in run.data.tags
    assert run.data.metrics["rows"] == 2_000
