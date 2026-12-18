import json
import shutil
from pathlib import Path

import polars as pl
import pytest

from fraudlens.core.datasets import IeeeCisSpec
from fraudlens.core.layout import DataLayout
from fraudlens.training import data_pipeline
from fraudlens.training.splits import main


class NoDownload:
    def download(self, *_args: object) -> None:
        raise AssertionError


@pytest.fixture
def data_dir(tmp_path: Path, raw_ieee_dir: Path) -> Path:
    layout = DataLayout(tmp_path / "data")
    shutil.copytree(raw_ieee_dir, layout.raw_dir("ieee-cis"))
    data_pipeline.run(IeeeCisSpec(), layout, NoDownload())
    return layout.root


def test_make_splits_writes_gold_and_manifest(
    data_dir: Path, mlflow_store: tuple[str, Path], monkeypatch: pytest.MonkeyPatch
) -> None:
    uri, artifacts = mlflow_store
    monkeypatch.setenv("FRAUDLENS_DATA_DIR", str(data_dir))
    monkeypatch.setenv("FRAUDLENS_MLFLOW_TRACKING_URI", uri)
    monkeypatch.setenv("FRAUDLENS_MLFLOW_ARTIFACT_ROOT", str(artifacts))
    assert main([]) == 0

    layout = DataLayout(data_dir)
    parts = {n: pl.read_parquet(layout.gold_split(n)) for n in ("train", "val", "test")}
    assert parts["train"]["event_time"].max() < parts["val"]["event_time"].min()
    assert parts["val"]["event_time"].max() < parts["test"]["event_time"].min()
    manifest = json.loads((layout.gold_dir / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["data_version"] == layout.version_file.read_text(encoding="utf-8").strip()
    assert manifest["gap_days"] == 7
    assert sum(p["rows"] for p in manifest["splits"].values()) == sum(
        f.height for f in parts.values()
    )


def test_bad_fractions_write_nothing(data_dir: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("FRAUDLENS_DATA_DIR", str(data_dir))
    with pytest.raises(ValueError, match="train_frac"):
        main(["--train-frac", "0.9", "--val-frac", "0.2", "--no-mlflow"])
    assert not DataLayout(data_dir).gold_dir.exists()
