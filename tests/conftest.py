"""Shared test setup.

Tests never touch the real dataset or the network: MLflow telemetry is off and every
Kaggle download entry point raises, so a test that tries to download fails loudly.
"""

from __future__ import annotations

import importlib
import importlib.util
from pathlib import Path

import pytest


@pytest.fixture(autouse=True)
def _offline_and_isolated(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("MLFLOW_DISABLE_TELEMETRY", "true")
    monkeypatch.setenv("DO_NOT_TRACK", "true")
    if importlib.util.find_spec("kagglehub") is not None:
        kagglehub = importlib.import_module("kagglehub")

        def _refuse(*_args: object, **_kwargs: object) -> str:
            msg = "tests must not download data; use tests/fixtures instead"
            raise AssertionError(msg)

        for name in ("competition_download", "dataset_download"):
            if hasattr(kagglehub, name):
                monkeypatch.setattr(kagglehub, name, _refuse)


@pytest.fixture
def mlflow_store(tmp_path: Path) -> tuple[str, Path]:
    """A throwaway local MLflow store: (tracking URI, artifact root)."""
    return f"sqlite:///{tmp_path / 'mlflow.db'}", tmp_path / "artifacts"


@pytest.fixture(scope="session")
def raw_ieee_dir(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """Synthetic raw IEEE-CIS CSVs (2,000 rows), written once per test session."""
    from tests.fixtures.make_fixture import write_raw_ieee  # noqa: PLC0415

    directory = tmp_path_factory.mktemp("raw") / "ieee-cis"
    write_raw_ieee(directory)
    return directory


@pytest.fixture(scope="session")
def gold_data_dir(tmp_path_factory: pytest.TempPathFactory, raw_ieee_dir: Path) -> Path:
    """Data root with raw, bronze, silver, VERSION and gold splits built from the fixture by
    the real pipeline. Shared by the session: tests must treat it as read-only."""
    import shutil  # noqa: PLC0415

    import polars as pl  # noqa: PLC0415

    from fraudlens.core.datasets import IeeeCisSpec  # noqa: PLC0415
    from fraudlens.core.layout import DataLayout  # noqa: PLC0415
    from fraudlens.core.splits import time_split  # noqa: PLC0415
    from fraudlens.training import data_pipeline  # noqa: PLC0415
    from fraudlens.training.splits import write_gold  # noqa: PLC0415

    class NoDownload:
        def download(self, *_args: object) -> None:
            raise AssertionError

    layout = DataLayout(tmp_path_factory.mktemp("gold") / "data")
    shutil.copytree(raw_ieee_dir, layout.raw_dir("ieee-cis"))
    data_pipeline.run(IeeeCisSpec(), layout, NoDownload())
    write_gold(
        layout.silver_transactions, layout, time_split(pl.read_parquet(layout.silver_transactions))
    )
    return layout.root


@pytest.fixture(scope="session")
def features_data_dir(tmp_path_factory: pytest.TempPathFactory, gold_data_dir: Path) -> Path:
    """A copy of ``gold_data_dir`` after ``make features``: gold/features_*.parquet exist.
    Shared by the session: tests must treat it as read-only."""
    import shutil  # noqa: PLC0415

    from fraudlens.config import Settings  # noqa: PLC0415
    from fraudlens.core.features import FeatureConfig  # noqa: PLC0415
    from fraudlens.training import features  # noqa: PLC0415

    root = tmp_path_factory.mktemp("features") / "data"
    shutil.copytree(gold_data_dir, root)
    features.run(Settings(data_dir=root), FeatureConfig(), use_mlflow=False)
    return root


@pytest.fixture(scope="session")
def sequences_data_dir(tmp_path_factory: pytest.TempPathFactory, features_data_dir: Path) -> Path:
    """A copy of ``features_data_dir`` after ``make sequences`` (max_len 8): gold/sequences/
    exists. Shared by the session: tests must treat it as read-only."""
    import shutil  # noqa: PLC0415

    from fraudlens.core.features import FeatureConfig  # noqa: PLC0415
    from fraudlens.core.layout import DataLayout  # noqa: PLC0415
    from fraudlens.core.sequences import SequenceConfig  # noqa: PLC0415
    from fraudlens.training import sequences  # noqa: PLC0415

    root = tmp_path_factory.mktemp("sequences") / "data"
    shutil.copytree(features_data_dir, root)
    sequences.build(DataLayout(root), SequenceConfig(max_len=8), FeatureConfig())
    return root
