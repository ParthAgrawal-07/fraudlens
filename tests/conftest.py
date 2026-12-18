"""Shared test setup.

Tests never touch the real dataset or the network: MLflow telemetry is off, every Kaggle
download entry point raises, and (FL-23) any socket connection to a public internet address
raises :class:`NetworkUsedInTestError`, so a test that tries to download anything fails
loudly. Loopback, private-network and Unix-socket connections (Redis, Testcontainers, the
Docker daemon) are allowed.
"""

from __future__ import annotations

import importlib
import importlib.util
import ipaddress
import socket
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest

from fraudlens.config import Settings


class NetworkUsedInTestError(AssertionError):
    """A test tried to reach the internet (for example to download the dataset)."""


_real_connect = socket.socket.connect
_real_connect_ex = socket.socket.connect_ex
_real_getaddrinfo = socket.getaddrinfo


def _is_public(host: str) -> bool:
    try:
        addresses = [ipaddress.ip_address(host.split("%", 1)[0])]
    except ValueError:
        if host == "localhost":
            return False
        try:
            infos = _real_getaddrinfo(host, None)
        except OSError:
            return False  # cannot resolve: the connection fails on its own
        addresses = [ipaddress.ip_address(str(info[4][0]).split("%", 1)[0]) for info in infos]
    return any(address.is_global for address in addresses)


def _check(sock: socket.socket, address: Any) -> None:
    if sock.family in (socket.AF_INET, socket.AF_INET6) and isinstance(address, tuple):
        host = str(address[0])
        if _is_public(host):
            msg = (
                f"tests must not use the internet (tried {host}:{address[1]}); "
                "use tests/fixtures and a local Redis instead"
            )
            raise NetworkUsedInTestError(msg)


def _guarded_connect(self: socket.socket, address: Any) -> None:
    _check(self, address)
    _real_connect(self, address)


def _guarded_connect_ex(self: socket.socket, address: Any) -> int:
    _check(self, address)
    return _real_connect_ex(self, address)


@pytest.fixture(autouse=True, scope="session")
def _no_internet() -> Iterator[None]:
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(socket.socket, "connect", _guarded_connect)
        patch.setattr(socket.socket, "connect_ex", _guarded_connect_ex)
        yield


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


TINY_SEQUENCE_PARAMS = {
    "gru": {"d_model": 8, "hidden": 8, "time_hidden": 4},
    "transformer": {"d_model": 8, "n_heads": 2, "n_layers": 1, "d_ff": 16, "time_hidden": 4},
}


@pytest.fixture(scope="session")
def trained_root(tmp_path_factory: pytest.TempPathFactory, sequences_data_dir: Path) -> Path:
    """A workspace with its own copy of ``sequences_data_dir`` (as ``data/``), a throwaway
    MLflow store holding a registered ``fraudlens-lgbm``, and one seed of each sequence model
    in ``checkpoints/``. Shared by the session: copy it before writing to it."""
    import shutil  # noqa: PLC0415

    from fraudlens.training import lgbm, train_sequence  # noqa: PLC0415
    from fraudlens.training.trainer import TrainerConfig  # noqa: PLC0415

    root = tmp_path_factory.mktemp("trained")
    shutil.copytree(sequences_data_dir, root / "data")
    settings = workspace_settings(root)
    fast = lgbm.LgbmConfig(n_trials=2, max_rounds=100, early_stopping_rounds=10, num_threads=2)
    lgbm.run(settings, fast)
    for kind, params in TINY_SEQUENCE_PARAMS.items():
        train_sequence.train_one(
            settings,
            kind=kind,  # type: ignore[arg-type]
            seed=1,
            model_params=params,
            trainer_config=TrainerConfig(epochs=1, batch_size=256, device="cpu"),
            use_mlflow=False,
        )
    return root


def workspace_settings(root: Path) -> Settings:
    """Settings whose data, reports, checkpoints and MLflow store all live under ``root``."""
    return Settings(
        data_dir=root / "data",
        reports_dir=root / "reports",
        checkpoint_dir=root / "checkpoints",
        mlflow_tracking_uri=f"sqlite:///{root / 'mlflow.db'}",
        mlflow_artifact_root=root / "artifacts",
    )


@pytest.fixture
def trained_copy(trained_root: Path, tmp_path: Path) -> Path:
    """A private copy of ``trained_root`` that a test may write to."""
    import shutil  # noqa: PLC0415

    target = tmp_path / "workspace"
    shutil.copytree(trained_root, target)
    return target


@pytest.fixture(scope="session")
def served_root(tmp_path_factory: pytest.TempPathFactory, trained_root: Path) -> Path:
    """A copy of ``trained_root`` after ``make ensemble`` (GRU), ``make student`` (tiny, one
    epoch) and ``make bundle``: the serving bundle is in ``bundle/``. Shared by the session:
    tests must treat it as read-only."""
    import shutil  # noqa: PLC0415

    from fraudlens.models.student import StudentConfig  # noqa: PLC0415
    from fraudlens.training import bundle, distill, ensemble  # noqa: PLC0415

    root = tmp_path_factory.mktemp("served") / "workspace"
    shutil.copytree(trained_root, root)
    settings = workspace_settings(root).model_copy(update={"bundle_dir": root / "bundle"})
    ensemble.run(settings, ensemble.EnsembleConfig(sequence_model="gru", folds=3, device="cpu"))
    distill.run(
        settings,
        distill.DistillConfig(
            student=StudentConfig(d_model=8, hidden=8, mlp_hidden=16),
            epochs=1,
            device="cpu",
            latency_samples=5,
        ),
    )
    bundle.run(settings, bundle.BundleConfig(rows=3000, check_rows=2000))
    return root
