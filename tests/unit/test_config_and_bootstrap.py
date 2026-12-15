from datetime import UTC
from pathlib import Path

import pytest

from fraudlens.adapters.mlflow_sink import MlflowMetricsSink
from fraudlens.bootstrap import build_clock, build_metrics_sink
from fraudlens.config import Settings


def test_defaults_point_at_local_folders(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.chdir(tmp_path)  # no stray .env
    settings = Settings()
    assert settings.data_dir == Path("data")
    assert settings.mlflow_tracking_uri.startswith("sqlite:///")
    assert settings.seed == 42


def test_environment_overrides(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("FRAUDLENS_DATA_DIR", "/tmp/elsewhere")
    monkeypatch.setenv("FRAUDLENS_SEED", "7")
    settings = Settings()
    assert settings.data_dir == Path("/tmp/elsewhere")
    assert settings.seed == 7


def test_negative_seed_is_rejected(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("FRAUDLENS_SEED", "-1")
    with pytest.raises(ValueError, match="seed"):
        Settings()


def test_bootstrap_wires_adapters(tmp_path: Path) -> None:
    assert build_clock().now().tzinfo is UTC
    sink = build_metrics_sink(Settings(mlflow_artifact_root=tmp_path), run_name="x")
    assert isinstance(sink, MlflowMetricsSink)
