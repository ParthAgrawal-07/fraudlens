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
