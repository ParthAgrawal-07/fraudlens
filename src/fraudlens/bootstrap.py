"""Composition root: the only place where adapters are chosen and wired to core ports.

The scoring API image installs only the serving dependencies (no MLflow, Kaggle client,
PyTorch or LightGBM), so the training adapters are imported inside the functions that
build them, and importing this module never needs them.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from fraudlens.adapters.onnx_model import OnnxModel
from fraudlens.adapters.redis_features import RedisOnlineFeatureEngine
from fraudlens.adapters.redis_score_log import RedisScoreLog
from fraudlens.adapters.system_clock import SystemClock
from fraudlens.config import Settings
from fraudlens.core.features import FeatureConfig
from fraudlens.core.ports import Clock, RawDataDownloader
from fraudlens.core.scoring import ScoringService
from fraudlens.core.serving import ServingBundle

if TYPE_CHECKING:
    from fastapi import FastAPI

    from fraudlens.adapters.mlflow_sink import MlflowMetricsSink


def build_clock() -> Clock:
    return SystemClock()


def build_metrics_sink(
    settings: Settings, run_name: str, *, nested: bool = False
) -> MlflowMetricsSink:
    """Return an MLflow sink for one run; use it as a context manager."""
    from fraudlens.adapters.mlflow_sink import MlflowMetricsSink  # noqa: PLC0415 - see above

    return MlflowMetricsSink(
        tracking_uri=settings.mlflow_tracking_uri,
        artifact_root=settings.mlflow_artifact_root,
        experiment_name=settings.experiment_name,
        run_name=run_name,
        nested=nested,
    )


def build_downloader() -> RawDataDownloader:
    from fraudlens.adapters.kaggle_download import KagglehubDownloader  # noqa: PLC0415

    return KagglehubDownloader()


def build_online_features(
    settings: Settings,
    config: FeatureConfig | None = None,
    *,
    prefix: str | None = None,
    history: int = 16,
    socket_timeout: float | None = None,
) -> RedisOnlineFeatureEngine:
    """The Redis online feature engine at ``FRAUDLENS_REDIS_URL`` (FL-17)."""
    return RedisOnlineFeatureEngine.from_url(
        settings.redis_url,
        socket_timeout=socket_timeout,
        config=config,
        prefix=prefix or settings.redis_prefix,
        history=history,
    )


def build_score_log(settings: Settings) -> RedisScoreLog | None:
    """The Redis Stream score log the drift job reads (FL-20), or None when it is off."""
    if settings.score_log_maxlen == 0:
        return None
    return RedisScoreLog.from_url(
        settings.redis_url,
        key=settings.score_log_key,
        maxlen=settings.score_log_maxlen,
        socket_timeout=settings.redis_timeout_seconds,
    )


def build_scoring_service(
    settings: Settings, *, engine: RedisOnlineFeatureEngine | None = None
) -> ScoringService:
    """The FL-18 scoring service: the bundle at ``FRAUDLENS_BUNDLE_DIR``, its student in ONNX
    Runtime, the Redis online features (with the bundle's feature config), the clock and
    the FL-20 score log."""
    bundle = ServingBundle.load(settings.bundle_dir)
    features = engine or build_online_features(
        settings,
        bundle.feature_config,
        history=bundle.history,
        socket_timeout=settings.redis_timeout_seconds,
    )
    return ScoringService(
        bundle, OnnxModel(bundle.onnx_path), features, build_clock(), build_score_log(settings)
    )


def build_app(settings: Settings | None = None) -> FastAPI:
    """The FL-18 API, for ``uvicorn fraudlens.bootstrap:build_app --factory``.

    The scoring service (bundle, ONNX session, Redis client) is built once, when the app
    starts, not per request.
    """
    from fraudlens.api.app import create_app  # noqa: PLC0415 - keeps FastAPI out of training
    from fraudlens.api.logs import configure_logging  # noqa: PLC0415

    resolved = settings or Settings()
    configure_logging(resolved.log_level)
    return create_app(lambda: build_scoring_service(resolved))
