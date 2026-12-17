"""Composition root: the only place where adapters are chosen and wired to core ports."""

from fraudlens.adapters.kaggle_download import KagglehubDownloader
from fraudlens.adapters.mlflow_sink import MlflowMetricsSink
from fraudlens.adapters.redis_features import RedisOnlineFeatureEngine
from fraudlens.adapters.system_clock import SystemClock
from fraudlens.config import Settings
from fraudlens.core.features import FeatureConfig
from fraudlens.core.ports import Clock, RawDataDownloader


def build_clock() -> Clock:
    return SystemClock()


def build_metrics_sink(
    settings: Settings, run_name: str, *, nested: bool = False
) -> MlflowMetricsSink:
    """Return an MLflow sink for one run; use it as a context manager."""
    return MlflowMetricsSink(
        tracking_uri=settings.mlflow_tracking_uri,
        artifact_root=settings.mlflow_artifact_root,
        experiment_name=settings.experiment_name,
        run_name=run_name,
        nested=nested,
    )


def build_downloader() -> RawDataDownloader:
    return KagglehubDownloader()


def build_online_features(
    settings: Settings, config: FeatureConfig | None = None, *, prefix: str | None = None
) -> RedisOnlineFeatureEngine:
    """The Redis online feature engine at ``FRAUDLENS_REDIS_URL`` (FL-17)."""
    return RedisOnlineFeatureEngine.from_url(
        settings.redis_url, config=config, prefix=prefix or settings.redis_prefix
    )
