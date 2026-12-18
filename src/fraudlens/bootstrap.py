"""Composition root: the only place where adapters are chosen and wired to core ports.

The scoring API image installs only the serving dependencies (no MLflow, Kaggle client,
PyTorch or LightGBM), so the training adapters are imported inside the functions that
build them, and importing this module never needs them.
"""

from __future__ import annotations

import json
import logging
from typing import TYPE_CHECKING

from fraudlens.adapters.onnx_model import OnnxModel
from fraudlens.adapters.redis_features import RedisOnlineFeatureEngine
from fraudlens.adapters.redis_score_log import RedisScoreLog
from fraudlens.adapters.system_clock import SystemClock
from fraudlens.config import Settings
from fraudlens.core.demo import demo_transactions
from fraudlens.core.features import FeatureConfig, FeatureStoreUnavailableError
from fraudlens.core.ports import Clock, RawDataDownloader
from fraudlens.core.scoring import ScoringService
from fraudlens.core.serving import ServingBundle

if TYPE_CHECKING:
    from fastapi import FastAPI

    from fraudlens.adapters.mlflow_sink import MlflowMetricsSink


log = logging.getLogger("fraudlens.bootstrap")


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
    candidate, candidate_version = build_candidate(settings, bundle)
    return ScoringService(
        bundle,
        OnnxModel(bundle.onnx_path),
        features,
        build_clock(),
        build_score_log(settings),
        candidate=candidate,
        candidate_version=candidate_version,
        treatment_share=settings.ab_treatment_share if candidate is not None else 0.0,
        ab_salt=settings.ab_salt,
    )


def build_candidate(settings: Settings, bundle: ServingBundle) -> tuple[OnnxModel | None, str]:
    """The FL-21 candidate at ``FRAUDLENS_CANDIDATE_DIR``, checked against the bundle.

    It must read the same inputs (columns and history) as the champion, because both score
    the same encoded tensors. Returns ``(None, "")`` when no candidate is configured.
    """
    if settings.candidate_dir is None:
        if settings.ab_treatment_share:
            msg = "FRAUDLENS_AB_TREATMENT_SHARE needs FRAUDLENS_CANDIDATE_DIR"
            raise ValueError(msg)
        return None, ""
    card = json.loads((settings.candidate_dir / "student.json").read_text(encoding="utf-8"))
    expected = {
        "numeric_columns": list(bundle.scaler.columns),
        "categorical_columns": [v.column for v in bundle.vocabularies],
        "vocab_sizes": [v.size for v in bundle.vocabularies],
        "history": bundle.history,
    }
    found = {key: card.get(key) for key in expected}
    if found != expected:
        msg = f"the candidate in {settings.candidate_dir} reads other inputs than the bundle"
        raise ValueError(msg)
    label = f"{bundle.model_name}:{card.get('model_version', 'candidate')}"
    return OnnxModel(settings.candidate_dir / "student.onnx"), label


def build_app(settings: Settings | None = None) -> FastAPI:
    """The FL-18 API, for ``uvicorn fraudlens.bootstrap:build_app --factory``.

    The scoring service (bundle, ONNX session, Redis client) is built once, when the app
    starts, not per request.
    """
    from fraudlens.api.app import create_app  # noqa: PLC0415 - keeps FastAPI out of training
    from fraudlens.api.logs import configure_logging  # noqa: PLC0415

    resolved = settings or Settings()
    configure_logging(resolved.log_level)
    return create_app(lambda: start_scoring_service(resolved))


def start_scoring_service(settings: Settings) -> ScoringService:
    """Build the scoring service, warm its models and, when asked, seed the demo customers.

    Seeding needs Redis; if Redis is not up yet the API still starts (``/ready`` says 503
    until it is) and the demo customers simply start with no history (FL-22).
    """
    service = build_scoring_service(settings)
    service.warm_up()
    if settings.seed_demo:
        try:
            added = service.seed(demo_transactions(service.clock.now()))
        except FeatureStoreUnavailableError:
            log.warning("demo customers not seeded: the feature store cannot be reached")
        else:
            log.info("demo customers seeded", extra={"transactions": added})
    return service
