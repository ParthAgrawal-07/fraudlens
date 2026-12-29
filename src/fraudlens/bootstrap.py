"""Composition root: the only place where adapters are chosen and wired to core ports.

The scoring API image installs only the serving dependencies (no MLflow, Kaggle client,
PyTorch or LightGBM), so the training adapters are imported inside the functions that
build them, and importing this module never needs them.
"""

from __future__ import annotations

import json
import logging
from typing import TYPE_CHECKING

from fraudlens.adapters.aes_text import AesText
from fraudlens.adapters.onnx_model import OnnxModel, tuned_options
from fraudlens.adapters.otel_tracing import OtelTracer
from fraudlens.adapters.redis_audit_log import RedisAuditLog
from fraudlens.adapters.redis_cache import RedisCache
from fraudlens.adapters.redis_cases import RedisCaseStore
from fraudlens.adapters.redis_connection import connect
from fraudlens.adapters.redis_dead_letters import RedisDeadLetters
from fraudlens.adapters.redis_errors import RedisErrorTracker
from fraudlens.adapters.redis_features import RedisOnlineFeatureEngine
from fraudlens.adapters.redis_flags import RedisFlagStore
from fraudlens.adapters.redis_idempotency import RedisIdempotencyStore
from fraudlens.adapters.redis_ratelimit import RedisTokenBucketLimiter
from fraudlens.adapters.redis_score_log import RedisScoreLog
from fraudlens.adapters.redis_sessions import RedisSessionStore
from fraudlens.adapters.system_clock import SystemClock
from fraudlens.config import Settings
from fraudlens.core.access import FAILURE_BURST, AccessPolicy, KeyRing, Role, parse_networks
from fraudlens.core.batching import MicroBatcher
from fraudlens.core.breaker import CircuitBreaker
from fraudlens.core.demo import demo_transactions
from fraudlens.core.features import FeatureConfig, FeatureStoreUnavailableError
from fraudlens.core.flags import FeatureFlags, catalogue
from fraudlens.core.optimized import OptimizedModels
from fraudlens.core.policy import StudentPolicy
from fraudlens.core.ports import Clock, RawDataDownloader, TensorModel
from fraudlens.core.ratelimit import (
    FallbackLimiter,
    Limiters,
    RateLimiter,
    TokenBucketLimiter,
)
from fraudlens.core.scoring import ScoringService
from fraudlens.core.seal import Sealer
from fraudlens.core.serving import ServingBundle
from fraudlens.core.twostep import TwoStep, parse_secrets
from fraudlens.core.versioning import file_sha256
from fraudlens.core.webhooks import WebhookVerifier

if TYPE_CHECKING:
    from fastapi import FastAPI
    from redis import Redis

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
    breaker: CircuitBreaker | None = None,
) -> RedisOnlineFeatureEngine:
    """The Redis online feature engine at ``FRAUDLENS_REDIS_URL`` (FL-17), with connection
    retries and, for serving, a circuit breaker (FL-73)."""
    return RedisOnlineFeatureEngine.from_url(
        settings.redis_url,
        socket_timeout=socket_timeout,
        retries=settings.redis_retries,
        config=config,
        prefix=prefix or settings.redis_prefix,
        history=history,
        breaker=breaker,
    )


def build_redis(settings: Settings) -> Redis:
    """FL-91: the one bounded connection pool an API process shares between its adapters."""
    return connect(
        settings.redis_url,
        socket_timeout=settings.redis_timeout_seconds,
        retries=settings.redis_retries,
        max_connections=settings.redis_max_connections,
    )


def build_breaker(settings: Settings, name: str) -> CircuitBreaker:
    return CircuitBreaker(settings.breaker_failures, settings.breaker_reset_seconds, name=name)


def build_case_store(
    settings: Settings, breaker: CircuitBreaker | None = None, client: Redis | None = None
) -> RedisCaseStore:
    """FL-75: analysts' cases, next to the online features; closed cases expire with the
    audit retention."""
    return RedisCaseStore(
        client or build_redis(settings),
        settings.redis_prefix,
        retention_days=settings.audit_retention_days,
        breaker=breaker,
        cipher=AesText.parse(settings.data_keys.get_secret_value()),
    )


def build_audit_log(
    settings: Settings, breaker: CircuitBreaker | None = None, client: Redis | None = None
) -> RedisAuditLog:
    """The FL-73 audit trail: a Redis Stream next to the online features."""
    return RedisAuditLog(
        client or build_redis(settings),
        key=settings.audit_log_key,
        retention_days=settings.audit_retention_days,
        maxlen=settings.audit_maxlen,
        breaker=breaker,
        sealer=Sealer.parse(settings.audit_keys.get_secret_value()),
    )


def build_idempotency_store(
    settings: Settings, breaker: CircuitBreaker | None = None, client: Redis | None = None
) -> RedisIdempotencyStore | None:
    """FL-83: the answers kept for ``Idempotency-Key`` retries, or None when off."""
    if settings.idempotency_ttl_seconds == 0:
        return None
    return RedisIdempotencyStore(
        client or build_redis(settings),
        settings.redis_prefix,
        ttl_s=settings.idempotency_ttl_seconds,
        breaker=breaker,
        cipher=AesText.parse(settings.data_keys.get_secret_value()),
    )


def build_cache(
    settings: Settings, breaker: CircuitBreaker | None = None, client: Redis | None = None
) -> RedisCache:
    """FL-88: short-lived answers, next to the online features."""
    return RedisCache(
        client or build_redis(settings),
        settings.redis_prefix,
        breaker=breaker,
    )


def build_limiters(
    settings: Settings,
    breaker: CircuitBreaker | None = None,
    access: AccessPolicy | None = None,
) -> Limiters | None:
    """FL-90: rate limits counted in Redis for all instances together, each with its own
    buckets to fall back on; None (``FRAUDLENS_RATE_LIMIT_STORE=memory``) counts per process.
    ``access`` names the keys with a limit of their own (FL-106)."""
    if settings.rate_limit_store == "memory":
        return None
    # No retries: a limit is not worth waiting for, and the fallback is ready.
    # Its own connections, so a queue for the others does not hold up the limit check.
    client = connect(
        settings.redis_url,
        socket_timeout=settings.redis_timeout_seconds,
        retries=0,
        max_connections=max(1, settings.redis_max_connections // 2),
    )

    def shared(scope: str, rate: float, burst: int) -> RateLimiter:
        return FallbackLimiter(
            RedisTokenBucketLimiter(
                client, rate, burst, scope=scope, prefix=settings.redis_prefix, breaker=breaker
            ),
            TokenBucketLimiter(rate, burst),
        )

    rate = settings.rate_limit_per_minute
    return Limiters(
        requests=shared("requests", rate, settings.rate_limit_burst) if rate > 0 else None,
        failures=shared("failures", settings.auth_failures_per_minute, FAILURE_BURST),
        own={
            key_id: shared("requests", *limit)
            for key_id, limit in (access.own_limits() if access else {}).items()
        },
    )


def build_tracer(settings: Settings) -> OtelTracer | None:
    """FL-86: OpenTelemetry spans to ``FRAUDLENS_OTLP_ENDPOINT``, or None when it is empty."""
    if not settings.otlp_endpoint:
        return None
    return OtelTracer.to_endpoint(
        settings.otlp_endpoint,
        sample_ratio=settings.trace_sample_ratio,
        build=settings.build_sha,
    )


def build_score_log(settings: Settings, client: Redis | None = None) -> RedisScoreLog | None:
    """The Redis Stream score log the drift job reads (FL-20), or None when it is off."""
    if settings.score_log_maxlen == 0:
        return None
    return RedisScoreLog(
        client or build_redis(settings),
        key=settings.score_log_key,
        maxlen=settings.score_log_maxlen,
        retention_days=settings.score_log_retention_days,
        breaker=build_breaker(settings, "score log"),
    )


def build_scoring_service(
    settings: Settings,
    *,
    engine: RedisOnlineFeatureEngine | None = None,
    client: Redis | None = None,
    flags: FeatureFlags | None = None,
) -> ScoringService:
    """The FL-18 scoring service: the bundle at ``FRAUDLENS_BUNDLE_DIR``, its student in ONNX
    Runtime, the Redis online features (with the bundle's feature config), the clock and
    the FL-20 score log."""
    if settings.explanations == "direct" and settings.uses("microbatch"):
        raise ValueError("direct explanations score a batch per request; turn off microbatch")
    bundle = ServingBundle.load(settings.bundle_dir)
    if bundle.policy and (
        bundle.policy.block_fpr > settings.max_block_fpr
        or bundle.policy.review_rate > settings.review_capacity
    ):
        raise ValueError("champion exceeds deployment limits")
    client = client or build_redis(settings)
    features = engine or RedisOnlineFeatureEngine(
        client,
        config=bundle.feature_config,
        prefix=settings.redis_prefix,
        history=bundle.history,
        breaker=build_breaker(settings, "feature store"),
    )
    candidate, candidate_version, policy = _candidate(settings, bundle)
    return ScoringService(
        bundle,
        build_student_model(settings, bundle),
        features,
        build_clock(),
        build_score_log(settings, client),
        candidate=candidate,
        candidate_version=candidate_version,
        candidate_policy=policy,
        treatment_share=settings.ab_treatment_share if candidate is not None else 0.0,
        ab_salt=settings.ab_salt,
        optimizations=settings.optimizations,
        explanations=settings.explanations,
        flags=flags,
    )


def build_flags(settings: Settings, client: Redis | None = None) -> FeatureFlags:
    """FL-97: the switches of this deployment, starting at what its settings say."""
    return FeatureFlags(
        catalogue(
            candidate_share=settings.ab_treatment_share if settings.candidate_dir else None,
            # Direct explanations score a batch per request, which micro-batching cannot take.
            direct_reasons=None
            if settings.uses("microbatch")
            else settings.explanations == "direct",
            webhooks=bool(settings.webhook_secrets.get_secret_value()),
        ),
        RedisFlagStore(
            client or build_redis(settings),
            settings.redis_prefix,
            breaker=build_breaker(settings, "feature flags"),
        ),
    )


def build_student_model(settings: Settings, bundle: ServingBundle) -> TensorModel:
    """The champion student as the API serves it, with the FL-24 ``optimizations`` applied.

    ``make bench-compare`` scores offline through this function too, so its offline
    metrics are those of the model the API runs in each mode.
    """
    if not settings.optimizations:
        return OnnxModel(bundle.onnx_path)  # v1: the exported graph, default session
    model = _optimized_onnx(settings, bundle)
    if settings.uses("microbatch"):
        return MicroBatcher(
            model,
            max_wait_ms=settings.batch_wait_ms,
            max_batch=settings.batch_max_rows,
            max_queue=settings.batch_queue,
            timeout_s=settings.batch_timeout_seconds,
        )
    return model


def _optimized_onnx(settings: Settings, bundle: ServingBundle) -> OnnxModel:
    if not settings.uses("onnx_opt") and not settings.uses("int8"):
        return OnnxModel(bundle.onnx_path)  # microbatch alone batches the exported graph
    optimized = OptimizedModels.load(bundle)
    path = bundle.onnx_path
    if settings.uses("int8"):
        if not optimized.int8.kept:
            msg = (
                f"int8 was rejected by make optimize-onnx ({optimized.int8.reason}); "
                "take it out of FRAUDLENS_OPTIMIZATIONS"
            )
            raise ValueError(msg)
        path = optimized.int8_path
    elif settings.uses("onnx_opt"):
        path = optimized.opt_path
    options = tuned_options(settings.onnx_threads) if settings.uses("onnx_opt") else None
    return OnnxModel(path, options=options)


def build_candidate(settings: Settings, bundle: ServingBundle) -> tuple[OnnxModel | None, str]:
    """The FL-21 candidate at ``FRAUDLENS_CANDIDATE_DIR``, checked against the bundle.

    It must read the same inputs (columns and history) as the champion, because both score
    the same encoded tensors. Returns ``(None, "")`` when no candidate is configured.
    """
    model, label, _ = _candidate(settings, bundle)
    return model, label


def _candidate(
    settings: Settings, bundle: ServingBundle
) -> tuple[OnnxModel | None, str, StudentPolicy | None]:
    if settings.candidate_dir is None:
        if settings.ab_treatment_share:
            msg = "FRAUDLENS_AB_TREATMENT_SHARE needs FRAUDLENS_CANDIDATE_DIR"
            raise ValueError(msg)
        return None, "", None
    card = json.loads((settings.candidate_dir / "student.json").read_text(encoding="utf-8"))
    expected = {
        "numeric_columns": list(bundle.scaler.columns),
        "categorical_columns": [v.column for v in bundle.vocabularies],
        "vocab_sizes": [v.size for v in bundle.vocabularies],
        "history": bundle.history,
        "encoder_hash": bundle.encoder_hash,
        "data_version": bundle.data_version,
        "feature_config": {
            "label_delay_seconds": bundle.feature_config.label_delay.total_seconds(),
            "prior_strength": bundle.feature_config.prior_strength,
        },
    }
    found = {key: card.get(key) for key in expected}
    if found != expected:
        msg = f"the candidate in {settings.candidate_dir} reads other inputs than the bundle"
        raise ValueError(msg)
    if file_sha256(settings.candidate_dir / "student.onnx") != card.get("onnx_sha256"):
        raise ValueError("candidate ONNX checksum mismatch")
    policy = StudentPolicy.load(card["policy"])
    if policy.block_fpr > settings.max_block_fpr or policy.review_rate > settings.review_capacity:
        raise ValueError("candidate exceeds deployment limits")
    label = f"{bundle.model_name}:{card.get('model_version', 'candidate')}"
    return OnnxModel(settings.candidate_dir / "student.onnx"), label, policy


def build_app(settings: Settings | None = None) -> FastAPI:
    """The FL-18 API, for ``uvicorn fraudlens.bootstrap:build_app --factory``.

    The scoring service (bundle, ONNX session, Redis client) is built once, when the app
    starts, not per request.
    """
    from fraudlens.api.app import Timeouts, create_app  # noqa: PLC0415 - no FastAPI in training
    from fraudlens.api.assets import cdn_base  # noqa: PLC0415
    from fraudlens.api.logs import configure_logging  # noqa: PLC0415

    resolved = settings or Settings()
    configure_logging(resolved.log_level)
    # FL-82: cases and the audit trail share a circuit of their own, so trouble there never
    # stops scoring.
    records = build_breaker(resolved, "cases and audit")
    redis = build_redis(resolved)
    access = build_access_policy(resolved)
    flags = build_flags(resolved, redis)
    return create_app(
        lambda: start_scoring_service(resolved, redis, flags),
        access=access,
        two_step=build_two_step(resolved, access, redis),
        errors=RedisErrorTracker(
            redis, resolved.redis_prefix, breaker=build_breaker(resolved, "errors")
        ),
        flags=flags,
        dead_letters=RedisDeadLetters(
            redis, resolved.redis_prefix, breaker=build_breaker(resolved, "dead letters")
        ),
        webhooks=WebhookVerifier.parse(resolved.webhook_secrets.get_secret_value()),
        max_body_bytes=resolved.max_body_bytes,
        max_requests=resolved.max_concurrent_requests,
        audit=build_audit_log(resolved, records, redis),
        cases=build_case_store(resolved, records, redis),
        build=resolved.build_sha or None,
        idempotency=build_idempotency_store(
            resolved, build_breaker(resolved, "idempotency keys"), redis
        ),
        timeouts=Timeouts(resolved.request_timeout_seconds, resolved.body_timeout_seconds),
        tracer=build_tracer(resolved),
        cache=build_cache(resolved, build_breaker(resolved, "cache"), redis),
        trends_cache_s=resolved.trends_cache_seconds,
        limiters=build_limiters(resolved, build_breaker(resolved, "rate limits"), access),
        dashboard_requests=resolved.dashboard_requests,
        asset_cdn=cdn_base(resolved.asset_cdn, resolved.build_sha),
    )


def build_access_policy(settings: Settings) -> AccessPolicy:
    """FL-72: who may call the API and how often, from ``FRAUDLENS_AUTH_*`` settings."""
    keyring = KeyRing.parse(settings.api_keys)
    if len(keyring) and not settings.auth_required:
        log.warning("API keys are configured but FRAUDLENS_AUTH_REQUIRED is off; not enforced")
    return AccessPolicy(
        required=settings.auth_required,
        keyring=keyring,
        rate_per_minute=settings.rate_limit_per_minute,
        burst=settings.rate_limit_burst,
        auth_failures_per_minute=settings.auth_failures_per_minute,
        trust_proxy_headers=settings.trust_proxy_headers,
        client_ip_header=settings.client_ip_header,
        trusted_proxy_hops=settings.trusted_proxy_hops,
        public_metrics=settings.public_metrics,
        admin_networks=parse_networks(settings.admin_networks),
        admin_second_factor=settings.admin_second_factor,
    )


def build_two_step(
    settings: Settings, access: AccessPolicy, client: Redis | None = None
) -> TwoStep | None:
    """FL-94: the keys that need a one-time code, or None when there are none."""
    codes = parse_secrets(settings.totp_secrets.get_secret_value())
    admins = {key.key_id for key in access.keyring.keys if key.role is Role.ADMIN}
    if access.admin_second_factor and not (access.required and admins & codes.keys()):
        # Refused at start, so the version before keeps running and nobody is locked out.
        raise ValueError(
            "FRAUDLENS_ADMIN_SECOND_FACTOR needs FRAUDLENS_AUTH_REQUIRED and an admin key "
            "with an entry in FRAUDLENS_TOTP_SECRETS"
        )
    if not codes:
        return None
    if not access.required:
        log.warning("a second factor is configured but FRAUDLENS_AUTH_REQUIRED is off")
    return TwoStep(
        access.keyring,
        codes,
        RedisSessionStore(
            client or build_redis(settings),
            settings.redis_prefix,
            breaker=build_breaker(settings, "sessions"),
        ),
        ttl_s=int(settings.session_hours * 3600),
    )


def start_scoring_service(
    settings: Settings, client: Redis | None = None, flags: FeatureFlags | None = None
) -> ScoringService:
    """Build the scoring service, warm its models and, when asked, seed the demo customers.

    Seeding needs Redis; if Redis is not up yet the API still starts (``/ready`` says 503
    until it is) and the demo customers simply start with no history (FL-22).
    """
    service = (
        build_scoring_service(settings, client=client, flags=flags)
        if client is not None
        else build_scoring_service(settings)
    )
    try:
        service.warm_up()
    except Exception:
        service.close()
        raise
    if settings.seed_demo:
        _seed_demo(service)
        # FL-73: an in-memory Redis that restarts loses the demo history; re-seed it when
        # the readiness check finds the store wiped.
        service.on_store_reset = lambda: _seed_demo(service)
    return service


def _seed_demo(service: ScoringService) -> None:
    try:
        added = service.seed(demo_transactions(service.clock.now()))
    except FeatureStoreUnavailableError:
        log.warning("demo customers not seeded: the feature store cannot be reached")
    else:
        service.demo_seeded = True
        log.info("demo customers seeded", extra={"transactions": added})
