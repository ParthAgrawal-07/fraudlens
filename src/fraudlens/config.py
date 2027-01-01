"""Configuration from the environment (prefix ``FRAUDLENS_``) or a local ``.env`` file.

The few secrets among the fields are ``SecretStr``, which prints as asterisks. The Kaggle
client reads its own credentials from ``~/.kaggle/kaggle.json`` or
``KAGGLE_USERNAME``/``KAGGLE_KEY``; FraudLens never sees them.
"""

from pathlib import Path
from typing import Annotated, Any, Literal

from pydantic import Field, SecretStr, field_validator
from pydantic_settings import BaseSettings, NoDecode, SettingsConfigDict

#: FL-24: serving optimizations ``FRAUDLENS_OPTIMIZATIONS`` can switch on, by name. Each
#: story of Sprint 6 adds the names it implements; an empty set is v1 behaviour exactly.
OPTIMIZATIONS: frozenset[str] = frozenset({"onnx_opt", "int8", "microbatch"})
#: The set v2 runs with (FL-26, ADR-0021): micro-batching measured no gain, so it stays off.
RECOMMENDED_V2: frozenset[str] = frozenset({"onnx_opt", "int8"})


class Settings(BaseSettings):
    """Runtime settings. Every field can be overridden with ``FRAUDLENS_<NAME>``."""

    model_config = SettingsConfigDict(
        allow_inf_nan=False,
        env_prefix="FRAUDLENS_",
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    data_dir: Path = Path("data")
    reports_dir: Path = Path("reports")
    checkpoint_dir: Path = Path("checkpoints")
    mlflow_tracking_uri: str = "sqlite:///mlruns/mlflow.db"
    mlflow_artifact_root: Path = Path("mlruns/artifacts")
    experiment_name: str = "fraudlens"
    seed: int = Field(default=42, ge=0)
    target_fpr: float = Field(default=0.01, gt=0, lt=1)
    false_alarm_cost: float = Field(default=5.0, ge=0)
    review_capacity: float = Field(default=0.02, gt=0, le=1)
    review_recovery: float = Field(default=0.5, ge=0, le=1)
    review_cost: float = Field(default=1.0, ge=0)
    max_block_fpr: float = Field(default=0.03, gt=0, lt=1)
    redis_url: str = "redis://localhost:6379/0"
    redis_prefix: str = "fraudlens:v2"
    bundle_dir: Path = Path("bundle")
    redis_timeout_seconds: float = Field(default=0.5, gt=0)
    # FL-91: the most Redis connections one API process opens. Everything but the rate
    # limiter shares them; the limiter has half as many of its own on top. The API works on
    # 40 requests at a time, so at 48 nothing waits for a connection.
    redis_max_connections: int = Field(default=48, ge=1)
    # FL-20: the API keeps the features and score of the latest scored transactions in a
    # Redis Stream for the drift job; 0 turns it off.
    score_log_maxlen: int = Field(default=50_000, ge=0)
    score_log_key: str = "fraudlens:v2:scores"
    # FL-21: a candidate model (a folder with student.onnx and student.json from
    # make retrain) scored next to the champion. Share 0 is shadow mode (logged, never
    # used); above 0, that share of cards is served by the candidate (an A/B test).
    candidate_dir: Path | None = None
    ab_treatment_share: float = Field(default=0.0, ge=0, le=1)
    ab_salt: str = "fraudlens-ab"
    # FL-22: on startup, give the demo customers (core/demo.py) a short past, for a hosted
    # demo whose in-memory Redis may have been wiped.
    seed_demo: bool = False
    log_level: str = "INFO"
    # FL-24: v2 serving optimizations, comma separated (e.g. "onnx_opt,int8"). Empty is v1.
    optimizations: Annotated[frozenset[str], NoDecode] = frozenset()
    # FL-25: ONNX Runtime intra-op threads with onnx_opt (1 suits a one-CPU Render instance).
    onnx_threads: int = Field(default=1, ge=1)
    # FL-26 microbatch: how long the first queued call waits for others, the most rows in
    # one inference, the most calls waiting (more run directly) and the caller's timeout.
    batch_wait_ms: float = Field(default=3.0, ge=0, le=50)
    batch_max_rows: int = Field(default=32, ge=1)
    batch_queue: int = Field(default=256, ge=1)
    batch_timeout_seconds: float = Field(default=2.0, gt=0)
    # FL-72 (ADR-0023): API keys and rate limits. api_keys holds id:role:sha256 entries
    # (comma separated), hashes only: `make api-key` prints a new key and its entry. A fourth
    # part, id:role:sha256:1200, is that key's own requests a minute (FL-106). With
    # auth_required off every caller is anonymous, as in local development.
    auth_required: bool = False
    api_keys: str = ""
    # FL-94 (ADR-0034): id:secret entries for keys that also need a one-time code from an
    # authenticator app; `make second-factor` prints one. Such a key opens a session of
    # session_hours at /v1/sessions and nothing else.
    totp_secrets: SecretStr = SecretStr("")
    session_hours: float = Field(default=8.0, gt=0, le=168)
    # FL-95 (ADR-0035): secrets a payment provider signs its chargeback webhooks with, comma
    # separated while one replaces another; empty turns /v1/webhooks/chargebacks off.
    webhook_secrets: SecretStr = SecretStr("")
    rate_limit_per_minute: float = Field(default=600.0, ge=0)  # per key or address; 0 = off
    rate_limit_burst: int = Field(default=60, ge=1)
    auth_failures_per_minute: float = Field(default=20.0, gt=0)
    # FL-90: count in Redis, for all API instances together, or in each one's own memory.
    rate_limit_store: Literal["redis", "memory"] = "redis"
    # Read the client address from client_ip_header: only behind a proxy that sets it.
    # X-Forwarded-For is a list that proxies append to, so the entry the outermost of
    # trusted_proxy_hops proxies added is used; what a client puts in front is ignored
    # (FL-82). A single-value header such as CF-Connecting-IP is used as it is.
    trust_proxy_headers: bool = False
    client_ip_header: str = Field(default="x-forwarded-for", pattern=r"^[A-Za-z0-9-]+$")
    trusted_proxy_hops: int = Field(default=1, ge=1)
    # FL-104 (ADR-0042): a second gate before the admin routes (audit trail, errors, dead
    # letters, flags), open by default. Addresses or CIDR ranges they answer to, comma
    # separated: behind a proxy this needs trust_proxy_headers. And whether they need a
    # session opened with a one-time code. Emptying a variable opens its gate again.
    admin_networks: str = ""
    admin_second_factor: bool = False
    # Serve /metrics without a key even when auth_required is on.
    public_metrics: bool = False
    max_body_bytes: int = Field(default=64 * 1024, ge=1024)
    # FL-84: a request that has not answered by then gets 504; a body that has not arrived
    # by then gets 408.
    request_timeout_seconds: float = Field(default=15.0, gt=0)
    body_timeout_seconds: float = Field(default=10.0, gt=0)
    # FL-100 (ADR-0040): the most requests one API process works on at a time; more get 503
    # with Retry-After at once instead of waiting for the timeout. 0 sets no limit.
    max_concurrent_requests: int = Field(default=100, ge=0)
    # FL-106 (ADR-0044): how many of those may be the dashboard's and the admins'; more of them
    # wait a moment, so a payment always finds a free thread. 0 lets them use every one.
    dashboard_requests: int = Field(default=12, ge=0, le=40)
    # FL-73 (ADR-0024): Redis resilience. Connection failures are retried with backoff;
    # after breaker_failures failures in a row the feature store circuit opens for
    # breaker_reset_seconds and requests fail fast with 503.
    redis_retries: int = Field(default=2, ge=0, le=10)
    breaker_failures: int = Field(default=5, ge=1)
    breaker_reset_seconds: float = Field(default=5.0, gt=0)
    # FL-73: the audit trail (labels, refused requests) and data retention. Entries older
    # than the retention are dropped; score_log_retention_days 0 keeps by count only.
    audit_log_key: str = "fraudlens:v2:audit"
    audit_retention_days: float = Field(default=365.0, gt=0)
    audit_maxlen: int = Field(default=100_000, ge=1)
    # FL-105 (ADR-0043): keys that seal the audit trail, comma separated, the newest first
    # (`make audit-key` prints one). Empty still links the entries, but whoever can write to
    # Redis could then link new ones.
    audit_keys: SecretStr = SecretStr("")
    # FL-105: keys that encrypt case notes in Redis and its backups, comma separated, the
    # newest first (`make data-key` prints one). Empty stores new notes as plain text; notes
    # already encrypted can then not be read until the key is back.
    data_keys: SecretStr = SecretStr("")
    score_log_retention_days: float = Field(default=30.0, ge=0)
    # FL-83 (ADR-0029): how long the answer to a request with an Idempotency-Key is kept
    # for retries; 0 ignores the header.
    idempotency_ttl_seconds: int = Field(default=86_400, ge=0)
    # FL-88: how long the dashboard's risk trends are kept in Redis before they are worked
    # out again from the score log; 0 works them out every time.
    trends_cache_seconds: int = Field(default=15, ge=0)
    # FL-76 (ADR-0027): reasons from the bundle's linear surrogate (fast, approximate) or
    # from occlusion on the served model itself (direct, one batched inference).
    explanations: Literal["surrogate", "direct"] = "surrogate"
    # FL-86 (ADR-0030): send OpenTelemetry traces to this OTLP/HTTP URL (it ends in
    # /v1/traces); empty turns tracing off. Requests that carry a traceparent keep their
    # caller's sampling decision, others are sampled at trace_sample_ratio.
    otlp_endpoint: str = ""
    trace_sample_ratio: float = Field(default=1.0, ge=0, le=1)
    # FL-92 (ADR-0033): a CDN folder with the pages' CSS and JavaScript, where {build} is
    # build_sha; empty serves them from here only.
    asset_cdn: str = ""
    # FL-79 (ADR-0028): the git commit the image was built from, shown on /health so a
    # deploy can be checked from outside. The Dockerfile sets it from --build-arg GIT_SHA.
    build_sha: str = ""

    @field_validator("optimizations", mode="before")
    @classmethod
    def _parse_optimizations(cls, value: Any) -> frozenset[str]:
        if value is None:
            return frozenset()
        names = value.split(",") if isinstance(value, str) else list(value)
        chosen = frozenset(str(n).strip().lower() for n in names if str(n).strip())
        unknown = sorted(chosen - OPTIMIZATIONS)
        if unknown:
            known = ", ".join(sorted(OPTIMIZATIONS)) or "none yet"
            msg = f"unknown optimizations {unknown}; known: {known}"
            raise ValueError(msg)
        return chosen

    def uses(self, optimization: str) -> bool:
        """True when ``optimization`` is switched on (FL-24)."""
        return optimization in self.optimizations
