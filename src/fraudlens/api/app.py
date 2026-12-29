"""The FastAPI scoring service (FL-18).

``create_app`` takes a factory for the :class:`~fraudlens.core.scoring.ScoringService`
and calls it once, at startup, so the model is loaded before the first request and never
per request. The real factory lives in :mod:`fraudlens.bootstrap` (``build_app``), the one
place that wires adapters; this package only knows the core.

Routes are plain ``def``: ONNX Runtime and the Redis client block, so FastAPI runs them in
its thread pool instead of on the event loop.
"""

from __future__ import annotations

import logging
import os
from collections.abc import AsyncIterator, Callable
from contextlib import AbstractAsyncContextManager, asynccontextmanager
from dataclasses import dataclass
from typing import Any

from fastapi import Depends, FastAPI, Query, Request, Response
from fastapi.exceptions import RequestValidationError
from fastapi.responses import HTMLResponse, JSONResponse
from prometheus_client import CONTENT_TYPE_LATEST, CollectorRegistry, generate_latest, multiprocess
from starlette.exceptions import HTTPException as StarletteHTTPException

from fraudlens.api.assets import OWN, add_asset_route
from fraudlens.api.compression import CompressionMiddleware
from fraudlens.api.csp import HEADER as POLICY
from fraudlens.api.csp import add_docs_routes, page_policy
from fraudlens.api.dashboard import dashboard_page
from fraudlens.api.dead_letters import add_dead_letter_routes
from fraudlens.api.errors import ErrorCollector, add_error_routes
from fraudlens.api.flags import add_flag_routes
from fraudlens.api.idempotency import IdempotencyKey, Idempotent
from fraudlens.api.investigation import StreamCursor, add_investigation_routes
from fraudlens.api.landing import landing_page
from fraudlens.api.metrics import ApiMetrics
from fraudlens.api.middleware import (
    BodyLimitMiddleware,
    DashboardLaneMiddleware,
    RequestCapMiddleware,
    RequestContextMiddleware,
    RequestTimeoutMiddleware,
)
from fraudlens.api.outbox import Records
from fraudlens.api.problems import problem
from fraudlens.api.refresh import OnceCache
from fraudlens.api.schemas import (
    AuditCheckOut,
    AuditOut,
    HealthOut,
    LabelIn,
    LabelOut,
    ReadyOut,
    ScoreOut,
    TransactionIn,
)
from fraudlens.api.security import AccessDeniedError, Guard
from fraudlens.api.sessions import add_session_routes
from fraudlens.api.webhooks import add_webhook_route
from fraudlens.core.access import AccessPolicy, Permission, Principal
from fraudlens.core.batching import BatchTimeoutError
from fraudlens.core.cases import CaseExistsError, CaseStateError, CaseStore, UnknownCaseError
from fraudlens.core.errors import ErrorTracker
from fraudlens.core.features import (
    FeatureStoreUnavailableError,
    OutOfOrderEventError,
    UnknownTransactionError,
)
from fraudlens.core.flags import FeatureFlags, catalogue
from fraudlens.core.idempotency import (
    IdempotencyInProgressError,
    IdempotencyKeyReusedError,
    IdempotencyStore,
)
from fraudlens.core.paging import read_page
from fraudlens.core.ports import AuditLog, Cache, DeadLetters, Tracer
from fraudlens.core.ratelimit import Limiters
from fraudlens.core.scoring import (
    DuplicateTransactionError,
    InvalidPredictionError,
    InvalidTransactionError,
    ScoreResult,
    ScoringService,
)
from fraudlens.core.twostep import TwoStep
from fraudlens.core.webhooks import WebhookVerifier

log = logging.getLogger("fraudlens.api")
#: Seconds a client should wait before retrying when the feature store is down.
RETRY_AFTER = "1"

ServiceFactory = Callable[[], ScoringService]
#: FL-72: the largest request body accepted; a scoring request is about 2 KB.
MAX_BODY_BYTES = 64 * 1024
#: FL-88: the most audit entries one page looks at when it filters by action.
AUDIT_SCAN = 10_000
#: FL-100: the most requests worked on at a time: 40 on a thread, the others waiting for one.
MAX_REQUESTS = 100
#: FL-106: the most of them that may be the dashboard's and the admins'.
DASHBOARD_REQUESTS = 12


@dataclass(frozen=True, slots=True)
class Timeouts:
    """FL-84: how long the API waits, in seconds (``FRAUDLENS_REQUEST_TIMEOUT_SECONDS``
    and ``FRAUDLENS_BODY_TIMEOUT_SECONDS``)."""

    request: float = 15.0
    body: float = 10.0


def _lifespan(
    service_factory: ServiceFactory,
    metrics: ApiMetrics,
    collector: ErrorCollector,
    records: Records,
    tracer: Tracer | None = None,
) -> Callable[[FastAPI], AbstractAsyncContextManager[None]]:
    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        collector.start()
        try:
            service = service_factory()
        except Exception:
            log.exception("the API could not start")
            collector.stop()
            raise
        app.state.service = service
        bundle = service.bundle
        metrics.model_info.labels(service.model_version, bundle.data_version).set(1)
        log.info(
            "model loaded",
            extra={"model_version": service.model_version, "data_version": bundle.data_version},
        )
        sink = getattr(service, "score_log", None)
        buffer = records.start(sink)
        if buffer:
            service.score_log = buffer
        try:
            yield
        finally:
            records.close()
            if buffer:
                service.score_log = sink
            service.close()
            app.state.service = None
            collector.stop()
            if tracer is not None:
                tracer.close()

    return lifespan


def create_app(
    service_factory: ServiceFactory,
    *,
    title: str = "FraudLens",
    access: AccessPolicy | None = None,
    max_body_bytes: int = MAX_BODY_BYTES,
    max_requests: int = MAX_REQUESTS,
    dashboard_requests: int = DASHBOARD_REQUESTS,
    audit: AuditLog | None = None,
    cases: CaseStore | None = None,
    build: str | None = None,
    idempotency: IdempotencyStore | None = None,
    timeouts: Timeouts = Timeouts(),
    tracer: Tracer | None = None,
    cache: Cache | None = None,
    trends_cache_s: int = 0,
    limiters: Limiters | None = None,
    asset_cdn: str = "",
    two_step: TwoStep | None = None,
    webhooks: WebhookVerifier | None = None,
    errors: ErrorTracker | None = None,
    flags: FeatureFlags | None = None,
    dead_letters: DeadLetters | None = None,
) -> FastAPI:
    """The API. ``access`` (FL-72) sets authentication, roles and rate limits; None, as in
    most tests, is open access with no limit. ``audit`` (FL-73) records labels and refused
    requests. ``build`` (FL-79) is the git commit /health reports. ``idempotency`` (FL-83)
    keeps the answers of requests sent with an ``Idempotency-Key``. ``tracer`` (FL-86)
    sends a span per request. ``cache`` (FL-88) keeps risk trends for ``trends_cache_s``.
    ``limiters`` (FL-90) count requests for every instance; None counts in this one.
    ``asset_cdn`` (FL-92) is the CDN folder with this build's page files.
    ``two_step`` (FL-94) makes some keys need a one-time code. ``webhooks`` (FL-95)
    checks the signature of chargeback webhooks; None turns them off. ``errors`` (FL-96)
    keeps unexpected errors; without it they are only logged and counted. ``flags`` (FL-97)
    are the switches an admin can turn, the same object the scoring service reads.
    ``max_requests`` (FL-100) is the most requests worked on at a time; 0 sets no limit.
    ``dashboard_requests`` (FL-106) is how many of them may be other than payments.
    ``dead_letters`` (FL-101) keep the score and audit records their store refused."""
    switches = flags or FeatureFlags(catalogue(webhooks=webhooks is not None))
    metrics = ApiMetrics()
    collector = ErrorCollector(errors, metrics, build or "")
    once = Idempotent(idempotency, metrics)
    guard = Guard(access or AccessPolicy(rate_per_minute=0), limiters, two_step)

    records = Records(metrics, audit, dead_letters)
    audit_record = records.audit_record

    def record_label(
        body: LabelIn, request: Request, principal: Principal, source: str | None = None
    ) -> bool:
        recorded = _service(request).label(
            body.transaction_id, body.is_fraud, labelled_at=body.labelled_at
        )
        metrics.labels.labels("recorded" if recorded else "already_labelled").inc()
        entry = {
            "actor": principal.key_id,
            "request_id": request.state.request_id,
            "transaction_id": body.transaction_id,
            "is_fraud": body.is_fraud,
            "labelled_at": body.labelled_at.isoformat(),
            "recorded": recorded,
            **({"source": source} if source else {}),
        }
        audit_record({"action": "label", **entry})
        log.info("label", extra=entry)
        return recorded

    app = FastAPI(
        title=title,
        version="1",
        summary="Real-time card fraud scoring with reasons.",
        lifespan=_lifespan(service_factory, metrics, collector, records, tracer),
        docs_url=None,  # FL-99: served with a security policy by add_docs_routes
        redoc_url=None,
    )
    app.state.service = None
    app.state.metrics = metrics
    app.state.guard = guard
    app.state.audit_record = audit_record
    app.add_middleware(CompressionMiddleware)
    if max_requests:
        app.add_middleware(
            RequestCapMiddleware, limit=max_requests, on_refusal=metrics.overloaded.inc
        )
    if dashboard_requests:
        app.add_middleware(
            DashboardLaneMiddleware, limit=dashboard_requests, on_refusal=metrics.overloaded.inc
        )
    app.add_middleware(BodyLimitMiddleware, max_bytes=max_body_bytes, timeout_s=timeouts.body)
    app.add_middleware(RequestTimeoutMiddleware, seconds=timeouts.request)
    app.add_middleware(RequestContextMiddleware, metrics=metrics, tracer=tracer)
    _add_problem_handlers(app)

    @app.post(
        "/v1/score",
        response_model=ScoreOut,
        responses={
            401: {"description": "No valid API key (when authentication is on)."},
            403: {"description": "The key's role may not score."},
            409: {"description": "Already scored, or older than the user's last event."},
            413: {"description": "The body is too large."},
            422: {"description": "The transaction is not valid."},
            429: {"description": "Rate limit spent; see Retry-After."},
            503: {"description": "Scoring temporarily unavailable. See the problem type."},
            504: {"description": "No answer in time; retry with the same Idempotency-Key."},
        },
    )
    def score(
        transaction: TransactionIn,
        request: Request,
        idempotency_key: IdempotencyKey = None,
        principal: Principal = Depends(guard.require(Permission.SCORE)),  # noqa: B008
    ) -> Any:
        def work() -> ScoreOut:
            result = _service(request).score(transaction.to_event())
            _count_score(metrics, result)
            if request.state.span is not None:
                request.state.span.stages(result.timings_ms)
            log.info(
                "scored",
                extra={
                    "request_id": request.state.request_id,
                    "transaction_id": result.transaction_id,
                    "fraud_probability": round(result.fraud_probability, 6),
                    "decision": result.decision.value,
                    "model_version": result.model_version,
                    "actor": principal.key_id,
                },
            )
            return ScoreOut.from_result(result, request.state.request_id)

        return once.run(idempotency_key, request, principal, transaction, work)

    @app.post(
        "/v1/labels",
        response_model=LabelOut,
        responses={
            401: {"description": "No valid API key (when authentication is on)."},
            403: {"description": "The key's role may not label."},
            404: {"description": "No transaction with this id was scored."},
            429: {"description": "Rate limit spent; see Retry-After."},
            503: {"description": "The feature store cannot be reached; retry."},
        },
    )
    def label(
        body: LabelIn,
        request: Request,
        idempotency_key: IdempotencyKey = None,
        principal: Principal = Depends(guard.require(Permission.LABEL)),  # noqa: B008
    ) -> Any:
        def work() -> LabelOut:
            return LabelOut(
                request_id=request.state.request_id,
                transaction_id=body.transaction_id,
                recorded=record_label(body, request, principal),
            )

        return once.run(idempotency_key, request, principal, body, work)

    _add_ops_routes(app, guard, metrics, build)
    _add_audit_route(app, guard, audit)
    add_session_routes(app, guard, audit_record)
    add_error_routes(app, guard, collector, audit_record, switches)
    add_flag_routes(app, guard, switches, audit_record)
    add_dead_letter_routes(app, guard, records)
    add_webhook_route(app, guard, webhooks, once, record_label)
    add_investigation_routes(
        app, guard, cases, audit_record, once, trends_cache=OnceCache(cache, trends_cache_s)
    )

    _add_pages(app, guard, asset_cdn)
    return app


def _add_pages(app: FastAPI, guard: Guard, asset_cdn: str) -> None:
    @app.get("/", include_in_schema=False, response_class=HTMLResponse)
    def home(request: Request) -> HTMLResponse:
        """A small page with a scoring form and curl examples (FL-22)."""
        service: ScoringService | None = request.app.state.service
        cdn = _cdn(request, asset_cdn)
        html = landing_page(
            service.model_version if service else None,
            seeded=bool(service and service.demo_seeded),
            needs_key=guard.policy.required,
            cdn=cdn,
        )
        return _page(html, cdn)

    @app.get("/dashboard", include_in_schema=False, response_class=HTMLResponse)
    def dashboard(request: Request) -> HTMLResponse:
        """The analyst dashboard (FL-75); its data needs an analyst key when auth is on."""
        cdn = _cdn(request, asset_cdn)
        return _page(dashboard_page(needs_key=guard.policy.required, cdn=cdn), cdn)

    add_asset_route(app)
    add_docs_routes(app)


def _cdn(request: Request, cdn: str) -> str:
    return "" if request.query_params.get("assets") == OWN else cdn


def _page(html: str, cdn: str) -> HTMLResponse:
    # The page names its files by content, so it is the one thing to ask for every time.
    return HTMLResponse(
        html, headers={"Cache-Control": "no-cache", POLICY: page_policy(html, files=cdn)}
    )


def _count_score(metrics: ApiMetrics, result: ScoreResult) -> None:
    metrics.decisions.labels(result.decision.value).inc()
    metrics.score.observe(result.fraud_probability)
    if result.candidate_failed:
        metrics.fallbacks.inc()
    if result.shadow_probability is not None:
        metrics.arm_decisions.labels(result.arm, result.decision.value).inc()
        metrics.shadow_score.observe(result.shadow_probability)
    for stage, ms in result.timings_ms.items():
        metrics.stage.labels(stage).observe(ms / 1000)


def _add_ops_routes(
    app: FastAPI, guard: Guard, metrics: ApiMetrics, build: str | None = None
) -> None:
    @app.get("/health", response_model=HealthOut, response_model_exclude_none=True)
    def health() -> HealthOut:
        """Liveness: the process answers. Says nothing about the model or Redis. ``build``
        is the git commit of the image, when it was built with one (FL-79)."""
        return HealthOut(status="ok", build=build or None)

    @app.get("/ready", response_model=ReadyOut, responses={503: {"model": ReadyOut}})
    def ready(request: Request) -> Any:
        """Readiness: the model is loaded and Redis answers."""
        service: ScoringService | None = request.app.state.service
        redis = service is not None and service.ready()
        if service is not None:
            metrics.store_resets.set(service.store_resets)
        body = ReadyOut(
            status="ready" if redis else "not ready",
            model=service is not None,
            redis=redis,
            model_version=service.model_version if service is not None else None,
            optimizations=sorted(service.optimizations) if service is not None else [],
        )
        return JSONResponse(body.model_dump(), status_code=200 if redis else 503)

    @app.get("/metrics", include_in_schema=False, dependencies=[Depends(guard.metrics_check())])
    def prometheus() -> Response:
        registry = metrics.registry
        if os.environ.get("PROMETHEUS_MULTIPROC_DIR"):
            registry = CollectorRegistry()
            multiprocess.MultiProcessCollector(registry)  # type: ignore[no-untyped-call]
        return Response(generate_latest(registry), media_type=CONTENT_TYPE_LATEST)


def _add_audit_route(app: FastAPI, guard: Guard, audit: AuditLog | None) -> None:
    @app.get("/v1/audit", response_model=AuditOut, responses={403: {"description": "Admin only."}})
    def audit_trail(
        limit: int = Query(default=100, ge=1, le=1000),
        action: str | None = Query(default=None, max_length=32),
        cursor: StreamCursor = None,
        _: Principal = Depends(guard.require(Permission.AUDIT)),  # noqa: B008
    ) -> AuditOut:
        """The newest audit entries (labels, access refusals), newest first (FL-73)."""
        if audit is None:
            return AuditOut(enabled=False, entries=[])
        page = read_page(
            audit.before,
            lambda e: bool(e) and action in (None, e.get("action")),
            limit=limit,
            scan=AUDIT_SCAN,
            cursor=cursor,
        )
        return AuditOut(
            enabled=True, entries=[dict(e) for e in page.entries], next_cursor=page.next_cursor
        )

    @app.get("/v1/audit/check", response_model=AuditCheckOut)
    def check_audit_trail(
        _: Principal = Depends(guard.require(Permission.AUDIT)),  # noqa: B008
    ) -> AuditCheckOut:
        """Follow the seals of the whole trail to see whether it was tampered with (FL-105)."""
        if audit is None:
            return AuditCheckOut(enabled=False, intact=True)
        found = audit.check()
        if found.problem:
            log.error("the audit trail is not intact", extra={"reason": found.problem})
        return AuditCheckOut(
            enabled=True,
            intact=found.problem is None,
            problem=found.problem,
            entries=found.entries,
            sealed=found.sealed,
            keyed=found.keyed,
            newest=found.newest.number if found.newest else None,
            seal=found.newest.seal if found.newest else None,
        )


def _service(request: Request) -> ScoringService:
    service: ScoringService | None = request.app.state.service
    if service is None:
        raise FeatureStoreUnavailableError("the model is not loaded yet")
    return service


def _add_problem_handlers(app: FastAPI) -> None:
    def request_id(request: Request) -> str | None:
        return getattr(request.state, "request_id", None)

    @app.exception_handler(RequestValidationError)
    async def invalid_request(request: Request, error: RequestValidationError) -> Response:
        details = [
            {
                "loc": [str(part) for part in item.get("loc", ())],
                "msg": item.get("msg", ""),
                "type": item.get("type", ""),
            }
            for item in error.errors()
        ]
        return problem(
            422,
            "Invalid request",
            slug="invalid-request",
            detail="The body does not match the schema; see errors.",
            instance=request.url.path,
            request_id=request_id(request),
            errors=details,
        )

    @app.exception_handler(StarletteHTTPException)
    async def http_error(request: Request, error: StarletteHTTPException) -> Response:
        return problem(
            error.status_code,
            _title(error.status_code),
            detail=str(error.detail) if error.detail else None,
            instance=request.url.path,
            request_id=request_id(request),
            headers=getattr(error, "headers", None),
        )

    domain: list[tuple[type[Exception], int, str, str]] = [
        (InvalidTransactionError, 422, "invalid-transaction", "Invalid transaction"),
        (DuplicateTransactionError, 409, "duplicate-transaction", "Transaction already scored"),
        (OutOfOrderEventError, 409, "out-of-order", "Transaction older than the user's last"),
        (UnknownTransactionError, 404, "unknown-transaction", "Unknown transaction"),
        (FeatureStoreUnavailableError, 503, "feature-store-unavailable", "Service unavailable"),
        (InvalidPredictionError, 503, "invalid-prediction", "Scoring unavailable"),
        (BatchTimeoutError, 503, "model-busy", "Service unavailable"),
        (CaseExistsError, 409, "case-exists", "Case already open"),
        (CaseStateError, 409, "case-state", "Case change not allowed"),
        (UnknownCaseError, 404, "unknown-case", "Unknown case"),
        (IdempotencyInProgressError, 409, "idempotency-in-progress", "Request still running"),
        (IdempotencyKeyReusedError, 422, "idempotency-key-reused", "Idempotency key reused"),
    ]
    for error_type, status, slug, title in domain:
        app.add_exception_handler(error_type, _domain_handler(status, slug, title, request_id))

    @app.exception_handler(AccessDeniedError)
    async def denied(request: Request, error: AccessDeniedError) -> Response:
        metrics = request.app.state.metrics
        metrics.denied.labels(error.reason).inc()
        if error.audited:
            request.app.state.audit_record(
                {
                    "action": "access_denied",
                    "actor": error.actor,
                    "reason": error.reason,
                    "status": error.status,
                    "client": error.client,
                    "path": request.url.path,
                    "request_id": request_id(request),
                }
            )
        return problem(
            error.status,
            error.title,
            slug=error.slug,
            detail=error.detail,
            instance=request.url.path,
            request_id=request_id(request),
            headers=error.headers,
        )


def _domain_handler(
    status: int, slug: str, title: str, request_id: Callable[[Request], str | None]
) -> Callable[[Request, Exception], Any]:
    async def handle(request: Request, error: Exception) -> Response:
        if status >= 500:
            # The cause (host, port, driver message) goes to the log, not to the client.
            log.warning("%s: %s", title, error, extra={"request_id": request_id(request)})
            detail = {
                "model-busy": "The scoring model is busy. Retry shortly.",
                "invalid-prediction": "The model could not produce a valid score. Try again later.",
            }.get(slug, "The feature store is unavailable. Retry shortly.")
        else:
            detail = str(error.args[0] if error.args else error)
        return problem(
            status,
            title,
            slug=slug,
            detail=detail,
            instance=request.url.path,
            request_id=request_id(request),
            headers={"Retry-After": RETRY_AFTER}
            if status == 503 or slug == "idempotency-in-progress"
            else None,
        )

    return handle


def _title(status: int) -> str:
    from http import HTTPStatus  # noqa: PLC0415 - only on the error path

    try:
        return HTTPStatus(status).phrase
    except ValueError:
        return "Error"
