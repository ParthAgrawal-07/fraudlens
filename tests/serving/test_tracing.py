"""OpenTelemetry spans of the API (FL-86, ADR-0030)."""

from __future__ import annotations

import json
import logging
from collections.abc import AsyncIterator

import httpx
import pytest
from opentelemetry.sdk.trace import ReadableSpan
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter
from opentelemetry.trace import SpanKind, StatusCode, format_span_id, format_trace_id

from fraudlens.adapters.otel_tracing import OtelTracer
from fraudlens.api.app import create_app
from fraudlens.api.logs import JsonFormatter
from fraudlens.bootstrap import build_tracer
from fraudlens.config import Settings
from fraudlens.core.scoring import ScoringService
from tests.serving.conftest import ServiceFactory
from tests.serving.test_api import BODY

TRACE, PARENT = "0af7651916cd43dd8448eb211c80319c", "b7ad6b7169203331"


@pytest.fixture
def anyio_backend() -> str:
    return "asyncio"


@pytest.fixture
def exporter() -> InMemorySpanExporter:
    return InMemorySpanExporter()


@pytest.fixture
def tracer(exporter: InMemorySpanExporter) -> OtelTracer:
    return OtelTracer(exporter, build="abc123")


@pytest.fixture
async def client(
    make_service: ServiceFactory, tracer: OtelTracer
) -> AsyncIterator[httpx.AsyncClient]:
    app = create_app(make_service, tracer=tracer)
    async with (
        app.router.lifespan_context(app),
        httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app, raise_app_exceptions=False),
            base_url="http://test",
        ) as c,
    ):
        yield c


def _spans(tracer: OtelTracer, exporter: InMemorySpanExporter) -> dict[str, ReadableSpan]:
    tracer.provider.force_flush()
    return {span.name: span for span in exporter.get_finished_spans()}


@pytest.mark.anyio
async def test_a_score_is_one_trace_with_its_stages(
    client: httpx.AsyncClient, tracer: OtelTracer, exporter: InMemorySpanExporter
) -> None:
    headers = {"traceparent": f"00-{TRACE}-{PARENT}-01", "x-request-id": "req-1"}
    assert (await client.post("/v1/score", json=BODY, headers=headers)).is_success
    spans = _spans(tracer, exporter)
    root = spans.pop("POST /v1/score")
    assert root.kind is SpanKind.SERVER
    assert format_trace_id(root.context.trace_id) == TRACE
    assert root.parent is not None
    assert format_span_id(root.parent.span_id) == PARENT
    assert root.attributes is not None
    assert root.attributes["http.response.status_code"] == 200
    assert root.attributes["fraudlens.request_id"] == "req-1"
    assert root.resource.attributes["service.version"] == "abc123"
    assert list(spans) == ["score.features", "score.model", "score.explain", "score.record"]
    for stage in spans.values():
        assert stage.parent is not None
        assert stage.parent.span_id == root.context.span_id
        assert stage.end_time is not None
        assert stage.start_time is not None
        assert stage.start_time <= stage.end_time
    # Nothing about the payment leaves in a span.
    exported = " ".join(span.to_json() for span in exporter.get_finished_spans())
    assert "user-1" not in exported
    assert "117.5" not in exported


@pytest.mark.anyio
async def test_probes_are_not_traced_and_client_errors_are_not_span_errors(
    client: httpx.AsyncClient, tracer: OtelTracer, exporter: InMemorySpanExporter
) -> None:
    for path in ("/health", "/ready", "/metrics"):
        await client.get(path)
    assert (await client.post("/v1/score", json={})).status_code == 422
    spans = _spans(tracer, exporter)
    assert list(spans) == ["POST /v1/score"]
    assert spans["POST /v1/score"].status.status_code is StatusCode.UNSET


@pytest.mark.anyio
async def test_an_unhandled_error_is_recorded(
    make_service: ServiceFactory, tracer: OtelTracer, exporter: InMemorySpanExporter
) -> None:
    def broken() -> ScoringService:
        service = make_service()

        def explode(_: object) -> None:
            raise RuntimeError("boom")

        service.score = explode  # type: ignore[assignment, method-assign]
        return service

    app = create_app(broken, tracer=tracer)
    async with (
        app.router.lifespan_context(app),
        httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as c,
    ):
        assert (await c.post("/v1/score", json=BODY)).status_code == 500
        span = _spans(tracer, exporter)["POST /v1/score"]
    assert span.status.status_code is StatusCode.ERROR
    assert span.events[0].name == "exception"


@pytest.mark.anyio
async def test_logs_carry_the_trace_id(
    client: httpx.AsyncClient, caplog: pytest.LogCaptureFixture
) -> None:
    seen: list[str] = []

    class Collect(logging.Handler):
        def emit(self, record: logging.LogRecord) -> None:
            seen.append(JsonFormatter().format(record))

    logger = logging.getLogger("fraudlens.api")
    handler = Collect()
    logger.addHandler(handler)
    try:
        with caplog.at_level(logging.INFO, logger="fraudlens.api"):
            headers = {"traceparent": f"00-{TRACE}-{PARENT}-01"}
            await client.post("/v1/score", json=BODY, headers=headers)
    finally:
        logger.removeHandler(handler)
    scored = [json.loads(line) for line in seen if '"scored"' in line]
    assert [entry["trace_id"] for entry in scored] == [TRACE]


def test_sampling_and_settings() -> None:
    exporter = InMemorySpanExporter()
    silent = OtelTracer(exporter, sample_ratio=0.0)
    span = silent.request("POST", "/v1/score", {}, "r")
    span.stages({"model": 1.0})
    span.end(route="/v1/score", status=200)
    traced = {"traceparent": f"00-{TRACE}-{PARENT}-01"}  # the caller decided to sample
    silent.request("GET", "/v1/cases", traced, "r").end(route="/v1/cases", status=200)
    silent.close()
    assert [s.name for s in exporter.get_finished_spans()] == ["GET /v1/cases"]
    assert build_tracer(Settings()) is None
    built = build_tracer(Settings(otlp_endpoint="http://127.0.0.1:1/v1/traces"))
    assert built is not None
    built.close()  # nothing to send, so an unreachable collector does not matter
