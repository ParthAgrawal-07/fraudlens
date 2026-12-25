"""OpenTelemetry tracing over OTLP/HTTP (FL-86, ADR-0030).

Spans go to a batch processor's background thread, so a slow or missing collector never
delays a request: when its queue is full, spans are dropped. Names and attributes follow
the OpenTelemetry HTTP conventions; nothing about the payment itself (amount, keys, score)
is recorded.
"""

from __future__ import annotations

import time
from collections.abc import Mapping

from opentelemetry.exporter.otlp.proto.http.trace_exporter import OTLPSpanExporter
from opentelemetry.sdk.resources import Resource
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import BatchSpanProcessor, SpanExporter
from opentelemetry.sdk.trace.sampling import ParentBased, TraceIdRatioBased
from opentelemetry.trace import Span, SpanKind, Status, StatusCode, format_trace_id
from opentelemetry.trace import Tracer as OtelTracerApi
from opentelemetry.trace.propagation import set_span_in_context
from opentelemetry.trace.propagation.tracecontext import TraceContextTextMapPropagator

#: How long close() waits for the last spans.
FLUSH_MS = 2000


class OtelRequestSpan:
    """Implements :class:`fraudlens.core.ports.RequestSpan`."""

    def __init__(self, tracer: OtelTracerApi, span: Span, method: str) -> None:
        self._tracer = tracer
        self._span = span
        self._method = method
        self.trace_id = format_trace_id(span.get_span_context().trace_id)

    def stages(self, timings_ms: Mapping[str, float]) -> None:
        if not self._span.is_recording():
            return
        context = set_span_in_context(self._span)
        at = time.time_ns() - int(sum(timings_ms.values()) * 1e6)
        for name, ms in timings_ms.items():
            stage = self._tracer.start_span(f"score.{name}", context=context, start_time=at)
            at += int(ms * 1e6)
            stage.end(end_time=at)

    def end(self, *, route: str, status: int, error: BaseException | None = None) -> None:
        self._span.update_name(f"{self._method} {route}")
        self._span.set_attribute("http.route", route)
        self._span.set_attribute("http.response.status_code", status)
        if error is not None:
            self._span.record_exception(error)
        if status >= 500:
            self._span.set_status(Status(StatusCode.ERROR))
        self._span.end()


class OtelTracer:
    """Implements :class:`fraudlens.core.ports.Tracer`."""

    def __init__(
        self,
        exporter: SpanExporter,
        *,
        sample_ratio: float = 1.0,
        build: str = "",
    ) -> None:
        self.provider = TracerProvider(
            resource=Resource.create(
                {"service.name": "fraudlens-api", "service.version": build or "dev"}
            ),
            # A caller that traces its request decides for ours too, so traces stay whole.
            sampler=ParentBased(TraceIdRatioBased(sample_ratio)),
        )
        self.provider.add_span_processor(BatchSpanProcessor(exporter))
        self._tracer = self.provider.get_tracer("fraudlens")
        self._propagator = TraceContextTextMapPropagator()

    @classmethod
    def to_endpoint(cls, endpoint: str, *, sample_ratio: float, build: str = "") -> OtelTracer:
        """Send to an OTLP/HTTP traces URL. Credentials for a hosted collector come from
        the standard ``OTEL_EXPORTER_OTLP_HEADERS`` variable, which the exporter reads."""
        return cls(
            OTLPSpanExporter(endpoint=endpoint, timeout=5), sample_ratio=sample_ratio, build=build
        )

    def request(
        self, method: str, path: str, headers: Mapping[str, str], request_id: str
    ) -> OtelRequestSpan:
        span = self._tracer.start_span(
            method,
            context=self._propagator.extract(headers),
            kind=SpanKind.SERVER,
            attributes={
                "http.request.method": method,
                "url.path": path,
                "fraudlens.request_id": request_id,
            },
        )
        return OtelRequestSpan(self._tracer, span, method)

    def close(self) -> None:
        self.provider.force_flush(FLUSH_MS)
        self.provider.shutdown()
