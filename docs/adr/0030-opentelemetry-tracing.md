# ADR 0030 · OpenTelemetry traces, one span per request

## Context

Metrics say that requests are slow and logs say what happened in one of them, but neither
shows where one slow request spent its time, or links it to the caller's own trace. The
scoring service already measures its stages (features, model, explain, record, monitor).

## Decision

- **OpenTelemetry behind a port.** `core/ports/tracing.py` has a `Tracer` that starts a
  request span; `adapters/otel_tracing.py` implements it with the SDK and OTLP over HTTP.
  The core and the API import no OpenTelemetry.
- **Our own middleware makes the span**, not the FastAPI instrumentation package: it
  already knows the route, the status (including a 504 or 413 sent by other middleware) and
  the request id, and the package would add a second middleware per request.
- **Stages become child spans from the timings the service measured**, so scoring is not
  touched and nothing is timed twice.
- **Off by default.** `FRAUDLENS_OTLP_ENDPOINT` turns it on. `FRAUDLENS_TRACE_SAMPLE_RATIO`
  samples requests that bring no trace; a caller's `traceparent` decides for its own.
  Probes and `/metrics` are not traced.
- **Never in the way.** Spans leave through a bounded queue on a background thread and are
  dropped when the collector is slow or gone.
- **No payment data in spans**: no amounts, entity keys or scores.
- Every JSON log line carries `trace_id` next to `request_id`.
- `make monitoring` adds Jaeger at `localhost:16686`.

## Alternatives

- **Auto-instrumentation** of FastAPI and Redis gives a span per Redis command. The feature
  read is one pipelined call, so the `features` and `record` stages already say the same.
- **Tempo with Grafana** keeps traces beside the metrics, but needs object storage or a
  volume and more configuration than a local demo should.

## Consequences

The image gains the OpenTelemetry SDK and the OTLP exporter. The live demo sends no traces
until someone gives it a collector: a hosted one needs an account, its endpoint in
`FRAUDLENS_OTLP_ENDPOINT` and its key in `OTEL_EXPORTER_OTLP_HEADERS` on Render.
