# ADR-0013: Scoring API design and reasons from a linear surrogate

- Status: accepted
- Date: 2026-12-17
- Story: FL-18

## Context

A payments service has to call FraudLens inline, before it approves a card payment, so
`POST /v1/score` must answer in well under 50 ms at p99 with a probability, a decision
(approve, review, block), three reasons and the model version. Delayed fraud labels arrive
later through `POST /v1/labels`. The pieces already exist: the distilled ONNX student
(ADR-0011), the Redis online features proved equal to offline (ADR-0012) and the decision
bands from the FL-15 ensemble (ADR-0010). This story joins them behind HTTP, chooses how
to explain a score fast, and measures the latency.

## Decision

1. **A core `ScoringService`, a thin FastAPI shell.** `core/scoring.py` validates the
   transaction, reads its features and the user's last transactions from the online
   engine, encodes the student's inputs, runs the model, maps the probability to a band,
   explains it and records the event. It sees only ports (`ServingFeatureEngine`,
   `TensorModel`, `Clock`), so it is tested with fakeredis and a fixed clock. `api/` holds
   the routes, schemas, problem details, middleware, logs and metrics, and a new
   import-linter contract stops it importing adapters, training code, MLflow, Redis,
   ONNX Runtime or PyTorch: `bootstrap.build_app()` wires everything and hands
   `api.app.create_app` a factory.
2. **One bundle, loaded once.** `make bundle` writes a directory with the student, the
   fitted token encoders, the surrogate, the decision bands and the feature config.
   The app's lifespan calls the factory once; `/ready` reports whether the model is loaded
   and Redis answers. The Docker image bakes the bundle in, so a container never starts
   without a model. Loading checks the bundle's format, files and that the surrogate
   matches the model's inputs, and the service refuses a feature config other than the
   one the student was trained with.
3. **Reasons from a ridge surrogate of the student's logit.** At bundle time a ridge
   regression is fitted to the student's logit on the student's own current-transaction
   inputs (scaled numeric values, their missing flags, one weight per category). A
   reason is weight times distance from the training mean, summed per column, and the
   top three by contribution towards fraud are returned with a short text. It costs about
   0.1 ms. Its fidelity (R² of the logit and mean probability gap on held-out rows) is
   written to `reports/bundle.md` with every bundle: 0.89 R² on the fixture. The score
   always comes from the student; the surrogate only orders the reasons.
4. **Plain `def` routes.** ONNX Runtime and the Redis client block, so FastAPI runs routes
   in its thread pool. One worker is bound by the interpreter lock at about 3 ms of CPU
   per request; capacity grows with workers or replicas sharing Redis
   ([docs/perf/v1-load.md](../perf/v1-load.md)).
5. **Errors are RFC 9457 problem details** (`application/problem+json`) with a `type`
   per cause: invalid request (422, with the field errors), invalid transaction (422),
   duplicate transaction (409), out-of-order event (409), unknown transaction for a label
   (404) and feature store unavailable (503 with `Retry-After`). Unhandled errors give a
   500 without internals and are logged with the request ID. Messages never echo Redis
   hosts or stack traces.
6. **Request IDs and JSON logs.** A pure ASGI middleware keeps a caller's `X-Request-ID`
   when it is a short safe token and otherwise makes one, returns it in the header and the
   body, and logs one JSON access line per request with route, status and duration. Score
   and label logs carry the same ID. Uvicorn's own access log is off so lines are not
   doubled.
7. **Prometheus metrics** on `/metrics`: requests and latency per route, scores per
   decision, the probability distribution, time per scoring stage (features, model,
   explain, record), labels by outcome and the model and data version.
8. **Training dependencies are optional.** PyTorch, LightGBM, MLflow, Optuna and the rest
   move to a `train` dependency group (installed by default for development); the image
   installs only the serving dependencies, and CI checks the image cannot import PyTorch
   or MLflow.
9. **The encoder skips Polars at request time.** Building Polars frames for the 17 rows
   of one request cost about 10 ms. The encoder now uses NumPy entry points of the same
   fitted encoders; property tests hold them equal to the Polars code used in training,
   and the end-to-end test replays the fixture through the service and matches offline
   ONNX scores within 1e-5.

## Alternatives considered

| Option | Why not chosen |
|---|---|
| TreeSHAP on a small LightGBM shadow model | Exact for the shadow, but explains a different model than the one that scored. It adds LightGBM to the image and a second model to keep in step; TreeSHAP over a few hundred trees costs milliseconds. |
| Gradients or integrated gradients through the student | Needs PyTorch or several extra ONNX runs per request; too slow and heavy for the budget. |
| Precomputed per-feature contribution tables | Fast, but ignores how values combine; the ridge fit is just as fast and reports its own fidelity. |
| `async` routes with an async Redis client | ONNX inference still blocks, so it would need a thread pool anyway; the measured limit is CPU, not waiting. |
| Pulling the model from MLflow at start | Makes start-up depend on the registry being reachable; `make bundle` can still take the student from MLflow when building the image. |

## Consequences

- The reasons are an approximation. When a bundle's surrogate R² drops, the reasons
  describe the student less well; `reports/bundle.md` makes that visible per release.
- Events for one card must reach Redis in time order (ADR-0012). With the time stamped
  on arrival, two requests for the same card in flight at once can still arrive in the
  other order, and the second gets 409 out-of-order without being recorded. Callers
  should send `event_time` or keep one card's requests in sequence (the load test gives
  each simulated client its own cards for this reason).
- [ADR 0022](0022-label-confirmation.md) supersedes the original logging-only treatment
  of `labelled_at`. Late confirmations now postpone visibility beyond the training delay.
- On the shared 4-CPU test machine, p99 stays under 50 ms up to 100 requests/s on one
  worker and 300 requests/s on two (docs/perf/v1-load.md). These are fixture figures;
  the real-data bundle has to be load-tested again.
