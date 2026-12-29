# Changelog

The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/); versions
follow [Semantic Versioning](https://semver.org/). Each story is a GitHub issue (FL-n).

## [Unreleased]

### Review hardening
- API keys with roles (`scorer`, `labeller`, `analyst`, `monitor`, `admin`), stored as
  SHA-256 hashes, enforced with `FRAUDLENS_AUTH_REQUIRED=true`; per-key or per-address
  token-bucket rate limits with 429 and `Retry-After`; a lockout for repeated invalid
  keys; 413 for bodies over 64 KiB; security headers; `make api-key` (FL-72, ADR-0023).
- Redis Sentinel URLs, retries on connection loss, a circuit breaker on the feature
  store, detection of a wiped store with demo re-seeding, an audit trail of labels and
  refused requests at `GET /v1/audit`, and age-based retention for the audit trail and
  score log (FL-73, ADR-0024).
- `make eval-fresh`: the served model on unseen labelled rows (replayed through the
  serving stack) or on live scores joined with their audited labels, with bootstrap
  intervals, Brier, calibration error and policy rates. Distillation options for the
  student's recall gap (logit matching, fraud and top-rank weights, width) and
  `make student-sweep` to compare them (FL-74, ADR-0025).
- An analyst dashboard at `/dashboard` with risk trends, transaction search and cases;
  resolving a case as fraud or legitimate records the label (analyst feedback). The score
  log keeps entity keys and top reasons (FL-75, ADR-0026).
- `FRAUDLENS_EXPLANATIONS=direct`: reasons measured on the served model by occlusion.
  Playwright browser regression tests for the demo and dashboard, with a CI job
  (FL-76, ADR-0027).

### Production checklist
- `Idempotency-Key` on every write (`/v1/score`, `/v1/labels`, `/v1/cases`): a retry with
  the same key and body gets the first answer again, with `Idempotency-Replayed: true`,
  instead of a 409 without the decision. The demo page uses it to retry once when an answer
  is lost (FL-83, ADR-0029).
- Timeouts on the API itself: 504 when a request has not answered after 15 seconds, 408
  when its body has not arrived after 10 (`FRAUDLENS_REQUEST_TIMEOUT_SECONDS`,
  `FRAUDLENS_BODY_TIMEOUT_SECONDS`). The dashboard gives up after 20 seconds and says when
  the API cannot be reached, where it used to stay silent (FL-84).
- Automatic rollback: a deploy whose `/health` or `/ready` does not come up goes back to
  the last image that passed, and the run fails. `:latest` moves only after the checks
  (FL-85, ADR-0028).
- OpenTelemetry traces with `FRAUDLENS_OTLP_ENDPOINT`: a span per request, a child span per
  scoring stage, `traceparent` in, and the trace id in every log line. `make monitoring`
  adds Jaeger. Alerts on p95 latency for scoring and the analyst routes, a p95 panel by
  route, and `make alerts-check` to test the rules (FL-86, ADR-0030).
- `next_cursor` and `cursor` on `/v1/transactions`, `/v1/cases` and `/v1/audit`. Search
  stops reading when its page is full, risk trends are cached in Redis for 15 seconds
  (`FRAUDLENS_TRENDS_CACHE_SECONDS`), and responses over 1 KB are compressed with Brotli or
  gzip (FL-88, ADR-0026).
- Daily Redis snapshots from a `backup` service in Docker Compose, `make backup`,
  `make restore`, and a CI job that restores a backup into a new Redis (FL-87, ADR-0031).
- Dashboard: search runs once typing pauses, both lists have "Show older", placeholders
  hold the space of what is loading, every empty list says what to do next, notes and
  assignees show before the server answers and are taken back if it refuses, and pages and
  case details cross-fade unless the system asks for less motion (FL-89).
- Rate limits and the lockout for wrong keys are counted in Redis for all API instances,
  with each instance's own buckets as the fallback (`FRAUDLENS_RATE_LIMIT_STORE`).
  `make scale` runs several instances behind HAProxy, and `make scale-check` proves in CI
  that three behave as one (FL-90, ADR-0032).

### App checklist
- Search by transaction, user or device and opening a case read an index of the score log
  instead of the log itself, which could mean 50,000 entries, and each case status has its
  own index. All API code shares one Redis connection pool with a limit
  (`FRAUDLENS_REDIS_MAX_CONNECTIONS`, 48), where seven had none (FL-91, ADR-0026).
- The pages' CSS and JavaScript are files that browsers keep, and each page loads only its
  own. `FRAUDLENS_ASSET_CDN` serves them from a CDN: jsDelivr on the demo, free, checked by
  hash, with this service's own copies as the fallback (FL-92, ADR-0033).
- Dark mode on both pages, from the system or a button; toasts for what happened; field
  errors under the field, for the API's refusals too; and undo for closing a case (which
  records a label for good, so it waits six seconds first), clearing filters and resetting
  the form (FL-93).
- A second factor for the keys people use: with `FRAUDLENS_TOTP_SECRETS` a key opens the
  dashboard only together with a code from an authenticator app, as a session that ends after
  8 hours or on sign-out (FL-94, ADR-0034).
- `POST /v1/webhooks/chargebacks` records labels from a payment provider's webhooks. The
  signature (Standard Webhooks, HMAC-SHA256) and the time are checked before anything else,
  and a message sent twice counts once (`FRAUDLENS_WEBHOOK_SECRETS`, FL-95, ADR-0035).
- Error tracking without another service: unexpected errors of the API and script errors of
  its pages are counted together by cause, with traceback, request id and build, in a list for
  admins (`GET /v1/errors` and the dashboard), and raise an alert (FL-96, ADR-0036).
- Feature flags that an admin turns without a restart, for everyone or for a share of cards:
  the candidate model, direct explanations, chargeback webhooks and page error reports
  (`/v1/flags` and the dashboard, FL-97, ADR-0037).
- Dependabot opens grouped updates once a month, and `make audit` checks every locked package
  for known vulnerabilities each week. The Mermaid checker moves to jsdom 31 and Mermaid 13,
  which removes its four (FL-98, ADR-0038).

### Hardening checklist
- A Content-Security-Policy on every answer: a page runs only its own scripts, named by file or
  by hash, so injected code cannot read the API key kept in the tab. HSTS makes browsers use
  HTTPS only (FL-99, ADR-0039).
- A cap on the requests one instance works on at a time (`FRAUDLENS_MAX_CONCURRENT_REQUESTS`,
  100). More get 503 `overloaded` with `Retry-After` at once, where they used to wait for the
  timeout, and an alert says when that goes on (FL-100, ADR-0040).
- Score-log and audit records wait for Redis instead of being lost in a short outage. One that
  Redis refuses is set aside: `GET /v1/dead-letters` shows it, `POST /v1/dead-letters/replay`
  sends it again, and an alert says so (FL-101, ADR-0041).
- Both pages ask again when the connection drops or the API is busy or restarting: up to three
  times, waiting longer each time and as long as `Retry-After` says. Only reads and changes with
  an `Idempotency-Key` are repeated (FL-102).
- The pages: field edges, the focus ring and the chart stand out at least 3 to 1 in light and dark,
  buttons answer the pointer and a press, corners and spaces come from shared tokens, a skip link
  leads past the header, and opening a case takes the focus there. A reload or the back button
  returns to the same filters, rows, case and scroll position (FL-103).

### Second hardening checklist
- A failed sign-in gives one answer, whichever part was wrong. `GET /v1/sessions` and the
  dashboard list the devices signed in with a key and sign them out. The admin routes can be
  kept to some networks (`FRAUDLENS_ADMIN_NETWORKS`) and to sessions opened with a code
  (`FRAUDLENS_ADMIN_SECOND_FACTOR`), both off by default (FL-104, ADR-0042).
- The audit trail is sealed: each entry is linked to the one before, and `GET /v1/audit/check`
  says whether one was changed, removed or added. `FRAUDLENS_AUDIT_KEYS` keeps the key outside
  Redis. With `FRAUDLENS_DATA_KEYS` case notes are encrypted in Redis and its backups, off by
  default (FL-105, ADR-0043).
- Payments first: the dashboard and the admins get at most 12 of the 40 threads
  (`FRAUDLENS_DASHBOARD_REQUESTS`), so slow trends cannot hold up a score. One caller refreshes a
  stale trend while the others get the last one. An API key can have its own rate limit, as a
  fourth part of its entry (FL-106, ADR-0044).
- The pages: Ctrl+K (or ⌘K) opens a list of commands, buttons have tips, and the address is
  always a link to what is on the screen, after the `#` so that no server sees it. Notes typed
  into a case are kept as a draft in the tab. Rare filters are folded away, next to a new one by
  date, and admin panels show only to admins. Amounts and percentages follow the reader's
  country (FL-107).
- Several cases at once: select up to 50 on the dashboard, or name them to
  `POST /v1/cases/bulk`, and assign them or close them with one undo. Each is changed by itself,
  so one that is closed already does not stop the others. A short tour of the dashboard is
  offered once and stays among the commands (FL-108).

### Delivery
- Continuous deployment: when CI passes on a push to `main`, `deploy.yml` builds the API
  image from the commit with the newest release's bundle, smoke-tests it with auth off
  and on, pushes it, deploys it through the Render deploy hook and checks that the live
  `/health` reports the commit and that `/v1/audit` refuses unkeyed calls. `/health`
  reports `build`; the release workflow uses the same scripts in `scripts/deploy/`
  (FL-79, ADR-0028).

### Fixes
- Rate limits and the failed-key lockout no longer believe the first `X-Forwarded-For`
  entry, which a caller can forge: `FRAUDLENS_CLIENT_IP_HEADER` and
  `FRAUDLENS_TRUSTED_PROXY_HOPS` choose the trusted address. Cases, search, trends and the
  audit trail answer 503 with `Retry-After` instead of 500 when Redis is down, behind
  circuits of their own (FL-82, ADR-0023, ADR-0024).
- The nightly retrain smoke run turns the API's rate limit off and fails when any replayed
  request is not answered 200. Since FL-72 the limit had refused most of its traffic
  while the job still passed. `make replay` explains 429 answers, and `--fail-on-error`
  makes them fatal (FL-81).

## [1.0.0] - unreleased

The first complete release: training, serving, monitoring and the launch material.

### Sprint 6: v2 optimizations and launch
- `FRAUDLENS_OPTIMIZATIONS` switches serving optimizations on by name (empty is v1) and
  `/ready` reports them; `make bench-compare` gives the v1 vs v2 table from one command
  and `make profile` a py-spy flamegraph (FL-24). The PR #63 model benchmark moved to
  `make bench-models`.
- `make optimize-onnx`: an offline-optimized ONNX graph and a dynamic INT8 copy, kept only
  if PR-AUC drops by less than one point, bound to the bundle by checksum (FL-25,
  ADR-0020).
- A thread-based micro-batcher for model calls (`microbatch`); measured no gain, so v2
  is `onnx_opt,int8` (FL-26, ADR-0021).
- `make features` reads only the columns it needs, runs feature queries together and
  writes one split at a time: 24% faster, 31% less peak memory, identical files;
  `make bench-features` and `make bench-epoch` measure it (FL-27).
- Recruiter-ready README, final model card, this changelog, and the Render
  blueprint and release workflow serving v2 (FL-28).

### Serving correctness (PR #63)
- Each exported model gets its own calibration and review and block thresholds; one
  transactional Redis snapshot per request; bundle format 2 with fingerprints; staged
  bundles with rollback; promotion only on version-matched evidence (ADR-0019).

### Sprint 5: drift and deployment
- Async replay with velocity-attack injection (FL-19); drift job, score log and Grafana
  dashboard (FL-20, ADR-0016); retrain, shadow mode and A/B test (FL-21, ADR-0017);
  Render blueprint, release image workflow and demo landing page (FL-22, ADR-0018); fast
  PR checks with slow jobs nightly (FL-23).

### Sprint 4: ensemble and serving
- Calibrated stack of LightGBM and the GRU with cost-based thresholds, test scored once
  (FL-15, ADR-0010; follow-ups ADR-0014 and ADR-0015 after the real-data run); distillation into one ONNX student (FL-16,
  ADR-0011); Redis online features with a skew test (FL-17, ADR-0012); scoring API with
  surrogate reasons, Docker image and load test (FL-18, ADR-0013).

### Sprint 3: sequence models
- Sequence dataset (FL-11, ADR-0007); Temporal Transformer from `torch.nn` primitives
  (FL-12, ADR-0008); training loop with focal loss and a GRU baseline (FL-13, ADR-0009);
  model comparison report (FL-14).

### Sprint 2: features and baselines
- Logistic regression baseline (FL-6); point-in-time feature module (FL-7, ADR-0005);
  LightGBM tuned with Optuna (FL-8, ADR-0006); SHAP explanations (FL-9); behavioural
  tests and the model card (FL-10).

### Sprint 1: foundations
- Repository, tooling and CI (FL-1); rules, requirements and templates (FL-2, ADR-0001);
  data download, validation and Parquet (FL-3, ADR-0002); time-based splits, leakage
  checks and EDA (FL-4, ADR-0003); evaluation harness (FL-5, ADR-0004).
