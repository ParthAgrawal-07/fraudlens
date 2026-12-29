# ADR 0044 · Payments first: a lane for the dashboard, one refresh at a time, limits per key

- Status: accepted
- Date: 2026-12-29
- Story: FL-106

## Context

All routes share 40 threads. Scoring takes milliseconds, but a risk trend reads up to 50,000 scores,
so a few open dashboards could hold every thread while payments waited. The trend cache (FL-88) let
every dashboard through at the moment its answer went stale, so ten of them read the same scores ten
times at once. And every API key had the same rate limit: raising it for one payment system raised
it for all.

## Decision

- **At most `FRAUDLENS_DASHBOARD_REQUESTS` (12) requests of the dashboard and the admins are worked
  on at a time.** The next ones wait up to 5 seconds without holding a thread or a place in the cap
  of ADR 0040, then get 503 with `Retry-After`, which the pages answer by asking again. Scores,
  labels and webhooks never wait there.
- **One caller refreshes a stale trend.** The others get the answer before it, which is kept for a
  minute (four times as long as it is fresh). When there is no answer yet, callers wait for the first.
  The turn is claimed in Redis, so it holds across instances.
- **A key can have its own limit**: a fourth part of its entry, `payments:scorer:<sha256>:6000`, is its
  requests a minute. Its burst grows and shrinks with it.

## Alternatives considered

| Option | Why not chosen |
|---|---|
| A second process or worker for the dashboard | Needs a second service, which the free plan does not have. |
| A second thread pool | The routes would have to be written differently, and the lane gives the same guarantee. |
| Materialized counts per hour | Faster trends, at the price of a write per score and a second truth to keep right. |
| Limits per customer in a table | There is no table of customers. The key is the customer. |

## Consequences

A trend can be up to a minute old if nobody looked for a while; the next look gets the fresh one.
Background writes (score log, audit trail) already have threads of their own (ADR 0041).
