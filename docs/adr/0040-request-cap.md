# ADR 0040 · A cap on requests worked on at a time

- Status: accepted
- Date: 2026-12-28
- Story: FL-100

## Context

The routes run on 40 threads, and requests beyond that wait for one. The wait had no end but
the 15-second timeout: in the recorded load test ([v1-load.md](../perf/v1-load.md)), at 100
requests a second on a busy laptop the slowest 5% took over 2.5 seconds, and at 200 over 6.
A request that times out is still worked on, so a burst keeps the service slow after it ends.
Rate limits bound one caller, not all of them together, and the demo has one small instance.

## Decision

- **At most `FRAUDLENS_MAX_CONCURRENT_REQUESTS` (100) at a time per process.** The next one gets
  503 `overloaded` with `Retry-After: 1` before anything is done, so it is safe to send again.
- **100 is 40 being worked on and 60 waiting.** The queue takes up a burst; it is short enough
  that whoever is let in is answered before the timeout.
- **Probes and `/metrics` are never refused.** A full instance is busy, not dead.
- **Counted inside the timeout and the body limit.** A timed-out request keeps its place until
  its thread is done, and a client that sends its body one byte at a time holds none.
- **`fraudlens_overloaded_total`** counts refusals, and an alert fires after five minutes of them.

## Alternatives considered

| Option | Why not chosen |
|---|---|
| uvicorn's `--limit-concurrency` | Counts connections, idle ones too, refuses the probes and answers in plain text. |
| A cap in the load balancer only | The live demo has none of ours in front. |
| A limit that follows the measured latency | Better on machines of unknown size, and much harder to reason about for one route that matters. |

## Consequences

Under more load than one instance can take, some callers are refused quickly and the others get
an answer in time. The number is per process: three instances take three times as many.
