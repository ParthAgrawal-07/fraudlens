# Scoring API load test (v1)

Written by `make load-test` on 2026-12-18 05:59 UTC against `fraudlens-student:2`. Each step runs for 30 s at a fixed target rate (Locust clients each sending at random intervals averaging one second, `POST /v1/score` with a fresh transaction from the silver table each time).

**p99 first goes over 50 ms at a target of 25 requests/s** (25 achieved, p99 1200 ms).

| Target req/s | Achieved req/s | Requests | Failures | p50 ms | p95 ms | p99 ms |
|---:|---:|---:|---:|---:|---:|---:|
| 25 | 24.5 | 548 | 0 | 14 | 47 | 1200 ⚠ |
| 50 | 51.0 | 1,352 | 0 | 15 | 56 | 270 ⚠ |
| 100 | 72.9 | 1,839 | 0 | 21 | 2500 | 3900 ⚠ |
| 200 | 86.7 | 2,625 | 0 | 340 | 6200 | 7500 ⚠ |
| 300 | 204.4 | 5,655 | 0 | 420 | 1000 | 2300 ⚠ |
| 400 | 186.3 | 5,195 | 0 | 870 | 1900 | 8700 ⚠ |

```mermaid
xychart-beta
    title "Latency by request rate (ms): p50, p95, p99 and the budget"
    x-axis "Target requests/s" [25, 50, 100, 200, 300, 400]
    y-axis "ms" 0 --> 200
    line [14, 15, 21, 200, 200, 200]
    line [47, 56, 200, 200, 200, 200]
    line [200, 200, 200, 200, 200, 200]
    line [50, 50, 50, 50, 50, 50]
```

Lines from the bottom: p50, p95, p99, then the 50 ms budget. Values above 200 ms are drawn at 200; the table has the real ones.

Mean server time per scoring stage (from `/metrics`, milliseconds):

| Target req/s | features | model | explain | record |
|---:|---:|---:|---:|---:|
| 25 | 41.81 | 2.82 | 0.21 | 6.95 |
| 50 | 5.90 | 1.45 | 0.20 | 5.22 |
| 100 | 14.12 | 2.26 | 0.20 | 12.36 |
| 200 | 22.91 | 3.79 | 0.25 | 20.06 |
| 300 | 13.81 | 2.59 | 0.21 | 13.09 |
| 400 | 15.33 | 2.83 | 0.23 | 14.09 |

## Setup

- Machine: 8 CPUs, Windows AMD64, Python 3.12.16. Locust, the API and Redis share it.
- API: one uvicorn worker. Requests come from a seeded 10,000-row sample of the IEEE-CIS silver table, cut to the columns the bundle reads (tests/load/locustfile.py). Desktop programs and Docker were running; free RAM was under 0.5 GB.
- Latency is what Locust measured end to end, so it includes the client's own time.
