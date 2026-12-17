# Scoring API load test (v1)

Written by `make load-test` on 2026-12-17 06:50 UTC against `fraudlens-student:1`. Each step runs for 30 s at a fixed target rate (Locust clients each sending at random intervals averaging one second, `POST /v1/score` with a fresh transaction from the silver table each time).

**p99 first goes over 50 ms at a target of 25 requests/s** (26 achieved, p99 560 ms).

| Target req/s | Achieved req/s | Requests | Failures | p50 ms | p95 ms | p99 ms |
|---:|---:|---:|---:|---:|---:|---:|
| 25 | 25.6 | 739 | 0 | 25 | 42 | 560 ⚠ |
| 50 | 48.3 | 1,401 | 0 | 29 | 60 | 92 ⚠ |
| 100 | 90.7 | 2,611 | 0 | 49 | 140 | 300 ⚠ |
| 200 | 161.8 | 4,681 | 0 | 180 | 690 | 1100 ⚠ |
| 300 | 167.9 | 4,888 | 0 | 750 | 1100 | 4300 ⚠ |
| 400 | 154.2 | 4,489 | 0 | 1400 | 2400 | 7700 ⚠ |

```mermaid
xychart-beta
    title "Latency by request rate (ms): p50, p95, p99 and the budget"
    x-axis "Target requests/s" [25, 50, 100, 200, 300, 400]
    y-axis "ms" 0 --> 200
    line [25, 29, 49, 180, 200, 200]
    line [42, 60, 140, 200, 200, 200]
    line [200, 92, 200, 200, 200, 200]
    line [50, 50, 50, 50, 50, 50]
```

Lines from the bottom: p50, p95, p99, then the 50 ms budget. Values above 200 ms are drawn at 200; the table has the real ones.

Mean server time per scoring stage (from `/metrics`, milliseconds):

| Target req/s | features | model | explain | record |
|---:|---:|---:|---:|---:|
| 25 | 18.82 | 2.71 | 0.38 | 7.80 |
| 50 | 9.11 | 3.00 | 0.39 | 9.13 |
| 100 | 12.73 | 3.51 | 0.37 | 12.56 |
| 200 | 20.44 | 4.07 | 0.27 | 16.78 |
| 300 | 14.59 | 3.39 | 0.27 | 13.28 |
| 400 | 16.37 | 3.71 | 0.29 | 14.75 |

## Setup

- Machine: 8 CPUs, Windows AMD64, Python 3.12.16. Locust, the API and Redis share it.
- API: one uvicorn worker. Requests are drawn from a seeded 10,000-row sample of the IEEE-CIS silver table, cut to the columns the model reads plus the entity keys (the full table does not fit in RAM and its 440 columns exceed the API limit of 256 extra fields); other desktop programs were running.
- Latency is what Locust measured end to end, so it includes the client's own time.
