# Scoring API load test (v1)

Written by `make load-test` on 2026-12-17 00:35 UTC (one worker) and 00:37 UTC (two
workers) against `fraudlens-student:1`, the student built from the synthetic fixture. Each
step runs for 20 s at a fixed target rate (Locust clients each sending at random intervals
averaging one second, `POST /v1/score` with a fresh transaction from the silver table each
time).

**Result: p99 is under 50 ms at 100 requests/s on one worker (23 ms) and at 300
requests/s on two workers (47 ms).** No request failed at any rate.

**One worker: p99 first goes over 50 ms at a target of 200 requests/s** (205 achieved, p99 140 ms).

| Target req/s | Achieved req/s | Requests | Failures | p50 ms | p95 ms | p99 ms |
|---:|---:|---:|---:|---:|---:|---:|
| 25 | 23.8 | 473 | 0 | 6 | 10 | 17 |
| 50 | 51.4 | 1,023 | 0 | 5 | 9 | 12 |
| 100 | 100.3 | 1,998 | 0 | 5 | 13 | 23 |
| 200 | 205.4 | 4,096 | 0 | 7 | 71 | 140 ⚠ |
| 300 | 279.0 | 5,567 | 0 | 59 | 250 | 930 ⚠ |
| 400 | 265.8 | 5,383 | 0 | 440 | 890 | 2600 ⚠ |

```mermaid
xychart-beta
    title "Latency by request rate (ms): p50, p95, p99 and the budget"
    x-axis "Target requests/s" [25, 50, 100, 200, 300, 400]
    y-axis "ms" 0 --> 200
    line [6, 5, 5, 7, 59, 200]
    line [10, 9, 13, 71, 200, 200]
    line [17, 12, 23, 140, 200, 200]
    line [50, 50, 50, 50, 50, 50]
```

Lines from the bottom: p50, p95, p99, then the 50 ms budget. Values above 200 ms are drawn at 200; the table has the real ones.

Mean server time per scoring stage (from `/metrics`, milliseconds):

| Target req/s | features | model | explain | record |
|---:|---:|---:|---:|---:|
| 25 | 1.12 | 1.04 | 0.13 | 1.20 |
| 50 | 1.16 | 0.97 | 0.12 | 1.25 |
| 100 | 1.29 | 0.84 | 0.10 | 1.33 |
| 200 | 3.86 | 1.07 | 0.10 | 3.58 |
| 300 | 13.62 | 2.30 | 0.11 | 11.14 |
| 400 | 47.01 | 3.60 | 0.13 | 34.92 |

## Two workers

The same test against `make serve WORKERS=2` on the same machine, from 200 requests/s up.
**p99 stays under 50 ms up to 300 requests/s and first goes over it at 400** (404 achieved, p99 130 ms).
Stage times here come from whichever worker answered `/metrics`, so they describe one of the two.

```mermaid
xychart-beta
    title "Latency by request rate (ms): p50, p95, p99 and the budget"
    x-axis "Target requests/s" [200, 300, 400]
    y-axis "ms" 0 --> 200
    line [4, 5, 9]
    line [15, 23, 66]
    line [25, 47, 130]
    line [50, 50, 50]
```

Lines from the bottom: p50, p95, p99, then the 50 ms budget. Values above 200 ms are drawn at 200; the table has the real ones.

| Target req/s | Achieved req/s | Requests | Failures | p50 ms | p95 ms | p99 ms |
|---:|---:|---:|---:|---:|---:|---:|
| 200 | 201.0 | 4,004 | 0 | 4 | 15 | 25 |
| 300 | 303.5 | 6,047 | 0 | 5 | 23 | 47 |
| 400 | 403.8 | 8,057 | 0 | 9 | 66 | 130 ⚠ |

Mean server time per scoring stage (from `/metrics`, milliseconds):

| Target req/s | features | model | explain | record |
|---:|---:|---:|---:|---:|
| 200 | 1.19 | 0.78 | 0.10 | 1.28 |
| 300 | 2.29 | 0.87 | 0.10 | 2.26 |
| 400 | 3.77 | 1.06 | 0.10 | 3.52 |

## What limits it

- One worker is bound by the Python interpreter lock: each request needs about 3 ms of CPU
  (request parsing, feature arithmetic, encoding, ONNX, logging), so past about 200
  requests/s requests queue for the lock and every stage's time stretches with them.
- The model is not the bottleneck: ONNX inference stays near 1 ms. Redis work (`features`
  reads and `record` writes, about 1.2 ms each when idle) is the largest share.
- Scaling out is by workers or replicas. Each worker loads its own copy of the bundle
  (a few MB) and shares Redis.
- Locust, the API and Redis share four CPUs here, so these are lower bounds; run
  `make load-test` against the API on its own machine for real figures.

## Setup

- Machine: 4 CPUs, Linux x86_64, Python 3.12.3. Locust, the API and Redis share it.
- API: `make serve` (one uvicorn worker, then two), serving-only install (no training dependencies), OMP_NUM_THREADS=1, fixture bundle; Redis 7 on the same machine.
- Latency is what Locust measured end to end, so it includes the client's own time.
