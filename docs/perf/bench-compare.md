# v1 vs v2 (FL-24)

Written by `make bench-compare` on 2026-12-19 05:29 UTC for `fraudlens-student:1` (data version `9cf814737c51`, data in `build/fixture-data`).

> Synthetic fixture data: these numbers check the harness, not the model. Run it on the real data for results.

| Mode | Optimizations | p50 ms @50 | p99 ms @50 | Max RPS, p99 ≤ 50 ms | Model MB | PR-AUC | Recall @ 1% FPR |
|---|---|---:|---:|---:|---:|---:|---:|
| v1 | (none) | 3 | 11 | 204 | 0.483 | 0.0607 | 0.000 |

- Load: Locust steps of 25, 50, 100, 200, 300, 400 target req/s, 20 s each, against one uvicorn worker and a fresh Redis per mode (`POST /v1/score`, a fresh transaction each time).
- Offline: 103 late-validation rows, 2 frauds, scored in batches of 256 by the model the API builds in that mode, after the bundle's calibration.
- Machine: 4 CPUs, Linux x86_64, Python 3.12.3. Locust, the API and Redis share it, so compare rows from one run rather than across machines.

Per step:

| Mode | Target | Achieved | Failures | p50 ms | p95 ms | p99 ms | features ms | model ms |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| v1 | 25 | 24.7 | 0 | 4 | 5 | 8 | 0.62 | 0.77 |
| v1 | 50 | 51.9 | 0 | 3 | 6 | 11 | 0.63 | 0.83 |
| v1 | 100 | 99.5 | 0 | 3 | 7 | 10 | 0.67 | 0.72 |
| v1 | 200 | 203.6 | 0 | 4 | 12 | 19 | 0.90 | 0.81 |
| v1 | 300 | 299.8 | 0 | 6 | 46 | 99 | 1.59 | 1.12 |
| v1 | 400 | 397.9 | 0 | 20 | 130 | 370 | 3.73 | 2.14 |
