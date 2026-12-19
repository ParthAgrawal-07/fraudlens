# v1 vs v2 (FL-24)

Written by `make bench-compare` on 2026-12-19 06:06 UTC for `fraudlens-student:1` (data version `9cf814737c51`, data in `build/fixture-data`).

> Synthetic fixture data: these numbers check the harness, not the model. Run it on the real data for results.

| Mode | Optimizations | p50 ms @50 | p99 ms @50 | Max RPS, p99 ≤ 50 ms | Model MB | PR-AUC | Recall @ 1% FPR |
|---|---|---:|---:|---:|---:|---:|---:|
| v1 | (none) | 3 | 8 | 203 | 0.483 | 0.0607 | 0.000 |
| v2 | int8, onnx_opt | 4 | 10 | 207 | 0.096 | 0.0620 | 0.000 |

- Load: Locust steps of 25, 50, 100, 200, 300, 400 target req/s, 20 s each, against one uvicorn worker and a fresh Redis per mode (`POST /v1/score`, a fresh transaction each time).
- Offline: 103 late-validation rows, 2 frauds, scored in batches of 256 by the model the API builds in that mode, after the bundle's calibration.
- Machine: 4 CPUs, Linux x86_64, Python 3.12.3. Locust, the API and Redis share it, so compare rows from one run rather than across machines.

Per step:

| Mode | Target | Achieved | Failures | p50 ms | p95 ms | p99 ms | features ms | model ms |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| v1 | 25 | 25.6 | 0 | 3 | 5 | 6 | 0.58 | 0.71 |
| v1 | 50 | 51.1 | 0 | 3 | 6 | 8 | 0.58 | 0.67 |
| v1 | 100 | 102.3 | 0 | 3 | 7 | 10 | 0.63 | 0.67 |
| v1 | 200 | 203.4 | 0 | 5 | 19 | 42 | 1.14 | 0.93 |
| v1 | 300 | 302.5 | 0 | 9 | 55 | 290 | 2.09 | 1.37 |
| v1 | 400 | 390.6 | 0 | 26 | 130 | 640 | 4.51 | 2.48 |
| v2 | 25 | 25.2 | 0 | 4 | 5 | 7 | 0.59 | 0.98 |
| v2 | 50 | 50.5 | 0 | 4 | 6 | 10 | 0.73 | 1.06 |
| v2 | 100 | 102.4 | 0 | 4 | 8 | 11 | 0.72 | 0.93 |
| v2 | 200 | 206.8 | 0 | 5 | 18 | 30 | 1.25 | 1.17 |
| v2 | 300 | 303.7 | 0 | 9 | 57 | 260 | 2.10 | 1.48 |
| v2 | 400 | 387.9 | 0 | 26 | 130 | 690 | 4.49 | 2.57 |
