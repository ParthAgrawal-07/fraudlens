# ADR-0021: Micro-batching is built and tested, but stays off in v2

- Status: proposed
- Date: 2026-12-19
- Story: FL-26 (#26)

## Context

FL-26 asks whether batching concurrent requests into one ONNX Runtime call raises the
highest request rate the API serves within 50 ms p99, and what it costs at low load.

Two facts shape the answer:

- **Feature reads are already one round trip.** PR #63 moved every Redis read of a
  request (duplicate check, history, window sums, label rates, first-seen flags) into one
  transactional pipeline, with the window reduction done by a small Lua `EVAL` inside it.
  The commit is one `EVALSHA`. So the "pipelined feature reads" half of FL-26 is v1
  behaviour; on the fixture the features stage takes about 0.6 to 0.7 ms at low load.
- **The model is a small share of a request.** One row takes about 0.15 ms in ONNX
  Runtime (ADR-0020); a request takes about 4 ms end to end. The rest is Python: request
  parsing and validation, encoding, the explanation, Redis client work and the response,
  all under one interpreter lock in one uvicorn worker. Under 100 req/s the py-spy
  profile (`make profile`, [docs/perf/v1-hotspots.md](../perf/v1-hotspots.md)) puts
  ONNX Runtime's `Session.run` at 17.9% of busy thread samples and the Redis client's
  send and receive at 24.4%; samples count every request thread, so calls that overlap
  weigh more than their CPU time.

## Decision

Keep the batcher (`core/batching.py`, `FRAUDLENS_OPTIMIZATIONS=microbatch`) as an option
and leave it out of the recommended v2 set (`RECOMMENDED_V2 = onnx_opt, int8`), which
`make bench-compare` and the Render blueprint use.

The batcher is thread based, not asyncio based: the score handler is a sync FastAPI
route, so every request already runs on a thread-pool worker, and the model call happens
inside it. A call with no other call in progress runs directly (no wait at low load).
Otherwise it joins a bounded queue (`FRAUDLENS_BATCH_QUEUE`, 256); one worker thread waits
up to `FRAUDLENS_BATCH_WAIT_MS` (3 ms) or `FRAUDLENS_BATCH_MAX_ROWS` (32) rows, adds every
call already queued, runs one inference and returns each caller its own rows. A full
queue runs the call directly; a caller waiting longer than
`FRAUDLENS_BATCH_TIMEOUT_SECONDS` cancels and gets 503 `model-busy`.

## Measurements (synthetic fixture, one worker, 4 shared CPUs)

`make bench-compare BENCH_V2=microbatch`, Locust steps of 20 s, same machine and run:

| Target req/s | v1 p99 ms | microbatch p99 ms (3 ms wait) | microbatch p99 ms (0 ms wait) | v1 model stage ms | microbatch model stage ms |
|---:|---:|---:|---:|---:|---:|
| 25 | 9 | 8 | 7 | 0.89 | 0.87 |
| 100 | 9 | 11 | 12 | 0.68 | 1.03 |
| 200 | 43 | 24 | 30 | 0.82 | 1.71 |
| 300 | 140 | 160 | 340 | 1.25 | 3.82 |
| 400 | 530 | 610 | 640 | 2.25 | 9.88 |

The highest rate within 50 ms p99 was about 205 req/s in every variant. Single runs on a
shared machine vary by tens of milliseconds at p99, so the 200 req/s difference is noise.
The model stage gets slower with batching, because callers now wait for each other.

## Alternatives

- **asyncio batcher with an async route.** Same queueing, but the encoding and Redis
  client are synchronous, so they would block the event loop or move back to threads.
- **More uvicorn workers.** The real throughput lever on a multi-CPU host (`make serve
  WORKERS=4`, metrics already aggregate across workers). It does not help a one-CPU
  Render instance, which is the deployment target.
- **Batching Redis reads across requests.** Requests of different users touch different
  keys; one pipeline per request is already one round trip.

## Consequences

- v2 does not claim a throughput gain from batching. The interview kit says so, with
  these numbers: profiling before optimizing would have pointed at the Python request
  path, not the model.
- If the model grows (a larger student, the Transformer teacher served directly) the
  model share of a request rises and `microbatch` becomes worth measuring again. The
  harness makes that one command.
