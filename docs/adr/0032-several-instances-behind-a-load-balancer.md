# ADR 0032 · Several API instances behind a load balancer

## Context

The API ran as one process. Scores, labels, cases, idempotency keys and the trends cache
were in Redis already, but the rate limits were not, and nothing in the repository showed
that a second instance would work.

## Decision

- **Instances hold no state of their own that matters to a caller.** The last piece, the
  rate limits, moved to Redis (ADR 0023, update FL-90). What stays in the process is safe to
  differ between instances: the loaded model, circuit breakers, metrics counters and up to
  1,024 score-log entries on their way to Redis.
- **`make scale`** starts three instances (or `REPLICAS=5`) behind HAProxy with
  `docker-compose.scale.yml`, a layer over the normal Compose file. Only HAProxy is
  published. It finds the instances through Docker's DNS and checks `/health` every second.
  A new request goes to the instance with the fewest open connections.
- **A payment is never sent twice by the balancer.** It tries another instance only when the
  connection failed, before the request was sent. If an instance dies while it is scoring,
  the caller gets an error and asks again with the same `Idempotency-Key` (ADR 0029).
- **Prometheus finds every instance** by DNS too. The dashboards and alerts already add up.
- **`make scale-check`** runs in CI on the image it just built: every instance gets
  requests, a payment scored by one is a duplicate for the others, 40 payments get through
  while one instance is killed, and three instances share one rate limit.

## Alternatives

- **nginx** checks its backends only by failed requests in the open-source version, so the
  first callers after a crash pay for the discovery.
- **Kubernetes** with a horizontal autoscaler is what a larger service would use. It adds a
  cluster to run for a demo that fits in one process.
- **`uvicorn --workers`** uses more cores on one machine, but one crash or deploy still
  takes all of them down, and the metrics would need a shared directory.
- **`/ready` as the health check** would take every instance out at once when Redis is down.
  Checking `/health` keeps them answering 503 with `Retry-After`.

## Consequences

The live demo stays at one instance: Render's free plan does not run more. On a paid plan,
raising the instance count is enough, because Render's own router balances the load and no
code depends on there being one.

Redis is now the one part that is not doubled. ADR 0024 describes running it with Sentinel.
