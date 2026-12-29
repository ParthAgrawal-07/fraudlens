# ADR 0024 · Redis failover, circuit breaking, an audit trail and retention

## Context

The API depends on one Redis primary for online features. When it stalls, every request
waits for the socket timeout before failing; when an in-memory instance restarts (Render's
free Key Value does), features silently restart from nothing and the demo loses its
customers until the next deploy. Nothing recorded who wrote a label, although labels
change the fraud rates that later scores read. Stored data had count caps but no age
limits. The review rated scalability 7.3/10 and listed failover and audit trails as gaps.

## Decision

- **Failover-aware clients.** One `connect()` builds every Redis client. It accepts
  `redis+sentinel://host1:26379,host2:26379/<master>/<db>`, so a Sentinel-promoted replica
  is found on reconnect without a restart. Connection failures are retried twice with
  exponential backoff (50 ms to 500 ms); timeouts are not retried, because a command that
  timed out may have been applied. A retried commit that had been applied returns 409,
  which the API already documents as "already recorded".
- **A circuit breaker** around the feature engine: after 5 failures in a row it opens for
  5 s and requests fail at once with 503 `feature-store-unavailable` and `Retry-After`,
  instead of each holding a worker for the timeout. One trial call then decides. A
  successful `/ready` ping closes it, so the readiness probe drives recovery.
- **Wipe detection.** An epoch marker under the feature prefix shows whether the store
  lost its data since the last check. `/ready` counts such resets
  (`fraudlens_feature_store_resets`) and, with `FRAUDLENS_SEED_DEMO`, re-seeds the demo
  customers. Seeding skips transactions already recorded, so several workers may race.
- **An audit trail** in a Redis Stream (`FRAUDLENS_AUDIT_LOG_KEY`): every label (actor,
  transaction, value, confirmation time, whether it was the first), every 403, and every
  invalid key. Lockout 429s are not recorded; the invalid keys before them were. Admins
  read it at `GET /v1/audit`. A failed audit write is counted
  (`fraudlens_audit_failures`) and logged, and does not fail the request it describes.
- **Retention by age** as well as count:

  | Data | Kept for | Setting |
  |---|---|---|
  | Audit trail | 365 days, at most 100,000 entries | `FRAUDLENS_AUDIT_RETENTION_DAYS`, `FRAUDLENS_AUDIT_MAXLEN` |
  | Score log (drift input) | 30 days, at most 50,000 entries | `FRAUDLENS_SCORE_LOG_RETENTION_DAYS`, `FRAUDLENS_SCORE_LOG_MAXLEN` |
  | Online entity state | 400 days after its last event | engine `state_ttl` |
  | Label records | 120 days plus the label delay | engine `label_window` |

## Alternatives

- **Redis Cluster** spreads load as well as surviving failures, but the Lua commit touches
  keys of several entities at once, which a cluster allows only within one hash slot.
  Sentinel keeps the scripts as they are.
- **A local fallback** (scoring with empty features when Redis is down) would keep
  answering, but with features the model never saw in training, so decisions would be
  quietly wrong. A fast 503 is honest and the caller can retry.
- **Audit in Postgres** gives queries and stronger durability. Redis is already the one
  store the API needs; with AOF on (as in `docker-compose.yml`) the stream survives
  restarts. A sink to a warehouse is the step for long-term compliance.

## Consequences

The free Render Key Value has no replica, so failover there means "restart and re-seed";
Sentinel needs a paid or self-hosted deployment. The audit stream holds actor key ids and
transaction ids, no keys or card data. The breaker is per process.

## Update (FL-82): the analyst paths

The breaker and the 503 covered the feature engine only: with Redis down, cases, search,
trends and the audit trail waited for the timeout and answered 500. All Redis adapters now
share the `reachable` wrapper, so they answer 503 with `Retry-After`. Cases and the audit
trail share one circuit and the score log has its own, so trouble there never opens the
circuit scoring uses. A refusal from Redis (a duplicate, an unknown id) now settles a
half-open trial call; before, it left the circuit refusing calls until the next `/ready`.
A case and its transaction pointer are written by one script, so a failure between the two
cannot block a transaction with a case that does not exist.

## Update (FL-101): late entries

An audit entry that cannot be stored is tried again and arrives with `occurred_at`; see
[ADR 0041](0041-dead-letters.md).
