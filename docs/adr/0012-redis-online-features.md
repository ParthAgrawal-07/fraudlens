# ADR-0012: Online features in Redis, proved equal to offline by replay

- Status: accepted
- Date: 2026-12-16
- Story: FL-17

## Context

The models are trained on features computed by the Polars engine over whole tables
(ADR-0005). The scoring API (FL-18) has to compute the same 12 features for one incoming
transaction in a millisecond or two, from state that survives restarts and is shared by
several workers. If the online values differ from the offline ones, even only for
transactions at the same instant or for labels that are not yet known, the model sees
inputs in production it never saw in training and its scores quietly drift. That gap is
training-serving skew, and it has to be measured, not argued away.

## Decision

1. **One spec list, two engines.** `RedisOnlineFeatureEngine` (`adapters/redis_features.py`)
   implements the `OnlineFeatureEngine` protocol and reads the same `FEATURE_SPECS` as the
   offline engine. It dispatches on each spec's aggregation, so a new spec of an existing
   kind needs no Redis code.
2. **State per entity, by aggregation:**
   - windowed counts and sums: a sorted set per card, scored by event time in integer
     microseconds (exact in a Redis double), read with `[t - w, t)` and trimmed to the
     longest window on every write;
   - z-score and time since last: a hash per card with count, sum and sum of squares,
     split into "before the card's latest instant" and "that instant". A read at the same
     instant uses only the first part, which is how events at the same instant never see
     each other, exactly as offline;
   - new device, new address: a hash per card of each value's first-seen time;
   - fraud rates: label counts per device, per product and overall, plus a sorted set of
     labels scored by when they become known (`event time + label_delay`). A read counts
     only labels known strictly before `t`; writes fold labels that have become known into
     the counts so the sorted sets stay small;
   - a sorted set per card with its last 16 transactions (event and features), for the
     distilled student (ADR-0011). It keeps 16 before the latest instant plus that instant,
     so ties never push real history out.
3. **Running sums, not Welford.** The issue suggested Welford's update for the mean and
   variance. The offline engine computes the z-score from cumulative count, sum and sum of
   squares, so the online engine keeps exactly those, updated by a Lua script in double
   precision in the same order. Welford is numerically nicer, but it would be a second
   formula, and the point of this story is that there is one. The constant-variance guard
   from the offline engine is reused, so the cancellation risk is the same in both.
4. **Reads and writes are separate.** `features(event)` runs one pipelined round trip and
   changes nothing. `observe(event)` runs after scoring and `observe_label(id, is_fraud)`
   whenever a chargeback or review result arrives. Updates that read and write the same
   hash run as Lua scripts, so concurrent workers cannot interleave them.
5. **Events of a card must arrive in time order.** An event older than the card's latest is
   rejected before anything is written (`OutOfOrderEventError`). The API stamps the event
   time at arrival, so this fires on replays fed out of order and when two requests for
   one card race each other (ADR-0013 covers how clients avoid that).
6. **Skew is a test and a command.** `core/features/skew.py` replays rows in production
   order (score, observe, label) and compares every value with `compute_features` on the
   same rows: counts and flags exactly, the rest within 1e-6. It runs on the fixture and
   on random tables with heavy timestamp ties against fakeredis in every test run, on
   5,000 rows against a real Redis in Testcontainers when Docker is available (CI), and as
   `make skew` against any Redis (CI's pipeline job has a Redis service).

## Alternatives considered

| Option | Why not chosen |
|---|---|
| Feast or another feature store with an online store | Same reason as ADR-0005: a registry and a materialisation job for 12 features. Point-in-time semantics would still need checking against our own definitions. |
| Precompute features in a stream processor (Flink, Kafka Streams) | Right at high volume, but another system to run and another implementation of each feature. One Redis and the shared specs are enough for this project. |
| Keep all of a card's raw history and recompute every feature per request | Simplest and obviously correct, but reads grow with history and the 7-day windows alone can hold hundreds of rows for an active card. |
| Welford running variance | See decision 3: it would differ from the offline formula. |

## Consequences

- Skew between the two engines is caught by a failing test, not by a production incident.
  Any change to a feature definition has to keep both engines equal on the replay.
- Labels that arrive later than `event time + label_delay` count from when they arrive.
  Offline assumes every label is known on time, so on real chargeback delays online rates
  lag slightly behind the training features; FL-18's `/v1/labels` is where that shows up.
- State expires after 400 days without activity (`state_ttl`), and a transaction's record
  for labelling after 127 days (`label_window` plus the delay). Offline keeps history
  forever; the difference only touches cards idle for over a year.
- Replay speed on one client is about 1 ms per event (read, write and label) against a
  local Redis, measured by `make skew` on the fixture.
