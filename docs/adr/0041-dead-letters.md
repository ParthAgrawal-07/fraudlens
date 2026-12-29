# ADR 0041 · Log records are tried again, and set aside when refused

- Status: accepted
- Date: 2026-12-28
- Story: FL-101

## Context

A scored payment's log entry and an audit entry are written beside the request, so that trouble
there does not stall or fail a payment (ADR 0019, ADR 0024). A failed write was counted and the
record was gone. A restart of the free Redis, a few seconds long, left holes in the audit trail
and in the log that search, drift and the dashboard read. A failed audit entry could only be found
in the server's log.

## Decision

- **Each record waits for Redis.** One thread per kind tries again after 0.1 seconds, then 0.2 and
  so on up to 5. At most 1,024 records of a kind wait. The request never does.
- **A record that Redis answers but does not take is a dead letter.** So is one that failed five
  times while the dead letters could still be written: then Redis is there and the record is the
  trouble. It goes to the stream `fraudlens:dead-letters` with the reason, and the next one goes on.
- **An admin reads them with `GET /v1/dead-letters` and sends them again with
  `POST /v1/dead-letters/replay`**, which the audit trail records. What works leaves the list.
- **At most 500, for 30 days**, the same time as the score log.
- **`fraudlens_dead_letters_total{kind}`** counts them, with an alert on the first.
  `fraudlens_score_log_dropped_total` and `fraudlens_audit_lost_total` count what is truly gone:
  more than 1,024 waiting, or the process stopped during an outage.
- **A late audit entry has `occurred_at`.** The trail's own `at` is when it was stored.

## Alternatives considered

| Option | Why not chosen |
|---|---|
| A message broker with its own dead-letter queue | Another service to run and pay for, for two kinds of record. |
| Write waiting records to disk | The live instance's disk is emptied on every restart. |
| Fail the request when its audit entry cannot be stored | ADR 0024 chose the opposite: a label must not be refused because its log is away. |

## Consequences

An outage shorter than the 1,024 records it takes to fill the queue loses nothing, unless the
process stops during it. The dead letters are in the same Redis as the logs, so they are for
records Redis refuses and not for its loss.

A write can time out and still have been done. The score log is looked up by transaction id before
the second try, so a payment is not listed twice. Audit entries have no id to look up, so a late
one can be there twice, with the same `request_id`: a doubled entry was preferred to a missing one.
