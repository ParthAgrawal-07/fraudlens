# ADR 0022 · Respect late label confirmations

## Context

A payment on day 1 with a seven-day label delay might only be confirmed as fraud on
day 13. Previously, once the confirmation reached Redis, replaying a payment from
day 10 for a different card could reveal this future outcome through device, product
or global rates. ADR 0013 used the configured delay alone to match training.

## Decision

For new confirmations, use the later of `event_time + label_delay` and `labelled_at`
as the availability time in all label sets. A transaction at the exact availability
instant still cannot see the label. As before, the first confirmation wins.
The configured delay remains a lower bound even if a chargeback arrives early.

Training fixtures and offline replays without confirmation timestamps keep using
the configured delay. The HTTP endpoint requires a confirmation timestamp.

## Alternatives and consequences

Using confirmation time alone would make early labels visible sooner than during
training. Using server receipt time would mix wall time with historical replay time.

Redis keys, retention and deduplication stay unchanged. Existing entries lack the
original confirmation timestamps. For historical comparisons requiring corrected
availability times, replay the source events and confirmations into a fresh prefix.
Monitor the share of late confirmations because a delay inferred from training
data can understate the time it takes to receive labels in production.
