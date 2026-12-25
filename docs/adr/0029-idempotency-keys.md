# ADR 0029 · Idempotency keys that return the first answer

## Context

A payment system that times out does not know whether its payment was scored. Sending it
again gets 409 `duplicate-transaction`: the state is safe, because `transaction_id` is
unique, but the decision is lost, and the caller must approve or block blind. Labels and
cases have the same gap, and a retried case note is stored twice.

## Decision

- **An optional `Idempotency-Key` header** on `POST /v1/score`, `POST /v1/labels`,
  `POST /v1/cases` and `PATCH /v1/cases/{id}`. Without it nothing changes, including the
  number of Redis calls.
- **The first success is stored and replayed.** A retry with the same key and body gets the
  same status and body, plus `Idempotency-Replayed: true`. The body keeps the first
  `request_id`, so logs lead to the request that did the work.
- **The same key with another body** gets 422 `idempotency-key-reused`; while the first
  request runs, 409 `idempotency-in-progress` with `Retry-After`.
- **Failures are not stored.** The key is released and a retry runs again. If a commit
  reached Redis but its reply was lost, that retry gets the 409 it gets today.
- **Keys are scoped** to the API key, the method and the path, then hashed, so one client
  can neither read nor block another's answers.
- **Redis holds them**, so any instance can answer a retry: `SET NX` reserves for 60 s (a
  crashed instance frees the key by itself) and the answer is kept for
  `FRAUDLENS_IDEMPOTENCY_TTL_SECONDS` (a day by default, an hour on Render's small free
  store, 0 turns the header off). A token stops a slow request from overwriting its
  successor's reservation.

## Alternatives

- **Return the stored score for a duplicate `transaction_id`** needs no header, but it
  would answer a different payment that reuses an id with someone else's decision, and it
  changes what 409 means to current clients.
- **Storing the answer in the scoring commit** would close the last gap (a lost commit
  reply), at the cost of a larger script on the hot path for every request.

## Consequences

A request with the header costs two more Redis calls. An answer takes about 1 KB for the
retention time, so a client that sends a key with every payment should size Redis for it.
`fraudlens_idempotency_total` counts replays, reuse and answers that could not be stored.
