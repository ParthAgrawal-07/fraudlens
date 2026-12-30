# ADR 0043 · A sealed audit trail and encrypted case notes

- Status: accepted
- Date: 2026-12-29
- Story: FL-105

## Context

The audit trail (ADR 0024) is a Redis Stream that our code only appends to, but anyone who can
write to Redis could change an entry or drop one and nobody would see it. Case notes are the one
free text people type, so they can hold a name or a phone number, and they lie in Redis and in its
backup files as plain text. So do the answers kept for `Idempotency-Key`, which can repeat them.

## Decision

- **Every audit entry is sealed to the one before**: an HMAC-SHA256 over its number, time, text and
  the seal before it. `GET /v1/audit/check` (admin) follows the chain and names the first entry that
  was changed, removed, added or moved.
- **One script appends**, and only if the newest seal is still the one the new seal was made for, so
  several instances make one chain.
- **`FRAUDLENS_AUDIT_KEYS` holds the key outside Redis.** Without it the chain still shows a careless
  change, but someone who knows how it works could make a new one; `keyed` says how many entries a
  key sealed. Each seal is also logged, so a trail set back to an older copy misses the last one.
- **Case notes and kept answers are encrypted with AES-256-GCM** once `FRAUDLENS_DATA_KEYS` is set.
  Off by default. The case id is part of what is checked, so a note cannot be moved to another case.
- **Both take several keys, the newest first**: the first is used, all are accepted.
- **Reading never fails for a missing key.** The note shows as it is stored (`enc:1:...`), and saving
  the case keeps it as it is.

## Alternatives considered

| Option | Why not chosen |
|---|---|
| Write-once storage elsewhere | Costs money or an account. The seals in the logs are a small version of it. |
| Encrypting user and device keys too | Search finds payments by them, and they are ids, not text people type. |
| A managed key service | Costs money; an environment variable is where the other secrets are. |

## Consequences

Anyone who holds the environment and Redis can still forge both. Retention drops the oldest entries,
which looks the same as someone deleting them, so the check says how many are left. A lost data key
means the notes made with it are lost: keep a copy. During the deploy that brings this, an instance
of the version before can add an entry without a seal, and the check then says so. New dependency in
the API image: `cryptography`, which the training side already had.
