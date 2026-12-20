# ADR 0023 · API keys with roles, and per-client rate limits

## Context

Until now anyone who could reach the API could score payments, write labels and read
`/metrics`. Labels decide the fraud rates every later score reads, so an open
`/v1/labels` lets anyone poison features. An open `/v1/score` lets one client exhaust a
one-CPU instance. The review of v2 rated security 5.5/10 for these reasons.

## Decision

- **API keys, stored as hashes.** `FRAUDLENS_API_KEYS` holds `id:role:sha256` entries.
  `make api-key KEY_ID=payments ROLE=scorer` prints a random 256-bit key once and its
  entry. The service never sees a key at rest, so the environment and logs hold no
  usable secret. Keys arrive as `Authorization: Bearer` or `X-API-Key`; every configured
  hash is compared in constant time.
- **Roles, least privilege.** `scorer` scores, `labeller` labels, `analyst` investigates
  and labels but cannot score, `monitor` reads `/metrics`, `admin` does everything.
  `/health`, `/ready`, `/` and `/docs` stay public.
- **Off by default, on in deployment.** `FRAUDLENS_AUTH_REQUIRED=false` keeps local
  development and the public demo as they were; true with no keys refuses to start.
- **Rate limits for everyone.** A token bucket per key, or per client address when
  anonymous: 600 a minute with bursts of 60 by default, 429 with `Retry-After` past it.
  Failed keys get their own bucket per address (10, then 20 a minute) so guessing is
  slow. `FRAUDLENS_TRUST_PROXY_HEADERS=true` reads the address from `X-Forwarded-For`,
  for use only behind a proxy that sets it (Render's does).
- **Abuse limits.** Bodies over 64 KiB are refused with 413 before parsing. Responses
  carry `nosniff`, `X-Frame-Options: DENY` and `Referrer-Policy: no-referrer`.
- Every score and label log line names the key id that sent it (`actor`).

## Alternatives

- **OAuth2/JWT** fits many human users with an identity provider. The callers here are a
  handful of systems, and an identity provider would be the first dependency the demo
  cannot run without. The `Principal` the API checks would stay the same.
- **Rate limits in Redis** (one counter per key and minute) hold across replicas. The
  in-process bucket costs no Redis round trip and is exact for the one process Render
  runs; it becomes per replica if the API scales out, and the Redis limiter is the next
  step then.
- **mTLS** suits service meshes; Render terminates TLS at its edge.

## Consequences

Turning authentication on is a deployment change: create keys, set
`FRAUDLENS_API_KEYS` and `FRAUDLENS_AUTH_REQUIRED=true`, and give Prometheus a monitor
key (or set `FRAUDLENS_PUBLIC_METRICS=true`). The demo page then asks for a scorer key.
Keys are rotated by adding the new entry, moving clients, and removing the old entry.
Load tests from one address need `FRAUDLENS_RATE_LIMIT_PER_MINUTE=0`, which
`docker-compose.yml` sets.
