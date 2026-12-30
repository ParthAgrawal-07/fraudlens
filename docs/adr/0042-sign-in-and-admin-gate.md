# ADR 0042 · One sign-in answer, a list of devices and a gate before the admin routes

- Status: accepted
- Date: 2026-12-29
- Story: FL-104

## Context

A second factor (ADR 0034) stops someone who copied a key, but the answers still helped them: a
wrong key was "not valid", and a right one "also needs a code", so the first request said whether
the copied key worked. The owner could not see where the key was signed in, or end a session on
a lost laptop without changing the key. And the audit trail, errors, dead letters and flags
answered an admin key from any address.

## Decision

- **One answer for every sign-in that fails.** `POST /v1/sessions` gives the same 401
  `sign-in-failed` for a wrong key, a wrong code and a used code. Where second factors are in use,
  every other route gives the same 401 `key-or-code` for a wrong key and for a right one without
  its code, and both count towards the lockout. The audit trail keeps the real reason.
- **`GET /v1/sessions` lists the devices of the key that asks**: browser and system, address, when
  it signed in and was last used. `DELETE /v1/sessions/{id}` ends one and
  `POST /v1/sessions/end-others` all but this one. An id is part of the token's hash and opens
  nothing. The list only describes; whether a session is open is still one read of its own key.
- **`GET /v1/me`** says who a key is and what it may do. The dashboard shows the admin panels only
  to those who may use them.
- **An admin gate, off by default.** `FRAUDLENS_ADMIN_NETWORKS` names the addresses the admin
  routes answer to. `FRAUDLENS_ADMIN_SECOND_FACTOR=true` makes them need a session opened with a
  code, so an admin key without a second factor is no way around it. Emptying the variable opens
  the gate again.

## Alternatives considered

| Option | Why not chosen |
|---|---|
| Cloudflare Access or another gateway in front | Needs a domain of our own, which costs money, and an account. |
| The same text for a locked-out key too | Its owner would keep typing right codes without learning why they fail. |
| Ending sessions by changing the key | Works, and still does, but ends the good ones too. |

## Consequences

A client that looked for `second-factor-required`, `wrong-code` or, with second factors in use,
`unauthorized` for a wrong key must look for the new names. The setting that needs a code is
refused at start when no admin key has a second factor, so a deploy cannot lock everyone out; a
wrong network can, until the variable is changed on the host. `FRAUDLENS_ADMIN_NETWORKS` needs
`FRAUDLENS_TRUST_PROXY_HEADERS` behind a proxy, or it sees the proxy's address.
