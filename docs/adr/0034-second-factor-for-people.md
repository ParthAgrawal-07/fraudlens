# ADR 0034 · A second factor for the keys people use

- Status: accepted
- Date: 2026-12-27
- Story: FL-94

## Context

FraudLens has no accounts or passwords. Callers send API keys: 256 random bits, stored as
hashes (ADR 0023). That suits systems. An analyst, though, pastes a key into the dashboard,
and a key that is copied from a chat, a clipboard or a screen opens every scored payment and
can record labels. Two-factor login asks for something the thief does not have.

## Decision

- **A key can have a TOTP secret** (RFC 6238, the 6-digit codes of any authenticator app), in
  `FRAUDLENS_TOTP_SECRETS`. `make second-factor KEY_ID=alice` prints one. It is optional and
  per key: systems keep using their keys, people get a second factor.
- **Such a key opens only a session.** `POST /v1/sessions` with the key and the current code
  returns a random token for `FRAUDLENS_SESSION_HOURS` (8). Every other route answers 401
  `second-factor-required` to the key alone. `DELETE /v1/sessions` signs out.
- **The session belongs to the key.** It has the key's role, limits and name in the audit
  trail. Redis keeps the token's hash with a fingerprint of the key, its role and its secret,
  so changing any of them ends the sessions.
- **Codes cannot be guessed or reused.** One code works once, 30 seconds either side of now is
  accepted, and wrong codes spend the failed-key limit of the address and of the key.
- **The dashboard** asks for the code when a key needs one, then forgets the key and keeps the
  session in that browser tab.

## Alternatives considered

| Option | Why not chosen |
|---|---|
| Accounts with passwords, then a second factor | Adds the weaker secret first: a password is worse than the random key it would replace. |
| Sign-in through Google or GitHub | A real option for a team. It needs an app registered with the provider and would be the first service the demo cannot run without. |
| Passkeys (WebAuthn) | Stronger against phishing, but needs a stored credential per device and a database of people. |
| Signed tokens that Redis does not know | Cannot be ended early. |

## Consequences

The secret is in the environment, next to the key hashes. Whoever can read the environment can
make codes, as they could already replace the keys. A lost phone means a new secret: change the
entry and restart. If Redis is down, people cannot sign in, but the dashboard shows nothing
without Redis anyway.
