# ADR 0037 · Feature flags an admin can turn while the API runs

- Status: accepted
- Date: 2026-12-27
- Story: FL-97

## Context

Every switch was an environment variable, so turning something off meant a restart: about a
minute on Render, and longer when it was urgent. The A/B share of the candidate model (ADR-0017)
could only be raised that way too.

## Decision

- **Four flags**: `candidate-model` and `direct-explanations` for a share of cards, and
  `chargeback-webhooks` and `page-error-reports` on or off. A flag that would do nothing in a
  deployment (no candidate, micro-batching, no webhook secret) is not there.
- **The settings give the default.** `FRAUDLENS_AB_TREATMENT_SHARE` and
  `FRAUDLENS_EXPLANATIONS` mean what they meant; a change made while running wins over them, and
  "Back to the default" removes it.
- **Changes live in one Redis hash.** Each process reads it at most every five seconds and
  decides from memory, so a flag adds no Redis call to most requests. If Redis is down, the last
  known values stay.
- **A share is a stable hash of the card**, as in the A/B test, so raising it only adds cards.
- **Admins only** (`GET`, `PUT` and `DELETE /v1/flags`, and a section on the dashboard with an
  undo), and every change is in the audit trail with who, from and to.
- A webhook that arrives while its flag is off gets a 503, so the provider sends it again later
  and no chargeback is lost.

## Alternatives considered

| Option | Why not chosen |
|---|---|
| LaunchDarkly, Unleash, Vercel Flags | An account or another server for four switches. |
| Only environment variables | A restart for each change, and no record of who changed what. |
| A flag for sign-in, rate limits or the block thresholds | Safety settings should need a deploy and a review, not one click. |

## Consequences

The demo's Redis keeps nothing over a restart, so its flags fall back to the settings then; a
change that must last belongs in the settings. Changing the candidate's share in the middle of
an A/B test mixes periods with different traffic, so compare the arms from the last change on.
