# ADR 0036 · Error tracking inside FraudLens

- Status: accepted
- Date: 2026-12-27
- Story: FL-96

## Context

An unexpected error was one line in the log of a free Render service, which keeps a few days
and which nobody reads unasked. Script errors on the pages were seen by nobody. Error tracking
means: the same error is one entry, with a count, a first and last time and the build.

## Decision

- **Collect in one place.** A log handler on the `fraudlens` loggers takes whatever is logged
  with a traceback: failed requests, background work, a failed start. The code that logs does
  not know about it. One thread stores the reports, so a slow Redis delays nobody.
- **Group by type and place** in our own code, not by message or line, so other values and
  unrelated edits do not make a new entry.
- **Store in the Redis we have**: at most 100 groups for the API and 100 for the pages, for 30
  days after they were last seen, about 1.5 MB when full of the longest tracebacks.
- **Show an admin**: `GET /v1/errors`, a section on the dashboard, and "Mark as fixed", which
  forgets the group so that it starts again at one if the error comes back. `fraudlens_errors_total`
  counts them, with an alert on the first.
- **The pages report** script errors to `POST /v1/client-errors`, only from our own origin and
  within the rate limit per address. Their groups have an index of their own, so a flood cannot
  push the API's errors out.
- Reports hold the traceback and message, never variables or request bodies. API keys, session
  tokens and webhook secrets are cut out.

## Alternatives considered

| Option | Why not chosen |
|---|---|
| Sentry | Better at everything here, with mails and releases. It needs an account, and the free plan has a limit on errors and one user. The collector is the one place to add it if the project outgrows this. |
| GlitchTip or self-hosted Sentry | Another server and a Postgres to run, which is not free. |
| Alerts from the log | Render's free plan has no log alerts. |

## Consequences

Nothing sends a message: somebody has to look, or run Prometheus with the alert. An error while
Redis is down is in the log only. On the demo a Redis restart clears the list, like everything
else there.
