# ADR 0035 · Signed chargeback webhooks

- Status: accepted
- Date: 2026-12-27
- Story: FL-95

## Context

FraudLens learns from confirmed fraud. Most of it arrives weeks later as chargebacks, and
payment providers report those by calling a URL. They sign what they send; few let you add an
API key. Until now somebody had to write a service in between that holds a `labeller` key.

## Decision

- **`POST /v1/webhooks/chargebacks`** takes `{"type": "chargeback.resolved", "data": {...}}`,
  where `data` is the body of `POST /v1/labels`. It records the label the same way: the first
  label of a payment wins, and it goes to the audit trail with the source `webhook`.
- **The signature is checked before anything is parsed**: HMAC-SHA256 over the id, the time
  and the exact bytes received, as in the Standard Webhooks specification, so providers' and
  common libraries work as they are. The comparison takes constant time.
- **Old messages are refused.** The signed time must be within 5 minutes, and a `webhook-id`
  seen before gets the first answer again (ADR 0029), so a recorded message cannot be replayed.
- **Several secrets** may be set at once in `FRAUDLENS_WEBHOOK_SECRETS`, to replace one
  without losing messages. With none set the route answers 404.
- Unsigned calls spend the same limit per address as wrong API keys, and are audited.

## Alternatives considered

| Option | Why not chosen |
|---|---|
| One adapter per provider (Stripe, Adyen, Razorpay) | Each signs and names things its own way. A small mapping can sit in front when there is a real provider. |
| An allow-list of the provider's addresses | Addresses change and are shared; it can come on top, not instead. |
| A key in the URL | Ends up in access logs. |

## Consequences

Nobody sends these webhooks to the demo today: the route is there for the first provider that
will. A payment that was never scored gets 404, which most providers retry for a few days.
