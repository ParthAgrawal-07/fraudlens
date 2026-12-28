# ADR 0026 · Analyst investigation: search, trends, cases and feedback

## Context

The demo page scores one payment at a time. An analyst has no way to find the payments
the model flagged, see whether risk is rising, keep a file on a suspicious payment, or
feed a confirmed outcome back. The review rated the investigation workflow 5/10.

## Decision

- **Read the score log.** Each score-log entry now also keeps the entity keys (user,
  device, merchant, address, product) and the names of the top three reasons.
  `GET /v1/transactions` filters the newest entries (up to 50,000) by transaction, user,
  device, decision, minimum probability and time; `GET /v1/trends` counts decisions and
  averages risk per time bucket.
- **Cases** live in Redis next to the features: one per transaction while it is not
  closed (`SET NX`), with an assignee, notes and a resolution. `POST /v1/cases`,
  `GET /v1/cases`, `GET /v1/cases/{id}`, `PATCH /v1/cases/{id}`. A closed case is final;
  closed cases expire with the audit retention.
- **Feedback is a label.** Resolving a case as fraud or legitimate records the
  transaction's label at that moment, through the same path as a chargeback: the first
  label wins and it becomes visible to later scores after the label delay (ADR 0022). It
  needs the `label` permission as well as `investigate`. Every case change and its label
  go to the audit trail with the analyst's key id.
- **`/dashboard`**, one page in the same style as the demo, with the risk trend, search,
  the case list and a case panel. Its data needs an analyst key when authentication is on.

## Alternatives

- **A separate analyst app and database** (Postgres, full-text search) scales to many
  analysts and long histories. Here the score log is already capped and the API already
  holds the keys and roles; a separate app would duplicate both.
- **Letting an analyst's verdict override an earlier chargeback** would make the label
  depend on who answered last. Keeping "first label wins" means features never change
  their past, which the skew tests rely on.

## Consequences

Search sees only what the score log still holds (30 days, at most 50,000 entries, by
default), and scans it in the API process, which is fine at demo scale and is the first
thing to move to a real index at production volume. A score log turned off
(`FRAUDLENS_SCORE_LOG_MAXLEN=0`) turns off search and trends.

## Update (FL-88): pages, and less reading

Search, cases and the audit trail return `next_cursor`; pass it back as `cursor` for the
next, older page. The cursor names the last entry seen (a stream position, or a case's
opening time and id), so scores that arrive between two pages neither repeat nor hide any.
Search now reads 500 entries at a time and stops when the page is full, where it always
read 5,000; opening a case read 50,000 to find one payment and now stops when it has it. A
rare match can still leave a page short or empty: it then has a `next_cursor` to search
further back.

Risk trends do need every entry in their window, so their answer is kept in Redis for 15
seconds (`FRAUDLENS_TRENDS_CACHE_SECONDS`), shared by all instances. Redis trouble there is
a cache miss, never an error. Scores are not cached: every payment changes the state the
next one reads.

## Update (FL-91): indexes

Search by transaction, user or device read the log until its page was full, so a payment
that is not there cost the whole log. The score log now keeps an index: one sorted set whose
members are a lookup term and the entry's position, in that order, so one range read finds
the newest entries of one user. One script writes the entry and its index members and takes
trimmed entries out of both, so the index never outgrows the log. It costs about 380 bytes
per entry (measured on Redis 7): 19 MB at the default 50,000 entries, 0.8 MB on the demo's
2,000. On 20,000 entries a search for a user who is not there went from 310 ms to under 1.

Entries written by a version without the index, before this deploy or during a rollback, are
not in it. The script notices them (the newest entry is not the one it wrote last), starts
the index again from its own entry, and until older entries are trimmed the API reads the log
as before. A search can be slower for a while, but never misses a payment.

Cases have an index per status next to the one of all cases. The first list after an upgrade
fills them. Searches by decision or minimum risk alone still read the log: nearly every page
of those fills within a few hundred entries.
