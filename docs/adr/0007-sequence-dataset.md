# ADR-0007: Sequence dataset: history length, history window and padding

- Status: accepted
- Date: 2026-12-15
- Story: FL-11

## Context

The GRU and the Temporal Transformer (FL-12, FL-13) score a transaction from the card
holder's recent transactions, not from one row. The dataset that feeds them has to be
point-in-time correct like the FL-7 features, cheap to read every epoch on a free GPU
notebook, and identical in meaning between training and serving. The full IEEE-CIS train
table has about 590,000 transactions; a user (`user_key`, ADR-0002) has a median of a
handful of transactions and a long tail of very active cards.

## Decision

1. **History = the same user's previous `max_len` transactions (default 32), strictly
   earlier in time.** Transactions at the same instant are not history of each other,
   which matches the FL-7 rule. Rows with no user key have no history. The current
   transaction is appended as the last token, so a sequence has `max_len + 1` tokens.
2. **History window = the whole silver timeline, not only the row's own split.** A
   validation transaction can see the user's training-period transactions, as it would in
   production. Transactions in the gaps between splits are history too. No label of an
   earlier transaction is a token input; the only label information is the delayed
   target encodings that FL-7 already computes point-in-time.
3. **Left padding with an explicit mask.** Histories are oldest first and padded on the
   left, so the current transaction is always at the last position. The mask is `True` on
   padding; padded tokens hold zeros (numeric) and id 0 (categorical), and the models must
   not depend on them (FL-12 tests that changing padded values does not change the output).
4. **Tokens are stored once, sequences as indices.** Every silver transaction becomes one
   token row: numeric inputs (the FL-6 base columns plus the FL-7 features) transformed
   with `sign(x) * log1p(|x|)`, standardised with train statistics, missing values set to
   0 plus one 0/1 missing flag per column; categorical inputs mapped to ids with
   vocabularies fitted on train only (0 = padding, 1 = `<unk>`, a missing value is its own
   entry). Each split stores an `(n, max_len)` int32 matrix of token-row indices, the
   `log1p` time gaps in seconds, the history length, the label and the transaction id. All
   arrays are `.npy` files under `gold/sequences/`, opened memory-mapped.
5. **Batches are gathered in one step.** `SequenceDataset.__getitems__` fancy-indexes the
   token table for a whole batch, so a `DataLoader` does no per-row Python work.

## Alternatives considered

| Option | Why not chosen |
|---|---|
| Materialise `(n, max_len + 1, width)` floats | About 8 GB for the full data at width 100, most of it copies of the same token. Indices are about 75 MB. |
| Rebuild histories inside `__getitem__` from a Parquet scan | Repeats the same group-by every epoch and is slow in Python. |
| Right padding | The current transaction would move with the history length; pooling and tests are simpler when it is always last. |
| Histories limited to the row's own split | Throws away real history at the start of validation and test, which production would have. |
| Calendar window (for example 30 days) instead of a count | Very active cards would give sequences of hundreds of tokens. A count bounds memory and attention cost; the time gaps tell the model how old each token is. |
| Per-column scaling choices | `signed log1p` plus a z-score handles the heavy-tailed amounts and sums without hand tuning. |

## Consequences

- `make sequences` must run after `make splits`; it recomputes the FL-7 features over the
  whole silver table (the same `compute_features` call, so there is one definition).
- Changing `max_len`, the vocabularies or the scaler means rebuilding the store; the
  metadata file records `max_len`, columns, vocabulary sizes and the data version.
- Serving (FL-17) must produce the same token for a transaction: the scaler and the
  vocabularies are saved as JSON next to the arrays for that reason.
- Users with no history get all-padding plus the current row, so the sequence models
  still see the current transaction's own features.
