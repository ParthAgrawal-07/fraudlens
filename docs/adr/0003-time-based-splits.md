# ADR-0003: Time-based splits with a 7-day gap, and expanding-window CV

- Status: accepted
- Date: 2026-12-15
- Story: FL-4

## Context

A fraud model is trained on the past and scores transactions that happen later. A random
split lets the model learn from transactions that come after the ones it is tested on: the
same fraud ring, the same compromised card on the following day, or a user-history feature
that already counts tomorrow's purchases. Random-split scores on IEEE-CIS are known to be far
higher than scores on later data, so they overstate what the model will do in production.

Two delays matter in practice:

- **Label delay.** Fraud is confirmed through chargebacks and investigations, days to weeks
  after the transaction. A model retrained today has labels only up to some days ago.
- **Feature windows.** History features (FL-7) look back up to 7 days. A validation
  transaction right after the training cut-off would have a history window that overlaps
  training rows.

## Decision

1. `core/splits.time_split(df, train_frac=0.70, val_frac=0.15, gap=7 days)` cuts the
   **timeline** (not the row count) into train, validation and test windows. Windows are
   half-open `[start, end)` and each gap is taken from the start of the later window, so
   rows inside a gap belong to no split.
2. **Gap = 7 days.** It equals the longest planned history window and stands in for label
   delay. It costs about 4% of a 182-day timeline per gap. The CLI takes `--gap-days` so
   the choice can be revisited with data.
3. `core/splits.rolling_cv_folds(df, n_folds=4, gap=7 days)` gives **expanding-window**
   folds for tuning, run on the training split only: the timeline is cut into
   `n_folds + 1` blocks, fold *k* trains on blocks `0..k` and validates on block `k + 1`
   after the gap.
4. **Leakage checks are code, not convention.** `core/leakage.check_split` asserts splits
   are disjoint, in order and separated by the gap; `make splits` runs it before writing
   anything. `assert_no_future_dependence` checks any feature function by truncation: the
   features of rows before a cut-off must not change when later rows are added. FL-7 runs
   every feature through it.
5. `make splits` writes `data/gold/{train,val,test}.parquet` and `gold/manifest.json` with
   the windows, row counts, fraud rates and data version.

## Alternatives considered

| Option | Why not chosen |
|---|---|
| Random or stratified split | Leaks the future (see Context); scores look better than production. |
| Split by row fractions | Uneven traffic would make windows of very different lengths; timeline fractions keep the test window a fixed share of calendar time. |
| Group split by user | Avoids user overlap but still mixes time; production sees known users at later times, so time order is the property that matters. |
| No gap | Validation rows just after the cut-off would share history windows with training rows. |
| Sliding (fixed-size) CV windows | Uses less data per fold; expanding windows match how the model is retrained on all history. |

## Consequences

- Validation and test scores are lower than random-split scores and closer to production.
- Users appear in more than one split; that is expected, since features only use each
  user's past.
- Rows in the two gaps (about two weeks) are not used for training or evaluation.
- If the fraud rate drifts over time, the test window measures that drift too; the EDA's
  weekly fraud-rate chart shows how much to expect.
