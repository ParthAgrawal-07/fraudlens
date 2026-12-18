# ADR-0015: Cap the block threshold at 3% of legitimate transactions

- Status: accepted
- Date: 2026-12-18
- Story: follow-up to FL-15 after the fixed real-data run (#56)

## Context

ADR-0010 sets `block_at` to the calibrated probability with the largest expected savings
on the later half of validation, with `false_alarm_cost = 5` (ADR-0004). After the fix in
ADR-0014, that rule blocks 12.8% of legitimate transactions on the later half of
validation and 14.1% on test. One in seven good customers declined is far more than a
review or support team can absorb, and ADR-0004 already says review capacity, not the
model, sets how many false alarms are acceptable.

The rule is also fragile: the best threshold depends almost entirely on the assumed cost
of a false alarm, which nobody has measured. The owner's sweep on the later half of
validation (money in the dataset's currency):

| Cap on legitimate blocked | Fraud caught | Savings at 5 | at 20 | at 50 |
|---|---|---|---|---|
| 1% | 52.9% | 54,709 | 50,584 | 42,334 |
| 3% | 64.6% | 68,432 | 56,072 | 31,352 |
| 5% | 71.8% | 76,681 | 56,101 | 14,941 |
| 10% | 79.8% | 83,517 | 42,357 | −39,963 |
| no cap (12.8%) | 83.6% | 86,053 | 33,223 | −72,437 |

Taking, for each cap, the largest shortfall from the best cap at each of the three costs
(the regret if the cost turns out to be another of the three): 3% loses at most about
17,600, 5% about 27,400, 1% about 31,300 and no cap about 114,800. At a cost of 50 the
uncapped rule loses money.

## Decision

1. `block_at` is the threshold with the largest expected savings **among thresholds that
   block at most `max_block_fpr` of legitimate transactions** on the later half of
   validation. Flagging nothing always qualifies; ties still go to the higher threshold.
2. `max_block_fpr` is a setting (`FRAUDLENS_MAX_BLOCK_FPR`), default **0.03**. It is
   logged to MLflow as a parameter and printed in `reports/final_test.md`.
3. `review_at` is unchanged: the 1%-FPR capacity threshold, or `block_at` if lower.

## Alternatives considered

| Alternative | Why not |
|---|---|
| Keep the uncapped rule | Blocks 13–14% of good customers and loses money if a false alarm costs 50. |
| Raise `false_alarm_cost` instead | Moves the problem to a number nobody has measured; a cap is a limit the business can state directly. |
| 1% cap | Safest at a cost of 50, but gives up the most savings at 5 and 20 (largest shortfall about 31,300). |
| 5% cap | Close to 3% at a cost of 20, but larger shortfall at 50 (about 27,400). |

## Consequences

- The cap is chosen on validation only; the test split was not read to pick it.
- A cap far below the savings-optimal FPR leaves money on the table if false alarms turn
  out to be cheap. The setting makes that a one-line change, with its own ADR.
- With `block_at` at up to 3% FPR, it usually sits below the 1%-FPR capacity threshold,
  so `review_at = block_at` and the review band is empty, as it already was with the
  uncapped rule. A real review band needs a separate review-capacity number.
- On test, the share blocked can differ from 3% because scores shift between periods;
  `reports/final_test.md` reports it.
- The re-run that applies the cap is another test evaluation (`--allow-test-reuse`), so
  its test numbers are not a clean estimate.
