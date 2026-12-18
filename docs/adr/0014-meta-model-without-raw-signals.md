# ADR-0014: Meta-model on the two base scores only, checked by rolling through validation

- Status: accepted
- Date: 2026-12-18
- Story: fix to FL-15 after the Sprint 4 real-data run (#53)

## Context

The first real-data run of `make ensemble` (PR #53, MLflow run `1decae5c`) scored PR-AUC
0.617 on the later half of validation but 0.320 on test, below both of its own inputs
(LightGBM 0.535, GRU 0.514 on test). A diagnosis run on the owner's data found:

- The whole drop is in test week 2: ensemble PR-AUC 0.213 and 0% recall at 1% FPR, while
  LightGBM scored 0.564 and the GRU 0.537 on the same rows. Weeks 1 and 3 were normal.
- 287 of the 300 highest-scored rows in that week belong to one user key with up to 880
  transactions in 24 hours. Only 13 of the 300 are fraud.
- `user_txn_count_24h` is one of the meta-model's raw signals (ADR-0010, point 2). Its
  mean on validation is 0.66 and its maximum 34, so those rows sit hundreds of standard
  deviations above the fitted mean. Standardised inputs have no upper limit, so a weight
  of +0.042 adds roughly +15 to the logit and the row's probability goes to about 1.
- The four raw signals together added 0.009 PR-AUC on the later half of validation
  (0.617 against LightGBM's 0.608).

A linear model extrapolates without bound; the tree and sequence models saturate, which is
why they were unaffected.

## Decision

1. `make ensemble` fits the meta-model on the **LightGBM and sequence logits only**. The
   raw signals stay available behind `--signals NAME ...` (`ENSEMBLE_FLAGS`), and a spec
   that was fitted with them still scores (the distillation timing reads the signal names
   from the spec).
2. A new `make ensemble-check` judges meta-model variants **inside validation only**,
   because the test split has been read and IEEE-CIS has no later period. It cuts
   validation into `CHECK_FOLDS + 1` time blocks (expanding window, no gap) and, for each
   fold, fits on the earlier blocks and scores the next: LightGBM alone, the sequence model
   alone, the two-score meta-model and the meta-model with every signal. It also reports
   how far each signal was extrapolated (largest |standardised value| in the scored block).
   It reads `gold/ensemble/teacher_val.parquet` and never the test split.
3. Raw signals come back only if the rolling check shows they add more than 0.01 PR-AUC on
   average **and** they are bounded first (clipped to the fitted range or log-scaled).

## Alternatives considered

| Option | Why not chosen |
|---|---|
| Clip each signal to the range seen when fitting | Fixes this signal, but every future signal needs the same care, and the gain from the signals is within noise (per-week PR-AUC moves by 0.1 for LightGBM alone). Kept as the way back in (point 3). |
| Log-scale the count signals | Same argument; also changes the meaning of the weights in the report. |
| Judge the fix on test weeks without the bad key | The fix would be chosen by looking at test, so its test score would flatter it. |
| Drop the ensemble and serve LightGBM alone | The ensemble also feeds the distilled student (FL-16); the two-score stack is cheap and keeps that path. Revisit if the rolling check shows no gain over LightGBM. |

## Consequences

- `make ensemble`, `make student` and `make bundle` must be re-run; the student was
  distilled from teacher probabilities that include the inflated rows.
- The test split has now been used for model selection once. Any test number after this
  change is reported with `--allow-test-reuse` and must say so; it is no longer a clean
  estimate.
- The burst key itself (880 transactions in a day) is worth a separate look: it is either
  a strong fraud signal for the base models or a quirk of the approximate user key
  (ADR-0002).
