# ADR-0016: Drift detection with KS and PSI on key features, plus recall on delayed labels

- Status: proposed
- Date: 2026-12-18
- Story: FL-20 (#20)

## Context

The scoring API (ADR-0013) answers in milliseconds, but nothing tells us when the traffic
stops looking like the data the student was trained on, or when the model stops catching
fraud. Labels arrive late (chargebacks take days to weeks; the FL-19 replay models this
with `--label-delay`), so a performance alarm alone is always late. Input drift is
visible at once but is only a hint: many columns drift without hurting the model.

Testing every column every window also raises false alarms by multiple testing: with 30
columns at alpha 0.05, one false drift a run is the norm.

## Decision

1. **Where the current window comes from.** The API leaves one entry per scored
   transaction in a capped Redis Stream (`fraudlens:scores`, about 50,000 entries,
   `FRAUDLENS_SCORE_LOG_MAXLEN`, 0 turns it off): the transaction's model inputs, the
   score and the decision. A failure to write it is logged and never fails a request.
   The drift job reads the newest `--window` entries (default 2,000).
2. **Reference.** A seeded sample of 20,000 rows of `gold/features_train.parquet` for the
   features, and the student's validation scores (`score_reference.json`, written by
   `make bundle`) for the score, since training scores are optimistic.
3. **Tests.** Numeric columns with more than 10 distinct values: two-sample
   Kolmogorov-Smirnov, p-values corrected with Benjamini-Hochberg across columns, drift
   when the corrected p < 0.01. Categorical and few-valued columns (counts, flags): PSI on
   the top 20 categories plus "other" and "missing", drift when PSI > 0.2 (the usual
   "significant shift" line). PSI is reported for numeric columns too, on reference
   deciles, as an effect size, because with thousands of rows KS flags tiny shifts.
4. **What alerts.** Only drift on the key features raises the alert: amount, the 1-hour
   and 24-hour velocity counts and sums, seconds since the user's last transaction, new
   device, device fraud rate and the model score. These are the student's strongest
   inputs (docs/shap.md) and the ones an attack moves. Every other column is reported
   but does not alert.
5. **Performance on labels.** The job takes the FL-19 replay log (or later, the label
   store) and computes recall at the decision threshold (review or block) over rolling
   windows of 500 labelled transactions, and the block-only recall beside it. The alert
   fires when the latest window with at least 10 frauds falls below 30% recall.
6. **Output.** `reports/drift/drift_report.{json,md,html}`; the HTML file is
   self-contained (no scripts, no external assets). `--fail-on-alert` exits 3 so a
   scheduler or the FL-21 retrain job can act on it.
7. **Live dashboard.** Prometheus scrapes `/metrics` and Grafana shows request rate,
   latency quantiles, decision mix, score quantiles, time per stage and error rate
   (`make monitoring`). Prometheus rules alert on p99 above 50 ms, more than 1% errors
   and a block rate three times its daily level.

## Alternatives considered

- **Evidently.** Its report is richer, but `evidently` 0.7 does not import with the
  pandas 3 that this project locks (`infer_dtype_from_object` was removed). Pinning pandas
  2 for one report is not worth it; the tests here are a few lines of SciPy. Revisit when
  Evidently supports pandas 3.
- **Alert on any drifted column.** Too noisy: on the fixture, the plain test week already
  drifts on columns like `d1` and `product_fraud_rate` that the model barely uses.
- **Chi-squared for categoricals.** Same problem as KS at volume (everything is
  significant); PSI gives a size, and its 0.1 and 0.2 lines are widely used in credit
  risk.
- **Monitoring the score only.** Cheap, but an attack can move inputs before it moves the
  score; and a score shift alone does not say which input to look at.

## Consequences

- The thresholds (alpha 0.01, PSI 0.2, recall floor 30%, window 2,000) are starting
  points for the fixture and need tuning on the real-data replay; they are flags on the
  command line.
- The score log holds model inputs, not raw identities: no user, card or device keys.
- A replay into an empty Redis makes history features (seconds since last transaction,
  new device, device fraud rate) look new, so they drift even without an attack. Replay
  the validation split first to warm the online store before a drift demo.
- Recall needs labels, so it lags by the label delay by construction; feature drift is
  the early warning and recall is the confirmation.
