# ADR-0005: One point-in-time feature module with a label delay, not a feature store

- Status: accepted
- Date: 2026-12-15
- Story: FL-7

## Context

The models need each card's recent behaviour: how many transactions in the last hour, how
unusual this amount is, whether the device is new, how risky the device or product has
been. Three things go wrong easily with such features:

- **Leakage from the future.** A user mean computed over the whole table, a backward fill
  or a window that includes the current row lets training see information production never
  has. Scores then look better offline than they will be.
- **Leakage from labels.** A device's fraud rate computed from all labels uses labels that
  arrive weeks later through chargebacks. At scoring time, only labels from transactions
  old enough to have been investigated are known.
- **Training-serving skew.** If training computes features in Polars and serving
  re-implements them for Redis, the two drift apart silently.

## Decision

1. **One module, `core/features`.** `definitions.py` declares every feature once as a
   `FeatureSpec` (name, entity, aggregation, source column, window, plain-words reason).
   `offline.py` computes all specs with Polars; `online.py` is the `OnlineFeatureEngine`
   protocol that FL-17 implements with Redis over the same specs. The plain-words reason is
   reused by the explanations in FL-9.
2. **Strictly earlier rows only.** The value for a transaction at time `t` reads rows with
   event time `< t`. Rows at the same instant do not see each other, because their order in
   the file says nothing about the order in which they happened. Windows are `[t - w, t)`.
3. **Label delay.** A label counts for a transaction at `t` only if
   `labelled_event_time + label_delay < t`. Default 7 days, the same as the split gap in
   ADR-0003, and configurable (`make features` takes `--label-delay-days`).
4. **Smoothed target encodings.** Entity fraud rates are
   `(frauds + m * prior) / (labels + m)` with `m = 20` pseudo-transactions. The prior is the
   overall fraud rate among labels known at `t`, so it is point-in-time correct too. Before
   any label is known the feature is null.
5. **Features over the whole timeline, then split.** `make features` computes features once
   over silver and takes each split's rows by id. A validation transaction therefore sees
   its card's history from the training period, as it would in production.
6. **Leakage is tested, not trusted.** Hypothesis property tests in
   `tests/unit/test_features_properties.py` check, on random tables with many timestamp
   ties, that the fast engine equals a slow row-by-row reference
   (`tests/features_reference.py`), that adding future rows never changes a past value
   (`core/leakage.assert_no_future_dependence`), that row order does not matter, and that
   flipping labels not yet known at `t` never changes the encodings at `t`.

The first feature set (12 features): transaction count and amount sum per card over 1 h,
24 h and 7 d; amount z-score against the card's history; seconds since the card's last
transaction; smoothed fraud rate of the device and of the product + card type (IEEE-CIS has
no merchant id; a `merchant_key` spec works the same way on PaySim); new-device and
new-address flags.

## Alternatives considered

| Option | Why not chosen |
|---|---|
| Feast or another feature store | Brings a registry, an offline store and a materialisation job for 12 features and one model. The value of a store is the shared definitions and point-in-time joins, which one module gives here with far less to run. Worth revisiting with many teams or models. |
| Separate pandas code for training and Python/Redis code for serving | Two implementations of the same feature drift apart; skew is the most common way online fraud models underperform. |
| Rows at the same instant see each other (ordered by id) | The file order of simultaneous events is arbitrary; a model trained that way learns from an ordering it will not see online. |
| No label delay (use every earlier label) | Overstates how informative device and product rates are; labels arrive days to weeks after a transaction. |
| Global prior from the whole training set | Simpler, but uses labels from after the transaction. The point-in-time prior costs one more as-of join. |

## Consequences

- The first transactions of a card get nulls (z-score, time since last) and every row in
  the first `label_delay` of the timeline gets null fraud rates; models must handle nulls
  (median imputation plus indicators for logistic regression, native for LightGBM).
- `user_key` is an approximation of a customer (ADR-0002), so card-history features are
  only as good as that key.
- Adding a feature means adding one `FeatureSpec` and, if it uses a new aggregation, one
  branch in each engine plus the reference; the property tests then cover it.
- FL-17's Redis engine must keep per-entity state for the longest window (7 days) and the
  label counts; its skew test compares it with this offline engine.
