# Model card: FraudLens

Filled in as the project went; Sprint 6 adds the final system below. The metrics come
from the full-data runs on IEEE-CIS (data versions `be5409a833af` for the base models,
`7c985bfa01bf` for the ensemble and student); numbers still marked *to fill* have not
been run on the real data yet. None of the numbers below come from the 2,000-row fixture.

## Final system (v1.0.0)

What the API serves is **`fraudlens-student`**: a GRU over the customer's last 16
transactions plus an MLP on the current one (27,905 parameters, ONNX), distilled from the
**`fraudlens-ensemble`** teacher, a logistic regression over the calibrated scores of the
tuned LightGBM and a GRU (seeds 42 to 44). The student has its own Platt calibration and
review and block thresholds, fitted on the later half of validation, with blocking capped
at 3% of legitimate payments and review at 2% of all payments
([ADR-0015](adr/0015-cap-on-blocked-legitimate-transactions.md),
[ADR-0019](adr/0019-serving-policy-and-rollout.md)). v2 serves the same model as an
offline-optimized graph and, when it passes its gate, an INT8 copy
([ADR-0020](adr/0020-onnx-optimization-and-int8.md)).

| Model | Rows | PR-AUC | ROC-AUC | Recall at 1% FPR | Precision there | Brier |
|---|---|---:|---:|---:|---:|---:|
| Ensemble (teacher) | test, scored once: 57,175, 2,146 frauds | 0.5558 | 0.9183 | 46.4% | 64.4% | 0.0233 |
| Ensemble (teacher) | later half of validation: 28,335, 898 frauds | 0.6185 | | 52.9% | | 0.0177 |
| Student, ONNX | later half of validation | 0.5129 | 0.8661 | 44.9% | 59.5% | 0.0204 |
| Student, INT8 | later half of validation | *to fill (`make optimize-onnx`, `reports/quantization.md`)* | | | | |

Sources: [reports/final_test.md](../reports/final_test.md),
[reports/distillation.md](../reports/distillation.md),
[reports/model_comparison.md](../reports/model_comparison.md). The student answers in
0.60 ms at the median on one CPU against 37.4 ms for the teacher (62 times faster) and
gives up 0.106 PR-AUC for it.

**Slices on validation** (PR-AUC; from [model_comparison.md](model_comparison.md), base
models, before any threshold):

| Slice | Rows | Frauds | LightGBM | GRU |
|---|---:|---:|---:|---:|
| No earlier transactions | 16,997 | 511 | 0.527 | 0.494 |
| 1 to 5 earlier | 22,271 | 773 | 0.534 | 0.447 |
| 6 to 20 earlier | 14,017 | 427 | 0.685 | 0.591 |
| 21 or more earlier | 3,384 | 159 | 0.899 | 0.683 |
| Amount under $50 | 18,319 | 682 | 0.686 | 0.618 |
| $50 to $200 | 28,716 | 799 | 0.524 | 0.455 |
| $200 to $1,000 | 8,819 | 369 | 0.553 | 0.472 |
| $1,000 and over | 815 | 20 | 0.244 | 0.167 |

The models are strongest for customers with long histories and weakest on large
amounts, which matter most for loss and have the fewest frauds (20). Slices of the
student and the ensemble by product, device and card type are *to fill*.

**Test-split history.** The first test evaluation gave the ensemble PR-AUC 0.320, while
LightGBM alone scored 0.535 and the GRU 0.514 on the same rows. The meta-model also read
the raw `user_txn_count_24h`, which it never clipped. In the second test week a burst
of payments under one customer key pushed that count far beyond anything seen in
validation, so legitimate payments rose to the top of the ranking: PR-AUC 0.213 and
recall 0% at 1% FPR that week, while LightGBM held 0.564
([reports/diagnosis_test_drop.md](../reports/diagnosis_test_drop.md)).
With the meta-model reading only the two model scores
([ADR-0014](adr/0014-meta-model-without-raw-signals.md)), the test PR-AUC is 0.556. That
second test read is a recorded reuse of the test split (`--allow-test-reuse`), so 0.556
is less untouched than a first read would be.

## Earlier card: the LightGBM base model

### Model details

- **Name and registry entry:** `fraudlens-lgbm` in the MLflow model registry, one version
  per `make train-lgbm` run. Each version carries the booster, `feature_schema.json`
  (input columns and category levels) and a `data_version` tag.
- **Type:** LightGBM gradient-boosted trees for binary classification; output is a fraud
  score in [0, 1]. Not calibrated: up-weighting of the fraud class is a tuned choice. On
  validation the scores track the fraud rate from 0.5 up but run low below it (rows
  scored 0.1 to 0.2 are fraud 22.7% of the time).
- **Training:** Optuna TPE search (50 trials, seed 42) on 4 rolling time folds of the
  training split, optimising mean PR-AUC with early stopping; refit on the whole training
  split. See [ADR-0006](adr/0006-gradient-boosting-and-tuning.md). The 2026-12-16 run
  chose 201 leaves, learning rate 0.036 and square-root class weights, with a mean fold
  PR-AUC of 0.595 and 1,467 rounds; all 50 trials are in
  [reports/runs/2026-12-16-ieee-cis](../reports/runs/2026-12-16-ieee-cis/).
- **Inputs:** amount and row-local time features, card, address, e-mail and device fields,
  the `c`/`d` count and time-delta families, `m` match flags, and 12 point-in-time card
  history features ([ADR-0005](adr/0005-point-in-time-features.md)). The 339 anonymous
  `v` columns and the `id_*` identity columns are not used.
- **Explanations:** `core/explain.explain` gives the top three reasons per transaction in
  plain words from TreeSHAP contributions; global report in [shap.md](shap.md).
- **Owner:** Parth Agrawal. **Version of this card:** Sprint 3.

## Intended use

- Rank card-not-present e-commerce transactions by fraud risk so that a reviewer or a rule
  can hold the riskiest for checks (step-up authentication, manual review).
- Offline evaluation and comparison with the Sprint 3 sequence models on the same split.

## Out-of-scope uses

- Declining transactions or closing accounts automatically without human review.
- Any decision about a person's credit, employment, insurance or housing.
- Other payment types (card-present, bank transfers, PaySim's mobile money) or other
  merchants without retraining and re-evaluation; the inputs are specific to IEEE-CIS.
- Use as a calibrated probability (for example expected-loss accounting) without a
  calibration step.

## Training data and version

- **Dataset:** IEEE-CIS Fraud Detection (Vesta), `train_transaction` joined with
  `train_identity`; 590,540 transactions, 3.50% fraud, about 6 months
  ([eda.md](eda.md), [ADR-0002](adr/0002-dataset-and-user-key.md)).
- **Data version:** `7c985bfa01bf` for the dataset profiled in `eda.md`; the registered
  model from the 2026-12-16 run was trained on `be5409a833af` (438,125 training and
  56,669 validation transactions). Each model version records the version it was trained
  on.
- **Split:** by time, 70 / 15 / 15 with 7-day gaps ([ADR-0003](adr/0003-time-based-splits.md)).
  The model trains on train, is tuned on folds of train, and is judged once on validation.
  Test is untouched until Sprint 4.
- **Labels:** `isFraud` as provided; chargeback-based, so delayed and noisy. Features use
  labels only after a 7-day delay.

## Metrics on validation

Headline metrics are PR-AUC and recall at 1% false-positive rate, never accuracy
([ADR-0004](adr/0004-metrics-and-cost-matrix.md)). Rows come from
`reports/model_comparison.md` and, for the sequence models, from
[model_comparison.md](model_comparison.md) (mean over three seeds). The validation split
has 56,669 transactions and 1,870 frauds.

| Model | PR-AUC | ROC-AUC | Recall at 1% FPR | Net saving |
|---|---|---|---|---|
| Dummy (random scores) | 0.0389 (test, Sprint 1) | | | |
| Logistic regression | *to fill* | *to fill* | *to fill* | *to fill* |
| LightGBM, tuned | 0.5889 | 0.9266 | 50.2% | 117,563 (41.6% of fraud amount) |
| GRU (3 seeds) | 0.5156 ± 0.0093 | 0.8764 | 44.5% | 95,198 to 103,454 |
| Temporal Transformer (3 seeds) | 0.4618 ± 0.0236 | 0.8775 | 39.2% | 81,965 to 91,985 |

Precision at that threshold is 63.2% for LightGBM, so about one flagged transaction in
three is legitimate. The model is weakest on amounts of $1,000 and over (PR-AUC 0.24, on
20 frauds) and strongest for users with 21 or more earlier transactions (0.90).

## Behavioural tests

`tests/model/test_behaviour.py` checks that the transaction id and columns the model
does not read never move the score, and that an amount ten times the card's usual spend or
20 transactions in the last hour raise it. In CI these run on a model trained on a
behaviour fixture; the slow versions run on the registered model with the real data and
require the directional checks to hold for at least 70% of 30 sampled cards.

- Registered model, real data: *to fill* (`make test-slow`).

## Slices to evaluate

To report on validation before any threshold is chosen (Sprint 4):

| Slice | Why |
|---|---|
| Amount bands (under 50, 50 to 200, 200 to 1,000, over 1,000) | Recall on large amounts matters most for loss; small amounts dominate volume |
| New vs returning cards (first transaction of the `user_key` or not) | Cold-start cards have no history features |
| Product code (`W`, `C`, `R`, `H`, `S`) | Fraud rates and feature coverage differ widely by product |
| Device type (desktop, mobile, unknown) | Identity data is missing for most transactions |
| Card network and card type | Proxy for issuer mix; checks the model is not just learning network |

## Limitations

- `user_key` approximates a customer from card and address fields (ADR-0002), so history
  features are only as good as that key; shared or reissued cards blur them.
- The time range is six months, so seasonality and longer drift are not seen. Fraud
  patterns change; the model needs monitoring and retraining (Sprint 5).
- Scores are not calibrated probabilities.
- The labels are chargebacks, so fraud that was never disputed is labelled legitimate.
- Global explanations in `shap.md` describe the model, not causes in the world.

## Ethical considerations

- Wrongly flagged transactions cost real customers time and can block purchases; the
  model is for prioritising review, with a person deciding.
- The dataset has no protected attributes, but features such as e-mail domain, device,
  address region and amount can act as proxies for income, age or location. The slice
  report above should include any proxy groups that can be defined, and large gaps in
  false-positive rate between slices must be reviewed before deployment.
- The data is a public, anonymised competition dataset; no personal data is added.
