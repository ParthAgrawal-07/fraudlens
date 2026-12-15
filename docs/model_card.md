# Model card: fraudlens-lgbm

A skeleton, filled in as the project goes. Numbers marked *to fill* come from the
real-data run (`make data splits features train-lgbm shap-report`); none of the numbers
below come from the 2,000-row fixture.

## Model details

- **Name and registry entry:** `fraudlens-lgbm` in the MLflow model registry, one version
  per `make train-lgbm` run. Each version carries the booster, `feature_schema.json`
  (input columns and category levels) and a `data_version` tag.
- **Type:** LightGBM gradient-boosted trees for binary classification; output is a fraud
  score in [0, 1]. Not calibrated: up-weighting of the fraud class is a tuned choice.
- **Training:** Optuna TPE search (50 trials, seed 42) on 4 rolling time folds of the
  training split, optimising mean PR-AUC with early stopping; refit on the whole training
  split. See [ADR-0006](adr/0006-gradient-boosting-and-tuning.md).
- **Inputs:** amount and row-local time features, card, address, e-mail and device fields,
  the `c`/`d` count and time-delta families, `m` match flags, and 12 point-in-time card
  history features ([ADR-0005](adr/0005-point-in-time-features.md)). The 339 anonymous
  `v` columns and the `id_*` identity columns are not used.
- **Explanations:** `core/explain.explain` gives the top three reasons per transaction in
  plain words from TreeSHAP contributions; global report in [shap.md](shap.md).
- **Owner:** Parth Agrawal. **Version of this card:** Sprint 2.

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
- **Data version:** `7c985bfa01bf` for the dataset profiled in `eda.md`; each model
  version records the version it was trained on.
- **Split:** by time, 70 / 15 / 15 with 7-day gaps ([ADR-0003](adr/0003-time-based-splits.md)).
  The model trains on train, is tuned on folds of train, and is judged once on validation.
  Test is untouched until Sprint 4.
- **Labels:** `isFraud` as provided; chargeback-based, so delayed and noisy. Features use
  labels only after a 7-day delay.

## Metrics on validation

Headline metrics are PR-AUC and recall at 1% false-positive rate, never accuracy
([ADR-0004](adr/0004-metrics-and-cost-matrix.md)). Rows come from
`reports/model_comparison.md`.

| Model | PR-AUC | ROC-AUC | Recall at 1% FPR | Net saving |
|---|---|---|---|---|
| Dummy (random scores) | 0.0389 (test, Sprint 1) | | | |
| Logistic regression | *to fill* | *to fill* | *to fill* | *to fill* |
| LightGBM, tuned | *to fill* | *to fill* | *to fill* | *to fill* |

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
