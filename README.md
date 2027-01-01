# FraudLens

[![CI](https://github.com/ParthAgrawal-07/fraudlens/actions/workflows/ci.yml/badge.svg)](https://github.com/ParthAgrawal-07/fraudlens/actions/workflows/ci.yml)
[![Nightly](https://github.com/ParthAgrawal-07/fraudlens/actions/workflows/nightly.yml/badge.svg)](https://github.com/ParthAgrawal-07/fraudlens/actions/workflows/nightly.yml)

Real-time payment rails such as UPI settle in seconds, so a fraud check has to answer
inside the payment: tens of milliseconds, from features that are current up to the
customer's previous transaction, with a reason a reviewer can act on. FraudLens is that
check, end to end: point-in-time features shared by training and serving, a model ladder
from logistic regression to a Temporal Transformer written from scratch, a stacked
ensemble distilled into an ONNX model that scores a payment in about a millisecond, a
FastAPI scoring service on Redis with API keys, rate limits and an audit trail, an
analyst dashboard for searching payments and resolving cases, and a drift-to-retrain loop
with shadow mode and A/B tests. It trains on the
[IEEE-CIS](https://www.kaggle.com/competitions/ieee-fraud-detection) card-not-present
e-commerce data, the largest public labelled payment-fraud dataset.

**Live demo:** <!-- DEMO_URL --> [fraudlens-api-qbh2.onrender.com](https://fraudlens-api-qbh2.onrender.com) (Render free plan, running the latest `main` that passed CI; the first request after 15 idle minutes is slow while it wakes).
Anyone can open the page, but scoring needs an API key with the `scorer` role: ask the
repository owner for one, then paste it into the form or send it with the request. This
scores a payment of the demo customer who usually spends small amounts:

```bash
export FRAUDLENS_API_KEY=...   # your key; never commit it
curl -s https://fraudlens-api-qbh2.onrender.com/v1/score -H 'content-type: application/json' \
  -H "authorization: Bearer $FRAUDLENS_API_KEY" \
  -d '{"transaction_id": 9000001, "amount": 2400, "user_key": "demo-regular", "product_cd": "W"}'
# {"fraud_probability": ..., "decision": "approve|review|block", "reasons": [...], "model_version": ...}
```

Use a new `transaction_id` for every payment: a repeated one gets 409. Without a valid key
the answer is 401. More in [Live demo on Render](#live-demo-on-render).

**Upgrading to bundle format 2** requires rebuilding the training artifacts and warming
a fresh Redis namespace. See the [migration and rollback steps](docs/adr/0019-serving-policy-and-rollout.md).

## Architecture

Training and serving import the same feature definitions (`core/features`): Polars
computes them over history for training, Redis keeps them current for serving, and a
replay test proves both give the same values ([ADR-0012](docs/adr/0012-redis-online-features.md)).

```mermaid
flowchart LR
    subgraph training["Training path (offline, make targets)"]
        raw[IEEE-CIS CSV] --> silver[(silver Parquet)]
        silver --> splits[time-based splits<br/>7-day gaps]
        splits --> offline[Polars engine]
        splits --> seq[user histories]
        offline --> lgbm[LightGBM]
        seq --> gru[GRU / Transformer]
        lgbm --> ens[stacked ensemble<br/>calibrated]
        gru --> ens
        ens --> student[distilled student<br/>ONNX]
        student --> bundle[(serving bundle<br/>+ INT8 copy)]
    end
    subgraph shared["core/features: one module"]
        specs[FeatureSpec list<br/>windows, z-score, rates, new-device]
    end
    subgraph serving["Serving path (FastAPI)"]
        req[POST /v1/score] --> guard[API key, role<br/>and rate limit]
        guard --> online[Redis engine<br/>one round trip]
        online --> enc[encode history]
        enc --> onnx[ONNX Runtime]
        onnx --> policy[calibration +<br/>review/block bands]
        policy --> reasons[surrogate reasons]
        reasons --> resp[decision]
        resp --> log[(score log)]
        log --> drift[drift job] --> retrain[retrain, shadow, A/B]
        log --> dash[analyst dashboard<br/>search, trends, cases]
    end
    specs --> offline
    specs --> online
    bundle --> onnx
    retrain --> bundle
```

## Results

All on IEEE-CIS, split by time 70 / 15 / 15 with 7-day gaps. Validation has 56,669
transactions (1,870 frauds). Headline metrics are PR-AUC and recall at a 1% false-positive
rate, never accuracy ([ADR-0004](docs/adr/0004-metrics-and-cost-matrix.md)).

The ensemble has been scored on the test split **twice**. The first one reached only PR-AUC
0.320, because its meta-model read a raw count that ran far outside the validation range
([diagnosis](reports/diagnosis_test_drop.md)). The corrected ensemble
([ADR-0014](docs/adr/0014-meta-model-without-raw-signals.md)) scored 0.556 on a recorded
second read, so that figure is less untouched than a first read would be.

| Model | Rows | PR-AUC | Recall at 1% FPR | CPU p50 per transaction |
|---|---|---:|---:|---:|
| Random scores (the floor) | test | 0.039 | 1.1% | |
| Logistic regression | validation | *not run on the full data yet (`make train-lr`)* | | |
| LightGBM, tuned with Optuna | validation | 0.589 | 50.2% | 27.7 ms |
| GRU, 3 seeds | validation | 0.516 ± 0.009 | 44.5% | 1.4 ms |
| Temporal Transformer, 3 seeds | validation | 0.462 ± 0.024 | 39.2% | 2.1 ms |
| Ensemble (LightGBM + GRU, calibrated) | later half of validation | 0.619 | 52.9% | 37.4 ms |
| **Ensemble** | **test, second read** | **0.556** | **46.4%** | |
| Distilled student (version 2), ONNX | later half of validation | 0.513 | 44.9% | 0.60 ms |
| Distilled student (version 3), ONNX | later half of validation | 0.532 | 46.8% | 1.02 ms |
| **Distilled student (version 3), INT8: what the API serves** | later half of validation | **0.532** | **46.8%** | 1.25 ms |

Sources: [docs/model_comparison.md](docs/model_comparison.md) (seeds, slices by history
length and amount), [reports/final_test.md](reports/final_test.md),
[reports/distillation.md](reports/distillation.md),
[reports/model_comparison.md](reports/model_comparison.md). The rows for student
version 3 come from `optimized/manifest.json` in the bundle attached to
[release v1.0.0](https://github.com/ParthAgrawal-07/fraudlens/releases/tag/v1.0.0); the
committed reports still describe version 2. The two versions were timed in separate runs,
so compare latencies only within a run.

LightGBM leads every slice; the GRU beat the Transformer, so the ensemble stacks LightGBM
with the GRU. The served student gives up 0.09 PR-AUC and 6 points of recall against its
teacher. In the run that timed both, student version 2 answered 62 times faster than
the ensemble. The [model card](docs/model_card.md) has the slices and limits.

### Measured and not yet measured

Every figure in the table above was measured on IEEE-CIS. These have not been run on the
real data, or have no committed result, so this README quotes no figure for them:

| What | How to run it | Real-data result |
|---|---|---|
| Logistic regression baseline | `make train-lr` | *not run yet* |
| Student variants that aim to close the recall gap | `make student-sweep` | *not run yet* |
| The served model on fresh, unseen rows | `make eval-fresh` | *not run yet* |
| v1 vs v2 request latency and throughput | `make bench-compare` | *not run yet; the committed table uses the synthetic fixture* |
| Drift, retraining and the A/B verdict | [the drift demo](docs/drift_demo.md) | *not run yet; the fixture run checks the wiring only* |
| Behavioural tests on the registered model | `make test-slow` | *no committed result* |
| Latency of the hosted demo | `make probe` | *no committed result* |

### v1 vs v2

v2 serves the offline-optimized ONNX graph and, when it keeps PR-AUC within one point, a
dynamic INT8 copy ([ADR-0020](docs/adr/0020-onnx-optimization-and-int8.md)).
`make bench-compare` produces the table (p50/p99, highest rate within 50 ms p99, model
size, PR-AUC, recall at 1% FPR) in [docs/perf/bench-compare.md](docs/perf/bench-compare.md).
The committed table is still from the synthetic fixture. The INT8 gate itself has run on
IEEE-CIS, for the released bundle:

- INT8 passed: PR-AUC went from 0.5322 to 0.5317 with recall at 1% FPR unchanged, and 188 of
  28,335 decisions changed. The file is 5 times smaller (583 KB to 116 KB), but one row is
  slightly slower (1.02 to 1.25 ms at the median).

On the fixture:

- One row takes about 0.15 ms in ONNX Runtime within a 4 ms request; under load the
  [py-spy profile](docs/perf/v1-hotspots.md) splits busy samples between the model call
  (18%) and the Redis client (24%), the rest spread over Python. v2 does not move request latency;
  micro-batching concurrent model calls measured no gain and stays off
  ([ADR-0021](docs/adr/0021-micro-batching.md)). The throughput lever is more API
  workers, not a faster model.
- `make features` runs 24% faster with 31% less peak memory and byte-identical output on a
  300,000-row synthetic table
  ([docs/perf/features-speed.md](docs/perf/features-speed.md)).

### Drift demo

`make replay` injects a velocity attack (a few cards, many small purchases from new
devices), `make drift` flags it with KS and PSI tests, `make retrain` trains a candidate on
the recent labels, and the API runs it in shadow and then in an A/B split by card before
`make promote` ([docs/drift_demo.md](docs/drift_demo.md)). On the fixture the loop runs end to
end and the A/B verdict is correctly *inconclusive* (about 150 frauds per arm is too few);
the real-data numbers are still to be filled.

## Design decisions

| # | Decision |
|---|---|
| [0001](docs/adr/0001-architecture.md) | Hexagonal architecture with one feature module shared by training and serving |
| [0002](docs/adr/0002-dataset-and-user-key.md) | IEEE-CIS as the dataset and a derived user key |
| [0003](docs/adr/0003-time-based-splits.md) | Time-based splits with a 7-day gap, expanding-window CV |
| [0004](docs/adr/0004-metrics-and-cost-matrix.md) | PR-AUC and recall at 1% FPR as headline metrics, with a cost matrix |
| [0005](docs/adr/0005-point-in-time-features.md) | Point-in-time features with a label delay, not a feature store |
| [0006](docs/adr/0006-gradient-boosting-and-tuning.md) | LightGBM tuned with Optuna on rolling time folds |
| [0007](docs/adr/0007-sequence-dataset.md) | Sequence dataset: history length, window and padding |
| [0008](docs/adr/0008-temporal-transformer.md) | Temporal Transformer architecture, from `torch.nn` primitives |
| [0009](docs/adr/0009-imbalance-loss-and-training-loop.md) | Focal loss and the sequence training loop |
| [0010](docs/adr/0010-stacked-ensemble-and-thresholds.md) | Stacked ensemble, calibration and decision thresholds |
| [0011](docs/adr/0011-distilled-onnx-student.md) | Distil the ensemble into one small ONNX student |
| [0012](docs/adr/0012-redis-online-features.md) | Online features in Redis, proved equal to offline by replay |
| [0013](docs/adr/0013-scoring-api.md) | Scoring API design and reasons from a linear surrogate |
| [0014](docs/adr/0014-meta-model-without-raw-signals.md) | Meta-model on the two base scores only |
| [0015](docs/adr/0015-cap-on-blocked-legitimate-transactions.md) | Cap blocking at 3% of legitimate transactions |
| [0016](docs/adr/0016-drift-detection.md) | Drift detection with KS and PSI, plus recall on delayed labels |
| [0017](docs/adr/0017-shadow-ab-rollout.md) | Shadow mode, then an A/B test, then promotion |
| [0018](docs/adr/0018-hosting-on-render.md) | Host the demo on Render's free plan from a released image |
| [0019](docs/adr/0019-serving-policy-and-rollout.md) | Bind the decision policy to the model that serves it |
| [0020](docs/adr/0020-onnx-optimization-and-int8.md) | Offline ONNX optimization and an INT8 copy behind a quality gate |
| [0021](docs/adr/0021-micro-batching.md) | Micro-batching built and tested, off in v2 |
| [0022](docs/adr/0022-label-confirmation.md) | Respect late confirmations when scoring historical payments |
| [0023](docs/adr/0023-api-keys-roles-and-rate-limits.md) | API keys with roles, and per-client rate limits |
| [0024](docs/adr/0024-redis-resilience-audit-and-retention.md) | Redis failover, circuit breaking, an audit trail and retention |
| [0025](docs/adr/0025-fresh-data-evaluation-and-student-recall.md) | Fresh-data evaluation and the student's recall gap |
| [0026](docs/adr/0026-analyst-cases-and-feedback.md) | Analyst investigation: search, trends, cases and feedback |
| [0027](docs/adr/0027-direct-explanations-and-browser-tests.md) | Direct explanations by occlusion, and browser regression tests |
| [0028](docs/adr/0028-deploy-on-merge-to-main.md) | Deploy every passing push to main |
| [0029](docs/adr/0029-idempotency-keys.md) | Idempotency keys that return the first answer |
| [0030](docs/adr/0030-opentelemetry-tracing.md) | OpenTelemetry traces, one span per request |
| [0031](docs/adr/0031-redis-backups.md) | Daily Redis snapshots, restored in CI |
| [0032](docs/adr/0032-several-instances-behind-a-load-balancer.md) | Several API instances behind a load balancer |
| [0033](docs/adr/0033-page-files-and-cdn.md) | Page files with content hashes, and a free CDN |
| [0034](docs/adr/0034-second-factor-for-people.md) | A second factor for the keys people use |
| [0035](docs/adr/0035-signed-chargeback-webhooks.md) | Signed chargeback webhooks |
| [0036](docs/adr/0036-error-tracking.md) | Error tracking inside FraudLens |
| [0037](docs/adr/0037-feature-flags.md) | Feature flags an admin can turn while the API runs |
| [0038](docs/adr/0038-dependency-updates.md) | Dependency updates every month, known vulnerabilities every week |
| [0039](docs/adr/0039-content-security-policy.md) | A security policy for every page, and HTTPS only |
| [0040](docs/adr/0040-request-cap.md) | A cap on requests worked on at a time |
| [0041](docs/adr/0041-dead-letters.md) | Log records are tried again, and set aside when refused |
| [0042](docs/adr/0042-sign-in-and-admin-gate.md) | One sign-in answer, a list of devices, an admin gate |
| [0043](docs/adr/0043-sealed-audit-trail-and-encrypted-notes.md) | A sealed audit trail and encrypted case notes |
| [0044](docs/adr/0044-payments-first.md) | Payments first, one refresh at a time, limits per key |

## Testing strategy

- **Unit and property tests** on CPU in seconds, on synthetic fixtures only; no test
  reaches the internet (`tests/conftest.py` fails any public connection).
- **Leakage guards**: point-in-time checks on every feature, time-ordered splits, and a
  guard file that refuses a second test evaluation unless it is asked for and recorded.
- **Training-serving skew**: the same transactions replayed through Redis must give the
  offline features exactly (counts, flags) or within 1e-6.
- **Model behaviour**: invariance (columns the model does not read never move the score)
  and directional tests (ten times the usual amount raises it); ONNX vs PyTorch parity to
  1e-4; the optimized graph vs the export to 1e-5.
- **API and serving**: contract tests, batching correctness, stale-bundle and
  stale-optimization refusals, the image serving v2 in CI.
- **Security and resilience**: keys, roles, rate limits and lockouts; Redis outages, the
  circuit breaker, a wiped store and the audit trail.
- **Browser**: Playwright drives the demo page and the analyst dashboard in Chromium at
  phone and desktop widths (`make test-browser`, its own CI job).
- **Load**: Locust steps nightly against the container, failing on errors, p99 over
  50 ms or throughput under 90% of target. The full matrix is under
  [Which checks run when](#which-checks-run-when).

## Limitations

- **Dataset.** IEEE-CIS is US card-not-present e-commerce from 2017-18, six months long,
  with chargeback labels (undisputed fraud counts as legitimate). The UPI framing is the
  motivation, not the data.
- **Synthetic drift.** The velocity attack is injected, not observed; it tests the loop,
  not how real fraud drifts.
- **User key.** There is no customer id; `user_key` approximates one from card and
  address fields ([ADR-0002](docs/adr/0002-dataset-and-user-key.md)), so shared or
  reissued cards blur history features.
- **Latency.** The committed load test on a shared machine missed the 50 ms p99 target
  even at 25 requests/s ([docs/perf/v1-load.md](docs/perf/v1-load.md)); on 4 CPUs with
  the fixture model one worker held it to about 200 requests/s. The bottleneck is the
  Python request path, not the model. Rerun on the deployment hardware before quoting
  latency.
- **Costs** in the decision policy (USD 5 per wrongly blocked payment, USD 1 per review)
  are assumptions to replace with real operations data.

## What I would add next

- A graph neural network over cards, devices and addresses to find mule rings that no
  single card's history shows.
- Self-supervised pretraining of the sequence encoder on unlabelled transactions, since
  labels arrive late and only for disputed payments.
- At scale: Feast for the feature registry and Kafka for the event stream in place of
  direct Redis writes, with the same feature definitions.

## Quick start

Requires [uv](https://docs.astral.sh/uv/) and GNU make. uv installs Python 3.12 if needed.

```bash
make install      # virtualenv from uv.lock + pre-commit hooks
make check        # ruff, mypy --strict, import rules, pytest
make data-fixture   # run the data pipeline on 2,000 synthetic rows (no download)
make mlflow-ui    # browse local experiment runs
make help         # every target
```

## Data

FraudLens uses the [IEEE-CIS Fraud Detection](https://www.kaggle.com/competitions/ieee-fraud-detection)
competition data. To download it you need, once:

1. A Kaggle account, and the competition's rules accepted on its Rules tab.
2. An API token: Kaggle > Settings > API > Create New Token, saved as `~/.kaggle/kaggle.json`
   (`chmod 600 ~/.kaggle/kaggle.json`). Never commit it or paste it anywhere.

Then `make data` downloads, validates and writes `data/bronze`, `data/silver` and
`data/VERSION`; `make splits` writes the time-based `data/gold` splits; `make eda` writes
[docs/eda.md](docs/eda.md) and its charts; `make eval-dummy` puts a random-score baseline
into [reports/model_comparison.md](reports/model_comparison.md). See [the data pipeline](docs/architecture/data-pipeline.md).

## Models

Every model trains on the train split and is judged once on validation through the same
harness; each run is logged to MLflow and appends a `(val)` row to
[reports/model_comparison.md](reports/model_comparison.md). Of these models only the
ensemble is scored on the test split, and `make ensemble` refuses to do it again unless
told to.

- `make features`: point-in-time features (card history over 1 h / 24 h / 7 d, amount
  z-score, time since last, smoothed device and product fraud rates, new device and
  address) written next to each split. See [features](docs/architecture/features.md).
- `make sequences`: each transaction with the same user's previous `MAX_LEN` (default 32)
  strictly earlier transactions, as memory-mapped arrays under `gold/sequences/` with a
  PyTorch `Dataset`. See [ADR-0007](docs/adr/0007-sequence-dataset.md).
- `src/fraudlens/models/transformer.py`: a Temporal Transformer written from `torch.nn`
  primitives (feature embeddings, learned time-gap encoding, masked multi-head attention,
  pre-norm blocks, `[CLS]` pooling). See [ADR-0008](docs/adr/0008-temporal-transformer.md).
- `make train-transformer` and `make train-gru`: train the Temporal Transformer and a GRU
  baseline on the sequences, one run per seed in `SEEDS` (default `42 43 44`), with focal
  loss, AdamW, warm-up plus cosine, gradient clipping and early stopping on validation
  PR-AUC. Checkpoints go to `checkpoints/` and to MLflow. `DEVICE=cuda` uses a GPU; see
  [the GPU notebook](notebooks/train_on_gpu.ipynb) to run on Kaggle or Colab, and
  [ADR-0009](docs/adr/0009-imbalance-loss-and-training-loop.md) for the loss.
- `make compare`: the registered LightGBM against every GRU and Transformer checkpoint on
  the validation split, with mean and spread over seeds, PR-AUC by history length and
  amount band, and CPU latency per transaction. Tables go to
  [docs/model_comparison.md](docs/model_comparison.md) (the findings there are written by
  hand) and to MLflow.
- `make ensemble`: stacks LightGBM and a sequence model (`SEQUENCE_MODEL`, default
  `gru`, which beat the Transformer on IEEE-CIS) with a logistic regression fitted on the earlier half of validation,
  calibrates it (Platt or isotonic, whichever has the lower cross-validated Brier score)
  and sets the block and review thresholds on the later half, then scores the test split
  once into [reports/final_test.md](reports/final_test.md). Registered in MLflow as
  `fraudlens-ensemble`; a second test evaluation needs `ENSEMBLE_FLAGS=--allow-test-reuse`.
  The logistic regression reads only the two model scores; raw signals are opt-in with
  `ENSEMBLE_FLAGS="--signals NAME ..."`. The block threshold is the one with the largest
  expected savings that blocks at most 3% of legitimate transactions
  (`FRAUDLENS_MAX_BLOCK_FPR`). See
  [ADR-0010](docs/adr/0010-stacked-ensemble-and-thresholds.md),
  [ADR-0014](docs/adr/0014-meta-model-without-raw-signals.md) and
  [ADR-0015](docs/adr/0015-cap-on-blocked-legitimate-transactions.md).
- `make ensemble-check`: after `make ensemble`, rolls forward through validation
  (`CHECK_FOLDS` blocks, default 3) and compares LightGBM, the sequence model and the
  meta-model with and without the raw signals, without reading the test split. Writes
  `reports/ensemble_check.md`.
- `make student`: distils the ensemble into one small model (a GRU over the last 16
  transactions plus an MLP on the current one), trained on the labels and the ensemble's
  calibrated scores, exported to ONNX and checked against PyTorch to 1e-4. Compares teacher
  and student PR-AUC and CPU latency in [reports/distillation.md](reports/distillation.md)
  and registers `fraudlens-student`. The exported model gets its own calibration and
  decision thresholds on later validation rows. Review capacity defaults to 2%.
  See
  [ADR-0011](docs/adr/0011-distilled-onnx-student.md).
- `make train-lr`: logistic regression baseline (imputation, scaling, one-hot, balanced
  class weights).
- `make train-lgbm`: LightGBM tuned with Optuna (`N_TRIALS`, default 50) on rolling time
  folds of the train split, optimising PR-AUC with early stopping; refitted on train,
  evaluated on validation and registered in MLflow as `fraudlens-lgbm`. See
  [ADR-0006](docs/adr/0006-gradient-boosting-and-tuning.md).
- `make shap-report`: global SHAP summary, top-5 dependence plots, permutation importance
  and a feature-selection check for the registered model, written to
  [docs/shap.md](docs/shap.md). Per transaction, `core/explain.py` returns the top three
  reasons in plain words.
- Behavioural tests in `tests/model/` (invariance and directional) run in CI on a fixture
  model and with `make test-slow` on the registered model. See the
  [model card](docs/model_card.md).

## Online features

Serving computes the same 12 features from Redis instead of Polars:
`adapters/redis_features.py` implements the `OnlineFeatureEngine` protocol over the same
`FeatureSpec` list, with sorted sets per card for the 1 h, 24 h and 7 d windows, running
sums per card for the z-score and time since last, first-seen hashes for the new-device and
new-address flags, label counts that only grow once a label is old enough
(`event time + 7 days`), and a buffer of each card's last 16 transactions for the student.
Reading features never changes state; recording the transaction and its label are separate
calls made after scoring.

- `make skew`: replays the first `SKEW_ROWS` (default 5,000) silver transactions through
  the Redis at `FRAUDLENS_REDIS_URL` (default `redis://localhost:6379/0`; start one with
  `docker run --rm -p 6379:6379 redis:7-alpine`) and checks every feature against the
  offline engine: counts and flags exactly, the rest within 1e-6. Writes
  `reports/skew.md` and fails on any mismatch. It uses its own key prefix
  and deletes its keys afterwards.
- `tests/integration/test_skew.py` runs the same check on the fixture and on random tables
  with many same-instant transactions (fakeredis), and on 5,000 rows against a real Redis
  in a Testcontainers container (skipped when Docker is not running). See
  [ADR-0012](docs/adr/0012-redis-online-features.md).

## Scoring API

`POST /v1/score` takes one transaction as a flat JSON object (the silver columns:
`transaction_id`, `amount`, the entity keys and any feature columns; `event_time` is
optional and defaults to now) and returns the fraud probability, the decision (approve,
review or block), the top three reasons, the model version and a request ID.
`POST /v1/labels` records a confirmed label. Its first confirmation becomes visible to
payments strictly after both `labelled_at` and the original event time plus the model's
label delay ([ADR 0022](docs/adr/0022-label-confirmation.md)). Send timestamps in UTC.

`/health`, `/ready` and `/metrics` (Prometheus) are for operations. Errors use RFC 9457
problem details. A 503 distinguishes model congestion (`model-busy`), unusable output
(`invalid-prediction`) and feature store failure (`feature-store-unavailable`). Respect
`Retry-After` and reuse the original transaction ID when retrying. A 409 for a duplicate
means the transaction was already recorded. To get the decision back after a timeout, send
an `Idempotency-Key` header (any unique value per operation) with `POST /v1/score`,
`/v1/labels` or `/v1/cases`: a retry with the same key and body returns the first answer
with `Idempotency-Replayed: true` ([ADR 0029](docs/adr/0029-idempotency-keys.md)).
A request that has not answered after 15 seconds gets 504 `request-timeout`; its work may
still finish, so retry it with the same key.
One instance works on at most 100 requests at a time (`FRAUDLENS_MAX_CONCURRENT_REQUESTS`,
[ADR 0040](docs/adr/0040-request-cap.md)); the next one gets 503 `overloaded` at once. Nothing was
done for it, so send it again after `Retry-After`.
The two pages follow these rules themselves: they ask again up to three times, waiting longer each
time, and only for reads and changes that carry an `Idempotency-Key`.

```bash
make bundle                      # student, encoders and reason surrogate -> bundle/
make serve                       # one worker on :8000 (WORKERS=2 for two); needs Redis
curl -s localhost:8000/v1/score -H 'content-type: application/json' \
  -d '{"transaction_id": 1, "amount": 49.5, "user_key": "u1", "product_cd": "W"}'
docker compose up --build        # the API image (no training dependencies) with Redis
make scale                       # the same with three instances behind HAProxy (REPLICAS=5)
make scale-check                 # proves they share limits and duplicates, and survive losing one
make load-test                   # Locust at increasing rates -> docs/perf/v1-load.md
```

`make load-test` and `make replay` send no API key and go far past the default rate limit,
so run them against a local API with authentication off and
`FRAUDLENS_RATE_LIMIT_PER_MINUTE=0`. Docker Compose already sets both; `make serve` leaves
the limit on.

Open `/` to submit synthetic payments, inspect risk and compare the last five successful
requests in the tab. Reset clears the form and assessment. Reloading also clears the
local list. Both actions leave shared Redis history intact. The generated curl example
shows the entity keys and categorical inputs used by the form.
The champion's ridge surrogate explains each score. The response identifies it in
`explanation_model` and marks candidate failures in `candidate_failed`.
[reports/bundle.md](reports/bundle.md) describes the bundle of student version 2. The
released bundle (version 3) records an R² of 0.71 between the surrogate and the student's logit on
validation, 2.9% of legitimate payments blocked and 1.8% of payments sent to review.
With `FRAUDLENS_EXPLANATIONS=direct` the reasons are measured on the served model by
occlusion instead, at the cost of one batched inference per request
([ADR 0027](docs/adr/0027-direct-explanations-and-browser-tests.md)).

The target is **50 ms p99**. The [recorded load test](docs/perf/v1-load.md) exceeded
that target even at 25 requests/s. Nightly checks now fail on request errors, p99 over
50 ms or throughput below 90% of target. Run `make bench-models` to compare LightGBM,
the calibrated ONNX student and temporary int8 inference on the same validation rows.
The result in `reports/serving_comparison.json` excludes Redis and HTTP.

### Authentication and rate limits

Authentication is off by default for local work and on in the live demo. With
`FRAUDLENS_AUTH_REQUIRED=true` every `/v1` route and `/metrics` needs an API key
([ADR 0023](docs/adr/0023-api-keys-roles-and-rate-limits.md)), sent as
`Authorization: Bearer <key>` or `X-API-Key: <key>`. The pages at `/`, `/dashboard` and
`/docs` still open without one, as do `/health` and `/ready`. Each key has one role:

| Role | May |
|---|---|
| `scorer` | score payments |
| `labeller` | record labels |
| `analyst` | search payments, read trends, work cases and record labels (not score) |
| `monitor` | read `/metrics` (or set `FRAUDLENS_PUBLIC_METRICS=true`) |
| `admin` | everything, including the audit trail |

Only the SHA-256 hashes of the keys are configured, so a lost key cannot be recovered,
only replaced.

```bash
make api-key KEY_ID=payments ROLE=scorer   # prints the key once and its entry
export FRAUDLENS_API_KEYS="payments:scorer:<sha256>,chargebacks:labeller:<sha256>"
export FRAUDLENS_AUTH_REQUIRED=true
curl -s localhost:8000/v1/score -H "authorization: Bearer $KEY" -H 'content-type: application/json' \
  -d '{"transaction_id": 2, "amount": 12.0, "user_key": "u1"}'
```

Without a valid key the API answers 401; with a key whose role lacks the permission,
403. Each key (or client address, when authentication is off) may send 600 requests a
minute with bursts of 60 (`FRAUDLENS_RATE_LIMIT_PER_MINUTE`, `FRAUDLENS_RATE_LIMIT_BURST`;
0 turns the limit off), then gets 429 with `Retry-After`. The limits are counted in Redis for
all instances together. A key can have a limit of its own: a fourth part of its entry,
`payments:scorer:<sha256>:6000`, is its requests a minute. Repeated invalid keys from one
address also get 429. Bodies over 64 KiB get 413.

Every page says which scripts may run on it, and every answer asks browsers to use HTTPS only
([ADR 0039](docs/adr/0039-content-security-policy.md)).

A key that a person uses can also need a one-time code from an authenticator app
([ADR 0034](docs/adr/0034-second-factor-for-people.md)). The key alone then opens nothing; with
a code it opens an 8-hour session (`FRAUDLENS_SESSION_HOURS`). The dashboard asks for the code by
itself, and has a button to sign out.

```bash
make second-factor KEY_ID=alice   # prints the secret for the app and its entry
export FRAUDLENS_TOTP_SECRETS="alice:<secret>"   # a secret: set it where the keys are set
curl -s localhost:8000/v1/sessions -H "authorization: Bearer $KEY" \
  -H 'content-type: application/json' -d '{"code": "123456"}'   # -> {"token": "fls_...", ...}
```

`GET /v1/sessions` lists the devices signed in with a key, and the dashboard can sign any of them
out ([ADR 0042](docs/adr/0042-sign-in-and-admin-gate.md)). A failed sign-in never says whether the
key or the code was wrong. Two settings add a gate before the admin routes (audit trail, errors,
dead letters, flags); both are off until you set them:

| Setting | Effect |
|---|---|
| `FRAUDLENS_ADMIN_NETWORKS="203.0.113.7, 10.0.0.0/8"` | Only these addresses reach them. Behind a proxy it needs `FRAUDLENS_TRUST_PROXY_HEADERS=true`. |
| `FRAUDLENS_ADMIN_SECOND_FACTOR=true` | They need a session opened with a code, not a key alone. |

### Chargeback webhooks

A payment provider can report confirmed chargebacks to `POST /v1/webhooks/chargebacks`
([ADR 0035](docs/adr/0035-signed-chargeback-webhooks.md)). It needs no API key: it signs each
message the Standard Webhooks way, and anything unsigned, altered or older than 5 minutes gets
401. The route is off until a secret is set.

```bash
make webhook-secret                               # for the provider and for us
export FRAUDLENS_WEBHOOK_SECRETS="whsec_..."
id=msg_1; at=$(date +%s); body='{"type":"chargeback.resolved","data":{"transaction_id":1,"is_fraud":true,"labelled_at":"2026-12-27T09:00:00Z"}}'
key=$(printf %s "${FRAUDLENS_WEBHOOK_SECRETS#whsec_}" | base64 -d | od -An -vtx1 | tr -d ' \n')
sig=$(printf %s "$id.$at.$body" | openssl dgst -sha256 -mac HMAC -macopt hexkey:$key -binary | base64)
curl -s localhost:8000/v1/webhooks/chargebacks -H 'content-type: application/json' \
  -H "webhook-id: $id" -H "webhook-timestamp: $at" -H "webhook-signature: v1,$sig" -d "$body"
```

### Analyst dashboard

Open `/dashboard` for the risk trend, transaction search (by transaction, user, device,
decision and minimum risk) and cases ([ADR 0026](docs/adr/0026-analyst-cases-and-feedback.md)).
An analyst opens a case on a scored payment, assigns it, adds notes and resolves it.
Search runs once typing pauses. A note shows at once and is taken back if the server refuses
it; a resolution shows only when the server has recorded it. Up to 50 selected cases can be
assigned or closed at once (`POST /v1/cases/bulk`).
A reload or the back button returns to the same filters, rows, open case and scroll position, kept
in that tab until you sign out.
Resolving as fraud or legitimate records the payment's label, so the verdict feeds the
online fraud rates like a chargeback. With authentication on, the page asks for a key with
the `analyst` or `admin` role and keeps it in that browser tab only. The same actions are
API routes: `GET /v1/transactions`, `GET /v1/trends`, `POST /v1/cases`, `GET /v1/cases`,
`GET /v1/cases/{id}` and `PATCH /v1/cases/{id}`. Lists return `next_cursor`; send it back
as `cursor` for the next page.

Ctrl+K (⌘K on a Mac) lists what the page can do; a transaction's number typed there finds it. The
address is always a link to the view, with everything after the `#`, where only the browser sees it.

### Error tracking

Errors that the API or its pages did not expect are kept for 30 days, the same error counted
once, with its traceback, the request id and the build
([ADR 0036](docs/adr/0036-error-tracking.md)). An admin sees them at the bottom of `/dashboard`
or with `GET /v1/errors`, and marks them as fixed there. `fraudlens_errors_total` counts them for
the `FraudLensUnexpectedError` alert.

### Records that could not be stored

The score log and the audit trail are written beside the request. While Redis is away their
records wait and are tried again; one that Redis refuses is set aside for 30 days
([ADR 0041](docs/adr/0041-dead-letters.md)). An admin sees those with `GET /v1/dead-letters` and
sends them again with `POST /v1/dead-letters/replay`. The `FraudLensDeadLetter` alert says when
there is a new one.

### Feature flags

An admin turns these without a restart, at the bottom of `/dashboard` or with the API
([ADR 0037](docs/adr/0037-feature-flags.md)). Every process follows within five seconds, and the
change is in the audit trail.

| Flag | What it does | Default |
|---|---|---|
| `candidate-model` | the candidate decides for this share of cards | `FRAUDLENS_AB_TREATMENT_SHARE` |
| `direct-explanations` | reasons from the served model for this share of cards | `FRAUDLENS_EXPLANATIONS` |
| `chargeback-webhooks` | off tells providers to send again later | on |
| `page-error-reports` | keep the script errors that the pages report | on |

```bash
curl -X PUT -H "Authorization: Bearer $ADMIN_KEY" -H 'Content-Type: application/json' \
  -d '{"percentage": 10}' https://<host>/v1/flags/direct-explanations
```

### Sealed audit trail and encrypted notes

Every audit entry is sealed to the one before it, and `GET /v1/audit/check` tells an admin whether
one was changed, removed or added ([ADR 0043](docs/adr/0043-sealed-audit-trail-and-encrypted-notes.md)).
Two secrets make this strong; set them where the other secrets are:

```bash
make audit-key   # FRAUDLENS_AUDIT_KEYS: nobody can make new seals without it
make data-key    # FRAUDLENS_DATA_KEYS: case notes are encrypted in Redis and its backups
```

Keep a copy of the data key: notes encrypted with a lost key cannot be read. To change a key, put
the new one first and keep the old one after a comma.

### Redis failover, audit trail and retention

`FRAUDLENS_REDIS_URL` may name a Sentinel group
(`redis+sentinel://s1:26379,s2:26379/mymaster/0`), so a promoted replica is found without
a restart. After five Redis failures in a row the API answers 503 at once for five
seconds rather than waiting for timeouts, and `/ready` closes the circuit when Redis
answers again. If the store comes back empty, `/ready` counts the reset and re-seeds the
demo customers ([ADR 0024](docs/adr/0024-redis-resilience-audit-and-retention.md)).

With Docker Compose a `backup` service snapshots Redis once a day into `backups/`, one file
per weekday; `make backup` takes one by hand and `make restore BACKUP=...` puts one back,
keeping the replaced data aside ([ADR 0031](docs/adr/0031-redis-backups.md)). The live
demo has no backups: Render's free Key Value keeps nothing on disk.

Every label, case change, refused role and invalid key goes to an audit trail that admins
read at `GET /v1/audit?action=label&limit=50`. Audit entries are kept 365 days and score
log entries 30 days.

### Serving optimizations

`FRAUDLENS_OPTIMIZATIONS` switches serving optimizations on by name (comma separated);
empty is v1 exactly, and `/ready` lists the ones in use. `make bench-compare` starts a
fresh Redis and one API worker per mode, runs the same Locust steps against each, scores
late validation offline with the model each mode serves and writes one table to
[docs/perf/bench-compare.md](docs/perf/bench-compare.md): p50/p99, the highest rate with
p99 within 50 ms, model size, PR-AUC and recall at 1% FPR. `make profile` records a
py-spy flamegraph of `/v1/score` under load (`docs/perf/v1.svg`) and its top hotspots.

| Name | What it changes | Story |
|---|---|---|
| `onnx_opt` | the offline-optimized graph and tuned ONNX Runtime session (`FRAUDLENS_ONNX_THREADS`) | FL-25, [ADR-0020](docs/adr/0020-onnx-optimization-and-int8.md) |
| `int8` | the dynamically quantized INT8 copy, only if it kept PR-AUC within one point | FL-25 |
| `microbatch` | batches concurrent model calls (`FRAUDLENS_BATCH_*`); off in v2, it measured no gain | FL-26, [ADR-0021](docs/adr/0021-micro-batching.md) |

v2 is `onnx_opt,int8` (`make bench-compare` uses it unless `BENCH_V2` says otherwise).

`make optimize-onnx` writes both copies to `bundle/optimized/` with their verdict
(`reports/quantization.md`); run it after every `make bundle` or `make promote`. The API
refuses to start with a named optimization it cannot honour.

The benchmarks start their own API, which keeps the default rate limit unless you turn it
off first:

```bash
export FRAUDLENS_RATE_LIMIT_PER_MINUTE=0           # for bench-compare and profile
make optimize-onnx                                 # after make bundle
make bench-compare                                 # v1 and v2 with every optimization
make bench-compare BENCH_MODES=v1                  # the baseline alone
make bench-compare BENCH_V2=onnx_opt BENCH_SECONDS=30
```

## Fresh-data evaluation and student variants

The served student trails the ensemble by 6 points of recall at 1% FPR (46.8% against
52.9%; the gap was 8 points for student version 2). Two tools address it
([ADR 0025](docs/adr/0025-fresh-data-evaluation-and-student-recall.md)). Neither has a
real-data result yet:

```bash
make student-sweep SWEEP_EPOCHS=10 DEVICE=cuda   # variants -> reports/student_sweep.md
make student STUDENT_FLAGS="--soft logit --top-weight 4"   # retrain the chosen variant
make eval-fresh FRESH=data/fresh.parquet WARMUP_DAYS=7     # unseen rows through serving
make eval-fresh FRESH=live                                 # the API's scores vs its labels
```

`make eval-fresh` reports PR-AUC and recall at 1% FPR with bootstrap intervals, the
Brier score, calibration error and the block and review rates against the policy's
promise. The sweep compares on late validation, so confirm its pick on fresh data.

## Live demo on Render

Public URL: **https://fraudlens-api-qbh2.onrender.com**. It runs the latest commit on
`main` that passed CI, with the model from the newest release (v1.0.0, student version 3).
`GET /health` reports `build`, the commit that is live. The free instance sleeps after 15
minutes idle, so the first request after a pause is slow.

Authentication is on, so each part needs a key with the right
[role](#authentication-and-rate-limits):

- **`/`**: a form that scores a payment for one of three demo customers, plus a curl
  example. The page opens for anyone; scoring needs a `scorer` key in its API key field.
- **`/dashboard`**: opens for anyone, but shows data only with an `analyst` or `admin` key.
- **`/v1/audit`**: `admin` only.

```bash
curl -s -X POST https://fraudlens-api-qbh2.onrender.com/v1/score \
  -H 'content-type: application/json' -H "authorization: Bearer $FRAUDLENS_API_KEY" \
  -d '{"transaction_id": 123456789, "amount": 49.99, "user_key": "demo-burst"}'
```

The demo customers (`demo-regular`, `demo-big-spender`, `demo-burst`) get a short
invented past whenever the API starts with `FRAUDLENS_SEED_DEMO=true`, so their scores read
real online features ([core/demo.py](src/fraudlens/core/demo.py)).

How it is deployed ([ADR-0018](docs/adr/0018-hosting-on-render.md),
[ADR-0028](docs/adr/0028-deploy-on-merge-to-main.md)): `render.yaml` is a Render Blueprint
with the API (image from GHCR, health check `/ready`) and a free Key Value for online
features, both on the free plan.

- **Every passing push to `main` deploys.** When CI passes on `main`,
  [`deploy.yml`](.github/workflows/deploy.yml) builds the image from that commit with the
  newest release's model bundle, smoke-tests it (open, and with auth on), pushes
  `ghcr.io/<owner>/fraudlens-api:main-<sha>`, calls the Render deploy hook, waits until
  `/health` reports the commit and `/ready` answers, and fails if `/v1/audit` answers
  without a key. A build that does not come up is rolled back to `:latest`, the last image
  that passed; only a deploy that passes moves that tag.
- **A GitHub release ships a new model** (and the code at its tag) the same way. Tag the
  tip of `main`: a release with older code rolls the demo back to that code until the
  next merge.

```bash
make bundle && make optimize-onnx && make release-bundle   # -> build/fraudlens-bundle.tar.gz
gh release create v1.1.0 build/fraudlens-bundle.tar.gz --title v1.1.0 --notes "..."
# .github/workflows/release.yml: image ghcr.io/<owner>/fraudlens-api:v1.1.0 and :latest
make probe PROBE_URL=https://fraudlens-api-qbh2.onrender.com   # cold start -> reports/render_probe.md
```

`make probe` sends no API key yet, so against the live demo it measures the cold start but
its scoring requests are refused with 401.

First-time setup, once, in this order:

1. Make the `fraudlens-api` package on GHCR public and create the Blueprint from
   `render.yaml` in the Render dashboard (free plans).
2. Turn authentication on in the Render service's environment
   ([ADR-0023](docs/adr/0023-api-keys-roles-and-rate-limits.md)): `FRAUDLENS_API_KEYS`
   (entries from `make api-key`), `FRAUDLENS_AUTH_REQUIRED=true` and
   `FRAUDLENS_TRUST_PROXY_HEADERS=true` (`render.yaml` names the header to trust). Visitors
   to the demo page then need a `scorer` key.
3. Save the API service's deploy hook URL as the `RENDER_DEPLOY_HOOK_URL` repository
   secret. Until it is set, both workflows only push the image. If the service has another
   address, set it as the `RENDER_SERVICE_URL` repository variable.

## Replay and drift injection

`make replay` sends the test split to a running API in event-time order at a set rate
(asyncio and httpx, bounded concurrency) and posts each label a set delay after its score.
`--scenario velocity_attack --start 60` mixes in an attack from the row the replay reaches
60 seconds in: a few cards make many small purchases within minutes, each from a device
the system has never seen, all labelled fraud. Requests that share a user, device or
merchant are kept in order, so the feature store never sees them out of order. Every
request and answer goes to a Parquet run log for later analysis.

```bash
# a fresh Redis database, and no rate limit (50 requests/s is five times the default)
FRAUDLENS_RATE_LIMIT_PER_MINUTE=0 FRAUDLENS_REDIS_URL=redis://localhost:6379/3 make serve &
make replay REPLAY_RPS=50 REPLAY_FLAGS="--scenario velocity_attack --start 60"
# -> build/replay/run.parquet: one row per request (scores, decisions, latencies, labels)
```

## Monitoring and drift

The API keeps the last ~50,000 scored transactions (model inputs, score, decision) for up
to 30 days in a Redis Stream (2,000 on the hosted demo) and exports Prometheus metrics at
`/metrics`. Two ways to watch it:

```bash
make monitoring          # API + Redis + Prometheus (:9090) + Grafana (:3000), dashboard "FraudLens"
make replay REPLAY_FLAGS="--scenario velocity_attack --start 60"
make drift               # last 2,000 scores vs the training features -> reports/drift/
```

`make drift` runs Kolmogorov-Smirnov tests (Benjamini-Hochberg corrected) and PSI per
column against a sample of the training features, and the score against the student's
validation scores. Only the key features (amount, velocity, new device, device fraud rate,
score) raise the alert. With a replay log (`build/replay/run.parquet`, used when present)
it also reports recall over rolling windows of labelled transactions.
`DRIFT_FLAGS=--fail-on-alert` exits 3 when either alerts. Details and thresholds:
[ADR-0016](docs/adr/0016-drift-detection.md).

## Retraining, shadow mode and A/B tests

When drift fires, `make retrain` trains a new student on recent labelled data (including
the replayed attack, whose rows `make replay` saves next to its run log) with the
champion's encoders, compares both on a later hold-out and registers the candidate in
MLflow with the alias `candidate`. The API then scores with both models:

```bash
export FRAUDLENS_RATE_LIMIT_PER_MINUTE=0             # the replays go past the default limit
make retrain                                         # -> bundle/candidate/, reports/retrain.md
FRAUDLENS_CANDIDATE_DIR=bundle/candidate make serve  # shadow: candidate scored and logged, never used
FRAUDLENS_CANDIDATE_DIR=bundle/candidate FRAUDLENS_AB_TREATMENT_SHARE=0.5 make serve  # A/B by card
# In a second terminal, against the A/B instance with fresh Redis state
make replay REPLAY_FLAGS="--candidate-dir bundle/candidate --log build/replay/ab.parquet"
make ab-analysis AB_LOG=build/replay/ab.parquet
make promote                         # only after an eligible A/B result
```

Answers carry `arm` and `shadow_probability`. Promotion requires fresh, complete
evidence for the registered versions and a positive customer-level bootstrap interval.
Restart without candidate settings after promotion. See
[ADR-0019](docs/adr/0019-serving-policy-and-rollout.md) and
[the attack demo](docs/drift_demo.md).

## Which checks run when

| When | Workflow | What runs | Why there |
|---|---|---|---|
| Every pull request and push to `main`, under 10 minutes | [`ci.yml`](.github/workflows/ci.yml) | `make check` (ruff, format, mypy --strict, import rules, unit, data-validation, behavioural, ONNX parity and API tests); pre-commit; Mermaid diagrams; browser tests of the demo page and dashboard in Chromium; the whole pipeline on the fixture (train, ensemble, student with parity check, skew through a Redis service, bundle), the API scoring a transaction, the image building, and three instances of it behind a load balancer | Fast enough to wait for, and catches anything that breaks the code, the pipeline or the image |
| Every night and on demand | [`nightly.yml`](.github/workflows/nightly.yml) | the 5,000-row skew test through a Testcontainers Redis; a retrain smoke run (`scripts/smoke_retrain.sh`: attack replay, drift report, retrain, A/B replay and analysis); a 60-second Locust run against the API container. Results go to the run summary and as artifacts | Each takes minutes or needs Docker; a nightly failure is caught within a day without slowing every PR |
| CI passing on a push to `main` | [`deploy.yml`](.github/workflows/deploy.yml) | builds the API image from the commit with the newest release's bundle, smoke-tests it (open and with auth on), pushes it, deploys it to Render and checks `/health` and auth on the live service | Merged work goes live without waiting for a release (ADR-0028) |
| A published GitHub release | [`release.yml`](.github/workflows/release.yml) | the same, with the release's code and bundle | A new model ships as a release (ADR-0018) |
| By hand, with the real data | `make test-slow` | behavioural tests on the registered real model | Needs the Kaggle data, which CI never downloads |

No test touches the internet: `tests/conftest.py` makes any connection to a public address,
and any Kaggle download, fail the test. `make fixture-model` runs the nightly pipeline
locally.

## Layout (hexagonal)

```
src/fraudlens/
  core/            domain logic: features, splits, evaluation (no web/cache/tracking frameworks)
    ports/         Protocols the core needs: Clock, MetricsSink, Model, FeatureStore, ModelRegistry, ScoreLog, AuditLog
    features/      the one feature module shared by training and serving
  models/          sequence models in PyTorch (depend on core only)
  adapters/        port implementations: MLflow, Kaggle, Redis, ONNX Runtime
  api/             FastAPI scoring service, demo page and analyst dashboard (knows only the core; wired in bootstrap)
  training/        offline commands: data, splits, training, evaluation, retrain, promote
  monitoring/      make drift: drift and recall report from the API's score log
  bootstrap.py     composition root, the only place adapters are wired
tests/unit         fast CPU tests
tests/integration  Redis skew tests (fakeredis everywhere, a real Redis via Testcontainers)
tests/serving      scoring service, API, security, dashboard, browser, bundle and serving-equals-training tests
tests/load         Locust load test for the scoring API
scripts/replay.py  traffic replay with an optional velocity attack (make replay)
scripts/ab_analysis.py  champion vs candidate recall per A/B arm (make ab-analysis)
scripts/probe.py   cold start and latency of the deployed API (make probe)
scripts/deploy/    bundle download, image smoke test and Render deploy, shared by both deploy workflows
scripts/smoke_retrain.sh  nightly retrain smoke run on the fixture
render.yaml        Render Blueprint for the hosted demo (free plan)
monitoring/        Prometheus config, alert rules and the Grafana dashboard (make monitoring)
tests/fixtures     small synthetic data; tests never use the real dataset
data/              downloaded and derived data (git-ignored)
```

`make arch` fails the build if `core` imports FastAPI, Redis, MLflow, ONNX Runtime or any outer layer.

## Docs

- [CLAUDE.md](CLAUDE.md): the rules every change follows
- [Requirements](docs/requirements.md): functional and non-functional targets, each with a story
- [Architecture overview](docs/architecture/overview.md), [data pipeline](docs/architecture/data-pipeline.md), [evaluation](docs/architecture/evaluation.md), [features](docs/architecture/features.md) and [ADRs](docs/adr)
- [Scoring API load test](docs/perf/v1-load.md), [v1 vs v2](docs/perf/bench-compare.md), [ONNX and INT8](docs/adr/0020-onnx-optimization-and-int8.md), [feature build speed](docs/perf/features-speed.md)
- [Model card](docs/model_card.md), [changelog](CHANGELOG.md)
- [Stand-up log](docs/standup.md)

## License

MIT. The datasets are not redistributed; `make data` downloads them under their own terms.
