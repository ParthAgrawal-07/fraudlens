# FraudLens requirements

Product goal: a fraud scoring API that scores a transaction in under 50 ms p99, catches more
fraud than a tuned LightGBM baseline at a 1% false positive rate, explains each decision, and
detects drift and recovers from it, all reproducible from one command.

Every requirement below has an ID, a measurable acceptance target and the story that delivers
it. A requirement is met only when its evidence (a test, a committed report or an MLflow run)
exists.

## Functional requirements

| ID | Requirement | Measurable target | Story |
|---|---|---|---|
| FR-1 | Score a transaction | `POST /v1/score` accepts one transaction and returns `fraud_probability` in [0, 1] | FL-18 |
| FR-2 | Return a decision | Response has `decision` in {approve, review, block}, from the cost-based threshold (FL-15) plus a review band | FL-15, FL-18 |
| FR-3 | Explain the decision | Response has exactly 3 `reasons`, each naming a feature, its value and a plain-words sentence | FL-9, FL-18 |
| FR-4 | Version every answer | Response has `model_version` and `request_id` | FL-18 |
| FR-5 | Accept delayed labels | `POST /v1/labels {transaction_id, is_fraud, labelled_at}` updates label-based statistics | FL-17, FL-18 |
| FR-6 | Detect drift | A drift job flags a feature when the Benjamini-Hochberg-corrected KS p-value < 0.01 or PSI > 0.2, and writes an Evidently report | FL-20 |
| FR-7 | Retrain on drift | `make retrain` trains a candidate on recent labelled data with the same pipeline and registers it under the `candidate` alias | FL-21 |
| FR-8 | Ship only proven models | A candidate is promoted only after shadow scoring and a simulated A/B test that reports a significance test, a 95% CI and the minimum detectable effect | FL-21 |
| FR-9 | Versioned data | `make data` writes bronze and silver Parquet and a content hash in `data/VERSION` | FL-3 |
| FR-10 | Production-like evaluation | Splits are by time with a gap; every model is scored by one harness | FL-4, FL-5 |

## Non-functional requirements

| ID | Quality | Measurable target | How it is verified | Story |
|---|---|---|---|---|
| NFR-1 | Latency | p99 scoring latency < 50 ms on the Render instance at the stated request rate | Locust report in `docs/perf/` | FL-18, FL-22 |
| NFR-2 | Detection quality | PR-AUC and recall at 1% FPR of the production model beat the tuned LightGBM baseline on the same split | `reports/model_comparison.md` and MLflow runs | FL-8, FL-14, FL-15 |
| NFR-3 | Honest metrics | Accuracy is never a headline metric; the test split is evaluated once, in FL-15 | Review of every ML PR | all ML stories |
| NFR-4 | Reproducibility | Every result is reproducible from a make target with a fixed, logged seed; every run logs params, metrics, data version and git sha | MLflow run tags; `make data splits eval-dummy` from a fresh clone | FL-3 to FL-5 onwards |
| NFR-5 | No raw data in git | `data/` is git-ignored; a pre-commit hook blocks files over 800 KB; tests use synthetic fixtures | `.gitignore`, `.pre-commit-config.yaml`, `tests/conftest.py` | FL-1, FL-3 |
| NFR-6 | No training-serving skew | Online features equal offline features within 1e-6 (exactly for counts) on 5,000 replayed rows | `tests/integration/test_skew.py` | FL-7, FL-17 |
| NFR-7 | Point-in-time correctness | Features and target encodings use only data strictly before the transaction time | Hypothesis property tests | FL-4, FL-7 |
| NFR-8 | Fast feedback | PR CI finishes in under 10 minutes; slow tests run nightly | GitHub Actions timings | FL-1, FL-23 |
| NFR-9 | Code quality | `mypy --strict` on `src/`, ruff clean, core free of framework imports | `make check` (includes `make arch`) | FL-1 |
| NFR-10 | Footprint | Service image runs within 512 MB RAM with headroom | Memory measured under load | FL-22 |
| NFR-11 | Security | No secrets in code, config files or logs; configuration only from the environment | Review, `detect-private-key` hook | all |

## Out of scope

- Real customer data. FraudLens uses public research datasets (IEEE-CIS; PaySim as fallback).
- Automated blocking without a review band. FraudLens is a decision-support service.
- Per-customer fairness guarantees beyond the slices reported in the model card (FL-10, FL-28).
