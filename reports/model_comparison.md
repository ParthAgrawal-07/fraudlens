# Model comparison

One row per evaluated model, appended by `fraudlens.training.reporting`. Metrics are on the test split unless the model name says otherwise. Recall and precision are at the threshold that keeps the false positive rate at or under 1%; savings use the cost matrix in ADR-0004. Compare rows only when the data version matches.

| Model | Data version | PR-AUC | ROC-AUC | Recall @1% FPR | Precision there | Savings | Savings share | Brier | Run |
|---|---|---|---|---|---|---|---|---|---|
| dummy-random | `7c985bfa01bf` | 0.0389 | 0.5012 | 1.07% | 4.01% | 372 | 0.1% | 0.3337 | 712e0111 |
| lightgbm-tuned (val) | `be5409a833af` | 0.5889 | 0.9266 | 50.16% | 63.16% | 117,563 | 41.6% | 0.0197 | 09ae4150 |
| fraudlens-ensemble (test) | `7c985bfa01bf` | 0.3201 | 0.9055 | 24.18% | 48.55% | 44,914 | 13.5% | 0.0328 | 1decae5c |
| fraudlens-student (val late half) | `7c985bfa01bf` | 0.5089 | 0.8693 | 44.43% | 59.29% | 44,229 | 35.0% | 0.0208 | d54d71ac |
| fraudlens-ensemble (test) | `7c985bfa01bf` | 0.5558 | 0.9183 | 46.37% | 64.40% | 121,654 | 36.7% | 0.0233 | a3bffe69 |
| fraudlens-student (val late half) | `7c985bfa01bf` | 0.5129 | 0.8661 | 44.88% | 59.53% | 42,772 | 33.8% | 0.0204 | d5db76a4 |
