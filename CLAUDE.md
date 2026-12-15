# FraudLens: rules for every change

## Architecture
- Hexagonal: src/fraudlens/core holds features, model interfaces and scoring logic with no imports from FastAPI, Redis, MLflow or ONNX Runtime.
- Ports in core/ports.py: FeatureStore, Model (predict_proba), ModelRegistry, MetricsSink, Clock.
- Adapters in src/fraudlens/adapters/<name>. Wiring only in src/fraudlens/bootstrap.py.
- ONE feature module (core/features) is used by offline training (Polars over Parquet) and online serving (Redis). Never duplicate feature logic.

## Data and ML rules
- Splits are time-based. Never shuffle across time. Features use only data strictly before the transaction timestamp.
- Primary metrics: PR-AUC and recall at 1% false positive rate. Never report accuracy as a headline.
- Every training run logs params, metrics, data version (hash of the Parquet files) and git sha to MLflow.
- Seeds fixed and logged. Results must be reproducible from a make target.
- Raw data lives in data/ (gitignored). Tests use small synthetic fixtures in tests/fixtures, never the real dataset.

## Code
- Python 3.12, type hints, mypy --strict on src/, ruff. Small modules, one responsibility each.
- Config from environment (pydantic-settings). Secrets never in code or logs.

## Tests
- pytest. Unit tests run in seconds on CPU with fixtures. Data validation with pandera.
- Model tests: invariance and directional tests, ONNX vs native parity, training-serving skew test.
- Slow tests (training, load tests) are marked @pytest.mark.slow and run only nightly or manually.

## Process
- One story per branch: fl-<n>-<slug>. Conventional commits.
- Start with a short plan and wait for approval.
- Significant design choices get an ADR in docs/adr/NNNN-title.md (context, decision, alternatives, consequences).
- Finish with a PR using the template, closing the issue, mapping each acceptance criterion to evidence (test name, MLflow run id, or command output).
- Never weaken a test, change a split, or drop a metric to make results look better.
