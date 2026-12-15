# FraudLens

[![CI](https://github.com/ParthAgrawal-07/fraudlens/actions/workflows/ci.yml/badge.svg)](https://github.com/ParthAgrawal-07/fraudlens/actions/workflows/ci.yml)

A real-time fraud scoring service: point-in-time-correct features, a tuned LightGBM baseline,
a Temporal Transformer written from scratch, a distilled ONNX model served under 50 ms p99,
and drift detection with safe retraining. Everything is reproducible from `make` targets.

> Status: Sprint 1 (foundation, data and evaluation harness) in progress.

## Quick start

Requires [uv](https://docs.astral.sh/uv/) and GNU make. uv installs Python 3.12 if needed.

```bash
make install      # virtualenv from uv.lock + pre-commit hooks
make check        # ruff, mypy --strict, import rules, pytest
make mlflow-ui    # browse local experiment runs
make help         # every target
```

## Layout (hexagonal)

```
src/fraudlens/
  core/            domain logic: features, splits, evaluation (no web/cache/tracking frameworks)
    ports/         Protocols the core needs: Clock, MetricsSink, Model, FeatureStore, ModelRegistry
    features/      the one feature module shared by training and serving
  adapters/        port implementations: MLflow, Kaggle, Redis, ONNX Runtime
  api/             FastAPI scoring service
  training/        offline commands: data, splits, training, evaluation
  bootstrap.py     composition root, the only place adapters are wired
tests/unit         fast CPU tests
tests/fixtures     small synthetic data; tests never use the real dataset
data/              downloaded and derived data (git-ignored)
```

`make arch` fails the build if `core` imports FastAPI, Redis, MLflow, ONNX Runtime or any outer layer.

## Docs

- [CLAUDE.md](CLAUDE.md): the rules every change follows
- [Requirements](docs/requirements.md): functional and non-functional targets, each with a story
- [Architecture overview](docs/architecture/overview.md) and [ADRs](docs/adr)
- [Stand-up log](docs/standup.md)

## License

MIT. The datasets are not redistributed; `make data` downloads them under their own terms.
