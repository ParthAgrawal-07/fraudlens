# FraudLens developer commands. Run `make help` for a list.
SHELL := /bin/bash
.DEFAULT_GOAL := help

UV ?= uv
RUN := $(UV) run
export MLFLOW_DISABLE_TELEMETRY := true
export DO_NOT_TRACK := true

.PHONY: help install fmt lint typecheck arch test test-slow check docs-check data mlflow-ui clean

help: ## Show this help
	@grep -E '^[a-zA-Z_-]+:.*?## ' $(MAKEFILE_LIST) | awk 'BEGIN {FS = ":.*?## "}; {printf "  %-14s %s\n", $$1, $$2}'

install: ## Create the virtualenv from the lock file and install git hooks
	$(UV) sync --frozen
	$(RUN) pre-commit install

fmt: ## Format and auto-fix lint issues
	$(RUN) ruff format .
	$(RUN) ruff check --fix .

lint: ## Lint and check formatting (no changes)
	$(RUN) ruff check .
	$(RUN) ruff format --check .

typecheck: ## mypy --strict on src/
	$(RUN) mypy

arch: ## Enforce the hexagonal dependency rules
	$(RUN) lint-imports

test: ## Fast unit tests (slow tests excluded)
	$(RUN) pytest --cov --cov-report=term

test-slow: ## Only the slow tests (training, load)
	$(RUN) pytest -m slow

check: lint typecheck arch test ## Everything CI runs on a pull request

docs-check: ## Parse every Mermaid diagram in the Markdown docs (needs Node 20+)
	cd tools/mermaid-check && npm ci --no-audit --no-fund --silent && node check.mjs ../..

data: ## Download, validate and store the dataset as Parquet (FL-3)
	@echo "make data arrives with FL-3" && exit 1

mlflow-ui: ## Browse local MLflow runs at http://127.0.0.1:5000
	$(RUN) mlflow ui --backend-store-uri sqlite:///mlruns/mlflow.db \
		--default-artifact-root ./mlruns/artifacts --host 127.0.0.1 --port 5000

clean: ## Remove caches and coverage files (keeps data/ and mlruns/)
	rm -rf .pytest_cache .mypy_cache .ruff_cache .coverage htmlcov build
