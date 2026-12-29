# FraudLens developer commands. Run `make help` for a list.
SHELL := /bin/bash
.DEFAULT_GOAL := help

UV ?= uv
RUN := $(UV) run
export MLFLOW_DISABLE_TELEMETRY := true
export DO_NOT_TRACK := true
export MLFLOW_DISABLE_AGENT_HINT := 1

DATASET ?= ieee-cis
DATA_DIR ?= $(or $(FRAUDLENS_DATA_DIR),data)
FIXTURE_DATA_DIR ?= build/fixture-data
export FRAUDLENS_DATA_DIR := $(DATA_DIR)

.PHONY: help api-key second-factor webhook-secret audit-key data-key student-sweep eval-fresh test-browser install fmt lint typecheck arch test test-slow check docs-check audit data data-fixture splits eda eval-dummy features sequences train-lr train-transformer train-gru train-lgbm compare ensemble ensemble-check student skew bundle serve image load-test alerts-check scale scale-check backup restore backup-check replay drift retrain ab-analysis promote fixture-model release-bundle probe monitoring shap-report mlflow-ui clean bench-compare bench-models profile optimize-onnx bench-features bench-epoch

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

test-slow: ## Only the slow tests (training, load, behaviour tests on the registered model)
	$(RUN) pytest -m slow

test-browser: ## Browser regression tests of the demo and dashboard in Chromium (needs: uv run playwright install chromium)
	$(RUN) pytest -m browser -p no:cacheprovider --no-cov

check: lint typecheck arch test ## Everything CI runs on a pull request

# Neither is in the API image, and neither can be reached here: LightGBM only loads models we
# trained, and nothing uses Pillow's ImageMath. They count again as soon as there is a fix.
ACCEPTED := GHSA-fhjh-xqqj-cjf5 GHSA-rr9w-vmjp-9cg9

audit: ## Look up every locked package in the public vulnerability databases (needs Node 20+)
	uv audit --frozen --preview-features audit-command $(addprefix --ignore-until-fixed ,$(ACCEPTED))
	cd tools/mermaid-check && npm audit --package-lock-only

docs-check: ## Parse every Mermaid diagram in the Markdown docs (needs Node 20+)
	cd tools/mermaid-check && npm ci --no-audit --no-fund --silent && node check.mjs ../..

data: ## Download (needs your Kaggle token), validate and store DATASET as Parquet + VERSION
	$(RUN) python -m fraudlens.training.data --dataset $(DATASET)

data-fixture: ## Same pipeline on 2,000 synthetic rows in FIXTURE_DATA_DIR (no download)
	$(RUN) python -m tests.fixtures.make_fixture $(FIXTURE_DATA_DIR)/raw/ieee-cis
	FRAUDLENS_DATA_DIR=$(FIXTURE_DATA_DIR) $(RUN) python -m fraudlens.training.data \
		--dataset ieee-cis --no-mlflow
	@echo "Synthetic data ready. Use DATA_DIR=$(FIXTURE_DATA_DIR) with later targets."

splits: ## Time-based train/val/test split with gaps -> DATA_DIR/gold (leakage checks first)
	$(RUN) python -m fraudlens.training.splits

eda: ## Write docs/eda.md and docs/img/*.png from DATA_DIR (run after make data)
	$(RUN) python scripts/eda.py --data-dir $(DATA_DIR)

eval-dummy: ## Random-score model through the evaluation harness (the floor to beat)
	$(RUN) python -m fraudlens.training.eval_dummy

features: ## Point-in-time features over silver -> DATA_DIR/gold/features_{train,val,test}.parquet
	$(RUN) python -m fraudlens.training.features

FEATURES_REPEATS ?= 3
bench-features: ## Wall time, peak memory and output hashes of make features, cache removed each run (FL-27) -> reports/features_speed.json
	$(RUN) python scripts/bench_features.py --data-dir $(DATA_DIR) --repeats $(FEATURES_REPEATS)

MAX_LEN ?= 32
sequences: ## User histories (MAX_LEN earlier transactions, default 32) -> DATA_DIR/gold/sequences/ for the GRU and Transformer
	$(RUN) python -m fraudlens.training.sequences --max-len $(MAX_LEN)

train-lr: ## Logistic regression baseline (run make features first): fit on train, evaluate on val, log + comparison row
	$(RUN) python -m fraudlens.training.baseline_lr

N_TRIALS ?= 50
train-lgbm: ## LightGBM tuned with Optuna (N_TRIALS, default 50) on rolling folds; refit, evaluate on val, register fraudlens-lgbm
	$(RUN) python -m fraudlens.training.lgbm --n-trials $(N_TRIALS)

SEEDS ?= 42 43 44
EPOCHS ?= 20
DEVICE ?= auto
train-transformer: ## Temporal Transformer on DATA_DIR/gold/sequences (run make sequences first); one run per seed in SEEDS
	$(RUN) python -m fraudlens.training.train_sequence --model transformer --seeds $(SEEDS) --epochs $(EPOCHS) --device $(DEVICE)

train-gru: ## GRU baseline on the same sequences, one run per seed in SEEDS
	$(RUN) python -m fraudlens.training.train_sequence --model gru --seeds $(SEEDS) --epochs $(EPOCHS) --device $(DEVICE)

bench-epoch: ## Seconds per epoch of SEQUENCE_MODEL with FP32, AMP and loader workers (FL-27; AMP needs DEVICE=cuda) -> reports/epoch_speed.json
	$(RUN) python scripts/bench_epoch.py --model $(or $(SEQUENCE_MODEL),gru) --device $(DEVICE)

COMPARE_OUTPUT ?= docs/model_comparison.md
DATA_LABEL ?= IEEE-CIS
compare: ## LightGBM vs GRU vs Transformer on val: every seed, slices, CPU latency -> COMPARE_OUTPUT
	$(RUN) python -m fraudlens.training.compare --output $(COMPARE_OUTPUT) --data-label "$(DATA_LABEL)"

SEQUENCE_MODEL ?= gru
ENSEMBLE_FLAGS ?=
ensemble: ## Stack LightGBM + SEQUENCE_MODEL on val, calibrate, pick thresholds, report test ONCE -> reports/final_test.md
	$(RUN) python -m fraudlens.training.ensemble --sequence-model $(SEQUENCE_MODEL) --device $(DEVICE) $(ENSEMBLE_FLAGS)

CHECK_FOLDS ?= 3
ensemble-check: ## Meta-model with and without raw signals, rolling forward through validation only (run make ensemble first) -> reports/ensemble_check.md
	$(RUN) python -m fraudlens.training.ensemble_check --folds $(CHECK_FOLDS)

STUDENT_EPOCHS ?= 10
STUDENT_FLAGS ?=
student: ## Distil the ensemble into a small ONNX model (run make ensemble first) -> reports/distillation.md
	$(RUN) python -m fraudlens.training.distill --epochs $(STUDENT_EPOCHS) --device $(DEVICE) $(STUDENT_FLAGS)

SWEEP_EPOCHS ?= $(STUDENT_EPOCHS)
student-sweep: ## Distil student variants (soft loss, fraud/top weights, width) and compare recall -> reports/student_sweep.md (FL-74)
	$(RUN) python -m fraudlens.training.student_sweep --epochs $(SWEEP_EPOCHS) --device $(DEVICE) $(SWEEP_FLAGS)

FRESH ?=
WARMUP_DAYS ?= 7
eval-fresh: ## Score fresh labelled rows (FRESH=path) through the serving stack, or the live API's labelled scores (FRESH=live) -> reports/fresh_evaluation.md (FL-74)
	@test -n "$(FRESH)" || { echo "set FRESH=path/to/labelled.parquet or FRESH=live"; exit 2; }
	$(RUN) python -m fraudlens.training.fresh_eval $(if $(filter live,$(FRESH)),--live,--input $(FRESH) --warmup-days $(WARMUP_DAYS))

SKEW_ROWS ?= 5000
skew: ## Replay the first SKEW_ROWS silver rows through Redis (FRAUDLENS_REDIS_URL) and compare with offline features -> reports/skew.md
	$(RUN) python -m fraudlens.training.skew --rows $(SKEW_ROWS)

BUNDLE_ROWS ?= 50000
BUNDLE_FLAGS ?=
bundle: ## Serving bundle for the API (run make student first): student ONNX, scaler, vocabularies, explanation surrogate -> bundle/
	$(RUN) python -m fraudlens.training.bundle --rows $(BUNDLE_ROWS) $(BUNDLE_FLAGS)

optimize-onnx: ## Offline-optimized graph and INT8 copy of the bundle's student, INT8 kept only if PR-AUC drops < 1 point (FL-25) -> bundle/optimized/, reports/quantization.md
	$(RUN) python -m fraudlens.training.onnx_opt

PORT ?= 8000
WORKERS ?= 1
serve: ## Run the scoring API on PORT against FRAUDLENS_REDIS_URL with the bundle in bundle/ (run make bundle first)
	@set -e; if (( $(WORKERS) > 1 )); then \
	  metrics_dir=$$(mktemp -d); export PROMETHEUS_MULTIPROC_DIR="$$metrics_dir"; \
	  trap 'rm -rf -- "$$metrics_dir"' EXIT; \
	fi; \
	$(RUN) uvicorn fraudlens.bootstrap:build_app --factory --host 127.0.0.1 --port $(PORT) --workers $(WORKERS) --no-access-log

IMAGE ?= fraudlens-api:dev
image: ## Build the API image (slim, non-root) with bundle/ baked in
	docker build -t $(IMAGE) .

FIXTURE_FLAGS = DATA_DIR=$(FIXTURE_DATA_DIR) FRAUDLENS_REPORTS_DIR=build/reports FRAUDLENS_CHECKPOINT_DIR=build/checkpoints DEVICE=cpu
fixture-model: ## The whole training pipeline on the synthetic fixture, CPU, smallest settings (no download) -> build/bundle (nightly CI, local smoke runs)
	$(MAKE) data-fixture
	$(MAKE) splits $(FIXTURE_FLAGS)
	$(MAKE) features $(FIXTURE_FLAGS)
	$(MAKE) sequences $(FIXTURE_FLAGS)
	$(MAKE) train-transformer SEEDS=42 EPOCHS=1 $(FIXTURE_FLAGS)
	$(MAKE) train-gru SEEDS=42 EPOCHS=1 $(FIXTURE_FLAGS)
	$(MAKE) train-lr $(FIXTURE_FLAGS)
	$(MAKE) train-lgbm N_TRIALS=3 $(FIXTURE_FLAGS)
	$(MAKE) ensemble $(FIXTURE_FLAGS)
	$(MAKE) student STUDENT_EPOCHS=1 STUDENT_FLAGS="--latency-samples 50" $(FIXTURE_FLAGS)
	$(MAKE) bundle BUNDLE_ROWS=5000 FRAUDLENS_BUNDLE_DIR=build/bundle $(FIXTURE_FLAGS)
	$(MAKE) optimize-onnx FRAUDLENS_BUNDLE_DIR=build/bundle $(FIXTURE_FLAGS)

release-bundle: ## Pack the serving bundle with its optimized copies for a GitHub release (FL-22, FL-28) -> build/fraudlens-bundle.tar.gz
	@test -f $(or $(FRAUDLENS_BUNDLE_DIR),bundle)/bundle.json || { echo "no bundle in $(or $(FRAUDLENS_BUNDLE_DIR),bundle)/: run make bundle first"; exit 2; }
	@test -f $(or $(FRAUDLENS_BUNDLE_DIR),bundle)/optimized/manifest.json || { echo "no optimized models in $(or $(FRAUDLENS_BUNDLE_DIR),bundle)/optimized/: run make optimize-onnx first (the v2 API needs them)"; exit 2; }
	mkdir -p build
	tar -czf build/fraudlens-bundle.tar.gz --exclude=./candidate -C $(or $(FRAUDLENS_BUNDLE_DIR),bundle) .
	@echo "build/fraudlens-bundle.tar.gz: attach it to a release, e.g. gh release create v0.5.0 build/fraudlens-bundle.tar.gz"

PROBE_URL ?=
PROBE_REQUESTS ?= 100
probe: ## Cold start and p50/p99 of a deployed API from this machine (FL-22): make probe PROBE_URL=https://... -> reports/render_probe.md
	@test -n "$(PROBE_URL)" || { echo "set PROBE_URL, e.g. make probe PROBE_URL=https://fraudlens-api.onrender.com"; exit 2; }
	$(RUN) python scripts/probe.py --url $(PROBE_URL) --requests $(PROBE_REQUESTS)

bench-models: ## Compare registered LightGBM, served ONNX and temporary int8 on late validation -> reports/serving_comparison.json
	$(RUN) python scripts/bench_models.py

BENCH_MODES ?= v1 v2
BENCH_V2 ?= recommended
BENCH_STEPS ?= 25 50 100 200 300 400
BENCH_SECONDS ?= 20
BENCH_FLAGS ?=
bench-compare: ## v1 vs v2 (FL-24): start the API per mode, same Locust steps, offline metrics on late validation -> docs/perf/bench-compare.md
	$(RUN) python scripts/bench_compare.py --modes $(BENCH_MODES) --v2 $(BENCH_V2) --rps $(BENCH_STEPS) --seconds $(BENCH_SECONDS) --data-dir $(DATA_DIR) --bundle-dir $(or $(FRAUDLENS_BUNDLE_DIR),bundle) $(BENCH_FLAGS)

PROFILE_RPS ?= 50
PROFILE_SECONDS ?= 30
PROFILE_FLAGS ?=
profile: ## py-spy flamegraph of /v1/score under PROFILE_RPS of load (FL-24) -> docs/perf/v1.svg, docs/perf/v1-hotspots.md
	$(RUN) python scripts/profile_api.py --rps $(PROFILE_RPS) --seconds $(PROFILE_SECONDS) --data-dir $(DATA_DIR) --bundle-dir $(or $(FRAUDLENS_BUNDLE_DIR),bundle) $(PROFILE_FLAGS)

LOAD_HOST ?= http://127.0.0.1:$(PORT)
LOAD_STEPS ?= 25 50 100 200 300 400
LOAD_SECONDS ?= 30
api-key: ## Make an API key: make api-key KEY_ID=payments ROLE=scorer (prints the key and its FRAUDLENS_API_KEYS entry)
	$(RUN) python -m fraudlens.api.keys --id $(KEY_ID) --role $(ROLE)

second-factor: ## Make a second factor for a key: make second-factor KEY_ID=alice (prints the secret and its FRAUDLENS_TOTP_SECRETS entry)
	$(RUN) python -m fraudlens.api.second_factor --id $(KEY_ID)

webhook-secret: ## Make a secret for signed chargeback webhooks (for the provider and FRAUDLENS_WEBHOOK_SECRETS)
	$(RUN) python -m fraudlens.api.webhook_secret

audit-key: ## Make a key that seals the audit trail (for FRAUDLENS_AUDIT_KEYS)
	@python3 -c 'import secrets; print(secrets.token_urlsafe(32))'

data-key: ## Make a key that encrypts case notes (for FRAUDLENS_DATA_KEYS)
	$(RUN) python -m fraudlens.adapters.data_key

load-test: ## Step the load on a running API (LOAD_HOST, rate limit off: FRAUDLENS_RATE_LIMIT_PER_MINUTE=0) through LOAD_STEPS requests/second -> docs/perf/v1-load.md
	$(RUN) python scripts/load_test.py --host $(LOAD_HOST) --rps $(LOAD_STEPS) --seconds $(LOAD_SECONDS) --data-dir $(DATA_DIR)

REPLAY_ROWS ?=
REPLAY_RPS ?= 50
REPLAY_FLAGS ?=
replay: ## Replay the test split into a running API (LOAD_HOST) at REPLAY_RPS with delayed labels; REPLAY_FLAGS="--scenario velocity_attack --start 60" injects an attack -> build/replay/run.parquet
	$(RUN) python scripts/replay.py --host $(LOAD_HOST) --data-dir $(DATA_DIR) --rps $(REPLAY_RPS) $(if $(REPLAY_ROWS),--rows $(REPLAY_ROWS)) --bundle-dir $(or $(FRAUDLENS_BUNDLE_DIR),bundle) $(REPLAY_FLAGS)

DRIFT_WINDOW ?= 2000
DRIFT_LOG ?= $(wildcard build/replay/run.parquet)
DRIFT_FLAGS ?=
drift: ## Drift report: last DRIFT_WINDOW scored transactions (API score log in Redis) vs the training features; recall from DRIFT_LOG -> reports/drift/
	$(RUN) python -m fraudlens.monitoring.drift --window $(DRIFT_WINDOW) $(if $(DRIFT_LOG),--log $(DRIFT_LOG)) $(DRIFT_FLAGS)

RETRAIN_ATTACKS ?= $(wildcard build/replay/run_attacks.parquet)
RETRAIN_EPOCHS ?= 10
RETRAIN_FLAGS ?=
retrain: ## Retrain the student on recent labelled data plus the replayed attack (RETRAIN_ATTACKS) and compare with the bundle's model -> bundle/candidate/, reports/retrain.md
	$(RUN) python -m fraudlens.training.retrain --epochs $(RETRAIN_EPOCHS) --device $(DEVICE) $(if $(RETRAIN_ATTACKS),--attacks $(RETRAIN_ATTACKS)) $(RETRAIN_FLAGS)

AB_LOG ?= build/replay/run.parquet
AB_REVIEW_RATE ?= 0.02
ab-analysis: ## Champion vs candidate from a replay against an API with FRAUDLENS_CANDIDATE_DIR set (AB_LOG) -> reports/ab/
	$(RUN) python scripts/ab_analysis.py --log $(AB_LOG) --review-rate $(AB_REVIEW_RATE)

promote: ## Make the MLflow candidate the champion and rebuild bundle/ from it (after ab-analysis says promote)
	$(RUN) python -m fraudlens.training.promote

monitoring: ## API + Redis + Prometheus (localhost:9090) + Grafana (localhost:3000, dashboard "FraudLens") + Jaeger traces (localhost:16686)
	FRAUDLENS_OTLP_ENDPOINT=http://jaeger:4318/v1/traces docker compose --profile monitoring up --build -d

REPLICAS ?= 3
scale: ## API instances behind a load balancer on localhost:8000: make scale REPLICAS=5 (run make bundle first)
	REPLICAS=$(REPLICAS) docker compose -f docker-compose.yml -f docker-compose.scale.yml up --build -d --wait redis api lb

scale-check: ## Prove that three instances behave as one, in a throwaway Compose project (needs Docker and the fraudlens-api:dev image)
	python3 scripts/scale/check_scale.py

backup: ## Take a Redis snapshot now, on top of the daily one -> backups/fraudlens-<time>.rdb (needs docker compose up)
	docker compose exec -T backup sh /backup_redis.sh "$$(date -u +%Y%m%dT%H%M%SZ)"

restore: ## Put a snapshot back: make restore BACKUP=backups/fraudlens-fri.rdb (stops the API; the earlier data is kept aside)
	@test -n "$(BACKUP)" || { echo "set BACKUP=backups/fraudlens-....rdb"; exit 2; }
	scripts/backup/restore_redis.sh "$(BACKUP)"

backup-check: ## Prove that a backup restores, in throwaway Compose projects (needs Docker)
	scripts/backup/check_round_trip.sh

PROMETHEUS_IMAGE ?= prom/prometheus:v3.1.0
alerts-check: ## Check the alert rules and run their unit tests with promtool (needs Docker)
	docker run --rm -v "$(CURDIR)/monitoring:/rules:ro" --entrypoint promtool $(PROMETHEUS_IMAGE) check rules /rules/alerts.yml
	docker run --rm -v "$(CURDIR)/monitoring:/rules:ro" --entrypoint promtool $(PROMETHEUS_IMAGE) test rules /rules/alerts.test.yml

shap-report: ## docs/shap.md and docs/img/shap_*.png from the registered fraudlens-lgbm (run make train-lgbm first)
	$(RUN) python scripts/shap_report.py --data-dir $(DATA_DIR)

mlflow-ui: ## Browse local MLflow runs at http://127.0.0.1:5000
	$(RUN) mlflow ui --backend-store-uri sqlite:///mlruns/mlflow.db \
		--default-artifact-root ./mlruns/artifacts --host 127.0.0.1 --port 5000

clean: ## Remove caches and coverage files (keeps data/ and mlruns/)
	rm -rf .pytest_cache .mypy_cache .ruff_cache .coverage htmlcov build
