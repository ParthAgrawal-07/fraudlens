#!/usr/bin/env bash
# Retrain smoke run on the synthetic fixture (FL-23), end to end against a live API:
# champion replay with a velocity attack -> drift report -> retrain -> A/B replay -> analysis.
# Checks that the pieces fit together, not model quality: the fixture is 2,000 rows.
#
#   make fixture-model                      # build/bundle from the fixture
#   FRAUDLENS_REDIS_URL=redis://localhost:6379/0 scripts/smoke_retrain.sh
#
# Writes build/nightly/ (logs, reports, api.log). The Redis database is flushed between
# runs, so point FRAUDLENS_REDIS_URL at a database you can wipe.
set -euo pipefail

OUT=${SMOKE_OUT:-build/nightly}
PORT=${SMOKE_PORT:-8000}
HOST="http://127.0.0.1:${PORT}"
export FRAUDLENS_BUNDLE_DIR=${FRAUDLENS_BUNDLE_DIR:-build/bundle}
export FRAUDLENS_DATA_DIR=${FRAUDLENS_DATA_DIR:-build/fixture-data}
export FRAUDLENS_REPORTS_DIR=${FRAUDLENS_REPORTS_DIR:-build/reports}
export FRAUDLENS_CHECKPOINT_DIR=${FRAUDLENS_CHECKPOINT_DIR:-build/checkpoints}
export FRAUDLENS_REDIS_URL=${FRAUDLENS_REDIS_URL:?set FRAUDLENS_REDIS_URL to a Redis database you can wipe}
# The replays send far more than the default 600 requests a minute from one address
# (FL-72, ADR-0023). This run checks the retrain loop, not the limiter, so it is off.
export FRAUDLENS_RATE_LIMIT_PER_MINUTE=0
export MLFLOW_DISABLE_TELEMETRY=true DO_NOT_TRACK=true MLFLOW_DISABLE_AGENT_HINT=1
# The fixture's test split is a few hundred rows over months, so the attack starts 1.5 s
# into the replay and spans the whole window; labels come back after half a second.
ATTACK=(--scenario velocity_attack --start 1.5 --attack-minutes 28000 --attack-users 25
        --attack-per-user 12 --seed 11)
mkdir -p "$OUT"
API_PID=""

stop_api() {
  if [ -n "$API_PID" ]; then kill "$API_PID" 2>/dev/null || true; wait "$API_PID" 2>/dev/null || true; fi
  API_PID=""
}
trap stop_api EXIT

start_api() {
  stop_api
  uv run python -c "import os, redis; redis.Redis.from_url(os.environ['FRAUDLENS_REDIS_URL']).flushdb()"
  env "$@" uv run uvicorn fraudlens.bootstrap:build_app --factory --host 127.0.0.1 \
    --port "$PORT" --no-access-log >> "$OUT/api.log" 2>&1 &
  API_PID=$!
  for _ in $(seq 60); do curl -fsS "$HOST/ready" > /dev/null 2>&1 && return 0; sleep 1; done
  echo "the API did not become ready; see $OUT/api.log" >&2
  return 1
}

replay() {
  uv run python scripts/replay.py --host "$HOST" --data-dir "$FRAUDLENS_DATA_DIR" \
    --bundle-dir "$FRAUDLENS_BUNDLE_DIR" --rps 50 --label-delay 0.5 "${ATTACK[@]}" \
    --fail-on-error --log "$1" "${@:2}"
}

echo "== 1. champion: replay with a velocity attack"
start_api
replay "$OUT/champion.parquet"

echo "== 2. drift report from the API's score log"
uv run python -m fraudlens.monitoring.drift --window 2000 --log "$OUT/champion.parquet"

echo "== 3. retrain on the recent window and the attack rows"
uv run python -m fraudlens.training.retrain --attacks "$OUT/champion_attacks.parquet" \
  --epochs "${SMOKE_RETRAIN_EPOCHS:-3}" --device cpu --no-mlflow --out "$FRAUDLENS_BUNDLE_DIR/candidate"

echo "== 4. A/B: half the cards on the candidate"
start_api FRAUDLENS_CANDIDATE_DIR="$FRAUDLENS_BUNDLE_DIR/candidate" FRAUDLENS_AB_TREATMENT_SHARE=0.5
replay "$OUT/ab.parquet" --start 0.1 --candidate-dir "$FRAUDLENS_BUNDLE_DIR/candidate"
stop_api

echo "== 5. A/B analysis"
uv run python scripts/ab_analysis.py --log "$OUT/ab.parquet" --out "$OUT/ab"

echo "smoke run finished: $OUT"
