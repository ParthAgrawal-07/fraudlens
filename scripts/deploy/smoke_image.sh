#!/usr/bin/env bash
# Smoke-test an API image before it is pushed (FL-22, FL-79).
#
#   scripts/deploy/smoke_image.sh ghcr.io/owner/fraudlens-api:TAG [BUNDLE_DIR]
#
# Needs Redis on localhost:6379 and the bundle the image was built with (for the
# optimizations it should run with). Checks, with the image as render.yaml runs it:
#   1. open mode: /ready, the landing page, 200 scores for a seeded demo customer;
#   2. auth on (FRAUDLENS_AUTH_REQUIRED=true with a throwaway admin key): calls without a
#      key are refused and the key is accepted, so turning auth on in Render works.
# Writes a table to $GITHUB_STEP_SUMMARY when it is set.
set -euo pipefail

image=${1:?usage: smoke_image.sh IMAGE [BUNDLE_DIR]}
bundle=${2:-build/bundle}
summary=${GITHUB_STEP_SUMMARY:-/dev/null}

cleanup() { docker rm -f fl-smoke fl-smoke-auth > /dev/null 2>&1 || true; }
trap cleanup EXIT

wait_ready() {
  for _ in $(seq 60); do curl -fsS "localhost:$1/ready" > /dev/null 2>&1 && return 0; sleep 0.5; done
  echo "::error::the API on port $1 never became ready"
  docker logs "$2" 2>&1 | tail -40
  return 1
}

# v2 as render.yaml runs it (FL-28): the optimized graph, plus INT8 when its gate kept it.
opts=$(python3 -c "import json, sys; m = json.load(open(sys.argv[1])); print('onnx_opt,int8' if m['int8']['kept'] else 'onnx_opt')" "$bundle/optimized/manifest.json")

# 1. Open mode. 200 back-to-back scores from one address exceed the default rate limit (FL-72).
docker run -d --name fl-smoke --network host \
  -e PORT=8000 -e FRAUDLENS_REDIS_URL=redis://localhost:6379/0 -e FRAUDLENS_SEED_DEMO=true \
  -e FRAUDLENS_RATE_LIMIT_PER_MINUTE=0 \
  -e FRAUDLENS_OPTIMIZATIONS="$opts" "$image" > /dev/null
started=$(date +%s.%N)
wait_ready 8000 fl-smoke
ready=$(date +%s.%N)
curl -fsS localhost:8000/ready
echo
curl -fsS localhost:8000/health
echo
grep -q "<h1>FraudLens</h1>" <<< "$(curl -fsS localhost:8000/)"
for i in $(seq 200); do
  curl -fsS -o /dev/null -X POST localhost:8000/v1/score -H 'content-type: application/json' \
    -d "{\"transaction_id\": $((1000000000 + i)), \"amount\": 49.5, \"user_key\": \"demo-regular\"}"
done
memory=$(docker stats --no-stream --format '{{.MemUsage}}' fl-smoke)
docker logs fl-smoke 2>&1 | tail -20

# 2. Auth on, as Render should run it (ADR-0023): a throwaway admin key made by the image.
made=$(docker run --rm "$image" python -m fraudlens.api.keys --id smoke --role admin)
key=$(printf '%s\n' "$made" | sed -n '2p' | tr -d ' ')
entry=$(printf '%s\n' "$made" | sed -n '4p' | tr -d ' ')
docker run -d --name fl-smoke-auth --network host \
  -e PORT=8001 -e FRAUDLENS_REDIS_URL=redis://localhost:6379/3 \
  -e FRAUDLENS_AUTH_REQUIRED=true -e FRAUDLENS_API_KEYS="$entry" \
  -e FRAUDLENS_OPTIMIZATIONS="$opts" "$image" > /dev/null
wait_ready 8001 fl-smoke-auth
code() { curl -s -o /dev/null -w '%{http_code}' "$@"; }
for path in /v1/audit /v1/transactions /v1/cases; do
  got=$(code "localhost:8001$path")
  case $got in
    401|403) ;;
    *) echo "::error::with auth on, $path without a key answered $got"; exit 1 ;;
  esac
done
got=$(code -X POST localhost:8001/v1/score -H 'content-type: application/json' \
  -d '{"transaction_id": 7, "amount": 49.5, "user_key": "demo-regular"}')
case $got in
  401|403) ;;
  *) echo "::error::with auth on, /v1/score without a key answered $got"; exit 1 ;;
esac
got=$(code localhost:8001/v1/audit -H "Authorization: Bearer $key")
[ "$got" = 200 ] || { echo "::error::with auth on, the admin key got $got from /v1/audit"; exit 1; }
echo "auth on: unkeyed calls refused, admin key accepted"

{
  echo "### API image $image"
  echo ""
  echo "| Measure | Value |"
  echo "|---|---|"
  echo "| Image size | $(docker image inspect "$image" --format '{{.Size}}' | awk '{printf "%.0f MB", $1 / 1e6}') |"
  echo "| Container start to /ready (warm runner) | $(python3 -c "import sys; print(f'{float(sys.argv[2]) - float(sys.argv[1]):.1f} s')" "$started" "$ready") |"
  echo "| Memory after 200 scores | $memory |"
  echo "| Auth on: unkeyed calls refused, key accepted | yes |"
} >> "$summary"
