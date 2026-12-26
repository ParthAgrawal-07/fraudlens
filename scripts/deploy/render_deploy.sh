#!/usr/bin/env bash
# Ask Render to run an image, check what went live, and go back if it is broken
# (FL-22, FL-79, FL-85).
#
#   RENDER_DEPLOY_HOOK_URL=... scripts/deploy/render_deploy.sh IMAGE_REF \
#     [SERVICE_URL [BUILD [ROLLBACK_REF [ROLLBACK_BUILD]]]]
#
# Without RENDER_DEPLOY_HOOK_URL it does nothing (the image is only pushed). With
# SERVICE_URL and BUILD it waits until SERVICE_URL/health reports BUILD (the git commit
# the image was built from) and SERVICE_URL/ready answers 200 (model loaded, Redis
# reachable). If that does not happen in time it deploys ROLLBACK_REF, the last image that
# passed this check, waits for it, and fails the run.
#
# It then fails if the investigation endpoints answer without a key: that means
# FRAUDLENS_AUTH_REQUIRED is not on in Render (ADR-0023, ADR-0028). An older image would
# run with the same settings, so this does not roll back.
#
# WAIT_TRIES and WAIT_SECONDS (90 and 10: 15 minutes, for free instances that sleep) set
# how long it waits for each deploy.
set -euo pipefail

ref=${1:?usage: render_deploy.sh IMAGE_REF [SERVICE_URL [BUILD [ROLLBACK_REF [ROLLBACK_BUILD]]]]}
url=${2:-}
build=${3:-}
rollback_ref=${4:-}
rollback_build=${5:-}
summary=${GITHUB_STEP_SUMMARY:-/dev/null}
hook=${RENDER_DEPLOY_HOOK_URL:-}
tries=${WAIT_TRIES:-90}
pause=${WAIT_SECONDS:-10}

if [ -z "$hook" ]; then
  echo "RENDER_DEPLOY_HOOK_URL is not set; pushed the image only." | tee -a "$summary"
  exit 0
fi

# deploy IMAGE_REF: call the hook with it.
deploy() {
  local image status
  image=$(python3 -c "import sys, urllib.parse; print(urllib.parse.quote(sys.argv[1], safe=''))" "$1")
  # The hook URL is a secret: never print it, and keep curl from echoing it on errors.
  status=$(curl -sS --max-time 60 -o /dev/null -w '%{http_code}' -X POST "${hook}&imgURL=${image}" 2> /dev/null || echo 000)
  case $status in
    200|201) echo "Asked Render to deploy $1." | tee -a "$summary" ;;
    202) echo "Render queued $1 behind a deploy in progress." | tee -a "$summary" ;;
    *) echo "::error::Render's deploy hook answered HTTP $status for $1"; return 1 ;;
  esac
}

# wait_live BUILD: until /health reports BUILD and /ready answers 200. Leaves what it saw
# in $live and $ready. An empty BUILD accepts any build but the one being replaced.
live=""
ready=""
wait_live() {
  local wanted=$1
  for _ in $(seq "$tries"); do
    live=$(curl -fsS --max-time 30 "$url/health" 2> /dev/null \
      | python3 -c "import json, sys; print(json.load(sys.stdin).get('build', ''))" 2> /dev/null || true)
    if [ "$live" = "$wanted" ] || { [ -z "$wanted" ] && [ "$live" != "$build" ]; }; then
      ready=$(curl -s -o /dev/null -w '%{http_code}' --max-time 30 "$url/ready" || true)
      [ "$ready" = 200 ] && return 0
    fi
    sleep "$pause"
  done
  return 1
}

deploy "$ref"
if [ -z "$url" ] || [ -z "$build" ]; then
  exit 0
fi

if ! wait_live "$build"; then
  if [ "$live" = "$build" ]; then
    why="$url runs $build but /ready answers $ready"
  else
    why="$url/health reports build '${live:-none}', not $build"
  fi
  if [ -z "$rollback_ref" ] || [ "$rollback_build" = "$build" ]; then
    echo "::error::the deploy failed: $why. There is no earlier image to go back to." | tee -a "$summary"
    exit 1
  fi
  echo "The deploy failed: $why. Rolling back to $rollback_ref." | tee -a "$summary"
  deploy "$rollback_ref"
  if wait_live "$rollback_build"; then
    echo "::error::$ref did not become healthy; rolled back to ${live:-the previous build}, which is ready" | tee -a "$summary"
  else
    echo "::error::$ref did not become healthy and the rollback is not ready either: build '${live:-none}', /ready ${ready:-unanswered}" | tee -a "$summary"
  fi
  exit 1
fi
echo "$url is serving $build and is ready." | tee -a "$summary"

for path in /v1/audit /v1/transactions; do
  got=$(curl -s -o /dev/null -w '%{http_code}' --max-time 30 "$url$path" || true)
  case $got in
    401|403) ;;
    *)
      echo "::error::$url$path answered $got without a key: set FRAUDLENS_API_KEYS and FRAUDLENS_AUTH_REQUIRED=true on the Render service (ADR-0023)" | tee -a "$summary"
      exit 1
      ;;
  esac
done
echo "Investigation endpoints refuse calls without a key." | tee -a "$summary"
