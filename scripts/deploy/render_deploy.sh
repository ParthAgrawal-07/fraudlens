#!/usr/bin/env bash
# Ask Render to run an image, then check what went live (FL-22, FL-79).
#
#   RENDER_DEPLOY_HOOK_URL=... scripts/deploy/render_deploy.sh IMAGE_REF [SERVICE_URL [BUILD]]
#
# Without RENDER_DEPLOY_HOOK_URL it does nothing (the image is only pushed). With
# SERVICE_URL and BUILD it waits until SERVICE_URL/health reports BUILD (the git commit
# the image was built from), then fails if the investigation endpoints answer without a
# key: that means FRAUDLENS_AUTH_REQUIRED is not on in Render (ADR-0023, ADR-0028).
set -euo pipefail

ref=${1:?usage: render_deploy.sh IMAGE_REF [SERVICE_URL [BUILD]]}
url=${2:-}
build=${3:-}
summary=${GITHUB_STEP_SUMMARY:-/dev/null}
hook=${RENDER_DEPLOY_HOOK_URL:-}

if [ -z "$hook" ]; then
  echo "RENDER_DEPLOY_HOOK_URL is not set; pushed the image only." | tee -a "$summary"
  exit 0
fi

image=$(python3 -c "import sys, urllib.parse; print(urllib.parse.quote(sys.argv[1], safe=''))" "$ref")
# The hook URL is a secret: never print it, and keep curl from echoing it on errors.
status=$(curl -sS -o /dev/null -w '%{http_code}' -X POST "${hook}&imgURL=${image}" 2> /dev/null || echo 000)
case $status in
  200|201) echo "Asked Render to deploy $ref." | tee -a "$summary" ;;
  202) echo "Render queued $ref behind a deploy in progress." | tee -a "$summary" ;;
  *) echo "::error::Render's deploy hook answered HTTP $status for $ref"; exit 1 ;;
esac

if [ -z "$url" ] || [ -z "$build" ]; then
  exit 0
fi

# Free instances sleep and a deploy takes a few minutes: wait up to 15 minutes.
live=""
for _ in $(seq 90); do
  live=$(curl -fsS --max-time 30 "$url/health" 2> /dev/null \
    | python3 -c "import json, sys; print(json.load(sys.stdin).get('build', ''))" 2> /dev/null || true)
  [ "$live" = "$build" ] && break
  sleep 10
done
if [ "$live" != "$build" ]; then
  echo "::error::after 15 minutes $url/health reports build '${live:-none}', not $build"
  exit 1
fi
echo "$url is serving $build." | tee -a "$summary"

for path in /v1/audit /v1/transactions; do
  got=$(curl -s -o /dev/null -w '%{http_code}' --max-time 30 "$url$path")
  case $got in
    401|403) ;;
    *)
      echo "::error::$url$path answered $got without a key: set FRAUDLENS_API_KEYS and FRAUDLENS_AUTH_REQUIRED=true on the Render service (ADR-0023)" | tee -a "$summary"
      exit 1
      ;;
  esac
done
echo "Investigation endpoints refuse calls without a key." | tee -a "$summary"
