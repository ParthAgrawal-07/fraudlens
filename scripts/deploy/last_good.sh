#!/usr/bin/env bash
# Find the image to go back to if a deploy fails (FL-85): IMAGE:latest, which the workflows
# move only after a deploy passed its checks.
#
#   scripts/deploy/last_good.sh ghcr.io/owner/fraudlens-api >> "$GITHUB_ENV"
#
# Prints ROLLBACK_REF and ROLLBACK_BUILD (the git commit in the image, empty for images
# from before FL-79), or both empty when nothing was ever deployed.
set -euo pipefail

image=${1:?usage: last_good.sh IMAGE}
if docker pull --quiet "$image:latest" > /dev/null 2>&1; then
  build=$(docker image inspect "$image:latest" \
    --format '{{range .Config.Env}}{{println .}}{{end}}' | sed -n 's/^FRAUDLENS_BUILD_SHA=//p')
  echo "ROLLBACK_REF=$image:latest"
  echo "ROLLBACK_BUILD=$build"
else
  echo "no $image:latest yet; a failed deploy cannot be rolled back" >&2
  echo "ROLLBACK_REF="
  echo "ROLLBACK_BUILD="
fi
