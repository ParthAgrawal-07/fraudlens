#!/usr/bin/env bash
# Download a release's model bundle into build/bundle and check it (FL-22, FL-79).
#
#   scripts/deploy/fetch_bundle.sh v1.0.0     # a given release
#   scripts/deploy/fetch_bundle.sh latest     # the newest published release
#
# Needs gh with GH_TOKEN. Prints the release tag it used on the last line of stdout.
set -euo pipefail

tag=${1:?usage: fetch_bundle.sh TAG|latest}
if [ "$tag" = latest ]; then
  tag=$(gh api "repos/${GITHUB_REPOSITORY:?}/releases/latest" --jq .tag_name)
fi

rm -rf build/bundle build/fraudlens-bundle.tar.gz
mkdir -p build/bundle
gh release download "$tag" --repo "${GITHUB_REPOSITORY:?}" --pattern fraudlens-bundle.tar.gz --dir build >&2
# Refuse absolute paths and parent-directory entries before unpacking.
if grep -Eq '(^/|(^|/)\.\.(/|$))' <<< "$(tar -tzf build/fraudlens-bundle.tar.gz)"; then
  echo "::error::the bundle archive has unsafe paths" >&2
  exit 1
fi
tar -xzf build/fraudlens-bundle.tar.gz -C build/bundle --no-same-owner
test -f build/bundle/bundle.json && test -f build/bundle/student.onnx
test -f build/bundle/optimized/manifest.json  # make optimize-onnx before make release-bundle
python3 -c "import json; b = json.load(open('build/bundle/bundle.json')); print(json.dumps({k: b.get(k) for k in ('model_name', 'model_version', 'data_version')}))" >&2
echo "$tag"
