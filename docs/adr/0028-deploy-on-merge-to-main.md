# ADR 0028 · Deploy every passing push to main

## Context

Until now Render only changed when a GitHub release was published (ADR 0018): the
release workflow built the image from the tag with the release's model bundle and called
the Render deploy hook. Merged work waited for someone to cut a release, so `main` and
the live demo drifted apart (FL-72 to FL-77 were merged but not live). The API image
needs two things: the code, and a model bundle that is trained on the real data and only
ever published as a release asset.

## Decision

- **A second workflow, `deploy.yml`, runs when CI passes on a push to `main`**
  (`workflow_run` on CI, conclusion `success`, event `push`). A failing or cancelled CI
  run deploys nothing. A run whose commit is no longer the tip of `main` skips itself;
  the newer commit's own CI run deploys.
- **Code from the commit, model from the newest release.** The image is built from the
  commit with the bundle of the newest published release (`scripts/deploy/fetch_bundle.sh
  latest`), tagged `main-<12-char sha>` and `latest`. A manual run can pin another
  release's bundle. Shipping a new model is still a release.
- **Same gate as a release.** `scripts/deploy/smoke_image.sh` runs the image against
  Redis: readiness, the landing page and 200 scores for a seeded demo customer, then the
  same image with `FRAUDLENS_AUTH_REQUIRED=true` and a throwaway admin key, which must
  refuse unkeyed calls to `/v1/score`, `/v1/audit`, `/v1/transactions` and `/v1/cases`
  and accept the key. Both workflows call the same scripts.
- **Deploy by tag, then check from outside.** `scripts/deploy/render_deploy.sh` calls the
  deploy hook with `imgURL` set to the new tag, then waits (up to 15 minutes, for a
  sleeping free instance) until `/health` reports the commit (`build`, from the
  Dockerfile's `GIT_SHA` build argument), and fails the run if `/v1/audit` or
  `/v1/transactions` answer without a key. A red run is the signal that the service is
  serving investigation data openly.
- **One queue.** Both workflows use the `render-deploy` concurrency group without
  cancelling, so a release and a merge never deploy at the same time.
- **Off until the secret is set.** Without `RENDER_DEPLOY_HOOK_URL` both workflows only
  push the image, as before.

## Alternatives

- **Render's own auto-deploy** builds from the repository on every commit. The model
  bundle is not in the repository, and an image-backed service does not watch a registry
  tag, so this would need the bundle committed or fetched at build time on Render.
- **Retagging `latest` and letting Render pull it** needs a deploy call anyway, and gives
  no record of which commit is live.
- **The Render API with an API key** could also wait for the deploy's status. The deploy
  hook is already the release path and holds less power if it leaks (it can only deploy
  this service); `/health` tells us what is live.
- **Refusing to deploy until auth is confirmed on Render.** The current v1.0.0 build has no
  auth routes, so the live service cannot be asked before the first deploy. The order of
  setup steps in the README, and the check after every deploy, cover this.

## Consequences

Merging to `main` is now releasing code: a passing merge is live a few minutes later.
Before the deploy hook secret is set, the Render service needs `FRAUDLENS_API_KEYS`,
`FRAUDLENS_AUTH_REQUIRED=true` and `FRAUDLENS_TRUST_PROXY_HEADERS=true`, or the first
deploy serves the dashboard's data without a key (the run then fails, after the fact).
`latest` on GHCR now means "what is deployed", not "the newest release". A release whose
code is older than `main` rolls the service back to that code until the next merge.
Bundle format changes must stay compatible with the newest release's bundle, or the
smoke test fails and nothing deploys until a new release ships a matching bundle.

## Update (FL-85): a broken deploy rolls itself back

A deploy that never became healthy used to turn the run red and stay live. Now
`render_deploy.sh` also needs `/ready` to answer 200 (model loaded, Redis reachable), and
if the new build does not get there in 15 minutes it deploys the last good image, waits
until that one is ready, and still fails the run so someone looks. The last good image is
`:latest`: both workflows now move that tag only after a deploy passed its checks. An open
investigation endpoint still only fails the run, because an older image would run with the
same Render settings.

Rolling back on live metrics (error rate or p95 after a deploy) would need something that
watches the metrics around the clock; Render's free plan has nowhere to run it.
