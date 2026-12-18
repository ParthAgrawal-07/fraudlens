# ADR-0018: Host the demo API on Render's free plan, from a released image

- Status: proposed
- Date: 2026-12-18
- Story: FL-22 (#22)

## Context

FraudLens needs a public URL that scores a transaction, for the Sprint 5 review and for
recruiters. The service is one Python process (FastAPI, ONNX Runtime, about 1 MB of model
files) and one Redis for online features. Traffic is a few people trying it, not
production load. The budget is zero while building; a small paid instance is acceptable
only during placement season. The playbook calls this record ADR-0016; that number is
taken (drift detection), so it is 0018.

Measured on a serving-only environment (`uv sync --no-default-groups`, the image's
dependencies) with the fixture bundle, 2026-12-18:

| Measure | Value |
|---|---|
| Installed dependencies | 341 MB, of which polars' runtime 164 MB and ONNX Runtime 73 MB |
| Process memory after startup and 300 scores | 130 MB resident |
| Process start to `/ready` | about 1 to 3 s (warm disk) |
| p50 / p99 of 200 sequential scores, same machine | 6 ms / 12 ms |

So the API fits Render's free instance (512 MB) with ample headroom. The real bundle has
the same architecture and file sizes, so memory should be close; the release workflow
records the image size and memory on every release.

## Decision

1. **Render, free plan, Singapore region** (closest to India), defined in `render.yaml`:
   the API as an image-backed web service with health check `/ready`, and a free Key
   Value instance reachable only inside the workspace (`ipAllowList: []`). No secrets in
   the file; `FRAUDLENS_REDIS_URL` comes from the Key Value service.
2. **Deploy from a release, not from every commit.** The model bundle is not in git
   (data and model files are kept out on purpose), so Render cannot build it from the
   repository. Instead `make release-bundle` packs `bundle/`, it is attached to a GitHub
   release, and `.github/workflows/release.yml` builds the image from the code at that
   tag with that bundle, smoke-tests it, pushes it to GHCR (free for a public
   repository) and calls the service's Render deploy hook with the new tag. A release is
   the deliberate "this model and this code go live" step; `main` can move without
   touching the demo.
3. **Cold start.** The free instance sleeps after 15 minutes idle. On start the API warms
   every ONNX session once (no Redis writes) and, with `FRAUDLENS_SEED_DEMO=true`, gives
   three invented demo customers a short past, so the first scores read real online
   features. The free Key Value keeps data in memory and may be wiped on restart; that
   is acceptable for a demo, and seeding runs again on the next start.
4. **Key Value settings.** `noeviction`, so feature state is never dropped silently; the
   drift score log is capped at 2,000 entries (`FRAUDLENS_SCORE_LOG_MAXLEN`) to stay well
   inside the free instance's memory.
5. **Placement season:** switch the API to Render's $7/month Starter instance by hand
   (no sleep, so no cold start for a recruiter). Nothing in this repository creates a
   paid resource.

## Alternatives considered

| Option | Why not chosen |
|---|---|
| Render building the Dockerfile from the repository | The bundle is not in git, and committing model files breaks the repository's rule against large or data-derived files. |
| AWS or Azure student credits (App Runner, Container Apps, ECS) | Credits run out and then bill silently; more setup (IAM, registry, networking) for a two-container demo; a managed Redis is not free there. IncidentPilot already shows AWS deployment. |
| Fly.io, Railway | No lasting free tier with a managed Redis comparable to Render's free Key Value. |
| Hugging Face Spaces (Docker) | Free and always on, but no managed Redis; running Redis inside the same container hides the two-service design the project is about. |
| Serverless (Lambda, Cloud Run) | Per-request cold starts with ONNX Runtime and a Redis connection would dominate latency, and Cloud Run needs a separate paid Redis. |

## Consequences

- A demo update needs a release (`make bundle`, `make release-bundle`, `gh release
  create`); the README lists the steps. The GHCR package must be public so Render can
  pull it without credentials.
- The first request after an idle period waits for the instance to wake; the landing
  page says so, and `make probe` measures it.
- Free-plan latency from India adds the network round trip and a fraction of one CPU;
  the numbers above are the process alone. `make probe` gives the end-to-end figures.
- polars is the largest part of the image because the serving path imports shared core
  modules that use it. Memory is far from the limit, so it stays; removing it from the
  serving path is a candidate for the Sprint 6 optimizations.
