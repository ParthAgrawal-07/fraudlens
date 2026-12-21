# syntax=docker/dockerfile:1.7
# FraudLens scoring API (FL-18, FL-22): serving dependencies only, non-root, model baked in.
#
#   make bundle && make image                  # bundle/ from the MLflow registry
#   docker build --build-arg BUNDLE=build/bundle -t fraudlens-api .   # any other bundle folder
#
# The release workflow (.github/workflows/release.yml) builds this image with the bundle
# attached to a GitHub release and pushes it to GHCR for Render (FL-22, ADR-0018).
#
# The image holds no training stack (PyTorch, LightGBM, MLflow, the Kaggle client): the
# lock file's `train` and `dev` groups are left out with --no-default-groups.

ARG PYTHON_IMAGE=python:3.12-slim-bookworm

FROM ${PYTHON_IMAGE} AS build
COPY --from=ghcr.io/astral-sh/uv:0.11 /uv /bin/uv
ENV UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy \
    UV_PYTHON_DOWNLOADS=never \
    UV_PROJECT_ENVIRONMENT=/opt/venv
WORKDIR /src
COPY pyproject.toml uv.lock ./
RUN --mount=type=cache,target=/root/.cache/uv \
    uv sync --frozen --no-default-groups --no-install-project
COPY README.md LICENSE ./
COPY src ./src
RUN --mount=type=cache,target=/root/.cache/uv \
    uv sync --frozen --no-default-groups --no-editable

FROM ${PYTHON_IMAGE}
ARG BUNDLE=bundle
# FL-79: the git commit this image was built from; /health reports it as "build".
ARG GIT_SHA=""
RUN groupadd --system --gid 10001 fraudlens \
    && useradd --system --uid 10001 --gid fraudlens --no-create-home --shell /usr/sbin/nologin fraudlens
COPY --from=build /opt/venv /opt/venv
COPY --chown=root:root ${BUNDLE}/ /app/bundle/
ENV PATH=/opt/venv/bin:$PATH \
    PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    FRAUDLENS_BUNDLE_DIR=/app/bundle \
    FRAUDLENS_REDIS_URL=redis://redis:6379/0 \
    FRAUDLENS_BUILD_SHA=${GIT_SHA} \
    OMP_NUM_THREADS=1
WORKDIR /app
USER 10001:10001
EXPOSE 8000
# PORT: Render (FL-22) and other hosts set it; 8000 otherwise.
HEALTHCHECK --interval=10s --timeout=3s --start-period=20s --retries=3 \
    CMD ["python", "-c", "import os, urllib.request; urllib.request.urlopen(f\"http://127.0.0.1:{os.environ.get('PORT', '8000')}/health\", timeout=2)"]
CMD ["sh", "-c", "exec uvicorn fraudlens.bootstrap:build_app --factory --host 0.0.0.0 --port \"${PORT:-8000}\" --no-access-log --timeout-graceful-shutdown 10"]
