"""Redis for the integration tests.

``fake_redis`` is an in-process fakeredis server (with Lua), so these tests run anywhere.
``redis_url`` is a real Redis: ``FRAUDLENS_TEST_REDIS_URL`` when set, otherwise a
Testcontainers ``redis:7-alpine`` container; tests that need it are skipped when neither
is available (no Docker daemon), and run in CI where Docker is.
"""

from __future__ import annotations

import os
from collections.abc import Iterator

import fakeredis
import pytest

REDIS_IMAGE = "redis:7-alpine"


@pytest.fixture
def fake_redis() -> fakeredis.FakeRedis:
    return fakeredis.FakeRedis(decode_responses=True)


def _docker_available() -> bool:
    try:
        import docker  # noqa: PLC0415

        docker.from_env().ping()
    except Exception:
        return False
    return True


@pytest.fixture(scope="session")
def redis_url() -> Iterator[str]:
    url = os.environ.get("FRAUDLENS_TEST_REDIS_URL")
    if url:
        yield url
        return
    if not _docker_available():
        pytest.skip("no Docker daemon and no FRAUDLENS_TEST_REDIS_URL; real-Redis test skipped")
    from testcontainers.community.redis import RedisContainer  # noqa: PLC0415

    with RedisContainer(REDIS_IMAGE) as container:
        host = container.get_container_host_ip()
        port = container.get_exposed_port(container.port)
        yield f"redis://{host}:{port}/0"
