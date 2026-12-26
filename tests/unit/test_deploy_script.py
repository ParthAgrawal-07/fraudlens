"""scripts/deploy/render_deploy.sh against a pretend Render (FL-85)."""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import threading
from collections.abc import Iterator
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlsplit

import pytest

SCRIPT = Path(__file__).resolve().parents[2] / "scripts" / "deploy" / "render_deploy.sh"
OLD, NEW = "a" * 40, "b" * 40
pytestmark = pytest.mark.skipif(
    not all(map(shutil.which, ("bash", "curl", "python3"))), reason="needs bash, curl and python3"
)


class Render(ThreadingHTTPServer):
    """Runs whichever image the hook names; ``broken`` builds start but are never ready."""

    def __init__(self) -> None:
        super().__init__(("127.0.0.1", 0), Handler)
        self.images = {"img:latest": OLD, "img:new": NEW}
        self.live = OLD
        self.deployed: list[str] = []
        self.broken: set[str] = set()  # starts, but /ready says 503
        self.dead: set[str] = set()  # never replaces the running build
        self.open_routes = False


class Handler(BaseHTTPRequestHandler):
    server: Render

    def do_POST(self) -> None:
        image = parse_qs(urlsplit(self.path).query)["imgURL"][0]
        self.server.deployed.append(image)
        if self.server.images[image] not in self.server.dead:
            self.server.live = self.server.images[image]
        self._answer(200, {})

    def do_GET(self) -> None:
        if self.path == "/health":
            self._answer(200, {"status": "ok", "build": self.server.live})
        elif self.path == "/ready":
            self._answer(503 if self.server.live in self.server.broken else 200, {})
        else:
            self._answer(200 if self.server.open_routes else 401, {})

    def _answer(self, status: int, body: dict[str, str]) -> None:
        payload = json.dumps(body).encode()
        self.send_response(status)
        self.send_header("content-length", str(len(payload)))
        self.end_headers()
        self.wfile.write(payload)

    def log_message(self, *args: object) -> None:
        pass


@pytest.fixture
def render() -> Iterator[Render]:
    server = Render()
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    yield server
    server.shutdown()
    server.server_close()


def _deploy(render: Render, *args: str, hook: bool = True) -> subprocess.CompletedProcess[str]:
    url = f"http://127.0.0.1:{render.server_port}"
    env = {**os.environ, "NO_PROXY": "127.0.0.1", "no_proxy": "127.0.0.1"}
    env |= {"WAIT_TRIES": "2", "WAIT_SECONDS": "0"}
    env.pop("GITHUB_STEP_SUMMARY", None)
    env.pop("RENDER_DEPLOY_HOOK_URL", None)
    if hook:
        env["RENDER_DEPLOY_HOOK_URL"] = f"{url}/deploy/srv-1?key=s3cret"
    command = ["bash", str(SCRIPT), "img:new", url, NEW, *args]
    result = subprocess.run(  # noqa: S603 - our own script
        command, env=env, capture_output=True, text=True, timeout=60, check=False
    )
    assert "s3cret" not in result.stdout + result.stderr
    return result


def test_a_healthy_deploy_passes_and_stays(render: Render) -> None:
    result = _deploy(render, "img:latest", OLD)
    assert result.returncode == 0, result.stdout + result.stderr
    assert render.deployed == ["img:new"]
    assert render.live == NEW


@pytest.mark.parametrize("fault", ["broken", "dead"])
def test_a_deploy_that_does_not_come_up_is_rolled_back(render: Render, fault: str) -> None:
    getattr(render, fault).add(NEW)
    result = _deploy(render, "img:latest", OLD)
    assert result.returncode == 1
    assert render.deployed == ["img:new", "img:latest"]
    assert render.live == OLD
    assert "rolled back" in result.stdout


def test_the_rollback_works_without_knowing_the_old_build(render: Render) -> None:
    render.broken.add(NEW)
    result = _deploy(render, "img:latest", "")
    assert result.returncode == 1
    assert render.live == OLD
    assert "rolled back" in result.stdout


def test_a_failed_rollback_says_so(render: Render) -> None:
    render.broken |= {OLD, NEW}
    result = _deploy(render, "img:latest", OLD)
    assert result.returncode == 1
    assert "the rollback is not ready either" in result.stdout


@pytest.mark.parametrize("args", [(), ("img:latest", NEW)])
def test_without_an_earlier_image_it_only_fails(render: Render, args: tuple[str, ...]) -> None:
    render.broken.add(NEW)
    result = _deploy(render, *args)
    assert result.returncode == 1
    assert render.deployed == ["img:new"]
    assert "no earlier image" in result.stdout


def test_open_investigation_routes_fail_without_a_rollback(render: Render) -> None:
    render.open_routes = True
    result = _deploy(render, "img:latest", OLD)
    assert result.returncode == 1
    assert render.deployed == ["img:new"]
    assert "FRAUDLENS_AUTH_REQUIRED" in result.stdout


def test_without_a_hook_it_does_nothing(render: Render) -> None:
    assert _deploy(render, "img:latest", OLD, hook=False).returncode == 0
    assert render.deployed == []
