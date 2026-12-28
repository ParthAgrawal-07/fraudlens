"""The security policy of the pages and of everything else (FL-99, ADR-0039)."""

from __future__ import annotations

import base64
import hashlib
import re

import pytest
from fastapi.testclient import TestClient

from fraudlens.api.app import create_app
from fraudlens.api.assets import cdn_base
from fraudlens.api.csp import HEADER, NOTHING
from tests.serving.conftest import ServiceFactory

CDN = "https://cdn.example/fraudlens@abc/"


def _rules(policy: str) -> dict[str, list[str]]:
    return {name: sources for name, *sources in (rule.split() for rule in policy.split(";"))}


@pytest.mark.parametrize("path", ["/", "/dashboard", "/docs", "/redoc"])
def test_a_page_allows_its_inline_scripts_by_hash_and_no_others(
    make_service: ServiceFactory, path: str
) -> None:
    with TestClient(create_app(make_service, asset_cdn=CDN)) as client:
        page = client.get(path)
        assert page.status_code == 200
        rules = _rules(page.headers[HEADER])
        scripts = set(re.findall(r"<script>(.*?)</script>", page.text, re.DOTALL))
        hashes = {
            f"'sha256-{base64.b64encode(hashlib.sha256(s.encode()).digest()).decode()}'"
            for s in scripts
        }
        assert {s for s in rules["script-src"] if s.startswith("'sha256-")} == hashes
        assert not {"'unsafe-inline'", "'unsafe-eval'", "'unsafe-hashes'"} & set(
            rules["script-src"]
        )
        assert not re.search(r"\son[a-z]+=", page.text)  # a handler in a tag would not run
        for rule in ("default-src", "base-uri", "form-action", "frame-ancestors"):
            assert rules[rule] == ["'none'"]


def test_the_cdn_is_allowed_by_folder_and_only_while_it_is_used(
    make_service: ServiceFactory,
) -> None:
    with TestClient(create_app(make_service, asset_cdn=CDN)) as client:
        rules = _rules(client.get("/dashboard").headers[HEADER])
        assert CDN in rules["script-src"]
        assert CDN in rules["style-src"]
        assert "cdn.example" not in client.get("/dashboard?assets=own").headers[HEADER]
    with pytest.raises(ValueError, match="plain address"):
        cdn_base("https://cdn.example/a; script-src *", "abc")


def test_what_is_no_page_may_load_nothing(make_service: ServiceFactory) -> None:
    with TestClient(create_app(make_service)) as client:
        for path in ("/health", "/v1/cases", "/assets/0000/landing.js", "/missing"):
            answer = client.get(path)
            assert answer.headers.get_list(HEADER) == [NOTHING], path
            assert answer.headers["strict-transport-security"] == "max-age=31536000"
