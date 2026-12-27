"""The pages' CSS and JavaScript as cacheable files, with or without a CDN (FL-92)."""

from __future__ import annotations

import base64
import hashlib
import re

import pytest
from fastapi.testclient import TestClient

from fraudlens.api.app import create_app
from fraudlens.api.assets import ASSETS, FOREVER, asset_tags, cdn_base
from tests.serving.conftest import ServiceFactory

CDN = "https://cdn.example/fraudlens@abc/"


def test_every_file_a_page_names_is_served_and_kept(make_service: ServiceFactory) -> None:
    with TestClient(create_app(make_service)) as client:
        for path in ("/", "/dashboard"):
            page = client.get(path)
            assert page.headers["cache-control"] == "no-cache"
            files = re.findall(r'(?:src|href)="(/assets/[^"]+)"', page.text)
            assert {f.rsplit(".", 1)[1] for f in files} == {"css", "js"}
            for file in files:
                answer = client.get(file)
                assert answer.status_code == 200, file
                assert answer.headers["cache-control"] == FOREVER
                assert answer.headers["content-type"].startswith(
                    "text/css" if file.endswith(".css") else "text/javascript"
                )
        assert client.get("/assets/0000/nothing.js").status_code == 404
        assert client.get("/assets/0000/..%2Fdashboard.html").status_code == 404


def test_a_page_of_another_version_gets_a_file_nobody_keeps(make_service: ServiceFactory) -> None:
    with TestClient(create_app(make_service)) as client:
        answer = client.get("/assets/0123456789abcdef/landing.js")
        assert answer.status_code == 200
        assert answer.headers["cache-control"] == "no-store"


def test_cdn_tags_carry_the_hash_of_the_file(make_service: ServiceFactory) -> None:
    with TestClient(create_app(make_service, asset_cdn=CDN)) as client:
        page = client.get("/").text
        body = ASSETS["landing.js"].body
        digest = base64.b64encode(hashlib.sha384(body).digest()).decode()
        assert f'src="{CDN}landing.js" integrity="sha384-{digest}" crossorigin="anonymous"' in page
        own = client.get("/?assets=own").text
        assert CDN not in own
        assert ASSETS["landing.js"].path in own
    assert "integrity" not in asset_tags("landing.js")


def test_the_cdn_folder_follows_the_build() -> None:
    template = "https://cdn.example/gh/me/repo@{build}/static/"
    assert cdn_base(template, "abc") == "https://cdn.example/gh/me/repo@abc/static/"
    assert cdn_base(template, "") == ""  # an image that does not know its commit
    assert cdn_base("", "abc") == ""
    assert cdn_base("https://cdn.example/static", "") == "https://cdn.example/static/"
    with pytest.raises(ValueError, match="https"):
        cdn_base("http://cdn.example/", "abc")
