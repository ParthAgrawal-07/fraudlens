"""The pages' CSS and JavaScript as files of their own (FL-92, ADR-0033).

Each file's address holds a hash of its content, so a browser or a CDN may keep it for a
year and a changed file is a new address. A page names only the files it needs: the demo
never downloads the dashboard's code.

With ``FRAUDLENS_ASSET_CDN`` the pages point at copies of the same files on a CDN. The
browser checks each one against the hash in the page, and when one is missing, altered or
unreachable the page loads itself again with this service's own files.
"""

from __future__ import annotations

import base64
import hashlib
from dataclasses import dataclass
from html import escape
from pathlib import Path

from fastapi import FastAPI, Response

MEDIA_TYPES = {".css": "text/css; charset=utf-8", ".js": "text/javascript; charset=utf-8"}
#: The query a page is asked for with to use this service's files, not the CDN's.
OWN = "own"
#: Loads the page again with our own files when one from the CDN is refused or missing. A
#: listener and not an attribute on each tag, because a page's policy allows scripts by hash.
_FALLBACK = (
    "<script>addEventListener('error',e=>{if(e.target.integrity)"
    f"location.replace('?assets={OWN}')}},true)</script>"
)
FOREVER = "public, max-age=31536000, immutable"


@dataclass(frozen=True, slots=True)
class Asset:
    name: str
    body: bytes
    media_type: str

    @property
    def path(self) -> str:
        return f"/assets/{hashlib.sha256(self.body).hexdigest()[:16]}/{self.name}"

    @property
    def integrity(self) -> str:
        return "sha384-" + base64.b64encode(hashlib.sha384(self.body).digest()).decode()


ASSETS: dict[str, Asset] = {
    file.name: Asset(file.name, file.read_bytes(), MEDIA_TYPES[file.suffix])
    for file in sorted((Path(__file__).parent / "static").iterdir())
    if file.suffix in MEDIA_TYPES
}


def cdn_base(template: str, build: str) -> str:
    """The CDN folder for this build, or "" without one. ``{build}`` in ``template`` is the
    git commit, so an image never links to files of another version; an image that does not
    know its commit uses its own files."""
    if not template or ("{build}" in template and not build):
        return ""
    if not template.startswith("https://"):
        raise ValueError("FRAUDLENS_ASSET_CDN must start with https://")
    if any(c in " ;,'\"" for c in template):  # it is named in the pages' security policy
        raise ValueError("FRAUDLENS_ASSET_CDN must be a plain address")
    return template.replace("{build}", build).rstrip("/") + "/"


def asset_tags(*names: str, cdn: str = "") -> str:
    """The ``<link>`` and ``<script>`` tags for a page's files, in order."""
    tags = [_tag(ASSETS[name], cdn) for name in names]
    return "\n".join([_FALLBACK, *tags] if cdn else tags)


def _tag(asset: Asset, cdn: str) -> str:
    checked = ""
    address = asset.path
    if cdn:
        address = cdn + asset.name
        checked = f' integrity="{asset.integrity}" crossorigin="anonymous"'
    if asset.name.endswith(".css"):
        return f'<link rel="stylesheet" href="{escape(address)}"{checked}>'
    return f'<script defer src="{escape(address)}"{checked}></script>'


def add_asset_route(app: FastAPI) -> None:
    @app.get("/assets/{digest}/{name}", include_in_schema=False)
    def page_file(digest: str, name: str) -> Response:
        """A page file. While a deploy replaces instances, a page from one version can ask
        the other for its file: it gets that version's file, which nobody may keep."""
        asset = ASSETS.get(name)
        if asset is None:
            return Response(status_code=404)
        current = asset.path == f"/assets/{digest}/{name}"
        return Response(
            asset.body,
            media_type=asset.media_type,
            headers={"Cache-Control": FOREVER if current else "no-store"},
        )
