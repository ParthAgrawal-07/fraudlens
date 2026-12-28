"""Which scripts, styles and addresses a page may use (FL-99, ADR-0039).

The dashboard keeps an API key or a session in the browser tab, so a script that got into a
page could read it. A page therefore names what may run on it: its own files, and the inline
scripts it was sent with, by their hash. Everything else is refused by the browser. An answer
that is no page may load nothing at all.
"""

from __future__ import annotations

import base64
import hashlib
import re

from fastapi import FastAPI
from fastapi.openapi.docs import get_redoc_html, get_swagger_ui_html
from fastapi.responses import HTMLResponse

HEADER = "Content-Security-Policy"
#: No other site may frame the answer, and nothing in it may send a form or move its links.
_CLOSED = "default-src 'none'; base-uri 'none'; form-action 'none'; frame-ancestors 'none'"
#: For everything that is not a page: JSON, files, refusals.
NOTHING = _CLOSED
_INLINE = re.compile(r"<script>(.*?)</script>", re.DOTALL)
_NPM = "https://cdn.jsdelivr.net/npm/"
#: Where FastAPI's documentation pages load their own code from.
SWAGGER, REDOC = _NPM + "swagger-ui-dist@5/", _NPM + "redoc@2/bundles/"


def page_policy(html: str, *, files: str = "", styles: str = "", more: str = "") -> str:
    """The policy of one page. ``files`` is a folder elsewhere with its scripts and styles:
    that folder, not the whole host, which on a public CDN anyone can publish to."""
    hashes = " ".join(
        f"'sha256-{base64.b64encode(hashlib.sha256(code.encode()).digest()).decode()}'"
        for code in _INLINE.findall(html)
    )
    rules = [
        _CLOSED,
        " ".join(filter(None, ["script-src 'self'", hashes, files])),
        " ".join(filter(None, ["style-src 'self'", files, styles])),
        "img-src 'self' data:",
        "connect-src 'self'",
        more,
    ]
    return "; ".join(filter(None, rules))


def add_docs_routes(app: FastAPI) -> None:
    """``/docs`` and ``/redoc`` as FastAPI serves them, each with its policy. Swagger UI and
    ReDoc write their styles into the page, so inline styles (not scripts) are allowed there."""
    openapi = app.openapi_url or "/openapi.json"
    swagger = get_swagger_ui_html(
        openapi_url=openapi, title=f"{app.title} · API docs", swagger_favicon_url="data:,"
    )
    redoc = get_redoc_html(
        openapi_url=openapi,
        title=f"{app.title} · API reference",
        redoc_favicon_url="data:,",
        with_google_fonts=False,
    )
    inline = "'unsafe-inline'"
    for path, page, files, more in (
        ("/docs", swagger, SWAGGER, ""),
        ("/redoc", redoc, REDOC, "worker-src blob:"),
    ):
        html = bytes(page.body).decode()
        policy = page_policy(html, files=files, styles=inline, more=more)
        _add_page(app, path, html, policy)


def _add_page(app: FastAPI, path: str, html: str, policy: str) -> None:
    @app.get(path, include_in_schema=False, response_class=HTMLResponse)
    def documentation() -> HTMLResponse:
        return HTMLResponse(html, headers={HEADER: policy})
