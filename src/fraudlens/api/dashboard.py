"""Render the analyst dashboard from packaged files (FL-75)."""

from pathlib import Path

from fraudlens.api.assets import asset_tags

_PAGE = (Path(__file__).parent / "dashboard.html").read_text(encoding="utf-8")
_FILES = ("ui.css", "dashboard.css", "ui.js", "commands.js", "dashboard.js", "tour.js")


def dashboard_page(*, needs_key: bool = False, cdn: str = "") -> str:
    return _PAGE.replace(
        "__ASSETS__",
        asset_tags(*_FILES, cdn=cdn),
    ).replace("__KEY_HIDDEN__", "" if needs_key else "hidden")
