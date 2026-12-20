"""Render the analyst dashboard from packaged assets (FL-75)."""

from pathlib import Path

_ASSETS = Path(__file__).parent
_PAGE = (
    (_ASSETS / "dashboard.html")
    .read_text(encoding="utf-8")
    .replace("__STYLE__", (_ASSETS / "dashboard.css").read_text(encoding="utf-8"))
    .replace("__SCRIPT__", (_ASSETS / "dashboard.js").read_text(encoding="utf-8"))
)


def dashboard_page(*, needs_key: bool = False) -> str:
    return _PAGE.replace("__KEY_HIDDEN__", "" if needs_key else "hidden")
