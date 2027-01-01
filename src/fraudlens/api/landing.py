"""Render the scoring demo from packaged files."""

from html import escape
from pathlib import Path

from fraudlens.api.assets import asset_tags
from fraudlens.core.demo import DEMO_CUSTOMERS

_PAGE = (Path(__file__).parent / "landing.html").read_text(encoding="utf-8")
_FILES = ("ui.css", "landing.css", "ui.js", "commands.js", "landing.js")


def landing_page(
    model_version: str | None, *, seeded: bool = False, needs_key: bool = False, cdn: str = ""
) -> str:
    options = "".join(
        f'<option value="{escape(c.user_key)}" data-description="{escape(c.description)}" '
        f'data-product="{escape(c.product_key)}" data-merchant="{escape(c.merchant_key)}">'
        f"{escape(c.user_key.removeprefix('demo-').replace('-', ' ').capitalize())}</option>"
        for c in DEMO_CUSTOMERS
    )
    message = "Synthetic history was seeded." if seeded else "Demo history may be empty."
    return (
        _PAGE.replace(
            "__ASSETS__",
            asset_tags(*_FILES, cdn=cdn),
        )
        .replace("__OPTIONS__", options)
        .replace("__SEED__", message)
        .replace("__MODEL__", escape(model_version or "loading"))
        .replace("__KEY_HIDDEN__", "" if needs_key else "hidden")
    )
