"""Render the standalone scoring demo from packaged assets."""

from html import escape
from pathlib import Path

from fraudlens.core.demo import DEMO_CUSTOMERS

_ASSETS = Path(__file__).parent
_PAGE = (
    (_ASSETS / "landing.html")
    .read_text(encoding="utf-8")
    .replace("__STYLE__", (_ASSETS / "landing.css").read_text(encoding="utf-8"))
    .replace("__SCRIPT__", (_ASSETS / "landing.js").read_text(encoding="utf-8"))
)


def landing_page(
    model_version: str | None, *, seeded: bool = False, needs_key: bool = False
) -> str:
    options = "".join(
        f'<option value="{escape(c.user_key)}" data-description="{escape(c.description)}" '
        f'data-product="{escape(c.product_key)}" data-merchant="{escape(c.merchant_key)}">'
        f"{escape(c.user_key.removeprefix('demo-').replace('-', ' ').capitalize())}</option>"
        for c in DEMO_CUSTOMERS
    )
    message = "Synthetic history was seeded." if seeded else "Demo history may be empty."
    return (
        _PAGE.replace("__OPTIONS__", options)
        .replace("__SEED__", message)
        .replace("__MODEL__", escape(model_version or "loading"))
        .replace("__KEY_HIDDEN__", "" if needs_key else "hidden")
    )
