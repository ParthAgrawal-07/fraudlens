"""Make a webhook secret: ``python -m fraudlens.api.webhook_secret`` (FL-95)."""

from __future__ import annotations

import sys

from fraudlens.core.webhooks import new_secret


def main() -> int:
    sys.stdout.write(
        "Give this to the payment provider, and add it to FRAUDLENS_WEBHOOK_SECRETS "
        f"(comma separated). Keep it secret:\n  {new_secret()}\n"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
