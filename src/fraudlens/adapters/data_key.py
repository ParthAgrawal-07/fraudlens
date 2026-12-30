"""Make a key that encrypts stored text: ``python -m fraudlens.adapters.data_key`` (FL-105)."""

from __future__ import annotations

import sys

from fraudlens.adapters.aes_text import new_key


def main() -> int:
    sys.stdout.write(
        "Put this first in FRAUDLENS_DATA_KEYS (comma separated, older keys after it), and keep "
        f"a copy somewhere safe: without it the encrypted notes cannot be read.\n  {new_key()}\n"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
