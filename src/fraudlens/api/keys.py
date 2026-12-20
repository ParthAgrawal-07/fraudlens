"""Make an API key: ``python -m fraudlens.api.keys --id payments --role scorer`` (FL-72).

Prints the key once (give it to the client) and the ``id:role:sha256`` entry to add to
``FRAUDLENS_API_KEYS``. The key itself is never stored anywhere by FraudLens.
"""

from __future__ import annotations

import argparse
import sys

from fraudlens.core.access import KEY_ID, Role, generate_key, hash_key


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--id", required=True, help="short name of the client, e.g. payments")
    parser.add_argument("--role", required=True, choices=[r.value for r in Role])
    args = parser.parse_args(argv)
    if not KEY_ID.fullmatch(args.id):
        parser.error("--id must be 1-32 lower-case letters, digits, - or _")
    key = generate_key()
    sys.stdout.write(
        f"API key (shown once, give it to the client):\n  {key}\n"
        f"Add this entry to FRAUDLENS_API_KEYS (comma separated):\n"
        f"  {args.id}:{args.role}:{hash_key(key)}\n"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
