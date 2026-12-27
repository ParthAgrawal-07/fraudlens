"""Make a second factor: ``python -m fraudlens.api.second_factor --id alice`` (FL-94).

Prints the secret once, for the person's authenticator app, and the ``id:secret`` entry to
add to ``FRAUDLENS_TOTP_SECRETS``.
"""

from __future__ import annotations

import argparse
import sys

from fraudlens.core.access import KEY_ID
from fraudlens.core.twostep import enrolment_uri, new_secret


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--id", required=True, help="the key's id in FRAUDLENS_API_KEYS")
    args = parser.parse_args(argv)
    if not KEY_ID.fullmatch(args.id):
        parser.error("--id must be 1-32 lower-case letters, digits, - or _")
    secret = new_secret()
    sys.stdout.write(
        f"Add this to an authenticator app (time-based, 6 digits), by hand or as a link:\n"
        f"  {secret}\n  {enrolment_uri(args.id, secret)}\n"
        f"Add this entry to FRAUDLENS_TOTP_SECRETS (comma separated), and keep it secret:\n"
        f"  {args.id}:{secret}\n"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
