"""``make promote``: move the MLflow alias ``champion`` to the ``candidate`` version (FL-21).

Run it only after ``make ab-analysis`` says *promote* (ADR-0017). ``make promote`` then
rebuilds ``bundle/`` from ``champion``; the old champion keeps its version number, so rolling
back is ``python -m fraudlens.training.promote --version <old>`` and another ``make bundle``.

Usage: ``python -m fraudlens.training.promote [--version N]``
"""

from __future__ import annotations

import argparse
from collections.abc import Sequence

from mlflow.exceptions import MlflowException
from mlflow.tracking import MlflowClient

from fraudlens.config import Settings
from fraudlens.training.distill import REGISTERED_MODEL
from fraudlens.training.retrain import CANDIDATE_ALIAS, CHAMPION_ALIAS


def promote(client: MlflowClient, version: str | None = None) -> tuple[str | None, str]:
    """Point ``champion`` at ``version`` (default: the ``candidate`` alias); return
    ``(previous champion or None, new champion)``."""
    if version is None:
        version = str(client.get_model_version_by_alias(REGISTERED_MODEL, CANDIDATE_ALIAS).version)
    try:
        previous: str | None = str(
            client.get_model_version_by_alias(REGISTERED_MODEL, CHAMPION_ALIAS).version
        )
    except MlflowException:
        previous = None
    client.set_registered_model_alias(REGISTERED_MODEL, CHAMPION_ALIAS, version)
    if version == _alias(client, CANDIDATE_ALIAS):
        client.delete_registered_model_alias(REGISTERED_MODEL, CANDIDATE_ALIAS)
    return previous, version


def _alias(client: MlflowClient, alias: str) -> str | None:
    try:
        return str(client.get_model_version_by_alias(REGISTERED_MODEL, alias).version)
    except MlflowException:
        return None


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0] if __doc__ else None)
    parser.add_argument("--version", default=None, help="default: the candidate alias")
    args = parser.parse_args(argv)
    settings = Settings()
    client = MlflowClient(tracking_uri=settings.mlflow_tracking_uri)
    try:
        previous, version = promote(client, args.version)
    except MlflowException as exc:
        print(f"promote: {exc.message}")
        return 2
    print(f"{REGISTERED_MODEL}: champion {previous or '(none)'} -> {version}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
