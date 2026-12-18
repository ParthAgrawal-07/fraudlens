"""Stage and verify the new champion. Use --version to restore an archived champion."""

from __future__ import annotations

import argparse
import json
import tempfile
from collections.abc import Sequence
from datetime import datetime
from pathlib import Path
from typing import Any

from mlflow.exceptions import MlflowException
from mlflow.tracking import MlflowClient

from fraudlens.config import Settings
from fraudlens.core.serving import ServingBundle
from fraudlens.training.bundle import BundleConfig, run
from fraudlens.training.distill import REGISTERED_MODEL
from fraudlens.training.retrain import CANDIDATE_ALIAS, CHAMPION_ALIAS


def _alias(client: MlflowClient, alias: str) -> str | None:
    try:
        return str(client.get_model_version_by_alias(REGISTERED_MODEL, alias).version)
    except MlflowException:
        return None


def validate_evidence(report: dict[str, Any], card: dict[str, Any], old: str, new: str) -> None:
    proof = report.get("evidence", {})
    champion = f"{REGISTERED_MODEL}:{old}"
    if (
        report.get("verdict") != "promote"
        or proof.get("eligible") is not True
        or proof.get("versions") != {"control": champion, "treatment": f"{REGISTERED_MODEL}:{new}"}
        or card.get("retrained_from") != champion
        or datetime.fromisoformat(proof["first_event_time"])
        <= datetime.fromisoformat(card["window"]["labels_until"])
    ):
        raise ValueError("need a passing A/B report for these versions on fresh holdout traffic")


def deploy(
    settings: Settings, client: MlflowClient, evidence: Path, rollback: str | None
) -> tuple[str, str]:
    target = settings.bundle_dir
    current = ServingBundle.load(target)
    old = current.model_version
    new = rollback or _alias(client, CANDIDATE_ALIAS)
    if not new or new == old or _alias(client, CHAMPION_ALIAS) != old:
        raise ValueError("check the local bundle and registry aliases before promotion")
    backup = target.with_name(f"{target.name}.v{old}")
    if backup.exists():
        raise FileExistsError(f"archive the previous backup first: {backup}")
    with tempfile.TemporaryDirectory(dir=target.parent) as tmp:
        staged = Path(tmp) / "staged"
        if rollback:
            staged = target.with_name(f"{target.name}.v{rollback}")
            if not rollback.isdecimal() or ServingBundle.load(staged).model_version != new:
                raise ValueError("rollback requires an archived champion")
        else:
            run(settings, BundleConfig(model_version=new), output=staged, use_mlflow=False)
            card = json.loads((staged / "student.json").read_text(encoding="utf-8"))
            validate_evidence(json.loads(evidence.read_text(encoding="utf-8")), card, old, new)
        if _alias(client, CHAMPION_ALIAS) != old or (
            not rollback and _alias(client, CANDIDATE_ALIAS) != new
        ):
            raise ValueError("registry changed during staging")
        target.rename(backup)
        try:
            staged.rename(target)
            client.set_registered_model_alias(REGISTERED_MODEL, CHAMPION_ALIAS, new)
        except BaseException:
            if target.exists():
                target.rename(staged)
            backup.rename(target)
            raise
    if _alias(client, CANDIDATE_ALIAS) == new:
        try:
            client.delete_registered_model_alias(REGISTERED_MODEL, CANDIDATE_ALIAS)
        except MlflowException:
            print("Champion deployed. Remove the stale candidate alias manually.")
    return old, new


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0] if __doc__ else None)
    parser.add_argument("--version", help="restore an archived champion")
    parser.add_argument("--evidence", type=Path)
    args = parser.parse_args(argv)
    settings = Settings()
    client = MlflowClient(tracking_uri=settings.mlflow_tracking_uri)
    try:
        previous, version = deploy(
            settings,
            client,
            args.evidence or settings.reports_dir / "ab" / "ab_test.json",
            args.version,
        )
    except (MlflowException, ValueError, OSError, KeyError, TypeError) as exc:
        print(f"promote: {exc}")
        return 2
    print(f"{REGISTERED_MODEL}: champion {previous or '(none)'} -> {version}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
