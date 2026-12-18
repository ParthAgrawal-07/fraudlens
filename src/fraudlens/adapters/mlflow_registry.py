"""ModelRegistry adapter on the MLflow model registry (FL-8).

A registered FraudLens LightGBM version is the booster (MLflow's ``lightgbm`` flavour) plus
``feature_schema.json`` in the same run, which fixes the input columns and category levels,
and a ``data_version`` tag on the model version.
"""

from __future__ import annotations

import json
import tempfile
from pathlib import Path
from typing import Any

import lightgbm as lgb
import mlflow
import mlflow.lightgbm
from mlflow.tracking import MlflowClient

from fraudlens.adapters.lightgbm_model import FeatureSchema, LightgbmModel
from fraudlens.adapters.onnx_model import OnnxModel
from fraudlens.core.ensemble import EnsembleSpec

SCHEMA_FILE = "feature_schema.json"
MODEL_ARTIFACT = "model"
ENSEMBLE_FILE = "ensemble/ensemble.json"
STUDENT_DIR = "student"


def log_lightgbm_model(model: LightgbmModel, *, registered_name: str, data_version: str) -> str:
    """Log the booster and its schema in the active run and register it; returns the version."""
    mlflow.log_text(model.schema.to_json(), SCHEMA_FILE)
    info = mlflow.lightgbm.log_model(
        model.booster,
        name=MODEL_ARTIFACT,
        registered_model_name=registered_name,
        pip_requirements=[f"lightgbm=={lgb.__version__}"],
    )
    version = str(info.registered_model_version)
    client = MlflowClient()
    client.set_model_version_tag(registered_name, version, "data_version", data_version)
    client.set_model_version_tag(registered_name, version, "schema_file", SCHEMA_FILE)
    return version


class MlflowModelRegistry:
    """Implements :class:`fraudlens.core.ports.ModelRegistry` for LightGBM models."""

    def __init__(self, tracking_uri: str) -> None:
        self._tracking_uri = tracking_uri
        self._client = MlflowClient(tracking_uri=tracking_uri, registry_uri=tracking_uri)

    def resolve(self, name: str, version_or_alias: str) -> str:
        """The version number for a number, ``latest``, or an alias such as ``champion``."""
        if version_or_alias.isdigit():
            return version_or_alias
        if version_or_alias == "champion":
            # A fresh registry can bootstrap its first student, never a later candidate.
            versions = self._client.search_model_versions(f"name = '{name}'")
            if (
                len(versions) == 1
                and str(versions[0].version) == "1"
                and "candidate" not in versions[0].aliases
            ):
                return "1"
        if version_or_alias == "latest":
            versions = self._client.search_model_versions(f"name = '{name}'")
            if not versions:
                msg = f"no versions registered for model {name!r}"
                raise LookupError(msg)
            return str(max(int(v.version) for v in versions))
        return str(self._client.get_model_version_by_alias(name, version_or_alias).version)

    def data_version(self, name: str, version_or_alias: str) -> str:
        version = self._client.get_model_version(name, self.resolve(name, version_or_alias))
        return str(version.tags.get("data_version", ""))

    def load(self, name: str, version_or_alias: str) -> LightgbmModel:
        version = self._client.get_model_version(name, self.resolve(name, version_or_alias))
        mlflow.set_tracking_uri(self._tracking_uri)
        mlflow.set_registry_uri(self._tracking_uri)
        booster = mlflow.lightgbm.load_model(f"models:/{name}/{version.version}")
        if version.run_id is None:
            msg = f"{name} version {version.version} has no source run"
            raise LookupError(msg)
        with tempfile.TemporaryDirectory() as tmp:
            path = self._client.download_artifacts(version.run_id, SCHEMA_FILE, tmp)
            schema = FeatureSchema.from_json(Path(path).read_text(encoding="utf-8"))
        return LightgbmModel(booster, schema)

    def load_ensemble(self, name: str, version_or_alias: str) -> EnsembleSpec:
        """The FL-15 ensemble spec (meta-model, calibrator, decision bands) of a version."""
        version = self._client.get_model_version(name, self.resolve(name, version_or_alias))
        if version.run_id is None:
            msg = f"{name} version {version.version} has no source run"
            raise LookupError(msg)
        with tempfile.TemporaryDirectory() as tmp:
            path = self._client.download_artifacts(version.run_id, ENSEMBLE_FILE, tmp)
            return EnsembleSpec.from_json(Path(path).read_text(encoding="utf-8"))

    def load_student(self, name: str, version_or_alias: str) -> tuple[OnnxModel, dict[str, Any]]:
        """The FL-16 student: its ONNX graph and ``student.json`` (inputs, window, columns)."""
        version = self._client.get_model_version(name, self.resolve(name, version_or_alias))
        if version.run_id is None:
            msg = f"{name} version {version.version} has no source run"
            raise LookupError(msg)
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(self._client.download_artifacts(version.run_id, STUDENT_DIR, tmp))
            card: dict[str, Any] = json.loads((folder / "student.json").read_text(encoding="utf-8"))
            return OnnxModel((folder / "student.onnx").read_bytes()), card

    def download_student(
        self, name: str, version_or_alias: str, destination: Path
    ) -> tuple[str, dict[str, Any]]:
        """Copy ``student.onnx`` and ``student.json`` of a version into ``destination``.

        Returns the resolved version number and the parsed card (FL-18's ``make bundle``).
        """
        version = self._client.get_model_version(name, self.resolve(name, version_or_alias))
        if version.run_id is None:
            msg = f"{name} version {version.version} has no source run"
            raise LookupError(msg)
        destination.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(self._client.download_artifacts(version.run_id, STUDENT_DIR, tmp))
            for file in ("student.onnx", "student.json"):
                (destination / file).write_bytes((folder / file).read_bytes())
        card: dict[str, Any] = json.loads(
            (destination / "student.json").read_text(encoding="utf-8")
        )
        return str(version.version), card
