"""The serving bundle and the student's inputs at request time (FL-18).

A *bundle* is a directory with everything the scoring API loads once at startup, written
by ``make bundle`` (``fraudlens.training.bundle``):

* ``student.onnx``: the FL-16 student;
* ``scaler.json`` and ``vocabularies.json``: the FL-11 token encoding, fitted on train;
* ``surrogate.json``: the linear surrogate that gives the reasons (ADR-0013);
* ``bundle.json``: model name and version, data version, history length, the feature
  config the features were trained with and the fitted student policy.

:class:`StudentEncoder` turns one request plus the user's recent history into the four
tensors the student reads. It uses the same fitted encoders as ``make sequences``
(:class:`~fraudlens.core.sequences.NumericScaler`,
:class:`~fraudlens.core.sequences.Vocabulary`) through their NumPy entry points
(``transform_array``, ``encode_values``, :func:`~fraudlens.core.model_inputs.row_feature_arrays`),
which skip building Polars frames for 17 rows; property tests hold them equal to the
Polars paths, and the end-to-end skew test holds the scores equal to offline ONNX.
"""

from __future__ import annotations

import json
import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import numpy as np

from fraudlens.core.ensemble import DecisionBands
from fraudlens.core.features import FeatureConfig, HistoryItem
from fraudlens.core.model_inputs import ROW_FEATURES, row_feature_arrays
from fraudlens.core.policy import StudentPolicy
from fraudlens.core.ports import TensorInputs
from fraudlens.core.sequences import PAD_ID, NumericScaler, Vocabulary
from fraudlens.core.surrogate import LinearSurrogate
from fraudlens.core.versioning import data_version, file_sha256

BUNDLE_FILE = "bundle.json"
ONNX_FILE = "student.onnx"
SCALER_FILE = "scaler.json"
VOCAB_FILE = "vocabularies.json"
SURROGATE_FILE = "surrogate.json"
BUNDLE_FORMAT = 2
_EPOCH = datetime(1970, 1, 1, tzinfo=UTC)


@dataclass(frozen=True)
class ServingBundle:
    """The parsed JSON parts of a bundle directory (the ONNX file is loaded by an adapter)."""

    directory: Path
    model_name: str
    model_version: str
    data_version: str
    history: int
    feature_config: FeatureConfig
    bands: DecisionBands
    scaler: NumericScaler
    vocabularies: tuple[Vocabulary, ...]
    surrogate: LinearSurrogate
    user_column: str = "user_key"
    created_at: str = ""
    policy: StudentPolicy | None = None
    encoder_hash: str = ""

    @property
    def onnx_path(self) -> Path:
        return self.directory / ONNX_FILE

    @property
    def label(self) -> str:
        """What the API reports as ``model_version``: ``name:version``."""
        return f"{self.model_name}:{self.model_version}"

    @property
    def raw_numeric(self) -> tuple[str, ...]:
        """Numeric inputs the request (or the online features) must supply."""
        return tuple(c for c in self.scaler.columns if c not in ROW_FEATURES)

    @property
    def categorical(self) -> tuple[str, ...]:
        return tuple(v.column for v in self.vocabularies)

    @classmethod
    def load(cls, directory: Path) -> ServingBundle:
        directory = Path(directory)
        missing = [
            name
            for name in (BUNDLE_FILE, ONNX_FILE, SCALER_FILE, VOCAB_FILE, SURROGATE_FILE)
            if not (directory / name).is_file()
        ]
        if missing:
            msg = f"bundle at {directory} lacks {missing}; run make bundle"
            raise FileNotFoundError(msg)
        meta = json.loads((directory / BUNDLE_FILE).read_text(encoding="utf-8"))
        if meta.get("format") != BUNDLE_FORMAT:
            msg = f"bundle format {meta.get('format')!r} is not {BUNDLE_FORMAT}; rebuild it"
            raise ValueError(msg)
        raw_scaler = json.loads((directory / SCALER_FILE).read_text(encoding="utf-8"))
        scaler = NumericScaler(
            columns=tuple(raw_scaler["columns"]),
            mean=tuple(float(v) for v in raw_scaler["mean"]),
            std=tuple(float(v) for v in raw_scaler["std"]),
        )
        raw_vocab = json.loads((directory / VOCAB_FILE).read_text(encoding="utf-8"))
        vocabularies = tuple(
            Vocabulary(column=column, ids={str(k): int(v) for k, v in raw_vocab[column].items()})
            for column in meta["categorical_columns"]
        )
        surrogate = LinearSurrogate.from_json(
            (directory / SURROGATE_FILE).read_text(encoding="utf-8")
        )
        if surrogate.feature_names != (*scaler.columns, *(v.column for v in vocabularies)):
            msg = "surrogate.json does not match the scaler and vocabularies of the bundle"
            raise ValueError(msg)
        for name in (
            ONNX_FILE,
            SCALER_FILE,
            VOCAB_FILE,
            SURROGATE_FILE,
            "student.json",
            "score_reference.json",
        ):
            if file_sha256(directory / name) != meta["checksums"][name]:
                raise ValueError(f"checksum mismatch for {name}")
        policy = StudentPolicy.load(meta["policy"])
        card = json.loads((directory / "student.json").read_text(encoding="utf-8"))
        if (
            card["policy"] != meta["policy"]
            or card["data_version"] != meta["data_version"]
            or card["feature_config"] != meta["feature_config"]
        ):
            raise ValueError("inconsistent student metadata")
        if meta["decision"] != meta["policy"]["bands"]:
            raise ValueError("policy threshold mismatch")
        features = meta["feature_config"]
        return cls(
            directory=directory,
            policy=policy,
            encoder_hash=data_version([directory / SCALER_FILE, directory / VOCAB_FILE]),
            model_name=str(meta["model_name"]),
            model_version=str(meta["model_version"]),
            data_version=str(meta["data_version"]),
            history=int(meta["history"]),
            feature_config=FeatureConfig(
                label_delay=timedelta(seconds=float(features["label_delay_seconds"])),
                prior_strength=float(features["prior_strength"]),
            ),
            bands=DecisionBands(
                review_at=float(meta["decision"]["review_at"]),
                block_at=float(meta["decision"]["block_at"]),
            ),
            scaler=scaler,
            vocabularies=vocabularies,
            surrogate=surrogate,
            user_column=str(meta.get("user_column", "user_key")),
            created_at=str(meta.get("created_at", "")),
        )


def bundle_metadata(
    *,
    model_name: str,
    model_version: str,
    data_version: str,
    history: int,
    feature_config: FeatureConfig,
    bands: DecisionBands,
    categorical_columns: Sequence[str],
    created_at: datetime,
    extra: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """The ``bundle.json`` document (``make bundle`` writes it; :meth:`ServingBundle.load`
    reads it)."""
    return {
        "format": BUNDLE_FORMAT,
        "model_name": model_name,
        "model_version": model_version,
        "data_version": data_version,
        "history": history,
        "sequence_slots": history + 1,
        "categorical_columns": list(categorical_columns),
        "feature_config": {
            "label_delay_seconds": feature_config.label_delay.total_seconds(),
            "prior_strength": feature_config.prior_strength,
        },
        "decision": {"review_at": bands.review_at, "block_at": bands.block_at},
        "user_column": "user_key",
        "created_at": created_at.isoformat(),
        **(extra or {}),
    }


def to_micros(value: datetime) -> int:
    """Microseconds since the epoch (naive datetimes count as UTC)."""
    if value.tzinfo is None:
        value = value.replace(tzinfo=UTC)
    return (value - _EPOCH) // timedelta(microseconds=1)


@dataclass(frozen=True)
class EncodedRequest:
    """The student's tensors for one request, plus the current token for the surrogate."""

    inputs: TensorInputs
    current_numeric: np.ndarray[Any, np.dtype[np.float32]]
    current_categorical: np.ndarray[Any, np.dtype[np.int32]]
    row_features: Mapping[str, float | None]  # the current row's ROW_FEATURES values


class StudentEncoder:
    """Builds the student's ``(1, S, ...)`` tensors from history items and the current row.

    It reuses the training objects (the fitted scaler and vocabularies) but not Polars:
    a Polars frame per request costs milliseconds, so rows go straight into NumPy.
    ``tests/serving`` checks the tensors equal the ones ``make sequences`` writes.
    """

    def __init__(self, bundle: ServingBundle) -> None:
        self.scaler = bundle.scaler
        self.vocabularies = bundle.vocabularies
        self.history = bundle.history
        self.slots = bundle.history + 1
        self._numeric = bundle.scaler.columns

    def encode(
        self,
        history: Sequence[HistoryItem],
        current: Mapping[str, Any],
        current_features: Mapping[str, float | None],
        current_time_us: int,
    ) -> EncodedRequest:
        """Tensors for ``current`` after the last ``history`` items of ``history``."""
        recent = list(history)[-self.history :] if self.history else []
        rows: list[Mapping[str, Any]] = [{**h.event, **h.features} for h in recent]
        rows.append({**current, **current_features})
        times = np.asarray([h.event_time_us for h in recent] + [current_time_us], dtype=np.int64)
        amounts = np.asarray([_number(row.get("amount")) for row in rows], dtype=np.float64)
        derived = row_feature_arrays(amounts, times)
        matrix = np.empty((len(rows), len(self._numeric)), dtype=np.float64)
        for j, column in enumerate(self._numeric):
            if column in derived:
                matrix[:, j] = derived[column]
            else:
                matrix[:, j] = [_number(row.get(column)) for row in rows]
        numeric = self.scaler.transform_array(matrix)
        categorical = (
            np.stack(
                [
                    v.encode_values([_text(row.get(v.column)) for row in rows])
                    for v in self.vocabularies
                ],
                axis=1,
            )
            if self.vocabularies
            else np.zeros((len(rows), 0), dtype=np.int32)
        )
        width = numeric.shape[1]
        pad = self.slots - len(rows)
        numeric_in = np.zeros((1, self.slots, width), dtype=np.float32)
        numeric_in[0, pad:] = numeric
        categorical_in = np.full((1, self.slots, categorical.shape[1]), PAD_ID, dtype=np.int64)
        categorical_in[0, pad:] = categorical
        gaps = np.zeros((1, self.slots), dtype=np.float32)
        seconds = (current_time_us - times[:-1]) / 1_000_000
        if (seconds < 0).any():
            msg = "a history item is later than the current transaction"
            raise ValueError(msg)
        gaps[0, pad : self.slots - 1] = np.log1p(seconds).astype(np.float32)
        mask = np.ones((1, self.slots), dtype=np.bool_)
        mask[0, pad:] = False
        return EncodedRequest(
            inputs={
                "numeric": numeric_in,
                "categorical": categorical_in,
                "time_gap": gaps,
                "pad_mask": mask,
            },
            current_numeric=numeric[-1],
            current_categorical=categorical[-1],
            row_features={c: float(derived[c][-1]) for c in ROW_FEATURES},
        )


def _number(value: Any) -> float:
    """A model column's value as a float, NaN when missing (or not a number)."""
    if value is None or isinstance(value, bool) or not isinstance(value, int | float):
        return math.nan
    return float(value)


def _text(value: Any) -> str | None:
    if value is None:
        return None
    return value if isinstance(value, str) else str(value)
