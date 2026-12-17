"""Per-transaction user histories for the sequence models (FL-11), as plain arrays.

For each transaction ``t`` the sequence models read the same user's previous ``max_len``
transactions, **strictly earlier** than ``t`` (transactions at the same instant are left
out, exactly like the FL-7 features), followed by ``t`` itself as the last token.

Nothing here copies a token per sequence slot. Every transaction becomes one *token row*
(preprocessed numeric values and categorical ids) and each sequence is a row of indices
into that token table, left-padded with :data:`PAD_INDEX`. This keeps the stored dataset
small (``n * max_len`` integers instead of ``n * max_len * width`` floats) and lets a
``Dataset`` gather a sequence with one fancy-index. Why: ADR-0007.

Everything in this module is NumPy and Polars only, so it is framework-free core code;
the PyTorch ``Dataset`` lives in ``fraudlens.training.sequences``.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field

import numpy as np
import numpy.typing as npt
import polars as pl

#: Index used in a history row for an empty (padding) slot.
PAD_INDEX = -1
#: Categorical id of a padding slot (embeddings reserve row 0 for it).
PAD_ID = 0
#: Categorical id of a value that was not seen in the training split.
UNK_ID = 1
#: How a missing categorical value is spelled inside a vocabulary.
NULL_TOKEN = "<null>"  # noqa: S105 - a vocabulary entry, not a password

IntArray = npt.NDArray[np.int64]
Int32Array = npt.NDArray[np.int32]
Float32Array = npt.NDArray[np.float32]


@dataclass(frozen=True)
class SequenceConfig:
    """How long a history is. ``max_len`` previous transactions, plus the current one."""

    max_len: int = 32

    def __post_init__(self) -> None:
        if self.max_len < 1:
            msg = f"max_len must be at least 1, got {self.max_len}"
            raise ValueError(msg)

    @property
    def seq_len(self) -> int:
        """Tokens per sequence: the history slots and the current transaction."""
        return self.max_len + 1


@dataclass(frozen=True)
class Histories:
    """Each row's earlier transactions as indices into the same row order.

    ``index[i, k]`` is a row number (or :data:`PAD_INDEX`), shape ``(n, max_len)``,
    oldest first and left-padded; ``length[i]`` is how many slots are real, shape ``(n,)``.
    """

    index: IntArray
    length: IntArray

    @property
    def pad_mask(self) -> npt.NDArray[np.bool_]:
        """``True`` where a slot is padding, shape ``(n, max_len)``."""
        mask: npt.NDArray[np.bool_] = np.equal(self.index, PAD_INDEX)
        return mask


def user_histories(
    users: Sequence[str | None] | pl.Series,
    times: Sequence[int] | pl.Series,
    config: SequenceConfig,
) -> Histories:
    """Up to ``max_len`` earlier rows of the same user for every row, strictly before it.

    ``users`` and ``times`` are aligned columns (any row order). Rows with a null user have
    no history: nobody can be matched to them. Ties in time are never history of each
    other, because neither happened before the other.
    """
    frame = pl.DataFrame(
        {"user": pl.Series(users, dtype=pl.String), "time": pl.Series(times, dtype=pl.Int64)}
    ).with_row_index("row")
    if frame["time"].null_count():
        msg = "every row needs a time"
        raise ValueError(msg)
    ordered = (
        frame.sort(["user", "time", "row"], nulls_last=True)
        .with_row_index("pos")
        .with_columns(
            group_start=pl.col("pos").min().over("user"),
            tie_start=pl.col("pos").min().over(["user", "time"]),
        )
    )
    pos_to_row = ordered["row"].to_numpy().astype(np.int64)
    tie_start = ordered["tie_start"].to_numpy().astype(np.int64)
    group_start = ordered["group_start"].to_numpy().astype(np.int64)
    has_user = ordered["user"].is_not_null().to_numpy()

    start = np.maximum(group_start, tie_start - config.max_len)
    length = np.where(has_user, tie_start - start, 0)
    offsets = (
        np.arange(config.max_len, dtype=np.int64)[None, :] - (config.max_len - length)[:, None]
    )
    real = offsets >= 0
    positions = start[:, None] + offsets
    index = np.where(real, pos_to_row[np.clip(positions, 0, None)], PAD_INDEX)

    out_index = np.empty_like(index)
    out_length = np.empty_like(length)
    rows = ordered["row"].to_numpy().astype(np.int64)
    out_index[rows] = index
    out_length[rows] = length
    return Histories(index=out_index, length=out_length)


def log_time_gaps(histories: Histories, seconds: npt.ArrayLike) -> Float32Array:
    """``log1p(seconds from each history slot to its row)``, 0 in padding, shape ``(n, L)``."""
    times = np.asarray(seconds, dtype=np.float64)
    gathered = times[np.clip(histories.index, 0, None)]
    gaps = times[:, None] - gathered
    gaps = np.where(histories.pad_mask, 0.0, gaps)
    if (gaps < 0).any():
        msg = "a history slot is later than its transaction"
        raise ValueError(msg)
    return np.log1p(gaps).astype(np.float32)


@dataclass(frozen=True)
class Vocabulary:
    """Value -> id for one categorical column. Ids 0 and 1 are padding and ``<unk>``."""

    column: str
    ids: Mapping[str, int] = field(default_factory=dict)

    @property
    def size(self) -> int:
        """Number of embedding rows needed: padding, ``<unk>`` and every known value."""
        return len(self.ids) + 2

    def encode_values(self, values: Iterable[str | None]) -> Int32Array:
        """:meth:`encode` for a few Python values (the scoring API's path, no Polars)."""
        ids = self.ids
        return np.fromiter(
            (ids.get(NULL_TOKEN if v is None else v, UNK_ID) for v in values), dtype=np.int32
        )

    def encode(self, values: pl.Series) -> Int32Array:
        keyed = values.cast(pl.String).fill_null(NULL_TOKEN)
        mapping = pl.DataFrame(
            {"value": list(self.ids), "id": list(self.ids.values())},
            schema={"value": pl.String, "id": pl.Int32},
        )
        joined = (
            pl.DataFrame({"value": keyed})
            .join(mapping, on="value", how="left", maintain_order="left")
            .get_column("id")
            .fill_null(UNK_ID)
        )
        return joined.to_numpy().astype(np.int32)


def fit_vocabulary(values: pl.Series, column: str, *, min_count: int = 1) -> Vocabulary:
    """Ids for every value seen at least ``min_count`` times (missing counts as a value).

    Fit on the training split only, so validation and test values the model has never seen
    map to ``<unk>``, as they would in production.
    """
    counts = (
        values.cast(pl.String)
        .fill_null(NULL_TOKEN)
        .value_counts(sort=True, name="n")
        .filter(pl.col("n") >= min_count)
        .sort(["n", values.name], descending=[True, False])
    )
    kept = counts.get_column(values.name).to_list()
    return Vocabulary(column=column, ids={v: i + 2 for i, v in enumerate(kept)})


@dataclass(frozen=True)
class NumericScaler:
    """``signed_log1p`` then a z-score with training statistics; missing becomes 0 plus a flag.

    The signed log tames the heavy tails of amounts and sums without a per-column choice.
    ``transform`` returns ``2 * len(columns)`` channels: the scaled values, then one 0/1
    missing flag per column.
    """

    columns: tuple[str, ...]
    mean: tuple[float, ...]
    std: tuple[float, ...]

    @property
    def width(self) -> int:
        return 2 * len(self.columns)

    def transform(self, frame: pl.DataFrame) -> Float32Array:
        return self.transform_array(_numeric_matrix(frame, self.columns))

    def transform_array(self, values: npt.ArrayLike) -> Float32Array:
        """:meth:`transform` on a ``(rows, len(columns))`` float matrix, NaN for missing."""
        raw = _signed_log1p(np.asarray(values, dtype=np.float64))
        missing = np.isnan(raw)
        scaled = (raw - np.asarray(self.mean)) / np.asarray(self.std)
        scaled = np.where(missing, 0.0, scaled)
        return np.concatenate([scaled, missing.astype(np.float64)], axis=1).astype(np.float32)


def fit_scaler(frame: pl.DataFrame, columns: Sequence[str]) -> NumericScaler:
    """Mean and standard deviation of each signed-log column over ``frame`` (the train split).

    A column with no spread (or no values) gets a standard deviation of 1 so it scales to 0.
    """
    raw = _signed_log1p(_numeric_matrix(frame, columns))
    present = ~np.isnan(raw)
    counts = np.maximum(present.sum(axis=0), 1)
    values = np.where(present, raw, 0.0)
    mean = values.sum(axis=0) / counts
    var = (np.where(present, raw - mean, 0.0) ** 2).sum(axis=0) / counts
    std = np.sqrt(var)
    std = np.where(std > 1e-12, std, 1.0)
    return NumericScaler(
        columns=tuple(columns),
        mean=tuple(float(m) for m in mean),
        std=tuple(float(s) for s in std),
    )


def _numeric_matrix(frame: pl.DataFrame, columns: Sequence[str]) -> npt.NDArray[np.float64]:
    if not columns:
        return np.zeros((frame.height, 0), dtype=np.float64)
    return (
        frame.select([pl.col(c).cast(pl.Float64).fill_nan(None) for c in columns])
        .to_numpy()
        .astype(np.float64)
    )


def _signed_log1p(values: npt.NDArray[np.float64]) -> npt.NDArray[np.float64]:
    return np.sign(values) * np.log1p(np.abs(values))
