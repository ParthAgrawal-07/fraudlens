"""Run pandera schemas and fail loudly with a readable summary."""

from typing import Any

import pandera.polars as pa
import polars as pl

_MAX_REPORTED = 20


class DataValidationError(ValueError):
    """Raised when a table breaks its schema. The message lists every failed check."""


def validate(frame: pl.DataFrame, schema: pa.DataFrameSchema, *, table: str) -> pl.DataFrame:
    """Validate ``frame`` against ``schema`` collecting all failures before raising."""
    try:
        validated: Any = schema.validate(frame, lazy=True)
    except pa.errors.SchemaErrors as exc:
        cases = exc.failure_cases
        summary = (
            cases.group_by(["column", "check"])
            .agg(pl.len().alias("rows"), pl.col("failure_case").head(3).alias("examples"))
            .sort(["column", "check"])
        )
        lines = [
            f"  - column={row['column']!s} check={row['check']!s} "
            f"failures={row['rows']} examples={row['examples']}"
            for row in summary.head(_MAX_REPORTED).iter_rows(named=True)
        ]
        more = summary.height - _MAX_REPORTED
        if more > 0:
            lines.append(f"  ... and {more} more failed checks")
        msg = f"{table} failed validation ({summary.height} failed checks):\n" + "\n".join(lines)
        raise DataValidationError(msg) from exc
    if not isinstance(validated, pl.DataFrame):  # pragma: no cover - pandera contract
        msg = "pandera returned an unexpected type"
        raise TypeError(msg)
    return validated
