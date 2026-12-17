"""The serving encoder's NumPy paths equal the Polars paths training uses (FL-18)."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta

import numpy as np
import polars as pl
from hypothesis import given, settings
from hypothesis import strategies as st

from fraudlens.core.model_inputs import ROW_FEATURES, add_row_features, row_feature_arrays
from fraudlens.core.sequences import NumericScaler, Vocabulary

EPOCH = datetime(1970, 1, 1, tzinfo=UTC)
amounts = st.one_of(
    st.floats(min_value=0, max_value=1e6, allow_nan=False),
    st.integers(min_value=0, max_value=100_000).map(lambda c: c / 1000),  # exact thousandths
    st.integers(min_value=0, max_value=10_000_000).map(lambda c: c / 10_000 + 0.0005),
)
times = st.integers(min_value=0, max_value=4_102_444_800_000_000)  # 1970 to 2100, microseconds


@settings(max_examples=300, deadline=None)
@given(rows=st.lists(st.tuples(amounts, times), min_size=1, max_size=20))
def test_row_features_match_polars(rows: list[tuple[float, int]]) -> None:
    amount = [a for a, _ in rows]
    micros = [t for _, t in rows]
    frame = pl.DataFrame(
        {
            "amount": amount,
            "event_time": [EPOCH + timedelta(microseconds=t) for t in micros],
        },
        schema={"amount": pl.Float64, "event_time": pl.Datetime("us", "UTC")},
    )
    expected = add_row_features(frame)
    got = row_feature_arrays(amount, micros)
    for column in ROW_FEATURES:
        # NumPy's and Polars' log1p can differ in the last bit; the rest must be exact.
        np.testing.assert_allclose(
            got[column], expected[column].to_numpy(), rtol=1e-15, atol=0, err_msg=column
        )


@settings(max_examples=100, deadline=None)
@given(values=st.lists(st.one_of(st.none(), st.sampled_from(["a", "b", "c", "zz", ""]))))
def test_vocabulary_lookup_matches_the_join(values: list[str | None]) -> None:
    vocabulary = Vocabulary("card4", {"a": 2, "b": 3, "<null>": 4})
    expected = vocabulary.encode(pl.Series(values, dtype=pl.String))
    np.testing.assert_array_equal(vocabulary.encode_values(values), expected)


@settings(max_examples=100, deadline=None)
@given(
    values=st.lists(
        st.lists(
            st.one_of(st.none(), st.floats(-1e9, 1e9, allow_nan=False)), min_size=3, max_size=3
        ),
        min_size=1,
        max_size=10,
    )
)
def test_scaler_on_arrays_matches_frames(values: list[list[float | None]]) -> None:
    scaler = NumericScaler(("x", "y", "z"), (0.5, -1.0, 2.0), (1.5, 2.0, 0.25))
    frame = pl.DataFrame(
        {c: [row[i] for row in values] for i, c in enumerate("xyz")},
        schema=dict.fromkeys("xyz", pl.Float64),
    )
    matrix = np.array([[np.nan if v is None else v for v in row] for row in values])
    np.testing.assert_array_equal(scaler.transform_array(matrix), scaler.transform(frame))
