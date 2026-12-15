"""FL-11: user histories are strictly earlier, padded on the left, and fitted on train only."""

from __future__ import annotations

import numpy as np
import polars as pl
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from fraudlens.core.sequences import (
    NULL_TOKEN,
    PAD_INDEX,
    UNK_ID,
    Histories,
    SequenceConfig,
    fit_scaler,
    fit_vocabulary,
    log_time_gaps,
    user_histories,
)


@st.composite
def timelines(draw: st.DrawFn) -> tuple[list[str | None], list[int]]:
    n = draw(st.integers(1, 40))
    users = draw(st.lists(st.sampled_from(["a", "b", "c", None]), min_size=n, max_size=n))
    # a coarse time grid so that ties are common
    times = draw(st.lists(st.integers(0, 12).map(lambda k: k * 60), min_size=n, max_size=n))
    return users, times


def _brute_force(users: list[str | None], times: list[int], max_len: int) -> list[list[int]]:
    """For each row, the rows of the same user strictly before it, oldest first, last max_len."""
    out = []
    for user, time in zip(users, times, strict=True):
        if user is None:
            out.append([])
            continue
        earlier = [j for j in range(len(users)) if users[j] == user and times[j] < time]
        earlier.sort(key=lambda j: (times[j], j))
        out.append(earlier[-max_len:] if earlier else [])
    return out


@settings(max_examples=200, deadline=None)
@given(timelines(), st.integers(1, 6))
def test_histories_match_a_brute_force_definition(
    timeline: tuple[list[str | None], list[int]], max_len: int
) -> None:
    users, times = timeline
    histories = user_histories(users, times, SequenceConfig(max_len=max_len))
    expected = _brute_force(users, times, max_len)
    for i, rows in enumerate(expected):
        real = histories.index[i][histories.index[i] != PAD_INDEX].tolist()
        assert real == rows
        assert histories.length[i] == len(rows)


@settings(max_examples=200, deadline=None)
@given(timelines(), st.integers(1, 6))
def test_no_history_element_is_at_or_after_its_transaction(
    timeline: tuple[list[str | None], list[int]], max_len: int
) -> None:
    users, times = timeline
    histories = user_histories(users, times, SequenceConfig(max_len=max_len))
    t = np.asarray(times)
    for i in range(len(users)):
        real = histories.index[i][histories.index[i] != PAD_INDEX]
        assert (t[real] < t[i]).all()
        assert all(users[j] == users[i] for j in real)


@settings(max_examples=100, deadline=None)
@given(timelines(), st.integers(1, 6))
def test_padding_mask_matches_lengths_and_is_on_the_left(
    timeline: tuple[list[str | None], list[int]], max_len: int
) -> None:
    users, times = timeline
    histories = user_histories(users, times, SequenceConfig(max_len=max_len))
    mask = histories.pad_mask
    assert (mask.sum(axis=1) == max_len - histories.length).all()
    for row, length in zip(mask, histories.length, strict=True):
        assert row[: max_len - length].all()
        assert not row[max_len - length :].any()


def test_first_transaction_of_a_user_is_all_padding() -> None:
    histories = user_histories(["u", "v", "u"], [10, 5, 20], SequenceConfig(max_len=4))
    assert histories.index[0].tolist() == [PAD_INDEX] * 4
    assert histories.index[1].tolist() == [PAD_INDEX] * 4
    assert histories.index[2].tolist() == [PAD_INDEX, PAD_INDEX, PAD_INDEX, 0]


def test_transactions_at_the_same_instant_are_not_each_others_history() -> None:
    histories = user_histories(["u", "u", "u"], [7, 7, 9], SequenceConfig(max_len=3))
    assert histories.length.tolist() == [0, 0, 2]


def test_long_histories_keep_the_most_recent_rows() -> None:
    times = [50, 10, 40, 20, 30]
    histories = user_histories(["u"] * 5, times, SequenceConfig(max_len=2))
    # row 0 (t=50) sees t=30 (row 4) and t=40 (row 2), oldest first
    assert histories.index[0].tolist() == [4, 2]


def test_result_does_not_depend_on_row_order() -> None:
    users = ["u", "v", "u", "u", "v"]
    times = [1, 2, 3, 4, 5]
    first = user_histories(users, times, SequenceConfig(max_len=3))
    order = [4, 2, 0, 3, 1]
    second = user_histories([users[i] for i in order], [times[i] for i in order], SequenceConfig(3))
    for new_pos, old_row in enumerate(order):
        mapped = [order[r] if r != PAD_INDEX else PAD_INDEX for r in second.index[new_pos]]
        assert mapped == first.index[old_row].tolist()


def test_config_rejects_empty_histories() -> None:
    with pytest.raises(ValueError, match="max_len"):
        SequenceConfig(max_len=0)
    assert SequenceConfig(max_len=32).seq_len == 33


def test_time_gaps_are_log_seconds_and_zero_in_padding() -> None:
    histories = user_histories(["u", "u"], [0, 100], SequenceConfig(max_len=2))
    gaps = log_time_gaps(histories, [0, 100])
    assert gaps[0].tolist() == [0.0, 0.0]
    assert gaps[1, 1] == pytest.approx(np.log1p(100.0))
    assert gaps[1, 0] == 0.0


def test_time_gaps_refuse_a_future_history_slot() -> None:
    bad = Histories(index=np.array([[1], [PAD_INDEX]]), length=np.array([1, 0]))
    with pytest.raises(ValueError, match="later"):
        log_time_gaps(bad, [0, 10])


def test_vocabulary_maps_unseen_values_to_unk_and_keeps_missing_as_a_value() -> None:
    vocab = fit_vocabulary(pl.Series("c", ["x", "x", "y", None]), "c")
    # most frequent first, ties by value; ids 0 and 1 are padding and <unk>
    assert vocab.ids == {"x": 2, NULL_TOKEN: 3, "y": 4}
    assert vocab.size == 5
    encoded = vocab.encode(pl.Series("c", ["y", "z", None, "x"]))
    assert encoded[1] == UNK_ID
    assert encoded[0] == vocab.ids["y"]
    assert encoded[2] == vocab.ids[NULL_TOKEN]


def test_vocabulary_min_count_sends_rare_values_to_unk() -> None:
    vocab = fit_vocabulary(pl.Series("c", ["x", "x", "y"]), "c", min_count=2)
    assert list(vocab.ids) == ["x"]
    assert vocab.encode(pl.Series("c", ["y"])).tolist() == [UNK_ID]


def test_scaler_standardises_signed_logs_and_flags_missing_values() -> None:
    train = pl.DataFrame({"a": [0.0, np.e - 1, None], "const": [3.0, 3.0, 3.0]})
    scaler = fit_scaler(train, ["a", "const"])
    assert scaler.width == 4
    out = scaler.transform(pl.DataFrame({"a": [0.0, None], "const": [3.0, 9.0]}))
    assert out.shape == (2, 4)
    assert out[0, 0] == pytest.approx(-1.0)
    assert out[1, 0] == 0.0  # missing -> 0 ...
    assert out[1, 2] == 1.0  # ... and flagged
    assert out[0, 2] == 0.0
    assert scaler.std[1] == 1.0  # no spread -> unit scale
    assert np.isfinite(out).all()
