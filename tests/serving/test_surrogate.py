"""The linear explanation surrogate (FL-18, ADR-0013)."""

from __future__ import annotations

import numpy as np
import pytest

from fraudlens.core.surrogate import LinearSurrogate, fit_surrogate, r2_score

NUMERIC = ("log_amount", "card1")
CATEGORICAL = ("card4",)


def _data(n: int = 400, seed: int = 0) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    values = rng.normal(size=(n, 2))
    missing = (rng.random((n, 2)) < 0.2).astype(float)
    numeric = np.concatenate([values * (1 - missing), missing], axis=1)
    categorical = rng.integers(1, 4, size=(n, 1))
    target = (
        0.5
        + 2.0 * numeric[:, 0]
        - 1.0 * numeric[:, 1]
        + 0.7 * numeric[:, 2]
        + np.array([0.0, 0.0, 1.5, -0.5])[categorical[:, 0]]
    )
    return numeric, categorical, target


def _fit(alpha: float = 1e-6) -> LinearSurrogate:
    numeric, categorical, target = _data()
    return fit_surrogate(
        numeric,
        categorical,
        target,
        numeric_columns=NUMERIC,
        categorical_columns=CATEGORICAL,
        vocab_sizes=(4,),
        alpha=alpha,
    )


def test_recovers_an_exactly_linear_target() -> None:
    surrogate = _fit()
    numeric, categorical, target = _data(seed=1)
    assert surrogate.value_weights == pytest.approx((2.0, -1.0), abs=1e-4)
    assert surrogate.missing_weights[0] == pytest.approx(0.7, abs=1e-4)
    assert r2_score(target, surrogate.batch_logits(numeric, categorical)) > 0.999999
    assert surrogate.fidelity["r2_fit"] > 0.999999


def test_contributions_add_up_to_the_logit() -> None:
    surrogate = _fit()
    numeric, categorical, _ = _data(n=5, seed=2)
    for row in range(5):
        parts = surrogate.contributions(numeric[row], categorical[row])
        assert parts.shape == (3,)
        assert surrogate.baseline + parts.sum() == pytest.approx(
            surrogate.logit(numeric[row], categorical[row])
        )


def test_contributions_are_relative_to_the_average_row() -> None:
    surrogate = _fit()
    numeric, categorical, _ = _data(n=2000, seed=3)
    mean = np.mean(
        [surrogate.contributions(n, c) for n, c in zip(numeric, categorical, strict=True)], axis=0
    )
    assert np.abs(mean).max() < 0.15


def test_an_unseen_category_contributes_like_the_unknown_token() -> None:
    surrogate = _fit()
    known = surrogate.contributions(np.zeros(4), np.array([99]))
    assert np.isfinite(known).all()
    assert known[-1] == pytest.approx(-surrogate.category_means[0])


def test_json_round_trip() -> None:
    surrogate = _fit()
    again = LinearSurrogate.from_json(surrogate.to_json())
    assert again == surrogate


def test_works_without_categorical_columns() -> None:
    numeric, _, target = _data()
    surrogate = fit_surrogate(
        numeric,
        np.zeros((numeric.shape[0], 0), dtype=np.int64),
        target,
        numeric_columns=NUMERIC,
        categorical_columns=(),
        vocab_sizes=(),
    )
    assert surrogate.feature_names == NUMERIC
    assert surrogate.contributions(numeric[0], np.zeros(0, dtype=np.int64)).shape == (2,)


def test_rejects_inputs_of_the_wrong_shape() -> None:
    numeric, categorical, target = _data()
    with pytest.raises(ValueError, match="column lists"):
        fit_surrogate(
            numeric[:, :3],
            categorical,
            target,
            numeric_columns=NUMERIC,
            categorical_columns=CATEGORICAL,
            vocab_sizes=(4,),
        )
    with pytest.raises(ValueError, match="numeric channels"):
        _fit().contributions(np.zeros(3), np.array([1]))
