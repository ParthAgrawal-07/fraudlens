from fraudlens.core.datasets import SILVER_SCHEMA
from fraudlens.core.validation import validate
from tests.fixtures.make_fixture import DEFAULT_ROWS, build_raw_ieee, build_silver_fixture


def test_silver_fixture_has_the_silver_schema_and_some_fraud() -> None:
    silver = build_silver_fixture()
    validate(silver, SILVER_SCHEMA, table="fixture")
    assert silver.height == DEFAULT_ROWS
    assert 10 <= silver["is_fraud"].sum() <= 200
    assert silver["user_key"].n_unique() < silver.height  # users repeat, so history exists


def test_fixture_is_deterministic() -> None:
    first, _ = build_raw_ieee(seed=3)
    second, _ = build_raw_ieee(seed=3)
    assert first.equals(second)
