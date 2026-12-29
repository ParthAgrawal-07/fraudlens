"""Feature flags: defaults, changes, shares of cards and a store that is down (FL-97)."""

from __future__ import annotations

from collections.abc import Mapping

import fakeredis
import pytest

from fraudlens.adapters.redis_flags import RedisFlagStore
from fraudlens.core.features import FeatureStoreUnavailableError
from fraudlens.core.flags import (
    CANDIDATE,
    DIRECT_REASONS,
    PAGE_ERRORS,
    WEBHOOKS,
    FeatureFlags,
    FlagChange,
    UnknownFlagError,
    catalogue,
)

AT = "2026-12-27T10:00:00+00:00"
ALL = catalogue(candidate_share=0.1, direct_reasons=False, webhooks=True)
CARDS = [f"card-{i}" for i in range(4000)]


def _store() -> RedisFlagStore:
    return RedisFlagStore(fakeredis.FakeRedis(decode_responses=True), "t")


def _turn(percentage: float) -> FlagChange:
    return FlagChange(percentage, "ops", AT)


def test_the_settings_give_the_defaults() -> None:
    flags = FeatureFlags(ALL)
    assert flags.share(CANDIDATE) == pytest.approx(0.1)
    assert not flags.on(DIRECT_REASONS, "card")
    assert flags.on(WEBHOOKS)
    assert flags.on(PAGE_ERRORS)


def test_a_flag_that_would_do_nothing_is_not_there() -> None:
    flags = FeatureFlags(catalogue())
    assert list(flags.flags) == [PAGE_ERRORS]
    assert CANDIDATE not in flags
    with pytest.raises(UnknownFlagError):
        flags.on(CANDIDATE, "card")


def test_a_share_is_the_same_cards_and_raising_it_only_adds_some() -> None:
    flags = FeatureFlags(ALL)
    flags.set(DIRECT_REASONS, _turn(10))
    tenth = {card for card in CARDS if flags.on(DIRECT_REASONS, card)}
    assert 0.08 < len(tenth) / len(CARDS) < 0.12
    assert not flags.on(DIRECT_REASONS)  # a payment without a card
    flags.set(DIRECT_REASONS, _turn(50))
    half = {card for card in CARDS if flags.on(DIRECT_REASONS, card)}
    assert tenth < half
    flags.set(DIRECT_REASONS, _turn(100))
    assert flags.on(DIRECT_REASONS)


@pytest.mark.parametrize(("name", "percentage"), [(WEBHOOKS, 50), (CANDIDATE, 101)])
def test_a_value_the_flag_cannot_have_is_refused(name: str, percentage: float) -> None:
    flags = FeatureFlags(ALL)
    with pytest.raises(ValueError, match=r"percentage|either off"):
        flags.set(name, _turn(percentage))
    assert flags.change(name) is None


def test_another_process_follows_within_the_refresh_time() -> None:
    store, now = _store(), [0.0]
    here = FeatureFlags(ALL, store)
    there = FeatureFlags(ALL, store, refresh_s=5, clock=lambda: now[0])
    assert there.on(WEBHOOKS)

    here.set(WEBHOOKS, _turn(0))
    assert not here.on(WEBHOOKS)
    now[0] = 4.9
    assert there.on(WEBHOOKS)
    now[0] = 5.0
    assert not there.on(WEBHOOKS)
    assert there.change(WEBHOOKS) == _turn(0)

    here.reset(WEBHOOKS)
    now[0] = 10.0
    assert there.on(WEBHOOKS)


def test_the_last_known_values_stay_while_the_store_is_down() -> None:
    class Failing(RedisFlagStore):
        down = False

        def load(self) -> Mapping[str, FlagChange]:
            if self.down:
                raise FeatureStoreUnavailableError("down")
            return super().load()

    store = Failing(fakeredis.FakeRedis(decode_responses=True), "t")
    flags = FeatureFlags(ALL, store, refresh_s=0)
    flags.set(WEBHOOKS, _turn(0))
    store.down = True
    assert not flags.on(WEBHOOKS)
    assert flags.on(PAGE_ERRORS)


def test_a_damaged_value_falls_back_to_the_default() -> None:
    store = _store()
    store.client.hset("t:flags", mapping={WEBHOOKS: "no", PAGE_ERRORS: '{"percent": 1}'})
    assert FeatureFlags(ALL, store).on(WEBHOOKS)
