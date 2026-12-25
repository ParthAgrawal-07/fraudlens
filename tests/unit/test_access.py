"""API keys, roles and the token-bucket limiter (FL-72)."""

from __future__ import annotations

import pytest

from fraudlens.core.access import (
    ROLE_PERMISSIONS,
    AccessPolicy,
    KeyRing,
    Permission,
    Role,
    generate_key,
    hash_key,
)
from fraudlens.core.ratelimit import TokenBucketLimiter


def _ring(**roles: str) -> tuple[KeyRing, dict[str, str]]:
    keys = {name: generate_key() for name in roles}
    spec = ",".join(f"{name}:{role}:{hash_key(keys[name])}" for name, role in roles.items())
    return KeyRing.parse(spec), keys


def test_a_key_authenticates_to_its_id_and_role() -> None:
    ring, keys = _ring(payments="scorer", chargebacks="labeller")
    principal = ring.authenticate(keys["payments"])
    assert principal is not None
    assert (principal.key_id, principal.role, principal.authenticated) == (
        "payments",
        Role.SCORER,
        True,
    )
    assert principal.may(Permission.SCORE)
    assert not principal.may(Permission.LABEL)


@pytest.mark.parametrize("presented", ["", "flk_wrong", "x" * 600])
def test_unknown_empty_or_huge_keys_do_not_authenticate(presented: str) -> None:
    ring, _ = _ring(payments="scorer")
    assert ring.authenticate(presented) is None


def test_roles_grant_least_privilege() -> None:
    assert ROLE_PERMISSIONS[Role.SCORER] == {Permission.SCORE}
    assert ROLE_PERMISSIONS[Role.LABELLER] == {Permission.LABEL}
    assert Permission.SCORE not in ROLE_PERMISSIONS[Role.ANALYST]
    assert ROLE_PERMISSIONS[Role.ADMIN] == frozenset(Permission)


@pytest.mark.parametrize(
    "spec",
    [
        "payments:scorer",  # no hash
        "payments:root:" + "a" * 64,  # unknown role
        "Payments:scorer:" + "a" * 64,  # id not lower-case
        "payments:scorer:" + "z" * 64,  # not hex
        f"a:scorer:{'a' * 64},a:admin:{'b' * 64}",  # duplicate id
        f"a:scorer:{'a' * 64},b:admin:{'a' * 64}",  # duplicate hash
    ],
)
def test_bad_key_specs_are_rejected(spec: str) -> None:
    with pytest.raises(ValueError, match=r"key|role|entry|hash"):
        KeyRing.parse(spec)


def test_spec_accepts_new_lines_and_upper_case_hashes() -> None:
    key = generate_key()
    ring = KeyRing.parse(f"\n ops : ADMIN : {hash_key(key).upper()} \n")
    assert len(ring) == 1
    assert ring.authenticate(key) is not None


def test_required_auth_needs_keys() -> None:
    with pytest.raises(ValueError, match="no API keys"):
        AccessPolicy(required=True)


def test_generated_keys_are_unique_and_prefixed() -> None:
    keys = {generate_key() for _ in range(100)}
    assert len(keys) == 100
    assert all(k.startswith("flk_") and len(k) > 40 for k in keys)


class _Clock:
    def __init__(self) -> None:
        self.t = 0.0

    def __call__(self) -> float:
        return self.t


def test_bucket_allows_a_burst_then_refills_at_the_rate() -> None:
    clock = _Clock()
    limiter = TokenBucketLimiter(60, burst=3, clock=clock)  # one token a second
    assert [limiter.hit("a").allowed for _ in range(4)] == [True, True, True, False]
    denied = limiter.hit("a")
    assert not denied.allowed
    assert denied.retry_after_s == pytest.approx(1.0)
    assert limiter.hit("b").allowed  # another key has its own bucket
    clock.t = 1.0
    assert limiter.hit("a").allowed
    assert not limiter.hit("a").allowed
    clock.t = 100.0
    assert limiter.hit("a").remaining == 2  # refills only up to the burst


def test_blocked_peeks_without_spending() -> None:
    limiter = TokenBucketLimiter(60, burst=1, clock=_Clock())
    assert not limiter.blocked("a")
    assert not limiter.blocked("a")
    limiter.hit("a")
    assert limiter.blocked("a")


def test_buckets_are_bounded() -> None:
    limiter = TokenBucketLimiter(60, burst=1, max_buckets=5, clock=_Clock())
    for i in range(50):
        limiter.hit(f"k{i}")
    assert len(limiter) == 5


@pytest.mark.parametrize(
    ("values", "hops", "expected"),
    [
        (["203.0.113.7"], 1, "203.0.113.7"),
        (["198.51.100.1, 203.0.113.7"], 1, "203.0.113.7"),  # the forged entry is first
        (["198.51.100.1", "203.0.113.7"], 1, "203.0.113.7"),  # sent as two headers
        (["198.51.100.1, 203.0.113.7, 10.0.0.1"], 2, "203.0.113.7"),
        (["2001:db8::1"], 1, "2001:db8::1"),
        (["203.0.113.7"], 2, None),  # shorter than the proxies we run: do not trust it
        (["not-an-address"], 1, None),
        ([], 1, None),
    ],
)
def test_forwarded_client_ignores_what_the_caller_can_forge(
    values: list[str], hops: int, expected: str | None
) -> None:
    assert AccessPolicy(trusted_proxy_hops=hops).forwarded_client(values) == expected


def test_trusted_proxy_hops_must_be_positive() -> None:
    with pytest.raises(ValueError, match="trusted_proxy_hops"):
        AccessPolicy(trusted_proxy_hops=0)
