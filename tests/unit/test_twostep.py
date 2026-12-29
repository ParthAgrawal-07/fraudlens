"""One-time codes and the sessions they open (FL-94)."""

from __future__ import annotations

import base64

import fakeredis
import pytest

from fraudlens.adapters.redis_sessions import RedisSessionStore
from fraudlens.api.second_factor import main
from fraudlens.core.access import KeyRing, Role, generate_key, hash_key
from fraudlens.core.twostep import (
    TwoStep,
    code_at,
    enrolment_uri,
    matching_step,
    new_secret,
    parse_secrets,
)

RFC_SECRET = base64.b32encode(b"12345678901234567890").decode()


@pytest.mark.parametrize(
    ("seconds", "code"),
    [
        (59, "287082"),
        (1111111109, "081804"),
        (1111111111, "050471"),
        (1234567890, "005924"),
        (2000000000, "279037"),
        (20000000000, "353130"),
    ],
)
def test_codes_match_rfc_6238(seconds: int, code: str) -> None:
    assert code_at(RFC_SECRET, seconds // 30) == code
    assert matching_step(RFC_SECRET, code, seconds) == seconds // 30


def test_a_code_is_good_for_one_step_either_side() -> None:
    now = 1_800_000_000.0
    code = code_at(RFC_SECRET, int(now // 30))
    assert matching_step(RFC_SECRET, code, now + 30) is not None
    assert matching_step(RFC_SECRET, code, now - 30) is not None
    assert matching_step(RFC_SECRET, code, now + 90) is None
    assert matching_step(RFC_SECRET, "12345", now) is None


def test_secrets_are_checked_when_they_are_read() -> None:
    secret = new_secret()
    assert parse_secrets(f"a:{secret},\n b:{secret.lower()}") == {"a": secret, "b": secret.lower()}
    assert parse_secrets("") == {}
    for spec, problem in (
        ("a", "id:secret"),
        (f":{secret}", "id:secret"),
        ("a:not base32!", "base32"),
        ("a:JBSWY3DP", "too short"),
        (f"a:{secret},a:{secret}", "two"),
    ):
        with pytest.raises(ValueError, match=problem) as error:
            parse_secrets(spec)
        assert secret not in str(error.value)


class Setup:
    def __init__(self, client: fakeredis.FakeRedis) -> None:
        self.now = 1_800_000_000.0
        self.secret = new_secret()
        self.key = generate_key()
        self.client = client
        self.two_step = self.build()

    def build(self, role: str = "analyst", secret: str | None = None) -> TwoStep:
        ring = KeyRing.parse(f"alice:{role}:{hash_key(self.key)}")
        store = RedisSessionStore(self.client, "t")
        return TwoStep(
            ring, {"alice": secret or self.secret}, store, ttl_s=60, now=lambda: self.now
        )

    def code(self) -> str:
        return code_at(self.secret, int(self.now // 30))


@pytest.fixture
def setup() -> Setup:
    return Setup(fakeredis.FakeRedis(decode_responses=True))


def test_a_code_opens_one_session_once(setup: Setup) -> None:
    alice = setup.two_step.keyring.authenticate(setup.key)
    assert alice is not None
    assert setup.two_step.covers(alice)
    assert setup.two_step.open(alice, "000000" if setup.code() != "000000" else "1") is None
    token = setup.two_step.open(alice, setup.code())
    assert token is not None
    assert setup.two_step.open(alice, setup.code()) is None  # a code seen over a shoulder
    assert setup.two_step.resume(token) == alice
    assert setup.two_step.resume(token + "x") is None
    stored = " ".join(setup.client.keys("*"))
    assert token not in stored
    assert 0 < setup.client.ttl(next(k for k in setup.client.keys("t:session:*"))) <= 60
    setup.two_step.close(token)
    assert setup.two_step.resume(token) is None


def test_changing_the_key_or_its_secret_ends_its_sessions(setup: Setup) -> None:
    alice = setup.two_step.keyring.authenticate(setup.key)
    assert alice is not None
    token = setup.two_step.open(alice, setup.code())
    assert token is not None
    assert setup.build().resume(token) is not None  # a restart changes nothing
    assert setup.build(role="scorer").resume(token) is None
    assert setup.build(secret=new_secret()).resume(token) is None
    setup.key = generate_key()
    assert setup.build().resume(token) is None


def test_the_second_factor_must_name_a_key(setup: Setup) -> None:
    with pytest.raises(ValueError, match="unknown key 'bob'"):
        TwoStep(setup.two_step.keyring, {"bob": setup.secret}, setup.two_step.store)
    assert setup.secret not in repr(setup.two_step)


def test_the_command_prints_an_entry_that_works(capsys: pytest.CaptureFixture[str]) -> None:
    assert main(["--id", "alice"]) == 0
    entry = capsys.readouterr().out.strip().splitlines()[-1].strip()
    (secret,) = parse_secrets(entry).values()
    assert enrolment_uri("alice", secret).startswith(
        f"otpauth://totp/FraudLens:alice?secret={secret}"
    )
    assert Role.ANALYST.value == "analyst"
