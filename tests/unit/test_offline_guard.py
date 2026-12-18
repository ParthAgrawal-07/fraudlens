"""FL-23: the test suite refuses the internet and Kaggle downloads (see tests/conftest.py)."""

from __future__ import annotations

import importlib.util
import socket

import pytest

from tests.conftest import NetworkUsedInTestError


@pytest.mark.parametrize("host", ["93.184.216.34", "8.8.8.8"])
def test_public_addresses_are_refused(host: str) -> None:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        with pytest.raises(NetworkUsedInTestError):
            sock.connect((host, 443))
        with pytest.raises(NetworkUsedInTestError):
            sock.connect_ex((host, 443))


def test_create_connection_is_refused_too() -> None:
    with pytest.raises(NetworkUsedInTestError):
        socket.create_connection(("93.184.216.34", 443), timeout=1)


@pytest.mark.parametrize("host", ["127.0.0.1", "localhost", "10.255.255.1"])
def test_local_and_private_addresses_are_allowed(host: str) -> None:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.settimeout(0.2)
        # a closed local port or an unroutable private address fails on its own, not here
        result = sock.connect_ex((host, 9))
    assert result != 0


def test_kaggle_downloads_raise() -> None:
    if importlib.util.find_spec("kagglehub") is None:
        pytest.skip("kagglehub is not installed")
    import kagglehub  # noqa: PLC0415

    with pytest.raises(AssertionError, match="must not download"):
        kagglehub.competition_download("ieee-fraud-detection")
