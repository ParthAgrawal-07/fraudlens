"""Error tracking without a service (FL-96, ADR-0036): the same error is one entry.

A traceback in a log is seen by whoever is reading the log at the time. Here every error the
API or a page did not expect becomes a report, and reports with the same cause are counted
together: what it was, where, how often, since when and in which build.
"""

from __future__ import annotations

import hashlib
import re
import traceback
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Literal, Protocol

Kind = Literal["server", "browser"]
MAX_MESSAGE = 500
MAX_TRACE = 6000
#: API keys, session tokens and webhook secrets, should one end up in a message.
_SECRET = re.compile(r"\b(flk_|fls_|whsec_)[A-Za-z0-9_+/=-]+")
_NUMBER = re.compile(r"\d+")
_PACKAGE = Path(__file__).parents[1]


def scrub(text: str) -> str:
    return _SECRET.sub(r"\1[removed]", text)


@dataclass(frozen=True, slots=True)
class ErrorReport:
    kind: Kind
    type: str
    message: str
    where: str  # the innermost place in our own code
    at: str  # RFC 3339
    trace: str = ""
    path: str = ""
    request_id: str = ""
    build: str = ""

    @property
    def fingerprint(self) -> str:
        """Same type at the same place is the same error. Without a place, the message
        decides, with its numbers left out: they are ids and amounts, not causes."""
        cause = self.where or _NUMBER.sub("#", self.message)
        return hashlib.sha256(f"{self.kind}\x00{self.type}\x00{cause}".encode()).hexdigest()[:16]


@dataclass(frozen=True, slots=True)
class ErrorGroup:
    fingerprint: str
    count: int
    first_at: str
    first_build: str
    latest: ErrorReport


class ErrorTracker(Protocol):
    def record(self, report: ErrorReport) -> None: ...

    def recent(self, limit: int) -> Sequence[ErrorGroup]:
        """The groups seen most recently, newest first."""
        ...

    def resolve(self, fingerprint: str) -> bool:
        """Forget a group; False if there is none. It comes back if the error does."""
        ...


def report_exception(
    error: BaseException,
    *,
    at: str,
    message: str = "",
    path: str = "",
    request_id: str = "",
    build: str = "",
) -> ErrorReport:
    """A report of an exception that was caught, with its traceback (never its variables)."""
    lines = "".join(traceback.format_exception(error))
    text = str(error) or message
    return ErrorReport(
        kind="server",
        type=type(error).__name__,
        message=scrub(text)[:MAX_MESSAGE],
        where=_place(error),
        at=at,
        trace=scrub(lines)[-MAX_TRACE:],  # the end says what happened
        path=path,
        request_id=request_id,
        build=build,
    )


def _place(error: BaseException) -> str:
    frames = traceback.extract_tb(error.__traceback__)
    ours = [f for f in frames if Path(f.filename).is_relative_to(_PACKAGE)]
    if not (ours or frames):
        return ""
    frame = (ours or frames)[-1]
    file = Path(frame.filename)
    name = file.relative_to(_PACKAGE).as_posix() if ours else file.name
    # The function, not the line: the line moves with every edit above it.
    return f"{name} in {frame.name}"
