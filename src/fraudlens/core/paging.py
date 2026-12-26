"""Reading a long log one page at a time (FL-88).

A cursor names the last entry the caller has seen, not a position, so entries that arrive
between two pages neither repeat nor hide any.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

#: Entries one read asks the store for: a page of matches rarely needs a second.
CHUNK = 500

Entry = Mapping[str, Any]
#: ``read(count, before)``: up to ``count`` entries older than the cursor ``before`` (None:
#: from the newest), newest first, each with its own cursor.
Read = Callable[[int, str | None], Sequence[tuple[str, Entry]]]


@dataclass(frozen=True, slots=True)
class Page:
    entries: list[Entry]  # newest first
    next_cursor: str | None  # None: nothing older is left
    scanned: int  # entries looked at, matching or not


def read_page(
    read: Read,
    matches: Callable[[Entry], bool],
    *,
    limit: int,
    scan: int,
    cursor: str | None = None,
) -> Page:
    """The next ``limit`` matching entries, looking at no more than ``scan``.

    It stops at the first entry past the page, so the usual page reads one chunk however
    long the log is. When ``scan`` runs out first, the page is short but has a cursor to go
    on from.
    """
    if limit < 1 or scan < 1:
        raise ValueError("limit and scan must be positive")
    found: list[Entry] = []
    scanned = 0
    while scanned < scan:
        wanted = min(CHUNK, scan - scanned)
        rows = read(wanted, cursor)
        for position, entry in rows:
            if len(found) == limit:
                return Page(found, cursor, scanned)
            scanned += 1
            cursor = position
            if matches(entry):
                found.append(entry)
        if len(rows) < wanted:
            return Page(found, None, scanned)
    return Page(found, cursor, scanned)
