"""Every text file the code writes or reads names its encoding.

Without ``encoding=``, Python uses the platform's default: UTF-8 on Linux and macOS but the
ANSI code page (often cp1252) on Windows. A report written on Windows then breaks the
``ruff format --check`` step in CI, and a JSON file written on one OS can fail to load on
another. Binary reads and writes (``"rb"``, ``"wb"``) are exempt.
"""

from __future__ import annotations

import ast
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
CHECKED = ("src", "scripts")
TEXT_METHODS = {"read_text", "write_text"}
NOT_FILES = {"gzip", "zipfile", "tarfile", "io", "os"}  # .open on these is not Path.open


def _mode(call: ast.Call, position: int) -> ast.expr | None:
    for keyword in call.keywords:
        if keyword.arg == "mode":
            return keyword.value
    return call.args[position] if len(call.args) > position else None


def _missing_encoding(call: ast.Call) -> bool:
    if any(keyword.arg == "encoding" for keyword in call.keywords):
        return False
    func = call.func
    if isinstance(func, ast.Attribute) and func.attr in TEXT_METHODS:
        return True
    if isinstance(func, ast.Name) and func.id == "open":
        mode = _mode(call, 1)
    elif isinstance(func, ast.Attribute) and func.attr == "open":
        owner = func.value
        if isinstance(owner, ast.Name) and (owner.id[:1].isupper() or owner.id in NOT_FILES):
            return False  # a classmethod such as SequenceStore.open, or a module function
        mode = _mode(call, 0)
    else:
        return False
    if mode is None:
        return True
    return isinstance(mode, ast.Constant) and isinstance(mode.value, str) and "b" not in mode.value


def test_text_file_io_names_its_encoding() -> None:
    offenders = []
    for folder in CHECKED:
        for path in sorted((ROOT / folder).rglob("*.py")):
            tree = ast.parse(path.read_text(encoding="utf-8"))
            offenders += [
                f"{path.relative_to(ROOT)}:{node.lineno}"
                for node in ast.walk(tree)
                if isinstance(node, ast.Call) and _missing_encoding(node)
            ]
    assert not offenders, 'add encoding="utf-8" to: ' + ", ".join(offenders)


def test_the_check_catches_a_missing_encoding() -> None:
    def calls(source: str) -> list[bool]:
        tree = ast.parse(source)
        return [_missing_encoding(n) for n in ast.walk(tree) if isinstance(n, ast.Call)]

    assert calls("p.write_text('x')") == [True]
    assert calls("open(p, 'w')") == [True]
    assert calls("p.open()") == [True]
    assert calls("p.read_text(encoding='utf-8')") == [False]
    assert calls("open(p, 'rb')") == [False]
    assert calls("p.open('wb')") == [False]
    assert calls("SequenceStore.open(layout)") == [False]
