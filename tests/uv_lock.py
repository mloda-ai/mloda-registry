"""uv.lock version lookup shared by the tests."""

from __future__ import annotations

import re
from pathlib import Path

_UV_LOCK = Path(__file__).resolve().parents[1] / "uv.lock"


def locked_version(name: str) -> str:
    """The version uv.lock locks for package ``name``."""
    match = re.search(
        rf'^name = "{re.escape(name)}"\nversion = "([^"]+)"', _UV_LOCK.read_text(encoding="utf-8"), re.MULTILINE
    )
    assert match is not None, f"uv.lock does not lock {name}"
    return match.group(1)
