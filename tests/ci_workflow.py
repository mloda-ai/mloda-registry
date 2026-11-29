"""Readers for ci.yaml jobs and uv.lock versions shared by the tests."""

from __future__ import annotations

import re
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[1]
_CI_WORKFLOW = _REPO_ROOT / ".github" / "workflows" / "ci.yaml"
_UV_LOCK = _REPO_ROOT / "uv.lock"


def job_text(name: str) -> str:
    """Text of the ci.yaml job ``name``, up to the next job."""
    match = re.search(
        rf"^  {re.escape(name)}:\n(.*?)(?=^  [\w-]+:\n|\Z)",
        _CI_WORKFLOW.read_text(encoding="utf-8"),
        re.MULTILINE | re.DOTALL,
    )
    assert match is not None, f".github/workflows/ci.yaml has no '{name}' job"
    return match.group(1)


def locked_version(name: str) -> str:
    """Version of package ``name`` locked in uv.lock."""
    match = re.search(
        rf'^name = "{re.escape(name)}"\nversion = "([^"]+)"', _UV_LOCK.read_text(encoding="utf-8"), re.MULTILINE
    )
    assert match is not None, f"uv.lock does not lock {name}"
    return match.group(1)
