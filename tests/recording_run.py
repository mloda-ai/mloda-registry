"""A recording stand-in for subprocess.run, shared by the script tests."""

from __future__ import annotations

import subprocess  # nosec
from collections.abc import Callable
from typing import Any


def recording_run(
    calls: list[tuple[list[str], dict[str, Any]]], fail_on: str | None = None
) -> Callable[..., subprocess.CompletedProcess[str]]:
    """A subprocess.run fake that records each call and fails the ones whose command or input contains fail_on."""

    def fake_run(command: list[str], *args: Any, **kwargs: Any) -> subprocess.CompletedProcess[str]:
        calls.append((command, kwargs))
        failed = fail_on is not None and fail_on in " ".join(command) + str(kwargs.get("input", ""))
        return subprocess.CompletedProcess(command, 1 if failed else 0, "", "probe exploded" if failed else "")

    return fake_run
