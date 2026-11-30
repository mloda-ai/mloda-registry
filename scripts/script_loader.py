"""Shared helpers for scripts/: switch to UTF-8 output, and import a sibling scripts/ module by file path,
so an arbitrary cwd cannot break the import."""

from __future__ import annotations

import importlib.util
import io
import os
import sys
from pathlib import Path
from types import ModuleType

_SCRIPTS_DIR = Path(__file__).resolve().parent


def use_utf8() -> None:
    """Switch this process's stdout/stderr, and any child Python, to UTF-8."""
    os.environ["PYTHONUTF8"] = "1"
    os.environ["PYTHONIOENCODING"] = "utf-8"
    if isinstance(sys.stdout, io.TextIOWrapper):
        sys.stdout.reconfigure(encoding="utf-8")
    if isinstance(sys.stderr, io.TextIOWrapper):
        sys.stderr.reconfigure(encoding="utf-8", errors="backslashreplace")


def load_sibling(name: str) -> ModuleType:
    """Load scripts/<name>.py by file path."""
    path = _SCRIPTS_DIR / f"{name}.py"
    if not path.exists():
        raise ImportError(f"{path} is missing; a scripts/ verifier derives its checks from {name}")
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise ImportError(f"could not load spec for {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module
