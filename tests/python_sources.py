"""Python source walker shared by the end2end guard tests."""

from __future__ import annotations

import ast
import os
from collections.abc import Collection, Iterator
from pathlib import Path

_SKIP_DIRS = {"__pycache__", "site-packages", "node_modules", "build", "dist", ".venv"}


def _skipped_part(part: str) -> bool:
    return part.startswith(".") or part in _SKIP_DIRS or part.endswith(".egg-info")


def skipped(rel: Path) -> bool:
    """True if any part of the relative path is a dot, cache, build or environment entry."""
    return any(_skipped_part(part) for part in rel.parts)


def parsed_modules(root: Path, exclude_names: Collection[str] = ()) -> Iterator[tuple[Path, ast.Module]]:
    """Yield (relative path, parsed tree) for each scannable .py file under root, in sorted order."""
    for dirpath, dirnames, filenames in os.walk(root):
        dirnames[:] = sorted(d for d in dirnames if not _skipped_part(d))
        for name in sorted(filenames):
            if not name.endswith(".py") or _skipped_part(name) or name in exclude_names:
                continue
            path = Path(dirpath) / name
            try:
                source = path.read_text(encoding="utf-8")
            except (UnicodeDecodeError, OSError):
                continue
            try:
                tree = ast.parse(source, filename=str(path))
            except SyntaxError:
                continue
            yield path.relative_to(root), tree
