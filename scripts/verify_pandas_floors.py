#!/usr/bin/env python3
"""Run each data-operations leaf's pandas suites at the pandas floor that leaf declares.

Leaves are grouped by their declared pandas specifier; per group pandas is installed into the current
environment (numpy held), its version is checked, and the leaves' test_pandas*.py suites run.

Run: tox -e pandas-floors
Exit code: 1 if any group fails to install, resolves the wrong version or fails its tests, 0 otherwise.
"""

from __future__ import annotations

import importlib.metadata
import os
import re
import runpy
import subprocess  # nosec
import sys
import tempfile
from collections.abc import Callable
from pathlib import Path
from types import ModuleType
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent

# Not a plain import: this script is also loaded by file path in tests, where scripts/ is not on sys.path.
_load_sibling: Callable[[str], ModuleType] = runpy.run_path(str(REPO_ROOT / "scripts" / "script_loader.py"))[
    "load_sibling"
]
leaf_packages: Callable[[dict[str, dict[str, Any]]], list[tuple[str, dict[str, Any]]]] = _load_sibling(
    "verify_backend_extras"
).leaf_packages

_FLOOR = re.compile(r">=\s*[0-9][\w.]*")
_PYTEST_FILES = "test_pandas.py test_pandas_*.py"


def pandas_specifier(entry: dict[str, Any]) -> str | None:
    """Specifier of the pandas requirement in the leaf's pandas extra ('' if bare); None without that extra."""
    requirements = entry.get("optional_dependencies", {}).get("pandas")
    if requirements is None:
        return None
    for requirement in requirements:
        match = re.fullmatch(r"pandas\s*(.*)", requirement.strip())
        if match is None:
            continue
        specifier = match.group(1).replace(" ", "")
        if specifier and not _FLOOR.fullmatch(specifier):
            raise ValueError(f"pandas specifier {specifier!r} must be bare or a single '>=X'")
        return specifier
    raise ValueError(f"pandas extra {requirements!r} has no pandas requirement")


def _version_key(version: str) -> tuple[int, ...]:
    parts = [int(p) for p in re.findall(r"\d+", version)]
    while parts and parts[-1] == 0:
        parts.pop()
    return tuple(parts)


def floor_groups(packages: dict[str, dict[str, Any]]) -> dict[str, list[Path]]:
    """Specifier -> tests dirs of the leaves declaring it; bare first, then ascending floors."""
    groups: dict[str, list[Path]] = {}
    for name, entry in leaf_packages(packages):
        specifier = pandas_specifier(entry)
        if specifier is None:
            continue
        tests_dir = REPO_ROOT / str(entry["path"]) / "tests"
        if not (list(tests_dir.rglob("test_pandas.py")) + list(tests_dir.rglob("test_pandas_*.py"))):
            raise ValueError(f"{name}: no test_pandas.py or test_pandas_*.py under {tests_dir}")
        groups.setdefault(specifier, []).append(tests_dir)
    return dict(sorted(groups.items(), key=lambda item: (item[0] != "", _version_key(item[0][2:]))))


def install_commands(specifier: str, numpy_version: str) -> list[list[str]]:
    """The uv commands that put the group's pandas in place with numpy held."""
    python = ["--python", sys.executable]
    held = f"numpy=={numpy_version}"
    if specifier:
        return [["uv", "pip", "install", *python, "--only-binary", ":all:", f"pandas=={specifier[2:]}", held]]
    return [
        ["uv", "pip", "uninstall", *python, "pandas"],
        ["uv", "pip", "install", *python, "--resolution", "lowest-direct", "--only-binary", ":all:", "pandas", held],
    ]


def _tail(result: subprocess.CompletedProcess[str]) -> str:
    return (result.stderr or result.stdout or "")[-500:]


def verify_group(specifier: str, dirs: list[Path] | list[str]) -> str | None:
    """Install the group's pandas, check it, run its suites; error message or None."""
    label = specifier or "bare (lowest)"
    numpy_version = importlib.metadata.version("numpy")
    with tempfile.TemporaryDirectory() as tmpdir:
        # Run from a temp dir so the checkout's [tool.uv] settings do not apply.
        for command in install_commands(specifier, numpy_version):
            result = subprocess.run(command, capture_output=True, text=True, cwd=tmpdir)  # nosec
            if result.returncode != 0:
                return f"pandas {label}: {' '.join(command)} failed:\n{_tail(result)}"
        probe = [sys.executable, "-c", "import pandas; print(pandas.__version__)"]
        result = subprocess.run(probe, capture_output=True, text=True, cwd=tmpdir)  # nosec
    if result.returncode != 0:
        return f"pandas {label}: import failed:\n{_tail(result)}"
    version = result.stdout.strip()
    print(f"pandas {label}: resolved {version}", flush=True)
    if specifier and _version_key(version) != _version_key(specifier[2:]):
        return f"pandas {label}: expected {specifier[2:]} but resolved {version}"
    workers = os.environ.get("PYTEST_WORKERS", "2")
    command = [
        sys.executable,
        "-m",
        "pytest",
        "-n",
        workers,
        "--dist",
        "worksteal",
        "-rs",
        "-o",
        f"python_files={_PYTEST_FILES}",
        *[str(d) for d in dirs],
    ]
    run = subprocess.run(command, cwd=REPO_ROOT)  # nosec
    if run.returncode != 0:
        return f"pandas {label} ({version}): pytest failed"
    return None


def main() -> int:
    if os.environ.get("TOX_ENV_NAME") != "pandas-floors":
        print("This runs only under `tox -e pandas-floors` (it uninstalls and downgrades pandas in the running env).")
        return 1
    load_packages_config: Callable[[], dict[str, dict[str, Any]]] = _load_sibling(
        "published_packages"
    ).load_packages_config
    os.chdir(REPO_ROOT)
    errors: list[str] = []
    for specifier, dirs in floor_groups(load_packages_config()).items():
        error = verify_group(specifier, dirs)
        if error is not None:
            print(f"✗ {error}")
            errors.append(error)
    if errors:
        print("\n❌ Errors:")
        for error in errors:
            print(f"  - {error}")
        return 1
    print("\n✅ every pandas suite passes at its declared floor")
    return 0


if __name__ == "__main__":
    sys.exit(main())
