"""Scripts that print non-ASCII text must switch themselves and their children to UTF-8."""

from __future__ import annotations

import ast
import os
import subprocess  # nosec
import sys
from pathlib import Path

import pytest

SCRIPTS_DIR = Path(__file__).resolve().parents[2] / "scripts"

_CHILD = """\
import runpy
import subprocess
import sys

runpy.run_path(sys.argv[1])["use_utf8"]()
print("\\u2713", flush=True)
print("\\u2713\\udcff", file=sys.stderr, flush=True)
subprocess.run([sys.executable, "-c", "import sys; print(chr(0x2713)); print(sys.flags.utf8_mode)"], check=True)
"""


def _has_non_ascii_string(path: Path) -> bool:
    tree = ast.parse(path.read_text(encoding="utf-8"))
    return any(
        isinstance(node, ast.Constant) and isinstance(node.value, str) and not node.value.isascii()
        for node in ast.walk(tree)
    )


NON_ASCII_SCRIPTS = sorted(path.name for path in SCRIPTS_DIR.glob("*.py") if _has_non_ascii_string(path))
assert NON_ASCII_SCRIPTS, "no script with non-ASCII strings found; the main block check would be vacuous"


def _is_main_guard(node: ast.stmt) -> bool:
    return isinstance(node, ast.If) and ast.unparse(node.test) == "__name__ == '__main__'"


def _calls_use_utf8(node: ast.AST) -> bool:
    return (
        isinstance(node, ast.Call)
        and isinstance(node.func, ast.Subscript)
        and isinstance(node.func.slice, ast.Constant)
        and node.func.slice.value == "use_utf8"
    )


def test_use_utf8_covers_this_process_and_its_children() -> None:
    env = {**os.environ, "PYTHONUTF8": "0", "PYTHONIOENCODING": "cp1252"}
    result = subprocess.run(  # nosec
        [sys.executable, "-c", _CHILD, str(SCRIPTS_DIR / "script_loader.py")], env=env, capture_output=True, timeout=60
    )
    assert result.returncode == 0, result.stderr.decode(errors="replace")
    check_mark = "✓".encode()
    assert result.stdout.splitlines() == [check_mark, check_mark, b"1"]
    assert check_mark + b"\\udcff" in result.stderr


@pytest.mark.parametrize("script", NON_ASCII_SCRIPTS)
def test_script_with_non_ascii_strings_calls_use_utf8_in_main(script: str) -> None:
    tree = ast.parse((SCRIPTS_DIR / script).read_text(encoding="utf-8"))
    guards = [node for node in tree.body if isinstance(node, ast.If) and _is_main_guard(node)]
    assert guards, f"{script} has no __main__ block"
    first = guards[0].body[0]
    assert isinstance(first, ast.Expr) and _calls_use_utf8(first.value), (
        f"{script} prints non-ASCII text but its __main__ block does not call use_utf8() first"
    )


def test_script_main_block_runs() -> None:
    env = {**os.environ, "PYTHONUTF8": "0", "PYTHONIOENCODING": "cp1252"}
    result = subprocess.run(  # nosec
        [sys.executable, str(SCRIPTS_DIR / "verify_published_imports.py"), "--help"],
        env=env,
        capture_output=True,
        text=True,
        encoding="utf-8",
        timeout=60,
    )
    assert result.returncode == 0, result.stderr
    assert "Traceback" not in result.stderr
