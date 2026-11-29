"""Flags `read_text`/`write_text` and text-mode `subprocess` calls without an explicit `encoding`, whatever the
receiver (ruff's `PLW1514` only types `open` and `pathlib.Path`). Files that do not decode or parse are skipped."""

import ast
from pathlib import Path

import pytest

from tests.python_sources import parsed_modules

_REPO_ROOT = Path(__file__).resolve().parents[2]

_SUBPROCESS_RUNNERS = {"run", "check_output", "Popen", "call", "check_call"}
_SUBPROCESS_ALWAYS_TEXT = {"getoutput", "getstatusoutput"}
_TEXT_FLAGS = {"text", "universal_newlines", "errors"}
_HINT = 'pass encoding="utf-8"'


def _has_encoding(call: ast.Call) -> bool:
    return any(kw.arg == "encoding" and not _is_literal(kw.value, None) for kw in call.keywords)


def _is_literal(node: ast.expr, value: bool | None) -> bool:
    return isinstance(node, ast.Constant) and node.value is value


def _positional_count(call: ast.Call) -> int:
    return sum(not isinstance(arg, ast.Starred) for arg in call.args)


def _is_text_mode(call: ast.Call) -> bool:
    return any(
        kw.arg in _TEXT_FLAGS and not (_is_literal(kw.value, False) or _is_literal(kw.value, None))
        for kw in call.keywords
    )


def _subprocess_names(tree: ast.Module) -> tuple[set[str], dict[str, str]]:
    """Return (names bound to the subprocess module, local name -> subprocess function)."""
    modules: set[str] = set()
    functions: dict[str, str] = {}
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            modules.update(alias.asname or alias.name for alias in node.names if alias.name == "subprocess")
        elif isinstance(node, ast.ImportFrom) and node.module == "subprocess":
            functions.update({alias.asname or alias.name: alias.name for alias in node.names})
    return modules, functions


def _subprocess_function(call: ast.Call, modules: set[str], functions: dict[str, str]) -> str | None:
    func = call.func
    if isinstance(func, ast.Attribute) and isinstance(func.value, ast.Name) and func.value.id in modules:
        return func.attr
    if isinstance(func, ast.Name):
        return functions.get(func.id)
    return None


def _unspecified(call: ast.Call, modules: set[str], functions: dict[str, str]) -> str | None:
    """Describe the call if it uses the platform default encoding, else None."""
    func = call.func
    if isinstance(func, ast.Attribute) and func.attr == "read_text":
        # A positional argument is Path.read_text's encoding or Distribution.read_text's filename (no encoding).
        if _positional_count(call) == 0 and not _has_encoding(call):
            return "read_text without encoding"
    elif isinstance(func, ast.Attribute) and func.attr == "write_text":
        if _positional_count(call) < 2 and not _has_encoding(call):
            return "write_text without encoding"
    name = _subprocess_function(call, modules, functions)
    if name in _SUBPROCESS_ALWAYS_TEXT and not _has_encoding(call):
        return f"subprocess.{name} without encoding"
    if name in _SUBPROCESS_RUNNERS and not _has_encoding(call):
        if _is_text_mode(call) or any(kw.arg is None for kw in call.keywords):
            return f"text-mode subprocess.{name} without encoding"
    return None


def find_unspecified_encodings(root: Path) -> list[str]:
    """Return sorted "relpath:lineno: ..." for every call under root that falls back to the platform encoding."""
    hits: list[str] = []
    for rel, tree in parsed_modules(root):
        modules, functions = _subprocess_names(tree)
        for node in ast.walk(tree):
            if isinstance(node, ast.Call) and (what := _unspecified(node, modules, functions)):
                hits.append(f"{rel.as_posix()}:{node.lineno}: {what}; {_HINT}")
    return sorted(hits)


def _scan(tmp_path: Path, body: str) -> list[str]:
    (tmp_path / "m.py").write_text(body, encoding="utf-8")
    return find_unspecified_encodings(tmp_path)


@pytest.mark.parametrize(
    ("body", "lineno"),
    [
        ("(tmp_path / 'x').read_text()\n", 1),
        ("p.read_text()\n", 1),
        ("a.b.c.read_text()\n", 1),
        ("f().read_text()\n", 1),
        ("p.read_text(encoding=None)\n", 1),
        ("p.read_text(**kw)\n", 1),
        ("(tmp_path / 'x').write_text(data)\n", 1),
        ("p.write_text(data)\n", 1),
        ("a.b.write_text(data)\n", 1),
        ("f().write_text(data)\n", 1),
        ("p.write_text(data, encoding=None)\n", 1),
        ("p.write_text(data, **kw)\n", 1),
        ("import subprocess\nsubprocess.run(cmd, text=True)\n", 2),
        ("import subprocess\nsubprocess.check_output(cmd, text=True)\n", 2),
        ("import subprocess\nsubprocess.Popen(cmd, text=True)\n", 2),
        ("import subprocess\nsubprocess.call(cmd, text=True)\n", 2),
        ("import subprocess\nsubprocess.check_call(cmd, text=True)\n", 2),
        ("import subprocess\nsubprocess.run(cmd, universal_newlines=True)\n", 2),
        ("import subprocess\nsubprocess.run(cmd, errors='strict')\n", 2),
        ("import subprocess\nsubprocess.run(cmd, text=flag)\n", 2),
        ("import subprocess\nsubprocess.run(cmd, text=True, encoding=None)\n", 2),
        ("import subprocess\nsubprocess.run(cmd, **kw)\n", 2),
        ("import subprocess as sp\nsp.run(cmd, text=True)\n", 2),
        ("def f():\n    import subprocess\n    subprocess.run(cmd, text=True)\n", 3),
        ("def f():\n    import subprocess as sp\n    sp.run(cmd, text=True)\n", 3),
        ("from subprocess import run\nrun(cmd, text=True)\n", 2),
        ("from subprocess import run as r\nr(cmd, text=True)\n", 2),
        ("import subprocess\nsubprocess.getoutput(cmd)\n", 2),
        ("import subprocess\nsubprocess.getstatusoutput(cmd)\n", 2),
        ("from subprocess import getoutput\ngetoutput(cmd)\n", 2),
    ],
    ids=[
        "read_text_paren_expr",
        "read_text_name",
        "read_text_attr_chain",
        "read_text_call_result",
        "read_text_encoding_none",
        "read_text_kwargs_splat",
        "write_text_paren_expr",
        "write_text_name",
        "write_text_attr_chain",
        "write_text_call_result",
        "write_text_encoding_none",
        "write_text_kwargs_splat",
        "run_text",
        "check_output_text",
        "popen_text",
        "call_text",
        "check_call_text",
        "run_universal_newlines",
        "run_errors",
        "run_non_literal_text",
        "run_encoding_none",
        "run_kwargs_splat",
        "alias_module",
        "function_local_import",
        "function_local_alias",
        "from_import",
        "from_import_aliased",
        "getoutput",
        "getstatusoutput",
        "from_import_getoutput",
    ],
)
def test_unspecified_encoding_flagged(tmp_path: Path, body: str, lineno: int) -> None:
    """A text read/write or text-mode subprocess call without an encoding is flagged, whatever the receiver."""
    hits = _scan(tmp_path, body)
    assert len(hits) == 1
    assert hits[0].startswith(f"m.py:{lineno}:")


@pytest.mark.parametrize(
    "body",
    [
        "p.read_text(encoding='utf-8')\n",
        "p.write_text(data, encoding='utf-8')\n",
        "p.read_text('utf-8')\n",
        "p.write_text(data, 'utf-8')\n",
        "write_text(p, data)\n",
        "import subprocess\nsubprocess.run(cmd, capture_output=True)\n",
        "import subprocess\nsubprocess.run(cmd, text=False)\n",
        "import subprocess\nsubprocess.run(cmd, text=None)\n",
        "import subprocess\nsubprocess.run(cmd, text=True, encoding='utf-8')\n",
        "import subprocess\nsubprocess.run(cmd, errors='replace', encoding='utf-8')\n",
        "import subprocess\nsubprocess.getoutput(cmd, encoding='utf-8')\n",
        "def run(cmd, text=True):\n    return cmd\n\n\nrun(cmd, text=True)\n",
    ],
    ids=[
        "read_text_encoding_keyword",
        "write_text_encoding_keyword",
        "read_text_positional_encoding",
        "write_text_positional_encoding",
        "bare_name_helper",
        "subprocess_bytes_mode",
        "text_false",
        "text_none",
        "encoding_given",
        "errors_with_encoding",
        "getoutput_with_encoding",
        "unrelated_run",
    ],
)
def test_explicit_or_binary_call_not_flagged(tmp_path: Path, body: str) -> None:
    """An explicit encoding, a bytes-mode subprocess, a bare-name helper and a non-subprocess run() are not flagged."""
    assert _scan(tmp_path, body) == []


def test_hits_sorted_with_posix_relpaths(tmp_path: Path) -> None:
    """Hits across two files in a subdirectory come back sorted with posix relative paths."""
    (tmp_path / "pkg").mkdir()
    (tmp_path / "pkg" / "b.py").write_text("p.read_text()\n", encoding="utf-8")
    (tmp_path / "pkg" / "a.py").write_text("p.write_text(data)\n", encoding="utf-8")
    hits = find_unspecified_encodings(tmp_path)
    assert [hit.split(":")[0] for hit in hits] == ["pkg/a.py", "pkg/b.py"]


def test_repo_has_no_unspecified_text_encoding() -> None:
    """Every `.py` file under the repo root, outside the skipped directories, passes an explicit text encoding."""
    offenders = find_unspecified_encodings(_REPO_ROOT)
    assert offenders == [], f"{len(offenders)} call(s) use the platform default encoding:\n" + "\n".join(offenders)
