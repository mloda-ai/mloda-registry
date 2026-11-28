"""Fail-closed import guards.

Core guard: flags any ``mloda.core`` import under ``mloda/`` unless the ``(module, name)`` pair is allowlisted.
Backend guard: flags any ``mloda_plugins.compute_framework`` import or dotted path under ``mloda/``, ``tests/`` and
the markdown docs unless allowlisted. Import from the public ``mloda.user.<backend>`` modules instead."""

import ast
from collections.abc import Iterator
from pathlib import Path

import pytest

_REPO_ROOT = Path(__file__).resolve().parents[2]
_SCAN_ROOT = _REPO_ROOT / "mloda"

_TESTS_ROOT = _REPO_ROOT / "tests"
_DOC_GLOBS = ("*.md", "docs/**/*.md", "mloda/**/*.md")
_DEEP_BACKEND = "mloda_plugins.compute_framework"
_BASE = "mloda_plugins.compute_framework.base_implementations"

_SKIP_DIRS = {"__pycache__", "site-packages", "node_modules", "build", "dist", ".venv"}

# (module, name) pairs with no public mloda.user/mloda.provider equivalent yet. Keyed by the
# exact module too, so a name that merely matches one of these (imported from some other
# mloda.core module) is not silently exempt. A pair nothing imports fails the guard.
_ALLOWED_INTERNAL_IMPORTS: set[tuple[str, str]] = set()

# (module, name) pairs with no public mloda.user.<backend> export. A pair nothing imports fails the guard.
_ALLOWED_DEEP_BACKEND_IMPORTS: set[tuple[str, str]] = {
    (f"{_BASE}.duckdb.duckdb_mask_engine", "DuckDBMaskEngine"),
    (f"{_BASE}.pandas.pandas_mask_engine", "PandasMaskEngine"),
    (f"{_BASE}.polars.polars_expr_mask_engine", "PolarsExprMaskEngine"),
    (f"{_BASE}.pyarrow.pyarrow_mask_engine", "PyArrowMaskEngine"),
    (f"{_BASE}.python_dict.python_dict_mask_engine", "PythonDictMaskEngine"),
    (f"{_BASE}.sqlite.sqlite_mask_engine", "SqliteMaskEngine"),
    (f"{_BASE}.sqlite.sqlite_relation", "_next_table_name"),
}


def _is_core_module(name: str) -> bool:
    return name == "mloda.core" or name.startswith("mloda.core.")


def _skipped(rel: Path) -> bool:
    return any(part.startswith(".") or part in _SKIP_DIRS or part.endswith(".egg-info") for part in rel.parts)


def _parsed_modules(root: Path) -> Iterator[tuple[Path, ast.Module]]:
    """Yield (relative path, parsed tree) for each scannable .py file under root."""
    for path in root.rglob("*.py"):
        rel = path.relative_to(root)
        if _skipped(rel):
            continue
        if path.name == "test_no_internal_core_imports.py":
            continue
        try:
            source = path.read_text(encoding="utf-8")
        except (UnicodeDecodeError, OSError):
            continue
        try:
            tree = ast.parse(source, filename=str(path))
        except SyntaxError:
            continue
        yield rel, tree


def find_unused_allowlist_entries(
    root: Path, allowlist: set[tuple[str, str]] = _ALLOWED_INTERNAL_IMPORTS
) -> list[tuple[str, str]]:
    """Return sorted allowlist pairs never imported via `from <module> import <name>` under root."""
    used = {
        (node.module, alias.name)
        for _, tree in _parsed_modules(root)
        for node in ast.walk(tree)
        if isinstance(node, ast.ImportFrom) and node.module is not None
        for alias in node.names
    }
    return sorted(allowlist - used)


def find_internal_core_imports(root: Path, allowlist: set[tuple[str, str]] = _ALLOWED_INTERNAL_IMPORTS) -> list[str]:
    """Return "relpath:lineno: ..." for every non-allowlisted mloda.core import under root."""
    hits: list[str] = []
    for rel, tree in _parsed_modules(root):
        for node in ast.walk(tree):
            if isinstance(node, ast.ImportFrom):
                if node.module is None or not _is_core_module(node.module):
                    continue
                for alias in node.names:
                    if (node.module, alias.name) in allowlist:
                        continue
                    hits.append(f"{rel.as_posix()}:{node.lineno}: {alias.name} from {node.module}")
            elif isinstance(node, ast.Import):
                for alias in node.names:
                    if not _is_core_module(alias.name):
                        continue
                    # A bare module import has no single symbol name to check against the
                    # allowlist, so any bare `import mloda.core...` is flagged outright.
                    target = f" as {alias.asname}" if alias.asname else ""
                    hits.append(f"{rel.as_posix()}:{node.lineno}: import {alias.name}{target}")
    return sorted(hits)


def _is_deep_backend_module(name: str) -> bool:
    return name == _DEEP_BACKEND or name.startswith(_DEEP_BACKEND + ".")


def find_deep_backend_imports(root: Path, allowlist: set[tuple[str, str]] = _ALLOWED_DEEP_BACKEND_IMPORTS) -> list[str]:
    """Return "relpath:lineno: ..." for every non-allowlisted deep compute_framework import or string under root."""
    hint = "import from mloda.user.<backend> instead"
    hits: list[str] = []
    for rel, tree in _parsed_modules(root):
        where = rel.as_posix()
        for node in ast.walk(tree):
            if isinstance(node, ast.ImportFrom):
                if node.module is None:
                    continue
                module_is_deep = _is_deep_backend_module(node.module)
                for alias in node.names:
                    if (node.module, alias.name) in allowlist:
                        continue
                    if not module_is_deep and not _is_deep_backend_module(f"{node.module}.{alias.name}"):
                        continue
                    hits.append(f"{where}:{node.lineno}: {alias.name} from {node.module}; {hint}")
            elif isinstance(node, ast.Import):
                for alias in node.names:
                    if _is_deep_backend_module(alias.name):
                        hits.append(f"{where}:{node.lineno}: import {alias.name}; {hint}")
            elif isinstance(node, ast.Constant) and isinstance(node.value, str) and _DEEP_BACKEND in node.value:
                hits.append(f"{where}:{node.lineno}: string mentions {_DEEP_BACKEND}; {hint}")
    return sorted(hits)


def find_deep_backend_doc_mentions(root: Path) -> list[str]:
    """Return "relpath:lineno: ..." for every markdown line under root with the dotted deep backend path."""
    found = {path for pattern in _DOC_GLOBS for path in root.glob(pattern) if path.is_file()}
    hits: list[str] = []
    for path in found:
        rel = path.relative_to(root)
        if _skipped(rel):
            continue
        try:
            lines = path.read_text(encoding="utf-8").splitlines()
        except (UnicodeDecodeError, OSError):
            continue
        for lineno, line in enumerate(lines, start=1):
            if _DEEP_BACKEND in line:
                hits.append(f"{rel.as_posix()}:{lineno}: {_DEEP_BACKEND}; import from mloda.user.<backend> instead")
    return sorted(hits)


def _write(path: Path, body: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(body)


def test_migratable_symbol_import_flagged(tmp_path: Path) -> None:
    """A symbol with a public equivalent imported from mloda.core.* is flagged."""
    _write(tmp_path / "m.py", "from mloda.core.abstract_plugins.components.options import Options\n")
    hits = find_internal_core_imports(tmp_path)
    assert len(hits) == 1
    assert "Options" in hits[0]
    assert "m.py" in hits[0]


def test_nested_function_local_import_flagged(tmp_path: Path) -> None:
    """A function-local (nested) mloda.core.* import is also caught, not just module-level ones."""
    body = "def f():\n    from mloda.core.abstract_plugins.components.feature_set import FeatureSet\n    return FeatureSet\n"
    _write(tmp_path / "m.py", body)
    hits = find_internal_core_imports(tmp_path)
    assert len(hits) == 1
    assert "FeatureSet" in hits[0]


def test_allowlisted_internal_name_not_flagged(tmp_path: Path) -> None:
    """An allowlisted (module, name) pair is not flagged."""
    allowlist = {("mloda.core.a", "name")}
    _write(tmp_path / "m.py", "from mloda.core.a import name\n")
    assert find_internal_core_imports(tmp_path, allowlist) == []


def test_allowlist_is_keyed_by_module_and_name(tmp_path: Path) -> None:
    """A name that matches an allowlisted symbol but comes from a different module is still flagged."""
    allowlist = {("mloda.core.a", "name")}
    name = "name"
    _write(tmp_path / "m.py", f"from mloda.core.wrong_module import {name}\n")
    hits = find_internal_core_imports(tmp_path, allowlist)
    assert len(hits) == 1
    assert name in hits[0]
    assert "mloda.core.wrong_module" in hits[0]


def test_bare_module_import_flagged(tmp_path: Path) -> None:
    """A bare `import mloda.core.x` has no allowlisted case and is always flagged."""
    _write(tmp_path / "m.py", "import mloda.core.abstract_plugins.components.options\n")
    hits = find_internal_core_imports(tmp_path)
    assert len(hits) == 1
    assert "mloda.core.abstract_plugins.components.options" in hits[0]


def test_public_user_import_not_flagged(tmp_path: Path) -> None:
    """A public mloda.user import is not flagged."""
    _write(tmp_path / "m.py", "from mloda.user import Options\n")
    assert find_internal_core_imports(tmp_path) == []


def test_public_provider_import_not_flagged(tmp_path: Path) -> None:
    """A public mloda.provider import is not flagged."""
    _write(tmp_path / "m.py", "from mloda.provider import FeatureSet\n")
    assert find_internal_core_imports(tmp_path) == []


def test_guard_module_self_excluded(tmp_path: Path) -> None:
    """A file named like this guard module is skipped even with a flaggable import."""
    _write(
        tmp_path / "test_no_internal_core_imports.py",
        "from mloda.core.abstract_plugins.components.options import Options\n",
    )
    assert find_internal_core_imports(tmp_path) == []


def test_build_artifact_dirs_not_scanned(tmp_path: Path) -> None:
    """A flaggable file under a build artifact directory is not scanned."""
    body = "from mloda.core.abstract_plugins.components.options import Options\n"
    _write(tmp_path / "build" / "lib" / "m.py", body)
    _write(tmp_path / "dist" / "m.py", body)
    _write(tmp_path / "pkg.egg-info" / "m.py", body)
    _write(tmp_path / ".venv" / "lib" / "m.py", body)
    assert find_internal_core_imports(tmp_path) == []


def test_mloda_package_is_clean() -> None:
    """The mloda/ package must currently have zero non-allowlisted mloda.core imports."""
    offenders = find_internal_core_imports(_SCAN_ROOT)
    assert offenders == [], "Non-allowlisted mloda.core import found:\n" + "\n".join(offenders)


def test_unused_allowlist_entry_reported(tmp_path: Path) -> None:
    """Only the allowlist pair that no file imports is reported as unused."""
    allowlist = {("mloda.core.a", "used"), ("mloda.core.b", "unused")}
    _write(tmp_path / "m.py", "from mloda.core.a import used\n")
    assert find_unused_allowlist_entries(tmp_path, allowlist) == [("mloda.core.b", "unused")]


def test_unused_allowlist_entry_keyed_by_module_and_name(tmp_path: Path) -> None:
    """A name imported from a different module does not count as a use of the allowlist pair."""
    allowlist = {("mloda.core.a", "name")}
    _write(tmp_path / "m.py", "from mloda.core.other import name\n")
    assert find_unused_allowlist_entries(tmp_path, allowlist) == [("mloda.core.a", "name")]


def test_allowlist_has_no_stale_entries() -> None:
    """Every allowlisted (module, name) pair must be imported somewhere under mloda/."""
    stale = find_unused_allowlist_entries(_SCAN_ROOT)
    assert stale == [], "Stale allowlist entries not imported under mloda/:\n" + "\n".join(
        f"{name} from {module}" for module, name in stale
    )


_DUCKDB_FRAMEWORK = "mloda_plugins.compute_framework.base_implementations.duckdb.duckdb_framework"


@pytest.mark.parametrize(
    ("body", "name"),
    [
        (f"from {_DUCKDB_FRAMEWORK} import X\n", "X"),
        (f"from {_DUCKDB_FRAMEWORK} import X as Y\n", "X"),
        (f"def f():\n    from {_DUCKDB_FRAMEWORK} import X\n", "X"),
        ("from mloda_plugins.compute_framework import X\n", "X"),
        ("from mloda_plugins import compute_framework\n", "compute_framework"),
        (
            f"from {_DUCKDB_FRAMEWORK} import _next_table_name\n",
            "_next_table_name",
        ),
    ],
    ids=[
        "plain",
        "aliased",
        "function_local",
        "root_package",
        "root_package_submodule_name",
        "allowlist_keyed_by_module",
    ],
)
def test_deep_backend_import_flagged(tmp_path: Path, body: str, name: str) -> None:
    """A non-allowlisted deep from-import is flagged, aliased or function-local too."""
    _write(tmp_path / "m.py", body)
    hits = find_deep_backend_imports(tmp_path)
    assert len(hits) == 1
    assert name in hits[0]
    assert "m.py" in hits[0]
    assert "mloda.user" in hits[0]


def test_deep_backend_mixed_line_flags_only_non_allowlisted(tmp_path: Path) -> None:
    """On a mixed line only the non-allowlisted name is flagged."""
    module = f"{_BASE}.sqlite.sqlite_relation"
    _write(tmp_path / "m.py", f"from {module} import SqliteRelation, _next_table_name\n")
    hits = find_deep_backend_imports(tmp_path)
    assert len(hits) == 1
    assert "SqliteRelation" in hits[0]
    assert "_next_table_name" not in hits[0]


def test_deep_backend_bare_import_flagged(tmp_path: Path) -> None:
    """A bare `import mloda_plugins.compute_framework.x` is flagged."""
    _write(tmp_path / "m.py", "import mloda_plugins.compute_framework.base_implementations.duckdb\n")
    hits = find_deep_backend_imports(tmp_path)
    assert len(hits) == 1
    assert "mloda_plugins.compute_framework.base_implementations.duckdb" in hits[0]


def test_deep_backend_string_constant_flagged(tmp_path: Path) -> None:
    """A str constant containing a deep path (lazy "module:Class" path) is flagged."""
    _write(tmp_path / "m.py", f'PATH = "{_BASE}.duckdb.duckdb_framework:DuckDBFramework"\n')
    hits = find_deep_backend_imports(tmp_path)
    assert len(hits) == 1
    assert "m.py:1" in hits[0]


def test_public_backend_import_not_flagged(tmp_path: Path) -> None:
    """A public mloda.user.<backend> import is not flagged."""
    _write(tmp_path / "m.py", "from mloda.user.duckdb import quote_ident\n")
    assert find_deep_backend_imports(tmp_path) == []


def test_mloda_and_tests_have_no_deep_backend_imports() -> None:
    """mloda/ and top-level tests/ must have zero non-allowlisted deep compute_framework imports."""
    offenders = [f"{root.name}/{hit}" for root in (_SCAN_ROOT, _TESTS_ROOT) for hit in find_deep_backend_imports(root)]
    assert offenders == [], "Deep compute_framework import found:\n" + "\n".join(offenders)


def test_deep_backend_allowlist_has_no_stale_entries() -> None:
    """Every deep backend allowlist pair must be imported somewhere under mloda/."""
    stale = find_unused_allowlist_entries(_SCAN_ROOT, _ALLOWED_DEEP_BACKEND_IMPORTS)
    assert stale == [], "Stale deep backend allowlist entries not imported under mloda/:\n" + "\n".join(
        f"{name} from {module}" for module, name in stale
    )


def test_docs_dotted_path_flagged_and_slash_link_not(tmp_path: Path) -> None:
    """A dotted deep path line is flagged; a GitHub source link with slashes is not."""
    _write(
        tmp_path / "docs" / "a.md",
        f"ok\nsee [src](https://x/blob/main/mloda_plugins/compute_framework/y.py)\nfrom {_BASE}.duckdb import X\n",
    )
    hits = find_deep_backend_doc_mentions(tmp_path)
    assert len(hits) == 1
    assert hits[0].startswith("docs/a.md:3:")


def test_docs_have_no_deep_backend_paths() -> None:
    """The repo markdown docs must have zero dotted deep compute_framework paths."""
    offenders = find_deep_backend_doc_mentions(_REPO_ROOT)
    assert offenders == [], "Deep compute_framework path in docs:\n" + "\n".join(offenders)
