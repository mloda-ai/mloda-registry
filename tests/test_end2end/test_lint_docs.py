"""Tests for scripts/lint_docs.py.

The lint script is not a packaged module, so it's loaded via a sys.path
insert. ``tests/**`` has ``E402`` ignored in ruff config so the post-path
import does not trip the linter.
"""

import sys
from pathlib import Path

import pytest

_REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(_REPO_ROOT / "scripts"))

import lint_docs


def _write(path: Path, body: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(body, encoding="utf-8")


def test_empty_tree_only_root_index(tmp_path: Path) -> None:
    _write(tmp_path / "index.md", "# Root\n")
    assert lint_docs.find_orphan_guides(tmp_path) == []


# (root index body, target file name, target body) triples whose link form must reach the target.
REACHING_LINK_FORMS = [
    pytest.param("# Root\n\n[Guide](guide.md)\n", "guide.md", "# Guide\n", id="linked_guide"),
    pytest.param(
        "# Root\n\n[Guide](guide.md#section)\n", "guide.md", "# Guide\n\n## Section\n", id="anchor_bearing_link"
    ),
    # A link with nested brackets in its text must still resolve to the target.
    pytest.param("# Root\n\n[a [nested] label](foo.md)\n", "foo.md", "# Foo\n", id="nested_bracket_link_text"),
    pytest.param("# Root\n\nsee [the wrapped\nguide](guide.md)\n", "guide.md", "# Guide\n", id="wrapped_link_text"),
]


@pytest.mark.parametrize(("index_body", "target_name", "target_body"), REACHING_LINK_FORMS)
def test_link_form_reaches_target(index_body: str, target_name: str, target_body: str, tmp_path: Path) -> None:
    _write(tmp_path / "index.md", index_body)
    _write(tmp_path / target_name, target_body)
    assert lint_docs.find_orphan_guides(tmp_path) == []


def test_unlinked_guide_flagged(tmp_path: Path) -> None:
    _write(tmp_path / "index.md", "# Root\n")
    _write(tmp_path / "orphan.md", "# Orphan\n")
    errors = lint_docs.find_orphan_guides(tmp_path)
    assert len(errors) == 1
    assert "orphan.md" in errors[0]


def test_transitive_reach_via_subdir_index(tmp_path: Path) -> None:
    _write(tmp_path / "index.md", "# Root\n\n[Sub](sub/index.md)\n")
    _write(tmp_path / "sub" / "index.md", "# Sub\n\n[Leaf](leaf.md)\n")
    _write(tmp_path / "sub" / "leaf.md", "# Leaf\n")
    assert lint_docs.find_orphan_guides(tmp_path) == []


def test_unlinked_subdir_index_is_flagged(tmp_path: Path) -> None:
    """Regression for the fixed CONFIRMED hole: subdir index.md is no longer exempt."""
    _write(tmp_path / "index.md", "# Root\n")
    _write(tmp_path / "sub" / "index.md", "# Sub\n\n[Leaf](leaf.md)\n")
    _write(tmp_path / "sub" / "leaf.md", "# Leaf\n")
    errors = lint_docs.find_orphan_guides(tmp_path)
    flagged = {Path(err.split(":")[0]).as_posix() for err in errors}
    assert "sub/index.md" in flagged
    assert "sub/leaf.md" in flagged


def test_link_inside_code_fence_is_ignored(tmp_path: Path) -> None:
    """Regression for the fenced-code fix: links inside ``` blocks don't fabricate edges."""
    _write(
        tmp_path / "index.md",
        "# Root\n\n```markdown\n[fake](only-in-fence.md)\n```\n",
    )
    _write(tmp_path / "only-in-fence.md", "# OnlyInFence\n")
    errors = lint_docs.find_orphan_guides(tmp_path)
    assert any("only-in-fence.md" in err for err in errors)


def test_http_link_does_not_count_as_local(tmp_path: Path) -> None:
    _write(tmp_path / "index.md", "# Root\n\n[Ext](https://example.com/foo.md)\n")
    _write(tmp_path / "foo.md", "# Local foo\n")
    errors = lint_docs.find_orphan_guides(tmp_path)
    assert any("foo.md" in err for err in errors)


def test_missing_root_index_returns_sentinel(tmp_path: Path) -> None:
    errors = lint_docs.find_orphan_guides(tmp_path)
    assert len(errors) == 1
    assert "missing root index" in errors[0]


def test_missing_root_index_names_scope_directory(tmp_path: Path) -> None:
    """The sentinel names the orphan-scope dir, which is no longer the same dir the linter walks."""
    guides = tmp_path / "guides"
    guides.mkdir()
    errors = lint_docs.find_orphan_guides(guides)
    assert len(errors) == 1
    assert errors[0] == "guides/index.md: missing root index for orphan check"
    assert str(tmp_path) not in errors[0]


def test_link_outside_docs_dir_does_not_crash(tmp_path: Path) -> None:
    outside = tmp_path.parent / "outside.md"
    outside.write_text("# Outside\n", encoding="utf-8")
    docs = tmp_path / "docs"
    _write(docs / "index.md", "# Root\n\n[Outside](../outside.md)\n")
    assert lint_docs.find_orphan_guides(docs) == []


def test_docs_dir_is_repo_docs_root() -> None:
    """DOCS_DIR is the docs root and GUIDES_DIR its guides subdir; re-narrowing DOCS_DIR breaks this."""
    assert lint_docs.DOCS_DIR == _REPO_ROOT / "docs"
    assert lint_docs.GUIDES_DIR == _REPO_ROOT / "docs" / "guides"
    assert lint_docs.GUIDES_DIR.is_dir()
    outside_guides = [p for p in lint_docs.DOCS_DIR.rglob("*.md") if not p.is_relative_to(lint_docs.GUIDES_DIR)]
    assert outside_guides, "markdown outside docs/guides must exist and be in lint scope"


def test_broken_link_suppresses_orphan_cascade(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """A link error inside guides can corrupt the reachability BFS, so it still suppresses the orphan check."""
    # "plgins" is an intentional typo: it's what makes the link broken for this test.
    _write(tmp_path / "guides" / "index.md", "# Guides\n\n[Plugins](plgins/index.md)\n")
    _write(tmp_path / "guides" / "plugins" / "index.md", "# Plugins\n\n[A](a.md)\n")
    _write(tmp_path / "guides" / "plugins" / "a.md", "# A\n")
    monkeypatch.setattr(lint_docs, "DOCS_DIR", tmp_path)
    monkeypatch.setattr(lint_docs, "GUIDES_DIR", tmp_path / "guides")
    empty_plugin_source = tmp_path / "empty_plugin_source"
    empty_plugin_source.mkdir()
    monkeypatch.setattr(lint_docs, "PLUGIN_SOURCE_DIR", empty_plugin_source)
    rc = lint_docs.main()
    out = capsys.readouterr().out
    assert rc == 1
    assert "broken link" in out
    assert "orphan guide" not in out


def test_docs_root_link_error_does_not_suppress_guides_orphan_check(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """A broken link outside guides cannot corrupt the guides BFS, so the orphan check must still run."""
    _write(tmp_path / "guides" / "index.md", "# Guides\n")
    _write(tmp_path / "guides" / "stray.md", "# Stray\n")
    _write(tmp_path / "packaging.md", "# Packaging\n\n[Missing](missing.md)\n")
    monkeypatch.setattr(lint_docs, "DOCS_DIR", tmp_path)
    monkeypatch.setattr(lint_docs, "GUIDES_DIR", tmp_path / "guides")
    empty_plugin_source = tmp_path / "empty_plugin_source"
    empty_plugin_source.mkdir()
    monkeypatch.setattr(lint_docs, "PLUGIN_SOURCE_DIR", empty_plugin_source)
    rc = lint_docs.main()
    out = capsys.readouterr().out
    assert rc == 1
    assert "broken link" in out
    assert "packaging.md" in out
    assert "stray.md: orphan guide" in out


def test_clean_tree_runs_orphan_check(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    _write(tmp_path / "index.md", "# Root\n")
    _write(tmp_path / "orphan.md", "# Orphan\n")
    monkeypatch.setattr(lint_docs, "DOCS_DIR", tmp_path)
    monkeypatch.setattr(lint_docs, "GUIDES_DIR", tmp_path)
    empty_plugin_source = tmp_path / "empty_plugin_source"
    empty_plugin_source.mkdir()
    monkeypatch.setattr(lint_docs, "PLUGIN_SOURCE_DIR", empty_plugin_source)
    rc = lint_docs.main()
    out = capsys.readouterr().out
    assert rc == 1
    assert "orphan guide" in out
    assert "orphan.md" in out


def test_main_flags_broken_link_outside_guides(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Markdown at the docs root (packaging.md, releasing.md) is link-checked, not only docs/guides."""
    _write(tmp_path / "guides" / "index.md", "# Guides\n")
    _write(tmp_path / "packaging.md", "# Packaging\n\n[Missing](missing.md)\n")
    monkeypatch.setattr(lint_docs, "DOCS_DIR", tmp_path)
    monkeypatch.setattr(lint_docs, "GUIDES_DIR", tmp_path / "guides")
    empty_plugin_source = tmp_path / "empty_plugin_source"
    empty_plugin_source.mkdir()
    monkeypatch.setattr(lint_docs, "PLUGIN_SOURCE_DIR", empty_plugin_source)
    rc = lint_docs.main()
    out = capsys.readouterr().out
    assert rc == 1
    assert "broken link" in out
    assert "packaging.md" in out


def test_main_flags_bare_fence_outside_guides(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """The fence check follows the widened walk: a bare ``` opener at the docs root is flagged."""
    _write(tmp_path / "guides" / "index.md", "# Guides\n")
    _write(tmp_path / "releasing.md", "# Releasing\n\n```\nuv build\n```\n")
    monkeypatch.setattr(lint_docs, "DOCS_DIR", tmp_path)
    monkeypatch.setattr(lint_docs, "GUIDES_DIR", tmp_path / "guides")
    empty_plugin_source = tmp_path / "empty_plugin_source"
    empty_plugin_source.mkdir()
    monkeypatch.setattr(lint_docs, "PLUGIN_SOURCE_DIR", empty_plugin_source)
    rc = lint_docs.main()
    out = capsys.readouterr().out
    assert rc == 1
    assert "bare fenced-code opener" in out
    assert "releasing.md" in out


def test_orphan_check_stays_scoped_to_guides(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Docs-root files are not guides, so they are never orphans; unlinked files under guides still are."""
    _write(tmp_path / "guides" / "index.md", "# Guides\n")
    _write(tmp_path / "guides" / "stray.md", "# Stray\n")
    _write(tmp_path / "packaging.md", "# Packaging\n")
    monkeypatch.setattr(lint_docs, "DOCS_DIR", tmp_path)
    monkeypatch.setattr(lint_docs, "GUIDES_DIR", tmp_path / "guides")
    empty_plugin_source = tmp_path / "empty_plugin_source"
    empty_plugin_source.mkdir()
    monkeypatch.setattr(lint_docs, "PLUGIN_SOURCE_DIR", empty_plugin_source)
    rc = lint_docs.main()
    out = capsys.readouterr().out
    assert rc == 1
    assert "stray.md: orphan guide" in out
    assert "packaging.md" not in out


def test_fenced_broken_link_is_ignored_by_link_check(tmp_path: Path) -> None:
    """Broken links inside ``` fences must not be flagged by the relative-link check."""
    md_file = tmp_path / "a.md"
    content = "# A\n\n```markdown\n[fake](missing.md)\n```\n"
    _write(md_file, content)
    assert lint_docs.check_relative_links_and_anchors(md_file, content) == []


@pytest.mark.parametrize(
    ("check", "target", "message"),
    [
        pytest.param("check_relative_links_and_anchors", "missing.md", "broken link", id="markdown-link"),
        pytest.param("check_relative_links_and_anchors", "b.md#nope", "broken anchor", id="markdown-anchor"),
        pytest.param("check_relative_file_links", "../missing.py", "broken file link", id="file-link"),
    ],
)
@pytest.mark.parametrize(
    ("text", "flagged"),
    [
        pytest.param("link text", True, id="single-line"),
        pytest.param("the wrapped\nlink text", True, id="wrapped"),
        pytest.param("the wrapped\n\nlink text", False, id="blank-line"),
        pytest.param("the wrapped\r\n\r\nlink text", False, id="blank-line-crlf"),
    ],
)
def test_relative_link_checks_flag_broken_targets(
    tmp_path: Path, check: str, target: str, message: str, text: str, flagged: bool
) -> None:
    """A broken target is flagged on the line the link starts; link text spanning a blank line is no link."""
    md_file = tmp_path / "a.md"
    content = f"# A\n\nsee [{text}]({target})\n"
    _write(md_file, content)
    _write(tmp_path / "b.md", "# B\n\n## real\n")
    errors = getattr(lint_docs, check)(md_file, content)
    if not flagged:
        assert errors == []
        return
    assert len(errors) == 1
    assert f"a.md:3: {message} -> {target}" in errors[0]


def test_check_relative_links_accepts_valid_anchor(tmp_path: Path) -> None:
    a_file = tmp_path / "a.md"
    content = "# A\n\n[link](b.md#real)\n"
    _write(a_file, content)
    _write(tmp_path / "b.md", "# B\n\n## real\n")
    assert lint_docs.check_relative_links_and_anchors(a_file, content) == []


def test_link_cycle_terminates(tmp_path: Path) -> None:
    _write(tmp_path / "index.md", "# Root\n\n[A](a.md)\n")
    _write(tmp_path / "a.md", "# A\n\n[B](b.md)\n")
    _write(tmp_path / "b.md", "# B\n\n[A](a.md)\n")
    assert lint_docs.find_orphan_guides(tmp_path) == []


def test_multiple_orphans_reported_sorted(tmp_path: Path) -> None:
    _write(tmp_path / "index.md", "# Root\n")
    _write(tmp_path / "z_orphan.md", "# Z\n")
    _write(tmp_path / "a_orphan.md", "# A\n")
    _write(tmp_path / "m_orphan.md", "# M\n")
    errors = lint_docs.find_orphan_guides(tmp_path)
    orphan_errors = [err for err in errors if "orphan.md" in err]
    assert len(orphan_errors) == 3
    names = [err.split(":")[0] for err in orphan_errors]
    assert names == ["a_orphan.md", "m_orphan.md", "z_orphan.md"]


def test_check_internal_imports_flags_mloda_core_import(tmp_path: Path) -> None:
    md_file = tmp_path / "a.md"
    content = "# A\n\n```python\nfrom mloda.core.something import X\n```\n"
    _write(md_file, content)
    errors = lint_docs.check_internal_imports(md_file, content)
    assert len(errors) == 1
    assert "internal import" in errors[0]
    assert "mloda.core" in errors[0]
    assert errors[0].startswith(f"{md_file}:4:")


def test_check_internal_imports_reports_own_line_for_repeated_import(tmp_path: Path) -> None:
    """Identical imports in separate fences must report their own line numbers."""
    md_file = tmp_path / "a.md"
    content = (
        "# Guide\n"
        "\n"
        "```python\n"
        "from mloda.core.abstract_plugins.components.options import Options\n"
        "```\n"
        "\n"
        "Some prose in between.\n"
        "Padding line.\n"
        "Padding line.\n"
        "Padding line.\n"
        "\n"
        "```python\n"
        "from mloda.core.abstract_plugins.components.options import Options\n"
        "```\n"
    )
    _write(md_file, content)
    errors = lint_docs.check_internal_imports(md_file, content)
    assert len(errors) == 2
    assert errors[0].startswith(f"{md_file}:4:")
    assert errors[1].startswith(f"{md_file}:13:")


def test_check_internal_imports_ignores_prose_match(tmp_path: Path) -> None:
    """The internal-import check must only scan inside fenced code blocks."""
    md_file = tmp_path / "a.md"
    content = "# A\n\nDo not write `from mloda.core.` in prose, but here we just mention it.\n"
    _write(md_file, content)
    assert lint_docs.check_internal_imports(md_file, content) == []


# Spec-field spellings that DefaultOptionKeys must not be used for: none of them are members of the
# current DefaultOptionKeys, and ``explanation`` was never a member at all.
RETIRED_SPEC_FIELDS = [
    "explanation",
    "allowed_values",
    "default",
    "strict_validation",
    "element_validator",
    "required_when",
    "match_guard",
]

# Members that survive the retirement and must never be flagged.
SURVIVING_OPTION_KEYS = ["context", "group", "in_features"]


@pytest.mark.parametrize("field", RETIRED_SPEC_FIELDS)
def test_check_retired_property_spec_spellings_flags_retired_option_key(field: str, tmp_path: Path) -> None:
    md_file = tmp_path / "a.md"
    content = f"# A\n\n```python\nkey = DefaultOptionKeys.{field}\n```\n"
    _write(md_file, content)
    errors = lint_docs.check_retired_property_spec_spellings(md_file, content)
    assert len(errors) == 1
    assert f"DefaultOptionKeys.{field}" in errors[0]
    assert "retired" in errors[0].lower()


@pytest.mark.parametrize("field", SURVIVING_OPTION_KEYS)
def test_check_retired_property_spec_spellings_allows_surviving_option_key(field: str, tmp_path: Path) -> None:
    """``context``, ``group`` and ``in_features`` still exist on DefaultOptionKeys."""
    md_file = tmp_path / "a.md"
    content = f"# A\n\n```python\nkey = DefaultOptionKeys.{field}\n```\n"
    _write(md_file, content)
    assert lint_docs.check_retired_property_spec_spellings(md_file, content) == []


# Snippets the retired-spelling check must leave alone, each with the reason it is legal.
ACCEPTED_SPEC_SNIPPETS = [
    # Like the internal-import check, only fenced code blocks are scanned.
    pytest.param(
        "# A\n\nThe retired `DefaultOptionKeys.allowed_values` spelling is gone; use `property_spec` instead.\n",
        id="prose_match",
    ),
    # The builder form is the supported spelling; its ``allowed_values={...}`` kwarg is not a spec value.
    pytest.param(
        "# A\n"
        "\n"
        "```python\n"
        "PROPERTY_MAPPING = {\n"
        '    "operation_type": property_spec(\n'
        '        "Arithmetic operation",\n'
        "        strict=True,\n"
        '        allowed_values={"add": "Addition", "sub": "Subtraction"},\n'
        '        default="add",\n'
        "    ),\n"
        "}\n"
        "```\n",
        id="property_spec_value",
    ),
    # ``DefaultOptionKeys.in_features`` as the mapping KEY stays valid when the value is a ``property_spec``.
    pytest.param(
        "# A\n"
        "\n"
        "```python\n"
        "PROPERTY_MAPPING = {\n"
        "    DefaultOptionKeys.in_features: property_spec(\n"
        '        "Source feature",\n'
        "        context=True,\n"
        "    ),\n"
        "}\n"
        "```\n",
        id="in_features_mapping_key",
    ),
    # ``: {`` inside an explanation string is prose, not a raw dict value.
    pytest.param(
        '# A\n\n```python\nPROPERTY_MAPPING = {\n    "fmt": property_spec("Template, e.g. {col}: {value}"),\n}\n```\n',
        id="colon_brace_inside_string",
    ),
    # ``: {`` inside a trailing comment is not a raw dict value either.
    pytest.param(
        "# A\n"
        "\n"
        "```python\n"
        "PROPERTY_MAPPING = {\n"
        '    "op": property_spec("Arithmetic"),  # shape: {value: doc}\n'
        "}\n"
        "```\n",
        id="colon_brace_in_comment",
    ),
    # A dict nested inside a ``property_spec(...)`` kwarg is not a PROPERTY_MAPPING value.
    pytest.param(
        "# A\n"
        "\n"
        "```python\n"
        "PROPERTY_MAPPING = {\n"
        '    "op": property_spec("Arithmetic", allowed_values={"add": {"alias": "plus"}}),\n'
        "}\n"
        "```\n",
        id="nested_dict_in_kwarg",
    ),
    # A ```text fence quoting a migration message is documentation, not code: skip both checks.
    pytest.param(
        "# A\n"
        "\n"
        "```text\n"
        "AttributeError: DefaultOptionKeys.allowed_values does not exist on the unreleased core.\n"
        "The old shape was: PROPERTY_MAPPING = {\n"
        '    "operation_type": {"explanation": "Arithmetic operation"},\n'
        "}\n"
        "```\n",
        id="non_python_fence",
    ),
    # Guide snippets are often fragments: a bare dict body must not raise and must not be read as a raw dict.
    pytest.param(
        '# A\n\n```python\n    "aggregation_type": ...,\n    "order_by": property_spec("x"),\n```\n',
        id="unparseable_fence",
    ),
    # A mapping cut off before its closing brace must not fall back to a scan that misreads the entries.
    pytest.param(
        "# A\n"
        "\n"
        "```python\n"
        "PROPERTY_MAPPING = {\n"
        '    "fmt": property_spec("Template, e.g. {col}: {value}"),\n'
        "    ...\n"
        "```\n",
        id="truncated_mapping_fence",
    ),
]


@pytest.mark.parametrize("content", ACCEPTED_SPEC_SNIPPETS)
def test_check_retired_property_spec_spellings_accepts_snippet(content: str, tmp_path: Path) -> None:
    md_file = tmp_path / "a.md"
    _write(md_file, content)
    assert lint_docs.check_retired_property_spec_spellings(md_file, content) == []


def test_check_retired_property_spec_spellings_reports_file_and_line(tmp_path: Path) -> None:
    md_file = tmp_path / "a.md"
    content = "# A\n\nIntro prose.\n\n```python\nSPEC = {\n    DefaultOptionKeys.strict_validation: True,\n}\n```\n"
    _write(md_file, content)
    errors = lint_docs.check_retired_property_spec_spellings(md_file, content)
    assert len(errors) == 1
    assert errors[0].startswith(f"{md_file}:7:")


# Raw dict PROPERTY_MAPPING values, paired with the 1-based line the single error must point at.
# A raw dict value now raises ValueError at class definition, so the error is reported where the dict opens.
FLAGGED_RAW_DICT_SNIPPETS = [
    pytest.param(
        "# A\n"
        "\n"
        "```python\n"
        "PROPERTY_MAPPING = {\n"
        '    "operation_type": {\n'
        '        "explanation": "Arithmetic operation",\n'
        "    },\n"
        "}\n"
        "```\n",
        5,
        id="raw_dict_spec",
    ),
    # A raw dict value written entirely on the PROPERTY_MAPPING opener line is still a raw dict.
    pytest.param(
        '# A\n\n```python\nPROPERTY_MAPPING = {"operation_type": {"explanation": "Arithmetic operation"}}\n```\n',
        4,
        id="single_line_raw_dict",
    ),
    # The first entry may open on the opener line and close later; it must still be checked.
    pytest.param(
        "# A\n"
        "\n"
        "```python\n"
        'PROPERTY_MAPPING = {"operation_type": {\n'
        '    "explanation": "Arithmetic operation",\n'
        "}}\n"
        "```\n",
        4,
        id="raw_dict_opened_on_mapping_line",
    ),
    # An unbalanced paren inside a string literal must not hide the following raw dict entry.
    pytest.param(
        "# A\n"
        "\n"
        "```python\n"
        "PROPERTY_MAPPING = {\n"
        '    "a": property_spec("mismatched ( paren in text"),\n'
        '    "b": {"explanation": "raw"},\n'
        "}\n"
        "```\n",
        6,
        id="raw_dict_after_paren_in_string",
    ),
    # An unbalanced brace inside a string literal must not hide the following raw dict entry.
    pytest.param(
        "# A\n"
        "\n"
        "```python\n"
        "PROPERTY_MAPPING = {\n"
        '    "a": property_spec(r"pattern with a { brace"),\n'
        '    "b": {"explanation": "raw"},\n'
        "}\n"
        "```\n",
        6,
        id="raw_dict_after_brace_in_string",
    ),
]


@pytest.mark.parametrize(("content", "expected_line"), FLAGGED_RAW_DICT_SNIPPETS)
def test_check_retired_property_spec_spellings_flags_raw_dict_value(
    content: str, expected_line: int, tmp_path: Path
) -> None:
    md_file = tmp_path / "a.md"
    _write(md_file, content)
    errors = lint_docs.check_retired_property_spec_spellings(md_file, content)
    assert len(errors) == 1
    assert errors[0].startswith(f"{md_file}:{expected_line}:")
    assert "property_spec" in errors[0]


def test_check_retired_property_spec_spellings_scans_py_alias_fence(tmp_path: Path) -> None:
    """```py is a python fence too, so both checks still apply inside it."""
    md_file = tmp_path / "a.md"
    content = (
        "# A\n"
        "\n"
        "```py\n"
        "PROPERTY_MAPPING = {\n"
        '    "operation_type": {"explanation": "Arithmetic operation"},\n'
        "}\n"
        "key = DefaultOptionKeys.allowed_values\n"
        "```\n"
    )
    _write(md_file, content)
    errors = lint_docs.check_retired_property_spec_spellings(md_file, content)
    assert len(errors) == 2
    assert any(err.startswith(f"{md_file}:5:") and "property_spec" in err for err in errors)
    assert any("DefaultOptionKeys.allowed_values" in err for err in errors)


def test_main_reports_retired_property_spec_spellings(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    _write(
        tmp_path / "index.md",
        "# Root\n\n```python\nkey = DefaultOptionKeys.allowed_values\n```\n",
    )
    monkeypatch.setattr(lint_docs, "DOCS_DIR", tmp_path)
    monkeypatch.setattr(lint_docs, "GUIDES_DIR", tmp_path)
    empty_plugin_source = tmp_path / "empty_plugin_source"
    empty_plugin_source.mkdir()
    monkeypatch.setattr(lint_docs, "PLUGIN_SOURCE_DIR", empty_plugin_source)
    rc = lint_docs.main()
    out = capsys.readouterr().out
    assert rc == 1
    assert "DefaultOptionKeys.allowed_values" in out


def test_main_flags_broken_link_in_top_level_markdown(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """A broken relative .md link in a repo-root file must fail the lint gate."""
    docs = tmp_path / "docs"
    guides = docs / "guides"
    _write(guides / "index.md", "# Root\n")
    _write(
        tmp_path / "README.md",
        "# README\n\n[Guide](docs/guides/index.md)\n\n[Missing](missing.md)\n",
    )
    monkeypatch.setattr(lint_docs, "DOCS_DIR", docs)
    monkeypatch.setattr(lint_docs, "GUIDES_DIR", guides)
    monkeypatch.setattr(lint_docs, "REPO_ROOT", tmp_path)
    empty_plugin_source = tmp_path / "empty_plugin_source"
    empty_plugin_source.mkdir()
    monkeypatch.setattr(lint_docs, "PLUGIN_SOURCE_DIR", empty_plugin_source)
    rc = lint_docs.main()
    out = capsys.readouterr().out
    assert rc == 1
    assert "broken link" in out
    assert "missing.md" in out


def test_main_flags_bare_fence_in_top_level_markdown(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """A bare fenced-code opener in a repo-root file must fail the lint gate."""
    docs = tmp_path / "docs"
    guides = docs / "guides"
    _write(guides / "index.md", "# Root\n")
    _write(tmp_path / "README.md", "# README\n\n```\nplain\n```\n")
    monkeypatch.setattr(lint_docs, "DOCS_DIR", docs)
    monkeypatch.setattr(lint_docs, "GUIDES_DIR", guides)
    monkeypatch.setattr(lint_docs, "REPO_ROOT", tmp_path)
    empty_plugin_source = tmp_path / "empty_plugin_source"
    empty_plugin_source.mkdir()
    monkeypatch.setattr(lint_docs, "PLUGIN_SOURCE_DIR", empty_plugin_source)
    rc = lint_docs.main()
    out = capsys.readouterr().out
    assert rc == 1
    assert "bare fenced-code opener" in out


def test_main_orphan_check_ignores_top_level_markdown(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Orphan reachability is guides-only; root files need no inbound links."""
    docs = tmp_path / "docs"
    guides = docs / "guides"
    _write(guides / "index.md", "# Root\n")
    _write(tmp_path / "notes.md", "# Notes\n")
    monkeypatch.setattr(lint_docs, "DOCS_DIR", docs)
    monkeypatch.setattr(lint_docs, "GUIDES_DIR", guides)
    monkeypatch.setattr(lint_docs, "REPO_ROOT", tmp_path)
    empty_plugin_source = tmp_path / "empty_plugin_source"
    empty_plugin_source.mkdir()
    monkeypatch.setattr(lint_docs, "PLUGIN_SOURCE_DIR", empty_plugin_source)
    rc = lint_docs.main()
    out = capsys.readouterr().out
    assert rc == 0
    assert "orphan" not in out


def test_main_reads_markdown_as_utf8(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Non-ASCII UTF-8 in guides must not crash on Windows' GBK locale."""
    docs = tmp_path / "docs"
    guides = docs / "guides"
    _write(guides / "index.md", "# Root\n\n[Guide](guide.md)\n")
    _write(guides / "guide.md", "# Guide\n\n```text\n\u251c\u2500\u2500 plugin\n```\n")
    monkeypatch.setattr(lint_docs, "DOCS_DIR", docs)
    monkeypatch.setattr(lint_docs, "GUIDES_DIR", guides)
    monkeypatch.setattr(lint_docs, "REPO_ROOT", tmp_path)
    empty_plugin_source = tmp_path / "empty_plugin_source"
    empty_plugin_source.mkdir()
    monkeypatch.setattr(lint_docs, "PLUGIN_SOURCE_DIR", empty_plugin_source)
    rc = lint_docs.main()
    assert rc == 0


def test_missing_root_index_uses_relative_path(tmp_path: Path) -> None:
    errors = lint_docs.find_orphan_guides(tmp_path)
    assert len(errors) == 1
    assert str(tmp_path) not in errors[0]


# check_source_property_mapping: same checks as check_retired_property_spec_spellings, applied
# directly to a whole .py file's content (no markdown fence extraction, offset always 0).


def test_plugin_source_dir_is_repo_mloda_root() -> None:
    """PLUGIN_SOURCE_DIR is the mloda/ package root scanned for source-level checks."""
    assert lint_docs.PLUGIN_SOURCE_DIR == _REPO_ROOT / "mloda"
    assert lint_docs.PLUGIN_SOURCE_DIR.is_dir()


def test_check_source_property_mapping_flags_raw_dict_value(tmp_path: Path) -> None:
    py_file = tmp_path / "base.py"
    content = (
        'PROPERTY_MAPPING = {\n    "operation_type": {\n        "explanation": "Arithmetic operation",\n    },\n}\n'
    )
    _write(py_file, content)
    errors = lint_docs.check_source_property_mapping(py_file, content)
    assert len(errors) == 1
    # The nested dict literal opens on line 2; the error must point there, not at the
    # PROPERTY_MAPPING assignment line.
    assert errors[0].startswith(f"{py_file}:2:")
    assert "property_spec" in errors[0]


def test_check_source_property_mapping_accepts_property_spec_values(tmp_path: Path) -> None:
    """No false positive when every PROPERTY_MAPPING value is a property_spec(...) call."""
    py_file = tmp_path / "base.py"
    content = (
        "PROPERTY_MAPPING = {\n"
        '    "operation_type": property_spec(\n'
        '        "Arithmetic operation",\n'
        "        strict=True,\n"
        '        allowed_values={"add": "Addition", "sub": "Subtraction"},\n'
        '        default="add",\n'
        "    ),\n"
        "}\n"
    )
    _write(py_file, content)
    assert lint_docs.check_source_property_mapping(py_file, content) == []


def test_check_source_property_mapping_flags_retired_option_key(tmp_path: Path) -> None:
    """The retired-spelling check is exhaustively field-tested against RETIRED_SPEC_FIELDS for
    check_retired_property_spec_spellings above; check_source_property_mapping delegates to the
    same underlying walk, so one representative field is enough to prove the delegation works."""
    py_file = tmp_path / "base.py"
    content = "key = DefaultOptionKeys.allowed_values\n"
    _write(py_file, content)
    errors = lint_docs.check_source_property_mapping(py_file, content)
    assert len(errors) == 1
    assert "DefaultOptionKeys.allowed_values" in errors[0]
    assert "retired" in errors[0].lower()
    assert errors[0].startswith(f"{py_file}:1:")


def test_check_source_property_mapping_accepts_surviving_option_key(tmp_path: Path) -> None:
    """``context`` still exists on DefaultOptionKeys; see the note on the retired-key test above
    for why one representative field suffices here."""
    py_file = tmp_path / "base.py"
    content = "key = DefaultOptionKeys.context\n"
    _write(py_file, content)
    assert lint_docs.check_source_property_mapping(py_file, content) == []


def test_check_source_property_mapping_returns_empty_for_syntax_error(tmp_path: Path) -> None:
    """A .py file that fails to parse yields no findings; unlike the markdown-fence path, there is no
    textual fallback scan. The fixture carries a retired DefaultOptionKeys spelling that a textual
    fallback (``_textual_retired_option_keys``) would catch if it were wired in, so this actually
    distinguishes the two behaviors rather than passing regardless."""
    py_file = tmp_path / "broken.py"
    content = "if True\n    x = DefaultOptionKeys.explanation\n"
    _write(py_file, content)
    assert lint_docs.check_source_property_mapping(py_file, content) == []


def test_main_reports_raw_dict_in_plugin_source(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    docs = tmp_path / "docs"
    _write(docs / "index.md", "# Root\n")
    plugin_src = tmp_path / "plugin_src"
    _write(
        plugin_src / "a" / "b" / "base.py",
        'PROPERTY_MAPPING = {\n    "operation_type": {\n        "explanation": "Arithmetic operation",\n    },\n}\n',
    )
    monkeypatch.setattr(lint_docs, "DOCS_DIR", docs)
    monkeypatch.setattr(lint_docs, "GUIDES_DIR", docs)
    monkeypatch.setattr(lint_docs, "PLUGIN_SOURCE_DIR", plugin_src)
    rc = lint_docs.main()
    out = capsys.readouterr().out
    assert rc == 1
    assert "raw dict PROPERTY_MAPPING" in out
    assert "base.py" in out


def test_check_source_property_mapping_has_no_findings_in_real_plugin_source() -> None:
    """Regression guard: production PROPERTY_MAPPING declarations are property_spec(...) calls,
    not raw dicts, and plugin source uses no retired DefaultOptionKeys spelling."""
    findings = [
        error
        for py_file in sorted(lint_docs.PLUGIN_SOURCE_DIR.rglob("*.py"))
        for error in lint_docs.check_source_property_mapping(py_file, py_file.read_text(encoding="utf-8"))
    ]
    assert findings == []


# check_readme_plugin_table: published data-operation packages must appear in the README Plugins table.

_DATA_OP_PACKAGES_TOML = """
[packages.mloda-community-data-operations]
path = "mloda/community/feature_groups/data_operations"
published = true

[packages.mloda-community-aggregation]
path = "mloda/community/feature_groups/data_operations/aggregation"
published = true

[packages.mloda-community-rank]
path = "mloda/community/feature_groups/data_operations/row_preserving/rank"
published = true

[packages.mloda-community-unreleased]
path = "mloda/community/feature_groups/data_operations/row_preserving/unreleased"
"""

_COMPLETE_TABLE = (
    "## Plugins\n\n"
    "| Plugin | Feature name |\n"
    "|--------|--------------|\n"
    "| `mloda-community-aggregation` | ... |\n"
    "| `mloda-community-rank` | ... |\n"
    "\n## PyPI packages\n"
)


def test_check_readme_plugin_table_accepts_complete_table(tmp_path: Path) -> None:
    readme = tmp_path / "README.md"
    _write(readme, _COMPLETE_TABLE)
    packages_config = tmp_path / "packages.toml"
    _write(packages_config, _DATA_OP_PACKAGES_TOML)
    assert lint_docs.check_readme_plugin_table(readme, packages_config) == []


def test_check_readme_plugin_table_flags_missing_package(tmp_path: Path) -> None:
    readme = tmp_path / "README.md"
    _write(readme, "## Plugins\n\n| `mloda-community-aggregation` | ... |\n\n## PyPI packages\n")
    packages_config = tmp_path / "packages.toml"
    _write(packages_config, _DATA_OP_PACKAGES_TOML)
    errors = lint_docs.check_readme_plugin_table(readme, packages_config)
    assert len(errors) == 1
    assert "mloda-community-rank" in errors[0]


def test_published_data_operation_packages_excludes_base_and_unpublished(tmp_path: Path) -> None:
    """The shared data-operations base and an unpublished package must never be required in the table."""
    packages_config = tmp_path / "packages.toml"
    _write(packages_config, _DATA_OP_PACKAGES_TOML)
    packages = lint_docs._load_packages_config(packages_config)
    assert lint_docs._published_data_operation_packages(packages) == [
        "mloda-community-aggregation",
        "mloda-community-rank",
    ]


def test_check_readme_plugin_table_ignores_matches_outside_plugins_section(tmp_path: Path) -> None:
    """A package name mentioned elsewhere in the README does not satisfy the Plugins table requirement."""
    readme = tmp_path / "README.md"
    _write(
        readme,
        "## Plugins\n\n| `mloda-community-aggregation` | ... |\n\n## PyPI packages\n\n`mloda-community-rank`\n",
    )
    packages_config = tmp_path / "packages.toml"
    _write(packages_config, _DATA_OP_PACKAGES_TOML)
    errors = lint_docs.check_readme_plugin_table(readme, packages_config)
    assert len(errors) == 1
    assert "mloda-community-rank" in errors[0]


def test_check_readme_plugin_table_ignores_prose_mention_inside_plugins_section(tmp_path: Path) -> None:
    """A package name mentioned in prose inside the Plugins section, but not in a table row, still counts missing."""
    readme = tmp_path / "README.md"
    _write(
        readme,
        "## Plugins\n\n"
        "| `mloda-community-aggregation` | ... |\n\n"
        "Also published: `mloda-community-rank` (not yet in the table above).\n\n"
        "## PyPI packages\n",
    )
    packages_config = tmp_path / "packages.toml"
    _write(packages_config, _DATA_OP_PACKAGES_TOML)
    errors = lint_docs.check_readme_plugin_table(readme, packages_config)
    assert len(errors) == 1
    assert "mloda-community-rank" in errors[0]


def test_check_readme_plugin_table_handles_plugins_as_last_section(tmp_path: Path) -> None:
    """The Plugins section must be read to end-of-file when no further ``## `` heading follows."""
    readme = tmp_path / "README.md"
    _write(readme, "# Root\n\n" + _COMPLETE_TABLE.rsplit("\n## PyPI packages\n", 1)[0] + "\n")
    packages_config = tmp_path / "packages.toml"
    _write(packages_config, _DATA_OP_PACKAGES_TOML)
    assert lint_docs.check_readme_plugin_table(readme, packages_config) == []


def test_check_readme_plugin_table_missing_readme_is_flagged(tmp_path: Path) -> None:
    packages_config = tmp_path / "packages.toml"
    _write(packages_config, _DATA_OP_PACKAGES_TOML)
    errors = lint_docs.check_readme_plugin_table(tmp_path / "missing.md", packages_config)
    assert len(errors) == 1
    assert "not found" in errors[0]


def test_check_readme_plugin_table_missing_packages_config_is_flagged(tmp_path: Path) -> None:
    readme = tmp_path / "README.md"
    _write(readme, _COMPLETE_TABLE)
    errors = lint_docs.check_readme_plugin_table(readme, tmp_path / "missing.toml")
    assert len(errors) == 1
    assert "not found" in errors[0]


def test_published_data_operation_packages_real_config_excludes_base() -> None:
    """Regression guard: the real config/packages.toml base package stays excluded from the required set."""
    packages = lint_docs._load_packages_config(lint_docs.PACKAGES_CONFIG)
    names = lint_docs._published_data_operation_packages(packages)
    assert "mloda-community-data-operations" not in names
    assert "mloda-community-aggregation" in names


def test_check_readme_plugin_table_real_repo_readme_is_complete() -> None:
    """Regression guard: the real README Plugins table stays in sync with published data-operation packages."""
    assert lint_docs.check_readme_plugin_table(lint_docs.README_PATH, lint_docs.PACKAGES_CONFIG) == []


_GUIDE = "docs/guides/data-operation-patterns/07-percentile-rank-offset.md"
_RANK_WITH_GUIDE_TOML = _DATA_OP_PACKAGES_TOML.replace(
    'row_preserving/rank"\npublished = true\n',
    f'row_preserving/rank"\npublished = true\nguide = "{_GUIDE}"\n',
)
_SHARED_GUIDE_TOML = _RANK_WITH_GUIDE_TOML.replace(
    'aggregation"\npublished = true\n',
    f'aggregation"\npublished = true\nguide = "{_GUIDE}"\n',
)
_AGG_PLAIN = "| `mloda-community-aggregation` | ... |"
_RANK_PLAIN = "| `mloda-community-rank` | ... |"


@pytest.mark.parametrize(
    ("packages_toml", "rows", "expected"),
    [
        pytest.param(
            _RANK_WITH_GUIDE_TOML,
            f"{_AGG_PLAIN}\n| [`mloda-community-rank`]({_GUIDE}) | ... |",
            [],
            id="guide-linked",
        ),
        pytest.param(
            _RANK_WITH_GUIDE_TOML,
            f"{_AGG_PLAIN}\n{_RANK_PLAIN}",
            [("mloda-community-rank", _GUIDE)],
            id="guide-not-linked",
        ),
        pytest.param(_DATA_OP_PACKAGES_TOML, f"{_AGG_PLAIN}\n{_RANK_PLAIN}", [], id="no-guide"),
        pytest.param(
            _SHARED_GUIDE_TOML,
            f"| [`mloda-community-aggregation`]({_GUIDE}) | ... |\n{_RANK_PLAIN}",
            [("mloda-community-rank", _GUIDE)],
            id="shared-guide-only-own-row-counts",
        ),
        pytest.param(
            _RANK_WITH_GUIDE_TOML,
            _AGG_PLAIN,
            [("mloda-community-rank", "missing")],
            id="guide-package-absent-from-table-reports-only-missing",
        ),
    ],
)
def test_check_readme_plugin_table_requires_guide_link_in_row(
    tmp_path: Path, packages_toml: str, rows: str, expected: list[tuple[str, str]]
) -> None:
    """A published data-operation package with a guide must link that guide in its own Plugins table row."""
    readme = tmp_path / "README.md"
    _write(readme, f"## Plugins\n\n{rows}\n\n## PyPI packages\n")
    packages_config = tmp_path / "packages.toml"
    _write(packages_config, packages_toml)
    errors = lint_docs.check_readme_plugin_table(readme, packages_config)
    assert len(errors) == len(expected), errors
    for error, (name, needle) in zip(errors, expected):
        assert name in error
        assert needle in error


REPOSITORY = "https://github.com/o/r"


def _guide_config(root: Path, guide_line: str) -> Path:
    """Write a one-package config at root/config/packages.toml, plus a shared.toml with ``REPOSITORY``."""
    config = root / "config" / "packages.toml"
    _write(config, f'[packages.mloda-x]\npath = "mloda/x"\n{guide_line}')
    _write(root / "config" / "shared.toml", f'[project.urls]\nRepository = "{REPOSITORY}"\n')
    return config


@pytest.mark.parametrize(
    ("guide", "guide_files", "flagged"),
    [
        pytest.param("docs/missing.md", {}, True, id="missing-file"),
        pytest.param("../outside.md", {}, True, id="escapes-repo-root"),
        pytest.param("{outside}", {}, True, id="absolute-path"),
        pytest.param("docs/g.md#nope", {"docs/g.md": "# Real\n"}, True, id="anchor-not-a-heading"),
        pytest.param("docs/g.md", {"docs/g.md": "# Real\n"}, False, id="existing-path"),
        pytest.param("docs/g.md#real", {"docs/g.md": "# Real\n"}, False, id="resolving-anchor"),
        pytest.param(None, {}, False, id="no-guide"),
        pytest.param(5, {}, True, id="non-string-guide"),
    ],
)
def test_check_package_guides(
    tmp_path: Path, guide: str | int | None, guide_files: dict[str, str], flagged: bool
) -> None:
    """A guide must be a file inside the repo root and its anchor a heading of it; each finding names the package."""
    root = tmp_path / "repo"
    outside = tmp_path / "outside.md"
    _write(outside, "# Outside\n")
    for rel, body in guide_files.items():
        _write(root / rel, body)
    if isinstance(guide, str):
        guide = guide.replace("{outside}", outside.as_posix())
    guide_toml = f'"{guide}"' if isinstance(guide, str) else guide
    config = _guide_config(root, "" if guide is None else f"guide = {guide_toml}\n")

    errors = lint_docs.check_package_guides(config)

    if not flagged:
        assert errors == []
        return
    assert len(errors) == 1
    assert "mloda-x" in errors[0]
    if isinstance(guide, str):
        assert guide in errors[0]


@pytest.mark.parametrize(
    ("published", "readme_body", "flagged"),
    [
        pytest.param(True, "# T\n\n[doc](docs/g.md)\n", (3, "use an absolute URL"), id="relative-link"),
        pytest.param(
            True,
            "# T\n\nsee [Names Claimed by an\nInstalled Package](../../docs/x.md)\n",
            (3, "use an absolute URL"),
            id="relative-link-wrapped-text",
        ),
        pytest.param(True, "# T\n\n[web](https://example.test/g.md)\n", None, id="absolute-link"),
        pytest.param(True, "# T\n\n[here](#install)\n", None, id="anchor-only-link"),
        pytest.param(True, "# T\n\n```markdown\n[doc](docs/g.md)\n```\n", None, id="fenced-link"),
        pytest.param(False, "# T\n\n[doc](docs/g.md)\n", None, id="unpublished-skipped"),
        pytest.param(True, None, None, id="published-without-readme-skipped"),
        pytest.param(True, f"# T\n\n[g]({REPOSITORY}/blob/main/docs/g.md)\n", None, id="repo-link-existing-path"),
        pytest.param(
            True, f"# T\n\n[g]({REPOSITORY}/blob/main/docs/g.md#real)\n", None, id="repo-link-resolving-anchor"
        ),
        pytest.param(
            True,
            f"# T\n\n[g]({REPOSITORY}/blob/main/docs/missing.md)\n",
            (3, "is not a file inside the repo"),
            id="repo-link-missing-file",
        ),
        pytest.param(
            True,
            f"# T\n\n[g]({REPOSITORY}/blob/main/docs/g.md#nope)\n",
            (3, "has no such heading"),
            id="repo-link-dead-anchor",
        ),
        pytest.param(
            True,
            f"# T\n\n[g]({REPOSITORY}/blob/main/../outside.md)\n",
            (3, "is not a file inside the repo"),
            id="repo-link-escapes-repo-root",
        ),
        pytest.param(
            True,
            f"# T\n\nsee [Names Claimed by an\nInstalled Package]({REPOSITORY}/blob/main/docs/g.md#nope)\n",
            (3, "has no such heading"),
            id="repo-link-dead-anchor-wrapped-text",
        ),
        pytest.param(
            True,
            f"# T\n\n```markdown\n[g]({REPOSITORY}/blob/main/docs/missing.md)\n```\n",
            None,
            id="repo-link-fenced",
        ),
        pytest.param(
            True, "# T\n\n[g](https://github.com/o/other/blob/main/docs/missing.md)\n", None, id="other-repo-link"
        ),
        pytest.param(True, "# T\n\n[g](https://example.test/blob/main/docs/missing.md)\n", None, id="other-host"),
        pytest.param(True, f"# T\n\n[g]({REPOSITORY}/tree/main/docs/missing)\n", None, id="repo-link-not-blob-main"),
        pytest.param(False, f"# T\n\n[g]({REPOSITORY}/blob/main/docs/missing.md)\n", None, id="repo-link-unpublished"),
        pytest.param(
            True,
            f"# T\n\nSee: {REPOSITORY}/blob/main/docs/missing.md\n",
            (3, "is not a file inside the repo"),
            id="bare-url-dead",
        ),
        pytest.param(True, f"# T\n\nSee {REPOSITORY}/blob/main/docs/g.md#real.\n", None, id="bare-url-resolving-punct"),
        pytest.param(
            True,
            f"# T\n\n<{REPOSITORY}/blob/main/docs/missing.md>\n",
            (3, "is not a file inside the repo"),
            id="autolink-dead",
        ),
        pytest.param(True, f"# T\n\n[src]({REPOSITORY}/blob/main/src/x.py#L10)\n", None, id="line-anchor-non-markdown"),
        pytest.param(
            True, f"# T\n\n[g]({REPOSITORY}/blob/main/docs/g.md?plain=1)\n", None, id="repo-link-query-string"
        ),
        pytest.param(
            True,
            f"# T\n\n[g]({REPOSITORY}/blob/main/docs/g.md?plain=1#nope)\n",
            (3, "has no such heading"),
            id="repo-link-query-dead-anchor",
        ),
        pytest.param(True, f"# T\n\nRun `{REPOSITORY}/blob/main/docs/g.md` here.\n", None, id="inline-code-url"),
        pytest.param(
            True,
            f"# T\n\n[i]({REPOSITORY}/blob/main/docs/g.md#__init__)\n",
            None,
            id="inline-link-keeps-trailing-underscores",
        ),
        pytest.param(True, f"# T\n\n<{REPOSITORY}/blob/main/docs/g.md>\n", None, id="autolink-resolving"),
    ],
)
def test_check_package_readme_links(
    tmp_path: Path, published: bool, readme_body: str | None, flagged: tuple[int, str] | None
) -> None:
    """A published README carries no relative link outside a fence, and its repo links resolve."""
    root = tmp_path / "repo"
    config = _guide_config(root, f"published = {'true' if published else 'false'}\n")
    _write(root / "docs" / "g.md", "# Real\n\n## `__init__`\n")
    _write(root / "src" / "x.py", "# a comment\nvalue = 1\n")
    _write(tmp_path / "outside.md", "# Outside\n")
    if readme_body is not None:
        _write(root / "mloda" / "x" / "README.md", readme_body)

    errors = lint_docs.check_package_readme_links(config)

    if flagged is None:
        assert errors == []
        return
    assert len(errors) == 1
    flagged_line, reason = flagged
    assert f"README.md:{flagged_line}:" in errors[0]
    assert reason in errors[0]
    assert readme_body is not None
    if "](" in readme_body:
        assert readme_body.split("](")[1].split(")")[0] in errors[0]
    else:
        assert readme_body.split("/blob/main/")[1].rstrip(">\n.") in errors[0]
    assert "mloda/x/README.md" in errors[0].replace("\\", "/")


@pytest.mark.parametrize(
    "check",
    [
        pytest.param("check_package_guides", id="guides"),
        pytest.param("check_package_readme_links", id="readme-links"),
    ],
)
def test_package_checks_missing_config_return_empty(tmp_path: Path, check: str) -> None:
    """A missing packages config is reported by the Plugins table check, not by these."""
    assert getattr(lint_docs, check)(tmp_path / "config" / "packages.toml") == []


def test_package_guide_and_readme_link_checks_real_repo_is_clean() -> None:
    """Regression guard: every guide resolves and published READMEs carry no relative or dead repo link."""
    assert lint_docs._repository_blob_link_re(lint_docs.PACKAGES_CONFIG) is not None
    assert lint_docs.check_package_guides(lint_docs.PACKAGES_CONFIG) == []
    assert lint_docs.check_package_readme_links(lint_docs.PACKAGES_CONFIG) == []


def test_main_runs_package_guide_and_readme_link_checks(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    _write(tmp_path / "guides" / "index.md", "# Guides\n")
    _write(tmp_path / "README.md", "## Plugins\n\n## PyPI packages\n")
    config = _guide_config(tmp_path, 'published = true\nguide = "docs/missing-guide.md"\n')
    _write(
        tmp_path / "mloda" / "x" / "README.md",
        f"# T\n\n[doc](docs/g.md)\n\n[dead]({REPOSITORY}/blob/main/docs/dead.md)\n",
    )
    monkeypatch.setattr(lint_docs, "DOCS_DIR", tmp_path / "guides")
    monkeypatch.setattr(lint_docs, "GUIDES_DIR", tmp_path / "guides")
    monkeypatch.setattr(lint_docs, "REPO_ROOT", tmp_path)
    monkeypatch.setattr(lint_docs, "README_PATH", tmp_path / "README.md")
    monkeypatch.setattr(lint_docs, "PACKAGES_CONFIG", config)
    empty_plugin_source = tmp_path / "empty_plugin_source"
    empty_plugin_source.mkdir()
    monkeypatch.setattr(lint_docs, "PLUGIN_SOURCE_DIR", empty_plugin_source)
    rc = lint_docs.main()
    out = capsys.readouterr().out
    assert rc == 1
    assert "docs/missing-guide.md" in out
    assert "mloda/x/README.md:3:" in out.replace("\\", "/")
    assert f"mloda/x/README.md:5: repository link -> {REPOSITORY}/blob/main/docs/dead.md" in out.replace("\\", "/")


def test_main_flags_readme_missing_published_package(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    _write(tmp_path / "guides" / "index.md", "# Guides\n")
    _write(tmp_path / "README.md", "## Plugins\n\n`mloda-community-aggregation`\n\n## PyPI packages\n")
    _write(tmp_path / "packages.toml", _DATA_OP_PACKAGES_TOML)
    monkeypatch.setattr(lint_docs, "DOCS_DIR", tmp_path / "guides")
    monkeypatch.setattr(lint_docs, "GUIDES_DIR", tmp_path / "guides")
    monkeypatch.setattr(lint_docs, "REPO_ROOT", tmp_path)
    monkeypatch.setattr(lint_docs, "README_PATH", tmp_path / "README.md")
    monkeypatch.setattr(lint_docs, "PACKAGES_CONFIG", tmp_path / "packages.toml")
    empty_plugin_source = tmp_path / "empty_plugin_source"
    empty_plugin_source.mkdir()
    monkeypatch.setattr(lint_docs, "PLUGIN_SOURCE_DIR", empty_plugin_source)
    rc = lint_docs.main()
    out = capsys.readouterr().out
    assert rc == 1
    assert "mloda-community-rank" in out


def test_main_reports_missing_plugin_source_dir(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    docs = tmp_path / "docs"
    _write(docs / "guides" / "index.md", "# Root\n")
    monkeypatch.setattr(lint_docs, "DOCS_DIR", docs)
    monkeypatch.setattr(lint_docs, "GUIDES_DIR", docs / "guides")
    monkeypatch.setattr(lint_docs, "PLUGIN_SOURCE_DIR", tmp_path / "does_not_exist")
    rc = lint_docs.main()
    out = capsys.readouterr().out
    assert rc == 1
    assert "Plugin source directory not found" in out


def test_existing_non_markdown_link_is_allowed(tmp_path: Path) -> None:
    source = tmp_path / "source.py"
    _write(source, "value = 1\n")
    guide = tmp_path / "guide.md"
    _write(guide, "# Guide\n\n[Source](source.py)\n")
    assert lint_docs.check_relative_file_links(guide, guide.read_text(encoding="utf-8")) == []


def test_non_markdown_link_inside_a_code_fence_is_ignored(tmp_path: Path) -> None:
    guide = tmp_path / "guide.md"
    _write(guide, "# Guide\n\n```markdown\n[Source](missing.py)\n```\n")
    assert lint_docs.check_relative_file_links(guide, guide.read_text(encoding="utf-8")) == []


def test_external_and_anchor_only_non_markdown_links_are_ignored(tmp_path: Path) -> None:
    guide = tmp_path / "guide.md"
    _write(
        guide,
        "# Guide\n\n[Web](https://example.com/source.py) [Mail](mailto:a@b.test) [Here](#guide)\n",
    )
    assert lint_docs.check_relative_file_links(guide, guide.read_text(encoding="utf-8")) == []
