"""Robustness guards for scripts/generate_pyproject.py.

The generator is the single source of truth for every package's
``pyproject.toml`` and for the root mloda-core pin. Five silent-failure modes
must be turned into loud failures:

Guard 1 -- a missing ``[defaults].core_dependency`` must raise, not silently
substitute ``""`` and emit ``dependencies = [""]``.

Guard 2 -- write mode must exit non-zero when the root mloda-core dependency
entry cannot be synced, instead of returning 0 and leaving a stale pin.

Guard 3 -- a meta-package (``workspace_deps``) flagged ``py_typed`` must raise,
instead of emitting ``packages = []`` and a wheel without its PEP 561 marker.

Guard 4 -- a configured package path with no Python package of its own must raise, not yield ``packages = []``.

Guard 5 -- the root core-dependency marker comment must be enforced: a missing
or stale marker fails --check, and write mode restores it. The marker must sit
directly above the entry, a commented-out pin is never matched, and multiple entries fail.

The generator lives at ``scripts/generate_pyproject.py`` (a script, not an
installed package), so it is loaded here by file path.
"""

from __future__ import annotations

import copy
import shutil
import sys
from pathlib import Path
from typing import Any

import pytest

from tests.script_loader import load_script
from tests.toml_loader import load_toml, loads_toml

_REPO_ROOT = Path(__file__).resolve().parents[2]
_GEN_PATH = _REPO_ROOT / "scripts" / "generate_pyproject.py"
_ROOT_PYPROJECT = _REPO_ROOT / "pyproject.toml"

gen = load_script("generate_pyproject", _GEN_PATH)

_LICENSE_SOURCE_FILES = {
    "LICENSE-APACHE": b"apache text\n",
    "NOTICE.md": b"notice text\n",
    "mloda/enterprise/LICENSE": b"prop\n",
}


def _write_license_sources(root: Path) -> None:
    """Create the license source files the generator copies from, under ``root``."""
    for rel, data in _LICENSE_SOURCE_FILES.items():
        (root / rel).parent.mkdir(parents=True, exist_ok=True)
        (root / rel).write_bytes(data)


def _sandbox_workspace(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, packages_toml: str, root_pyproject: str, *argv: str
) -> None:
    """Isolated generator workspace: real shared.toml, given packages.toml and root pyproject, chdir, argv."""
    (tmp_path / "config").mkdir()
    shutil.copy(_REPO_ROOT / "config" / "shared.toml", tmp_path / "config" / "shared.toml")
    (tmp_path / "config" / "packages.toml").write_text(packages_toml, encoding="utf-8")
    (tmp_path / "pyproject.toml").write_text(root_pyproject, encoding="utf-8")
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(sys, "argv", ["generate_pyproject.py", *argv])


def test_generate_quotes_all_configured_toml_string_values() -> None:
    """Every configured string surface must survive TOML generation unchanged."""
    special = 'value with "quotes" and \\backslashes'
    configured_path = f"missing/{special}"
    dotted_path = configured_path.replace("/", ".")
    entry_point_target = f"{dotted_path}.manifest:FEATURE_GROUPS"
    shared = {
        "build-system": {"requires": [special], "build-backend": special},
        "project": {
            "version": special,
            "authors": [{"name": special, "email": special}],
            "requires-python": special,
            "urls": {"Homepage": special},
            "keywords": [special, "shared-kw"],
            "classifiers": [special],
        },
        "defaults": {"license": special, "optional_dependencies": {"default-extra": [special]}},
    }
    pkg_config = {
        "description": special,
        "path": configured_path,
        "dependencies": [special],
        "optional_dependencies": {"package-extra": [special]},
        "entry_point_groups": ["mloda.feature_groups"],
        "py_typed": True,
        "keywords": ["pkg-kw", special],
    }

    generated = gen.generate_pyproject(special, pkg_config, shared, {special: pkg_config})
    parsed = loads_toml(generated)

    assert parsed["build-system"] == {"requires": [special], "build-backend": special}
    assert parsed["project"] == {
        "name": special,
        "version": special,
        "description": special,
        "license": special,
        "license-files": ["LICENSE", "NOTICE"],
        "authors": [{"name": special, "email": special}],
        "dependencies": [special],
        "requires-python": special,
        "optional-dependencies": {"default-extra": [special], "package-extra": [special]},
        "urls": {"Homepage": special},
        "entry-points": {"mloda.feature_groups": {special: entry_point_target}},
        "keywords": [special, "shared-kw", "pkg-kw"],
        "classifiers": [special, "Typing :: Typed"],
    }
    assert parsed["tool"]["setuptools"] == {
        "package-dir": {"": "../.."},
        "packages": [dotted_path],
        "package-data": {dotted_path: ["py.typed"]},
    }


def test_generate_raises_when_core_dependency_missing() -> None:
    """generate_pyproject must fail loudly if core_dependency is absent.

    Today ``defaults.get("core_dependency", "")`` turns a missing key into an
    empty string, so ``"{core_dependency}"`` placeholders collapse to ``""``
    and packages get an invalid ``dependencies = [""]``. This must raise
    ``ValueError`` instead.
    """
    shared, packages_config = gen.load_configs()
    packages = packages_config.get("packages", {})
    assert "core_dependency" in shared["defaults"], "fixture assumption: shared config defines core_dependency"

    # Simulate a misconfigured shared.toml with the pin removed.
    shared["defaults"].pop("core_dependency", None)

    pkg_config = packages["mloda-registry"]
    assert "{core_dependency}" in pkg_config.get("dependencies", []), (
        "fixture assumption: mloda-registry deps use the {core_dependency} placeholder"
    )

    with pytest.raises(ValueError):
        content = gen.generate_pyproject("mloda-registry", pkg_config, shared, packages)
        # Belt and suspenders: if it did NOT raise, it must at least not have
        # emitted an empty dependency entry. This makes the current failure
        # mode (silent "") produce a descriptive assertion rather than a bare
        # "DID NOT RAISE".
        assert '[""]' not in content and 'dependencies = [""]' not in content, (
            f"generate_pyproject silently produced an empty core dependency:\n{content}"
        )


@pytest.mark.parametrize(
    ("where", "bad_keywords"),
    [
        pytest.param("package", "tracing", id="package-string"),
        pytest.param("package", ["tracing", 1], id="package-non-string-item"),
        pytest.param("shared", "mloda", id="shared-string"),
    ],
)
def test_generate_raises_when_keywords_not_a_list_of_strings(where: str, bad_keywords: Any) -> None:
    """A mistyped keywords value must raise ValueError naming keywords, not be split into characters."""
    shared, packages_config = gen.load_configs()
    packages = copy.deepcopy(packages_config.get("packages", {}))
    shared = copy.deepcopy(shared)
    pkg_config = packages["mloda-registry"]
    if where == "package":
        pkg_config["keywords"] = bad_keywords
    else:
        shared["project"]["keywords"] = bad_keywords

    with pytest.raises(ValueError, match="keywords"):
        gen.generate_pyproject("mloda-registry", pkg_config, shared, packages)


def _authors_fixture(pkg_authors: Any = None) -> tuple[dict[str, Any], dict[str, Any], dict[str, dict[str, Any]]]:
    """Shared config with one email author, plus a leaf package config, optionally with per-package authors."""
    shared, packages_config = gen.load_configs()
    shared = copy.deepcopy(shared)
    shared["project"]["authors"] = [{"name": "Tom Kaltofen", "email": "info@mloda.ai"}]
    pkg_config = copy.deepcopy(packages_config["packages"]["mloda-registry"])
    pkg_config.pop("authors", None)
    if pkg_authors is not None:
        pkg_config["authors"] = pkg_authors
    return shared, pkg_config, {"mloda-registry": pkg_config}


def test_generate_appends_package_authors_after_shared_authors() -> None:
    """Per-package authors follow the shared ones; a name-only entry renders without email."""
    shared, pkg_config, packages = _authors_fixture([{"name": "Martin Kaiser"}, {"name": "Ada", "email": "a@b.c"}])

    generated = gen.generate_pyproject("mloda-registry", pkg_config, shared, packages)

    assert (
        'authors = [{ name = "Tom Kaltofen", email = "info@mloda.ai" }, { name = "Martin Kaiser" }, '
        '{ name = "Ada", email = "a@b.c" }]'
    ) in generated.splitlines(), generated
    assert loads_toml(generated)["project"]["authors"] == [
        {"name": "Tom Kaltofen", "email": "info@mloda.ai"},
        {"name": "Martin Kaiser"},
        {"name": "Ada", "email": "a@b.c"},
    ]


def test_generate_without_package_authors_emits_only_shared_authors() -> None:
    """A package without authors keeps exactly the shared authors."""
    shared, pkg_config, packages = _authors_fixture()

    generated = gen.generate_pyproject("mloda-registry", pkg_config, shared, packages)

    assert 'authors = [{ name = "Tom Kaltofen", email = "info@mloda.ai" }]' in generated.splitlines(), generated


@pytest.mark.parametrize(
    "bad_authors",
    [
        pytest.param("Martin Kaiser", id="string"),
        pytest.param(["Martin Kaiser"], id="entry-not-a-table"),
        pytest.param([{"email": "m@k.de"}], id="entry-missing-name"),
        pytest.param([{"name": 1}], id="non-string-name"),
        pytest.param([{"name": "Martin Kaiser", "email": 1}], id="non-string-email"),
    ],
)
def test_generate_raises_when_package_authors_malformed(bad_authors: Any) -> None:
    """A mistyped per-package authors value must raise ValueError naming authors and the package."""
    shared, pkg_config, packages = _authors_fixture(bad_authors)

    with pytest.raises(ValueError, match=r"(?s)(?=.*authors)(?=.*mloda-registry)"):
        gen.generate_pyproject("mloda-registry", pkg_config, shared, packages)


def _readme_fixture(
    *, published: bool, has_readme: bool, guide: Any = None
) -> tuple[dict[str, Any], dict[str, Any], dict[str, dict[str, Any]]]:
    """Real shared config plus a leaf package config with published, has_readme and guide set explicitly."""
    shared, pkg_config, packages = _authors_fixture()
    pkg_config.pop("published", None)
    pkg_config.pop("has_readme", None)
    pkg_config.pop("guide", None)
    if published:
        pkg_config["published"] = True
    if has_readme:
        pkg_config["has_readme"] = True
    if guide is not None:
        pkg_config["guide"] = guide
    return shared, pkg_config, packages


@pytest.mark.parametrize(
    ("published", "has_readme", "expected"),
    [
        pytest.param(True, False, True, id="published"),
        pytest.param(False, True, True, id="unpublished-has-readme"),
        pytest.param(False, False, False, id="unpublished"),
    ],
)
def test_generate_emits_readme_for_published_or_has_readme(published: bool, has_readme: bool, expected: bool) -> None:
    """The readme key appears for a published package or one with has_readme, and for no other."""
    shared, pkg_config, packages = _readme_fixture(published=published, has_readme=has_readme)

    generated = gen.generate_pyproject("mloda-registry", pkg_config, shared, packages)

    project = loads_toml(generated)["project"]
    assert project.get("readme") == ("README.md" if expected else None), generated


_URLS_BASE = {"Homepage": "https://example.test", "Repository": "https://example.test/repo"}
_URLS_WITH_DOCS = {
    "Homepage": "https://example.test",
    "Documentation": "https://example.test/docs",
    "Repository": "https://example.test/repo",
    "Issues": "https://example.test/repo/issues",
}


@pytest.mark.parametrize(
    ("shared_urls", "guide", "expected"),
    [
        pytest.param(
            _URLS_WITH_DOCS,
            "docs/guides/g.md#part",
            {
                "Homepage": "https://example.test",
                "Documentation": "https://example.test/repo/blob/main/docs/guides/g.md#part",
                "Repository": "https://example.test/repo",
                "Issues": "https://example.test/repo/issues",
            },
            id="replaces-documentation-in-place-keeps-anchor",
        ),
        pytest.param(
            _URLS_BASE,
            "docs/guides/g.md",
            {**_URLS_BASE, "Documentation": "https://example.test/repo/blob/main/docs/guides/g.md"},
            id="appends-documentation-when-shared-has-none",
        ),
        pytest.param(_URLS_WITH_DOCS, None, _URLS_WITH_DOCS, id="no-guide-leaves-shared-urls"),
    ],
)
def test_generate_urls_apply_guide_as_documentation(
    shared_urls: dict[str, str], guide: str | None, expected: dict[str, str]
) -> None:
    """A guide becomes the Documentation url under Repository/blob/main; without one the shared urls pass through."""
    shared, pkg_config, packages = _readme_fixture(published=True, has_readme=False, guide=guide)
    shared["project"]["urls"] = dict(shared_urls)

    urls = loads_toml(gen.generate_pyproject("mloda-registry", pkg_config, shared, packages))["project"]["urls"]

    assert list(urls.items()) == list(expected.items())


@pytest.mark.parametrize(
    ("guide", "shared_urls", "needle"),
    [
        pytest.param("docs/g.md", {"Homepage": "https://example.test"}, "Repository", id="no-shared-repository"),
        pytest.param(5, _URLS_BASE, "guide", id="non-string"),
        pytest.param("", _URLS_BASE, "guide", id="empty"),
    ],
)
def test_generate_raises_when_guide_unusable(guide: Any, shared_urls: dict[str, str], needle: str) -> None:
    """A malformed guide, or a guide with no shared Repository to build the url from, raises naming the package."""
    shared, pkg_config, packages = _readme_fixture(published=True, has_readme=False, guide=guide)
    shared["project"]["urls"] = dict(shared_urls)

    with pytest.raises(ValueError, match=rf"(?s)(?=.*mloda-registry)(?=.*{needle})"):
        gen.generate_pyproject("mloda-registry", pkg_config, shared, packages)


def _readme_packages() -> dict[str, dict[str, Any]]:
    """Synthetic bundle, a leaf it owns through dependencies, one through an extra, and a standalone package."""
    return {
        "mloda-bundle": {
            "description": "Bundle",
            "path": "mloda/bundle",
            "entry_point_bundle": True,
            "dependencies": ["mloda-dep-leaf=={version}"],
            "optional_dependencies": {
                "dev": ["pytest", "mloda-extra-leaf=={version}"],
                "alpha": ["mloda-extra-leaf=={version}"],
                "beta": ["mloda-extra-leaf=={version}"],
            },
        },
        "mloda-dep-leaf": {
            "description": "Leaf owned through dependencies",
            "path": "mloda/bundle/dep",
            "dependencies": [],
            "optional_dependencies": {"sqlite": ["sqlite-lib"], "dev": ["pytest"], "duckdb": ["duckdb"]},
        },
        "mloda-extra-leaf": {
            "description": "Leaf owned through an extra",
            "path": "mloda/bundle/extra",
            "dependencies": [],
            "optional_dependencies": {"dev": ["pytest"]},
        },
        "mloda-solo": {"description": "Standalone", "path": "mloda/solo", "dependencies": []},
        "mloda-defaulted": {"description": "Standalone", "path": "mloda/defaulted", "dependencies": []},
        "mloda-guided": {
            "description": "Standalone with a guide",
            "path": "mloda/guided",
            "dependencies": [],
            "guide": "docs/guides/g.md#part",
        },
    }


def _readme_shared(version: str = "1.0.0", default_extras: dict[str, list[str]] | None = None) -> dict[str, Any]:
    """Synthetic shared config for generate_readme: urls with a Documentation entry, optional shared default extras."""
    defaults: dict[str, Any] = {"optional_dependencies": default_extras} if default_extras else {}
    return {"project": {"version": version, "urls": dict(_URLS_WITH_DOCS)}, "defaults": defaults}


_SOURCE_BASE = "https://example.test/repo/tree/main"
_PLAIN_LINKS = [
    "- [Homepage](https://example.test)",
    "- [Documentation](https://example.test/docs)",
    "- [Repository](https://example.test/repo)",
    "- [Issues](https://example.test/repo/issues)",
]


@pytest.mark.parametrize(
    ("pkg_name", "extras_line", "bundle_line", "links"),
    [
        pytest.param(
            "mloda-bundle",
            "Extras: `alpha`, `beta`.",
            None,
            [*_PLAIN_LINKS, f"- [Source]({_SOURCE_BASE}/mloda/bundle)"],
            id="bundle-has-no-bundle-line",
        ),
        pytest.param(
            "mloda-dep-leaf",
            "Extras: `sqlite`, `duckdb`.",
            "Also installed by the bundle: `pip install mloda-bundle`.",
            [*_PLAIN_LINKS, f"- [Source]({_SOURCE_BASE}/mloda/bundle/dep)"],
            id="owned-through-dependencies",
        ),
        pytest.param(
            "mloda-extra-leaf",
            None,
            'Also installed by the bundle: `pip install "mloda-bundle[alpha]"`.',
            [*_PLAIN_LINKS, f"- [Source]({_SOURCE_BASE}/mloda/bundle/extra)"],
            id="owned-through-first-extra",
        ),
        pytest.param(
            "mloda-solo",
            None,
            None,
            [*_PLAIN_LINKS, f"- [Source]({_SOURCE_BASE}/mloda/solo)"],
            id="standalone",
        ),
        pytest.param(
            "mloda-defaulted",
            "Extras: `docs`.",
            None,
            [*_PLAIN_LINKS, f"- [Source]({_SOURCE_BASE}/mloda/defaulted)"],
            id="shared-default-extra-counts-dev-does-not",
        ),
        pytest.param(
            "mloda-guided",
            None,
            None,
            [
                "- [Homepage](https://example.test)",
                f"- [Documentation]({_SOURCE_BASE.replace('/tree/', '/blob/')}/docs/guides/g.md#part)",
                "- [Repository](https://example.test/repo)",
                "- [Issues](https://example.test/repo/issues)",
                f"- [Source]({_SOURCE_BASE}/mloda/guided)",
            ],
            id="guide-replaces-documentation",
        ),
    ],
)
def test_generate_readme_content(
    pkg_name: str, extras_line: str | None, bundle_line: str | None, links: list[str]
) -> None:
    """The README names the package, installs it, lists extras without dev, the owning bundle and the links."""
    packages = _readme_packages()
    pkg_config = packages[pkg_name]

    default_extras = {"dev": ["pytest"], "docs": ["sphinx"]} if pkg_name == "mloda-defaulted" else None
    text = gen.generate_readme(pkg_name, pkg_config, _readme_shared(default_extras=default_extras), packages)

    lines = text.splitlines()
    assert lines[0].startswith(gen.README_MARKER_PREFIX), text
    assert lines[1] == f"# {pkg_name}"
    assert pkg_config["description"] in lines
    assert f"pip install {pkg_name}" in lines
    assert [line for line in lines if line.startswith("Extras:")] == ([extras_line] if extras_line else [])
    assert [line for line in lines if line.startswith("Also installed by the bundle:")] == (
        [bundle_line] if bundle_line else []
    )
    assert [line for line in lines if line.startswith("- [")] == links
    assert "```python" not in text
    assert text.endswith("\n") and not text.endswith("\n\n")
    assert "\n\n\n" not in text
    other_version = _readme_shared("2.0.0", default_extras=default_extras)
    assert text == gen.generate_readme(pkg_name, pkg_config, other_version, packages)


def test_generate_readme_raises_without_shared_repository() -> None:
    """The Source link needs the shared Repository url; without it generate_readme raises naming the package."""
    packages = _readme_packages()
    shared = _readme_shared()
    shared["project"]["urls"] = {"Homepage": "https://example.test"}

    with pytest.raises(ValueError, match=r"(?s)(?=.*mloda-solo)(?=.*Repository)"):
        gen.generate_readme("mloda-solo", packages["mloda-solo"], shared, packages)


def test_write_mode_exits_nonzero_when_root_entry_missing(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Write mode must return non-zero when the root mloda-core entry is unsyncable.

    The generator's file-path globals are CWD-relative, so an isolated
    workspace under ``tmp_path`` (real configs copied in, a root
    ``pyproject.toml`` with no ``mloda`` core entry) fully sandboxes the run.
    ``update_root_core_dependency`` then returns ``(False, ...)``. Today
    ``main()`` ignores that in write mode and returns 0; it must return 1.
    """
    # Snapshot the real root pyproject to prove the run never touches the repo.
    real_root_before = _ROOT_PYPROJECT.read_text(encoding="utf-8")

    # Root pyproject deliberately lacks any ``mloda`` core dependency entry,
    # so update_root_core_dependency cannot find one to sync.
    packages_toml = (_REPO_ROOT / "config" / "packages.toml").read_text(encoding="utf-8")
    _sandbox_workspace(
        tmp_path,
        monkeypatch,
        packages_toml,
        '[project]\nname = "sandbox-root"\ndependencies = ["requests>=2.0"]\n',
    )
    # Every configured package path needs a Python package so the path guard does not fire first.
    for real_cfg in load_toml(_REPO_ROOT / "config" / "packages.toml")["packages"].values():
        (tmp_path / real_cfg["path"]).mkdir(parents=True, exist_ok=True)
        (tmp_path / real_cfg["path"] / "__init__.py").write_text("", encoding="utf-8")
        if real_cfg.get("has_readme"):
            (tmp_path / real_cfg["path"] / "README.md").write_text("# Hand written\n", encoding="utf-8")
    _write_license_sources(tmp_path)

    return_code = gen.main()

    assert return_code == 1, (
        "generate_pyproject.main() in write mode must exit non-zero when the root "
        f"mloda-core dependency entry cannot be synced, but it returned {return_code!r}."
    )

    # The real repository must be untouched by the sandboxed run.
    assert _ROOT_PYPROJECT.read_text(encoding="utf-8") == real_root_before, (
        "the sandboxed generator run modified the real repository root pyproject.toml"
    )


_SYNTHETIC_SHARED = {"defaults": {"core_dependency": "mloda>=0.15.0,<0.16.0"}}
_CORE_ENTRY_LINE = '    "mloda>=0.15.0,<0.16.0",\n'


def _root_content(marker_line: str | None) -> str:
    """Synthetic root pyproject text with an optional line above the core entry."""
    above = "" if marker_line is None else marker_line + "\n"
    return f'[project]\nname = "sandbox-root"\ndependencies = [\n    "requests>=2.0",\n{above}{_CORE_ENTRY_LINE}]\n'


@pytest.mark.parametrize(
    "marker_line",
    [None, "    # Generated from config/shared.toml (old wording)"],
    ids=["missing_marker", "stale_marker"],
)
def test_check_mode_fails_when_root_core_marker_missing_or_stale(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, marker_line: str | None
) -> None:
    """Check mode must report out of date for a missing or stale marker and not write."""
    root = tmp_path / "pyproject.toml"
    content = _root_content(marker_line)
    root.write_text(content, encoding="utf-8")
    monkeypatch.setattr(gen, "ROOT_PYPROJECT", root)

    ok, msg = gen.update_root_core_dependency(_SYNTHETIC_SHARED, check=True)

    assert ok is False
    assert "out of date" in msg
    assert root.read_text(encoding="utf-8") == content


def test_write_mode_inserts_root_core_marker_idempotently(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Write mode inserts the marker above the entry, then is a byte-identical no-op."""
    root = tmp_path / "pyproject.toml"
    root.write_text(_root_content(None), encoding="utf-8")
    monkeypatch.setattr(gen, "ROOT_PYPROJECT", root)

    assert gen.update_root_core_dependency(_SYNTHETIC_SHARED, check=False) == (True, "updated")
    lines = root.read_text(encoding="utf-8").splitlines()
    entry_index = lines.index(_CORE_ENTRY_LINE.rstrip("\n"))
    assert lines[entry_index - 1] == "    " + gen.CORE_DEPENDENCY_MARKER

    after_first = root.read_bytes()
    assert gen.update_root_core_dependency(_SYNTHETIC_SHARED, check=False) == (True, "up-to-date")
    assert root.read_bytes() == after_first
    assert gen.update_root_core_dependency(_SYNTHETIC_SHARED, check=True) == (True, "up-to-date")


def test_write_mode_ignores_commented_out_core_pin(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A commented-out pin above the entry must stay a comment, not become a live dependency."""
    commented = '    # "mloda>=0.13.0",'
    root = tmp_path / "pyproject.toml"
    root.write_text(_root_content(commented), encoding="utf-8")
    monkeypatch.setattr(gen, "ROOT_PYPROJECT", root)

    ok, _msg = gen.update_root_core_dependency(_SYNTHETIC_SHARED, check=False)

    text = root.read_text(encoding="utf-8")
    assert ok is True
    deps = loads_toml(text)["project"]["dependencies"]
    assert [d for d in deps if d.startswith("mloda")] == [_SYNTHETIC_SHARED["defaults"]["core_dependency"]], text
    assert commented in text.splitlines()


@pytest.mark.parametrize("check", [True, False], ids=["check", "write"])
def test_root_core_dependency_fails_when_multiple_entries_match(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, check: bool
) -> None:
    """More than one live mloda entry must fail without writing."""
    root = tmp_path / "pyproject.toml"
    content = _root_content(None) + '[project.optional-dependencies]\nextra = [\n    "mloda>=0.14.0",\n]\n'
    root.write_text(content, encoding="utf-8")
    monkeypatch.setattr(gen, "ROOT_PYPROJECT", root)

    ok, _msg = gen.update_root_core_dependency(_SYNTHETIC_SHARED, check=check)

    assert ok is False
    assert root.read_text(encoding="utf-8") == content


def _meta_package_config(py_typed: bool | None = None) -> dict[str, Any]:
    """Synthetic meta-package config, optionally flagged ``py_typed``."""
    pkg_config: dict[str, Any] = {
        "description": "Meta package aggregating workspace members",
        "path": "mloda/meta",
        "dependencies": [],
        "workspace_deps": ["mloda-registry"],
    }
    if py_typed is not None:
        pkg_config["py_typed"] = py_typed
    return pkg_config


def test_generate_raises_when_meta_package_is_flagged_py_typed() -> None:
    """The ``workspace_deps`` branch emits ``packages = []`` and never consults ``py_typed``."""
    shared, _packages_config = gen.load_configs()
    pkg_config = _meta_package_config(py_typed=True)
    all_packages: dict[str, dict[str, Any]] = {"mloda-meta": pkg_config}

    with pytest.raises(ValueError, match="py_typed"):
        gen.generate_pyproject("mloda-meta", pkg_config, shared, all_packages)


def test_meta_package_without_py_typed_still_generates() -> None:
    """The guard fires on the combination only, not on every meta-package."""
    shared, _packages_config = gen.load_configs()
    pkg_config = _meta_package_config()
    all_packages: dict[str, dict[str, Any]] = {"mloda-meta": pkg_config}

    content: str = gen.generate_pyproject("mloda-meta", pkg_config, shared, all_packages)

    assert "packages = []" in content, content
    assert "package-data" not in content, content


def test_generate_emits_flat_workspace_source_for_dotted_package_name() -> None:
    """An unquoted dot in a workspace source key would parse as a nested table."""
    shared, _packages_config = gen.load_configs()
    pkg_config = _meta_package_config()
    pkg_config["workspace_deps"] = ["mloda.foo", "mloda-registry"]
    all_packages: dict[str, dict[str, Any]] = {"mloda-meta": pkg_config}

    content: str = gen.generate_pyproject("mloda-meta", pkg_config, shared, all_packages)
    parsed = loads_toml(content)

    assert parsed["tool"]["uv"]["sources"] == {
        "mloda.foo": {"workspace": True},
        "mloda-registry": {"workspace": True},
    }, content


def test_discover_packages_excludes_real_egg_info_dirs(tmp_path: Path) -> None:
    """A planted ``<package>.egg-info/__init__.py`` must not be discovered as a package.

    ``discover_packages`` excluded directories via an exact-part match
    against the literal string ``".egg-info"``. Real egg-info directories are
    named ``<package>.egg-info`` (e.g. ``foo.egg-info``), so the exact
    comparison never matched and the entry was dead: a synthetic
    ``foo.egg-info`` package directory got discovered like any other package.
    """
    pkg_root = tmp_path / "mloda" / "demo"
    real_pkg = pkg_root / "widgets"
    real_pkg.mkdir(parents=True)
    (real_pkg / "__init__.py").write_text("", encoding="utf-8")

    egg_info_pkg = pkg_root / "widgets.egg-info"
    egg_info_pkg.mkdir(parents=True)
    (egg_info_pkg / "__init__.py").write_text("", encoding="utf-8")

    discovered = gen.discover_packages(str(pkg_root))

    assert any(pkg.endswith("widgets") and "egg-info" not in pkg for pkg in discovered), (
        f"expected the real widgets package to be discovered, got: {discovered}"
    )
    assert not any("egg-info" in pkg for pkg in discovered), (
        f"a synthetic '.egg-info' package leaked into discovery: {discovered}"
    )


@pytest.mark.parametrize(
    ("exclude_path", "expected"),
    [
        pytest.param(
            "mloda/parent/child",
            ["mloda.parent", "mloda.parent.child_extra", "mloda.parent.sibling"],
            id="child",
        ),
        pytest.param(
            "mloda/parent/child/grandchild",
            [
                "mloda.parent",
                "mloda.parent.child",
                "mloda.parent.child.grandchild_extra",
                "mloda.parent.child_extra",
                "mloda.parent.sibling",
            ],
            id="grandchild",
        ),
    ],
)
def test_discover_packages_excludes_configured_subtrees_at_path_boundaries(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, exclude_path: str, expected: list[str]
) -> None:
    """Separate package paths exclude their descendants while preserving neighboring packages."""
    monkeypatch.chdir(tmp_path)
    for relative in (
        "",
        "child",
        "child/grandchild",
        "child/grandchild/leaf",
        "child/grandchild_extra",
        "child_extra",
        "sibling",
    ):
        package = tmp_path / "mloda" / "parent" / relative
        package.mkdir(parents=True, exist_ok=True)
        (package / "__init__.py").write_text("", encoding="utf-8")

    assert gen.discover_packages("mloda/parent", exclude_paths=[exclude_path]) == expected


def test_dependency_closure_follows_dependencies_only() -> None:
    packages = {
        "a": {"dependencies": ["b>=1"], "optional_dependencies": {"x": ["d"]}},
        "b": {"dependencies": ["C.C~=2"]},
        "c_c": {"dependencies": []},
        "d": {"dependencies": []},
    }
    assert gen.dependency_closure(packages["a"], packages) == {"b", "c_c"}


def test_dependency_closure_terminates_on_a_cycle() -> None:
    packages = {"a": {"dependencies": ["b"]}, "b": {"dependencies": ["a"]}}
    assert gen.dependency_closure(packages["a"], packages) == {"a", "b"}


def test_dependency_closure_skips_names_not_in_all_packages(monkeypatch: pytest.MonkeyPatch) -> None:
    packages = {"a": {"dependencies": ["b"]}, "b": {"dependencies": []}}
    monkeypatch.setattr(gen, "sibling_dependency_names", lambda deps, all_packages: ["b", "mloda.foo"])
    assert gen.dependency_closure(packages["a"], packages) == {"b"}


@pytest.mark.parametrize(
    ("pkg_name", "expected"),
    [
        pytest.param("under", True, id="depends-on-typed-ancestor-path"),
        pytest.param("sibling", False, id="path-prefix-boundary"),
        pytest.param("extra-only", False, id="extra-dependency-ignored"),
        pytest.param("typed", True, id="flagged-itself"),
    ],
)
def test_has_typed_ancestor_on_synthetic_packages(pkg_name: str, expected: bool) -> None:
    """Typed via own flag or a runtime dependency whose path equals or is an ancestor, on whole segments only."""
    packages: dict[str, dict[str, Any]] = {
        "typed": {"path": "a/b", "dependencies": [], "py_typed": True},
        "under": {"path": "a/b/c", "dependencies": ["typed"]},
        "sibling": {"path": "a/bc", "dependencies": ["typed"]},
        "extra-only": {"path": "a/b/d", "dependencies": [], "optional_dependencies": {"x": ["typed"]}},
    }
    assert gen.has_typed_ancestor(packages[pkg_name], packages) is expected


def _leaf_config(path: str) -> dict[str, Any]:
    """Synthetic non-bundle package config at ``path``."""
    return {"description": "Leaf", "path": path, "dependencies": []}


@pytest.mark.parametrize(
    ("create", "init", "expect_raise"),
    [
        pytest.param(False, False, True, id="path-missing"),
        pytest.param(True, False, True, id="init-missing"),
        pytest.param(True, True, False, id="package-with-code"),
    ],
)
def test_validate_package_paths_requires_code_at_the_configured_path(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, create: bool, init: bool, expect_raise: bool
) -> None:
    """A missing path or a directory without ``__init__.py`` raises naming package and path; real code passes."""
    monkeypatch.chdir(tmp_path)
    if create:
        (tmp_path / "mloda" / "pkg").mkdir(parents=True)
    if init:
        (tmp_path / "mloda" / "pkg" / "__init__.py").write_text("", encoding="utf-8")
    packages = {"mloda-pkg": _leaf_config("mloda/pkg")}

    if not expect_raise:
        gen.validate_package_paths(packages)
        return
    with pytest.raises(ValueError, match="mloda-pkg") as excinfo:
        gen.validate_package_paths(packages)
    assert "mloda/pkg" in str(excinfo.value)


def test_validate_package_paths_skips_bundle_and_meta_package(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """An entry_point_bundle and a workspace_deps meta-package may have no own code."""
    monkeypatch.chdir(tmp_path)
    packages = {
        "mloda-bundle": {**_leaf_config("mloda/bundle"), "entry_point_bundle": True},
        "mloda-meta": _meta_package_config(),
    }

    gen.validate_package_paths(packages)


def test_validate_package_paths_raises_when_only_nested_package_has_code(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Code under a nested configured package's path is excluded, so the parent discovers nothing of its own."""
    monkeypatch.chdir(tmp_path)
    (tmp_path / "mloda" / "parent" / "child").mkdir(parents=True)
    (tmp_path / "mloda" / "parent" / "child" / "__init__.py").write_text("", encoding="utf-8")
    packages = {
        "mloda-parent": _leaf_config("mloda/parent"),
        "mloda-child": _leaf_config("mloda/parent/child"),
    }

    with pytest.raises(ValueError, match="mloda-parent"):
        gen.validate_package_paths(packages)


def test_main_raises_when_configured_package_has_no_code(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """main() must surface a code-less configured package before generating anything."""
    _sandbox_workspace(
        tmp_path,
        monkeypatch,
        '[packages.mloda-ghost]\ndescription = "Ghost"\npath = "mloda/ghost"\ndependencies = []\n',
        '[project]\nname = "sandbox-root"\ndependencies = []\n',
    )

    with pytest.raises(ValueError, match="mloda-ghost"):
        gen.main()


_LIC_PKG_PATH = "mloda/lic"


def _license_workspace(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    *argv: str,
    pkg_path: str = _LIC_PKG_PATH,
    description: str = "Lic",
    unmanaged_root: bool = False,
    published: bool = False,
    has_readme: bool = False,
) -> Path:
    """Sandbox with one package at ``pkg_path``; ``unmanaged_root`` gives a non-ASCII root with no core marker."""
    core = load_toml(_REPO_ROOT / "config" / "shared.toml")["defaults"]["core_dependency"]
    marker = "" if unmanaged_root else f"    {gen.CORE_DEPENDENCY_MARKER}\n"
    comment = "# Ángel\n" if unmanaged_root else ""
    root = f'{comment}[project]\nname = "sandbox-root"\ndependencies = [\n{marker}    "{core}",\n]\n'
    _sandbox_workspace(
        tmp_path,
        monkeypatch,
        f'[packages.mloda-lic]\ndescription = "{description}"\npath = "{pkg_path}"\ndependencies = []\n'
        + ("published = true\n" if published else "")
        + ("has_readme = true\n" if has_readme else ""),
        root,
        *argv,
    )
    (tmp_path / pkg_path).mkdir(parents=True)
    (tmp_path / pkg_path / "__init__.py").write_text("", encoding="utf-8")
    _write_license_sources(tmp_path)
    return tmp_path / pkg_path


_FORM_CASES = [
    pytest.param(_LIC_PKG_PATH, {"LICENSE": "LICENSE-APACHE", "NOTICE": "NOTICE.md"}, id="apache"),
    pytest.param("mloda/enterprise/x", {"LICENSE": "mloda/enterprise/LICENSE"}, id="proprietary"),
]


def test_write_mode_keeps_non_ascii_text_as_utf8_and_check_then_passes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Root and package files are rewritten as UTF-8 with non-ASCII text intact, and --check then passes."""
    pkg_dir = _license_workspace(tmp_path, monkeypatch, description="Ángel", unmanaged_root=True, published=True)

    assert gen.main() == 0

    root_text = (tmp_path / "pyproject.toml").read_bytes().decode("utf-8")
    assert "# Ángel" in root_text
    assert gen.CORE_DEPENDENCY_MARKER in root_text
    assert "[tool.uv.workspace]" in root_text
    assert load_toml(pkg_dir / "pyproject.toml")["project"]["description"] == "Ángel"
    readme_text = (pkg_dir / "README.md").read_bytes().decode("utf-8")
    assert readme_text.startswith(gen.README_MARKER_PREFIX)
    assert "Ángel" in readme_text
    monkeypatch.setattr(sys, "argv", ["generate_pyproject.py", "--check"])
    assert gen.main() == 0


@pytest.mark.parametrize("stale", [None, b"stale\n"], ids=["absent", "stale"])
@pytest.mark.parametrize(("pkg_path", "copies"), _FORM_CASES)
def test_write_mode_writes_license_copies_and_readme_idempotently(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    pkg_path: str,
    copies: dict[str, str],
    stale: bytes | None,
) -> None:
    """Write mode makes byte-equal copies (replacing a stale one), reports each written copy and the count,
    is idempotent (then reporting zero copies written), and check then passes."""
    pkg_dir = _license_workspace(tmp_path, monkeypatch, pkg_path=pkg_path, published=True)
    if stale is not None:
        (pkg_dir / "LICENSE").write_bytes(stale)
        (pkg_dir / "README.md").write_bytes(gen.README_MARKER_PREFIX.encode("utf-8") + b" -->\nstale body\n")

    assert gen.main() == 0
    out = capsys.readouterr().out
    assert f"  ✓ {pkg_path}/pyproject.toml" in out.splitlines(), out
    readme_text = (pkg_dir / "README.md").read_text(encoding="utf-8")
    assert readme_text.startswith(gen.README_MARKER_PREFIX)
    assert "stale body" not in readme_text
    assert f"  ✓ {pkg_path}/README.md" in out.splitlines(), out
    for name, source in copies.items():
        assert (pkg_dir / name).read_bytes() == _LICENSE_SOURCE_FILES[source]
        assert f"  ✓ {pkg_path}/{name}" in out.splitlines(), out
    assert f"license copies written: {len(copies)}" in out, out
    assert not (pkg_dir / "NOTICE").exists() or "NOTICE" in copies
    before = {p.name: p.read_bytes() for p in pkg_dir.iterdir() if p.is_file()}
    assert gen.main() == 0
    out = capsys.readouterr().out
    assert "license copies written: 0" in out, out
    assert f"✓ {pkg_path}/LICENSE" not in out, out
    assert f"✓ {pkg_path}/README.md" not in out, out
    assert {p.name: p.read_bytes() for p in pkg_dir.iterdir() if p.is_file()} == before
    monkeypatch.setattr(sys, "argv", ["generate_pyproject.py", "--check"])
    assert gen.main() == 0
    assert "READMEs are up-to-date" in capsys.readouterr().out


@pytest.mark.parametrize(("stale", "reason"), [(None, "missing"), (b"stale\n", "out of date")])
@pytest.mark.parametrize(
    ("name", "published"),
    [pytest.param("LICENSE", False, id="license"), pytest.param("README.md", True, id="readme")],
)
def test_check_mode_fails_on_missing_or_stale_generated_file(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    stale: bytes | None,
    reason: str,
    name: str,
    published: bool,
) -> None:
    """--check reports the copy or generated README as missing or out of date and exits 1 without writing it."""
    pkg_dir = _license_workspace(tmp_path, monkeypatch, published=published)
    assert gen.main() == 0
    (pkg_dir / name).unlink()
    stale_bytes = stale
    if stale is not None and name == "README.md":
        stale_bytes = gen.README_MARKER_PREFIX.encode("utf-8") + b" -->\n" + stale
    if stale_bytes is not None:
        (pkg_dir / name).write_bytes(stale_bytes)
    monkeypatch.setattr(sys, "argv", ["generate_pyproject.py", "--check"])
    capsys.readouterr()

    assert gen.main() == 1
    out = capsys.readouterr().out
    assert f"{_LIC_PKG_PATH}/{name}: {reason}" in out
    assert "Files out of date" in out
    assert (pkg_dir / name).exists() == (stale_bytes is not None)
    if stale_bytes is not None:
        assert (pkg_dir / name).read_bytes() == stale_bytes


def test_check_mode_accepts_generated_readme_with_windows_line_endings(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A Windows checkout may turn the generated README's line endings into CRLF; --check must not report drift."""
    pkg_dir = _license_workspace(tmp_path, monkeypatch, published=True)
    assert gen.main() == 0
    readme = pkg_dir / "README.md"
    readme.write_bytes(readme.read_bytes().replace(b"\n", b"\r\n"))
    monkeypatch.setattr(sys, "argv", ["generate_pyproject.py", "--check"])

    assert gen.main() == 0


@pytest.mark.parametrize("argv", [(), ("--check",)], ids=["write", "check"])
def test_missing_license_source_raises_naming_it(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, argv: tuple[str, ...]
) -> None:
    """A missing license source raises ValueError naming its path, before any file is written."""
    pkg_dir = _license_workspace(tmp_path, monkeypatch, *argv)
    (tmp_path / "NOTICE.md").unlink()

    with pytest.raises(ValueError, match="NOTICE.md"):
        gen.main()
    assert not (pkg_dir / "pyproject.toml").exists(), "pyproject.toml was written before the source check"
    assert not (pkg_dir / "LICENSE").exists(), "the LICENSE copy was written before the source check"


@pytest.mark.parametrize("argv", [(), ("--check",)], ids=["write", "check"])
@pytest.mark.parametrize(
    ("published", "has_readme", "readme_body"),
    [
        pytest.param(True, False, "# Hand written\n", id="published-hand-written-readme"),
        pytest.param(True, True, None, id="has-readme-without-file"),
        pytest.param(True, True, "{marker} -->\n# Leftover\n", id="has-readme-with-generated-file"),
        pytest.param(False, False, "{marker} -->\n# Leftover\n", id="unpublished-with-generated-file"),
    ],
)
def test_readme_guard_raises_naming_package_and_path(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    argv: tuple[str, ...],
    published: bool,
    has_readme: bool,
    readme_body: str | None,
) -> None:
    """A README the generator would overwrite or leave stale, or a has_readme package without one, raises first."""
    pkg_dir = _license_workspace(tmp_path, monkeypatch, *argv, published=published, has_readme=has_readme)
    if readme_body is not None:
        (pkg_dir / "README.md").write_text(readme_body.replace("{marker}", gen.README_MARKER_PREFIX), encoding="utf-8")

    with pytest.raises(ValueError, match="mloda-lic") as excinfo:
        gen.main()
    assert f"{_LIC_PKG_PATH}/README.md" in str(excinfo.value)
    assert not (pkg_dir / "pyproject.toml").exists(), "pyproject.toml was written before the README check"
    assert not (pkg_dir / "LICENSE").exists(), "the LICENSE copy was written before the README check"


@pytest.mark.parametrize(
    ("published", "has_readme"),
    [pytest.param(True, True, id="has-readme"), pytest.param(False, False, id="unpublished")],
)
def test_write_mode_leaves_hand_written_readme_untouched(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, published: bool, has_readme: bool
) -> None:
    """A has_readme package, and an unpublished one, keep their hand-written README byte-identical."""
    pkg_dir = _license_workspace(tmp_path, monkeypatch, published=published, has_readme=has_readme)
    hand_written = "# Hand written \u00c4\n".encode("utf-8")
    (pkg_dir / "README.md").write_bytes(hand_written)

    assert gen.main() == 0
    assert (pkg_dir / "README.md").read_bytes() == hand_written
