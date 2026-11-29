"""Drift check: every known-divergence entry must cite a regression test that exists.

The page at ``docs/guides/data-operation-patterns/known-divergences.md`` is the
authoritative record of every place a backend silently diverges from the operation's
reference. Each entry names a regression test that should fail if its mitigation
is removed, but historically those references were prose: if a cited test was
renamed, moved, or deleted, the doc rotted silently and a steward lost the
guarantee with no signal.

To make the link machine-checkable, every entry under ``## Entries`` carries a
``<!-- machine-checked ... -->`` HTML-comment block with these keys::

    operation: <comma-separated data operations>
    framework: <comma-separated frameworks>
    condition: <one-line description of the divergence>
    mitigation_location:
    - <repo-relative path to the file where the mitigation lives>
    regression_test:
    - <repo-relative path>::<Class>[::<method>]  (or <path>::<test_function>)

The ``operation`` / ``framework`` / ``condition`` values are single-line; the list
fields use ``- `` items, one per line. A wrapped value or an unrecognized line in
the block is a parse error, by design, so the block stays trivially machine-readable.

This module parses those blocks and asserts:

- ``test_every_entry_has_machine_block_with_required_keys`` -- every ``###``
  entry under ``## Entries`` carries a block with all required keys populated.
  This is the completeness guard: a new entry cannot land without a checkable
  guard.
- ``test_every_regression_test_reference_resolves`` -- every ``regression_test``
  reference resolves to a real, importable test class / method / function. The
  cited test methods live on ``*TestBase`` classes that pytest collects only
  through per-framework subclasses; resolving the symbol via ``importlib`` +
  ``getattr`` confirms it exists, which is what the sibling
  ``test_framework_support_matrix`` drift check does too. Beyond existence, for a
  concrete ``Test*`` class citing an inherited zero-fixture ``(self)`` method it
  also runs that method and fails if it skips for the class it is cited under,
  closing the gap where an inherited shared test (e.g. a capability mixin) is
  inert because the concrete class declared no config. The liveness check is
  scoped to inherited ``(self)``-only methods precisely because literal
  pytest-collection fidelity would be far more fragile.
- ``test_every_mitigation_location_exists`` -- every ``mitigation_location``
  path points at a file that still exists (DoD item 3).
- ``test_operation_and_framework_values_are_known`` -- every ``operation`` and
  ``framework`` token is a name the sibling support-matrix check recognizes, so
  those two fields cannot silently hold a typo or a stale name.

- ``test_declared_divergences_section_is_in_sync`` -- the generated block between the
  ``declared-divergences`` markers equals what ``render_declared_block`` renders from each
  Implementation's ``divergences`` records (via ``DataOperationsCatalog``).
- ``test_every_declared_record_has_an_entry`` -- every operation and framework that declares
  records is named by at least one entry's machine block.
- ``test_record_docs_links_resolve_to_a_heading`` -- a record's ``docs`` link into this page
  names an existing heading anchor.
- ``test_every_pinned_row_is_declared`` -- every pinned row of a twin is named by an entry's
  ``regression_test`` as ``...::test_mixin_pinned_row[<row id>]`` (the twin's or an identical-pin
  ``Test*`` ancestor's row).
- ``test_every_pinned_row_ref_names_a_pinned_row`` -- every row ref names a row some twin pins;
  DuckDB 1.x-only rows are listed in ``DUCKDB1_ONLY_ROW_REFS``.

When the entry checks fail, the doc references a test or file that no longer exists:
either restore the guard or update the entry's machine block to point at the
test that now guards the divergence.
"""

from __future__ import annotations

import importlib
import inspect
import re
from collections.abc import Iterable
from pathlib import Path
from typing import Any

import pytest
from mloda.provider import Cause, Divergence, DivergenceKind

from mloda.community.feature_groups.data_operations import OperationInfo
from mloda.community.feature_groups.data_operations.tests.test_framework_support_matrix import (
    FRAMEWORK_CATALOG_KEYS,
    FRAMEWORKS,
    OPERATIONS,
    is_artifact_path,
    operation_info,
    ordered_operations,
    splice_into_doc,
)
from mloda.community.feature_groups.data_operations.tests.test_twin_catalog_consistency import TWIN_SPECS
from mloda.testing.feature_groups.data_operations.mixins.frameworks import duckdb_below_2
from mloda.testing.feature_groups.data_operations.mixins.pinned_rows import PinnedRowTestMixin

REPO_ROOT = Path(__file__).resolve().parents[5]
DOC_PATH = REPO_ROOT / "docs" / "guides" / "data-operation-patterns" / "known-divergences.md"

# Known vocabularies, reused from the sibling support-matrix drift check so the two
# checks cannot disagree about what a valid framework / operation name is. Validating
# the machine block's ``framework`` and ``operation`` fields against these turns a typo
# or a stale name into a failure instead of letting those fields hold arbitrary text.
KNOWN_FRAMEWORKS: frozenset[str] = frozenset(key for key, _label in FRAMEWORKS)
KNOWN_OPERATIONS: frozenset[str] = frozenset(OPERATIONS)

BEGIN_MARKER = "<!-- BEGIN GENERATED: declared-divergences -->"
END_MARKER = "<!-- END GENERATED: declared-divergences -->"

ENTRIES_HEADING = "## Entries"
BLOCK_BEGIN = "<!-- machine-checked"
BLOCK_END = "-->"

REQUIRED_KEYS: tuple[str, ...] = (
    "operation",
    "framework",
    "condition",
    "mitigation_location",
    "regression_test",
)
LIST_KEYS: tuple[str, ...] = ("mitigation_location", "regression_test")

_KEY_RE = re.compile(r"^([a-z_]+):\s*(.*)$")
_ITEM_RE = re.compile(r"^-\s+(.+)$")


def _entries_section(doc: str) -> str:
    """Return the text of the ``## Entries`` section, up to the next ``## `` heading.

    Bounding on the next level-2 heading keeps the ``## Categories`` and
    ``## When to add`` sections out of the entry set:
    only ``### `` headings between ``## Entries`` and the following ``## `` count
    as divergence entries.
    """
    lines = doc.splitlines()
    start: int | None = None
    for i, line in enumerate(lines):
        if line.strip() == ENTRIES_HEADING:
            start = i + 1
            break
    if start is None:
        raise RuntimeError(f"{ENTRIES_HEADING!r} section not found in {DOC_PATH}")
    end = len(lines)
    for j in range(start, len(lines)):
        if lines[j].startswith("## "):
            end = j
            break
    return "\n".join(lines[start:end])


def _split_entries(section: str) -> list[tuple[str, str]]:
    """Split the entries section into ``(title, body)`` pairs, one per ``### `` heading."""
    entries: list[tuple[str, str]] = []
    title: str | None = None
    buf: list[str] = []
    for line in section.splitlines():
        if line.startswith("### "):
            if title is not None:
                entries.append((title, "\n".join(buf)))
            title = line[len("### ") :].strip()
            buf = []
        elif title is not None:
            buf.append(line)
    if title is not None:
        entries.append((title, "\n".join(buf)))
    return entries


def _parse_block(title: str, body: str) -> dict[str, Any]:
    """Parse the ``<!-- machine-checked ... -->`` block from an entry body."""
    if BLOCK_BEGIN not in body:
        raise AssertionError(f"entry {title!r} has no {BLOCK_BEGIN!r} machine block")
    rest = body[body.index(BLOCK_BEGIN) + len(BLOCK_BEGIN) :]
    if BLOCK_END not in rest:
        raise AssertionError(f"entry {title!r} machine block is not closed with {BLOCK_END!r}")
    block = rest[: rest.index(BLOCK_END)]

    data: dict[str, Any] = {}
    current: str | None = None
    for raw in block.splitlines():
        line = raw.strip()
        if not line:
            continue
        key_match = _KEY_RE.match(line)
        item_match = _ITEM_RE.match(line)
        if key_match:
            current = key_match.group(1)
            value = key_match.group(2).strip()
            data[current] = value if value else []
        elif item_match:
            if current is None or not isinstance(data.get(current), list):
                raise AssertionError(f"entry {title!r}: list item with no preceding list key: {line!r}")
            data[current].append(item_match.group(1).strip())
        else:
            raise AssertionError(f"entry {title!r}: unparseable machine-block line: {line!r}")
    return data


def _collected_entries() -> list[tuple[str, dict[str, Any]]]:
    doc = DOC_PATH.read_text(encoding="utf-8")
    entries = _split_entries(_entries_section(doc))
    assert entries, f"no '### ' entries found under {ENTRIES_HEADING!r} in {DOC_PATH}"
    return [(title, _parse_block(title, body)) for title, body in entries]


def _assert_leaf_is_live(cls: type, method_name: str, ref: str) -> None:
    """Fail if a cited inherited ``(self)``-only test method skips for its concrete class.

    Closes the hole where an inherited shared test guards nothing because the
    concrete class declared no per-class config. Limitation: methods taking
    fixtures/params (signature not exactly ``(self)``) cannot run outside pytest,
    so they fall back to the existence check only. Runs the instance's
    ``setup_method``/``teardown_method`` around the call, as pytest's xunit hooks would.
    """
    if method_name in cls.__dict__:
        return
    params = list(inspect.signature(getattr(cls, method_name)).parameters)
    if params != ["self"]:
        return
    instance = cls()
    setup = getattr(instance, "setup_method", None)
    teardown = getattr(instance, "teardown_method", None)
    try:
        if setup is not None:
            setup()
        getattr(instance, method_name)()
    except pytest.skip.Exception as exc:
        raise AssertionError(
            f"{ref}: cited regression test {method_name!r} skips for {cls.__name__} and so does not "
            "guard the divergence (inherited shared test with no per-class config)"
        ) from exc
    finally:
        if teardown is not None:
            teardown()


def _resolve_test_ref(ref: str) -> None:
    """Resolve a ``path.py::Class[::method]`` reference to a real test symbol.

    ``<path>::<Class>::test_mixin_pinned_row[<row id>]`` is also allowed; the row id must be a
    key of the class's ``pinned_row_cases()``.

    Raises ``AssertionError`` if the file, module, attribute chain, or leaf-test
    shape does not resolve. For a concrete ``Test*`` class citing an inherited
    ``(self)``-only ``test`` method, also asserts the method is live (does not
    skip) for that class via ``_assert_leaf_is_live``.
    """
    parts = ref.split("::")
    row_id: str | None = None
    suffixed = re.fullmatch(r"(\w+)\[(.+)\]", parts[-1])
    if suffixed:
        leaf_name, row_id = suffixed.group(1), suffixed.group(2)
        if leaf_name != "test_mixin_pinned_row" or len(parts) != 3 or not parts[1].startswith("Test"):
            raise AssertionError(
                f"a [row id] suffix is only allowed on <path>::<TestClass>::test_mixin_pinned_row: {ref!r}"
            )
        parts[-1] = leaf_name
    rel = parts[0]
    if not rel.endswith(".py"):
        raise AssertionError(f"reference path must be a .py file: {ref!r}")
    if not (REPO_ROOT / rel).exists():
        raise AssertionError(f"reference file does not exist: {rel!r}")
    if len(parts) < 2:
        raise AssertionError(f"reference must name a test class or function: {ref!r}")

    module_name = rel[: -len(".py")].replace("/", ".")
    try:
        module: Any = importlib.import_module(module_name)
    except Exception as exc:  # noqa: BLE001 - surface any import failure as a resolution failure
        raise AssertionError(f"could not import module {module_name!r} for {ref!r}: {exc}") from exc

    obj: Any = module
    for attr in parts[1:]:
        nxt = getattr(obj, attr, None)
        if nxt is None:
            raise AssertionError(f"attribute {attr!r} not found while resolving {ref!r}")
        obj = nxt

    leaf = parts[-1]
    if inspect.isclass(obj):
        if not leaf.startswith("Test"):
            raise AssertionError(
                f"class reference must be a pytest-collected Test* class: {ref!r}. "
                f"Base classes such as {leaf!r} are collected only via per-framework "
                "subclasses, so reference a specific '::method' on the base instead."
            )
    else:
        if not callable(obj):
            raise AssertionError(f"reference leaf is not callable: {ref!r}")
        if not leaf.startswith("test"):
            raise AssertionError(f"function/method reference must start with 'test': {ref!r}")

    # For ``path::TestClass::test_method`` refs whose class is a concrete
    # pytest-collected ``Test*`` (not a ``*TestBase`` / ``*Mixin``), also verify
    # the cited method is live for that class, not an inert inherited skip.
    if len(parts) == 3 and parts[1].startswith("Test") and leaf.startswith("test"):
        cls = getattr(module, parts[1])
        if inspect.isclass(cls):
            _assert_leaf_is_live(cls, leaf, ref)
    if row_id is not None:
        cls = getattr(module, parts[1])
        if row_id not in cls.pinned_row_cases():
            raise AssertionError(f"unknown pinned row id {row_id!r} for {parts[1]}: {ref!r}")


def _applies_to_cell(record: Divergence) -> str:
    if record.subtypes:
        return ", ".join(f"`{name}`" for name in sorted(record.subtypes))
    if record.outputs:
        return "output " + ", ".join(f"`{name}`" for name in sorted(record.outputs))
    return "(all)"


def _reason_cell(record: Divergence) -> str:
    reason = record.describe().replace("|", "\\|")
    return f"{reason} ([details]({record.docs}))" if record.docs else reason


def render_declared_block(infos: list[OperationInfo]) -> str:
    out: list[str] = [BEGIN_MARKER, ""]
    out.append(
        "Rendered from each Implementation's `divergences`, queryable through `DataOperationsCatalog` "
        "(`OperationInfo.divergences`). `(all)` means the record covers every subtype of the operation. "
        "A `variant` record runs only for a feature whose group options set `allow_variants` to that name."
    )
    out.append("")
    for info in infos:
        rows: list[str] = []
        for fw_key, label in FRAMEWORKS:
            for record in info.divergences.get(FRAMEWORK_CATALOG_KEYS[fw_key], ()):
                variant = f"`{record.variant}`" if record.variant else ""
                cells = [label, record.kind.value, variant, record.cause.value, _applies_to_cell(record)]
                rows.append("| " + " | ".join([*cells, _reason_cell(record)]) + " |")
        if not rows:
            continue
        out += [
            f"### {info.name}",
            "",
            "| Framework | Kind | Variant | Cause | Applies to | Reason |",
            "|---|---|---|---|---|---|",
        ]
        out += rows
        out.append("")
    out.append(END_MARKER)
    return "\n".join(out) + "\n"


_REGENERATION_HINT = (
    "Regenerate the block between the `BEGIN GENERATED: declared-divergences` / "
    "`END GENERATED: declared-divergences` markers in\n"
    f"{DOC_PATH.relative_to(REPO_ROOT)}\n"
    "so it matches render_declared_block(ordered_operations()) from this module, then rerun."
)


def _slug(heading: str) -> str:
    """GitHub heading anchor: lowercase, keep letters, digits, spaces, hyphens, underscores; spaces to hyphens."""
    kept = "".join(ch for ch in heading.lower() if ch.isalnum() or ch in " -_")
    return kept.replace(" ", "-")


def test_declared_divergences_section_is_in_sync() -> None:
    generated = render_declared_block(ordered_operations())
    current = DOC_PATH.read_text(encoding="utf-8")
    expected = splice_into_doc(current, generated, BEGIN_MARKER, END_MARKER)
    assert expected == current, "known-divergences.md is out of sync with the declared records.\n" + _REGENERATION_HINT


def test_every_declared_record_has_an_entry() -> None:
    covered: set[tuple[str, str]] = set()
    for _title, data in _collected_entries():
        ops = [tok.strip() for tok in str(data["operation"]).split(",")]
        fws = [tok.strip() for tok in str(data["framework"]).split(",")]
        covered.update((op, fw) for op in ops for fw in fws)
    missing = [
        f"{info.name} / {fw_key}"
        for info in ordered_operations()
        for fw_key, _label in FRAMEWORKS
        if info.divergences.get(FRAMEWORK_CATALOG_KEYS[fw_key]) and (info.name, fw_key) not in covered
    ]
    assert missing == [], "declared divergence records with no entry naming them (add a machine-checked entry):\n  " + (
        "\n  ".join(missing)
    )


def test_record_docs_links_resolve_to_a_heading() -> None:
    page = "known-divergences.md#"
    anchors = {
        _slug(line.lstrip("#").strip())
        for line in DOC_PATH.read_text(encoding="utf-8").splitlines()
        if line.startswith("#")
    }
    checked = 0
    for info in ordered_operations():
        for fw_key, records in info.divergences.items():
            for record in records:
                if record.docs and page in record.docs:
                    checked += 1
                    anchor = record.docs.split(page, 1)[1]
                    assert anchor in anchors, f"{info.name} / {fw_key}: docs anchor {anchor!r} matches no heading"
    assert checked, "no record links into known-divergences.md; the PythonDictRank record should"


def test_render_declared_block_rows_and_omissions() -> None:
    scoped = Divergence(
        kind=DivergenceKind.VARIANT,
        cause=Cause.BACKEND,
        subtypes=frozenset({"b", "a"}),
        variant="nan_as_null",
        reason="skips NaN",
    )
    scopeless = Divergence(kind=DivergenceKind.GAP, cause=Cause.NOT_IMPLEMENTED)
    on_outputs = Divergence(kind=DivergenceKind.VALUE, cause=Cause.BACKEND, outputs=frozenset({"z", "y"}), reason="a|b")
    linked = Divergence(
        kind=DivergenceKind.VALUE, cause=Cause.BACKEND, reason="see page", docs="known-divergences.md#anchor"
    )
    shown = operation_info(
        "shown",
        {"PythonDictFramework": (scopeless,), "PandasDataFrame": (scoped, scopeless, on_outputs, linked)},
    )
    hidden = operation_info("hidden", {"PandasDataFrame": ()})
    block = render_declared_block([shown, hidden])
    assert block.startswith(BEGIN_MARKER + "\n")
    assert block.endswith(END_MARKER + "\n")
    assert "### shown" in block
    assert "### hidden" not in block
    assert "| Framework | Kind | Variant | Cause | Applies to | Reason |" in block
    rows = [line for line in block.splitlines() if line.startswith("| Pandas") or line.startswith("| Python")]
    assert rows == [
        "| Pandas | variant | `nan_as_null` | backend | `a`, `b` | skips NaN |",
        "| Pandas | gap |  | not_implemented | (all) | not implemented |",
        "| Pandas | value |  | backend | output `y`, `z` | a\\|b |",
        "| Pandas | value |  | backend | (all) | see page ([details](known-divergences.md#anchor)) |",
        "| Python dict | gap |  | not_implemented | (all) | not implemented |",
    ]


def test_every_entry_has_machine_block_with_required_keys() -> None:
    for title, data in _collected_entries():
        for key in REQUIRED_KEYS:
            assert key in data, f"entry {title!r} missing required key {key!r}"
            assert data[key], f"entry {title!r} has an empty value for {key!r}"
        for key in LIST_KEYS:
            assert isinstance(data[key], list), f"entry {title!r}: {key!r} must be a list, got {type(data[key])}"


def test_every_regression_test_reference_resolves() -> None:
    """Every cited regression test resolves and, if an inherited ``(self)`` method, is live for its class."""
    for title, data in _collected_entries():
        for ref in data.get("regression_test", []):
            try:
                _resolve_test_ref(ref)
            except AssertionError as exc:
                raise AssertionError(f"entry {title!r}: {exc}") from exc


def test_every_mitigation_location_exists() -> None:
    for title, data in _collected_entries():
        for loc in data.get("mitigation_location", []):
            assert (REPO_ROOT / loc).exists(), f"entry {title!r}: mitigation_location does not exist: {loc!r}"


def test_operation_and_framework_values_are_known() -> None:
    """Each ``operation`` / ``framework`` token must be a name the suite recognizes.

    Without this, the two fields are write-only metadata: ``test_..._required_keys``
    only checks they are non-empty, so a typo (``polars_lzy``) or a stale operation
    name would stay green. Validating against the same vocabularies the sibling
    support-matrix check derives from keeps the fields meaningful and the two drift
    checks from disagreeing about valid names.
    """
    for title, data in _collected_entries():
        for op in (tok.strip() for tok in str(data["operation"]).split(",")):
            assert op in KNOWN_OPERATIONS, (
                f"entry {title!r}: unknown operation {op!r} (known: {sorted(KNOWN_OPERATIONS)})"
            )
        for fw in (tok.strip() for tok in str(data["framework"]).split(",")):
            assert fw in KNOWN_FRAMEWORKS, (
                f"entry {title!r}: unknown framework {fw!r} (known: {sorted(KNOWN_FRAMEWORKS)})"
            )


# --- _assert_leaf_is_live: inherited-skip hole in _resolve_test_ref ----------
#
# ``_resolve_test_ref`` confirms a cited symbol exists, but a method INHERITED
# from a mixin that ``pytest.skip(...)``s when the concrete class declares no
# config resolves fine while asserting nothing for the class it is cited under.
# The green helper ``_assert_leaf_is_live(cls, method_name, ref)`` closes that
# hole: it must raise ``AssertionError`` when an inherited cited method skips,
# and stay silent when it is live or defined on the concrete class itself.
#
# The probe classes below are named with a leading underscore so pytest does
# not collect them as test cases.


class _InertProbeMixin:
    """Mixin whose shared test skips when a concrete class declares no config."""

    def test_probe(self) -> None:
        """Skip: no per-class config declared."""
        pytest.skip("no per-class config declared")


class _ConcreteInertProbe(_InertProbeMixin):
    """Concrete class that inherits the skipping shared test unchanged."""


class _LiveProbeMixin:
    """Mixin whose shared test asserts for real."""

    def test_probe(self) -> None:
        """Live: asserts unconditionally."""
        assert True


class _ConcreteLiveProbe(_LiveProbeMixin):
    """Concrete class that inherits a live shared test."""


class _ConcreteOwnProbe:
    """Concrete class that defines the cited method directly in its own body."""

    def test_probe(self) -> None:
        """Skip that must be ignored: the method is defined on the concrete class itself."""
        pytest.skip("this skip must be ignored: method is defined on the concrete class itself")


def test_assert_leaf_is_live_rejects_inherited_skipping_method() -> None:
    """An inherited cited method that skips for the concrete class must fail the drift check."""
    with pytest.raises(AssertionError, match="(?i)skip"):
        _assert_leaf_is_live(_ConcreteInertProbe, "test_probe", "fake_ref::_ConcreteInertProbe::test_probe")


def test_assert_leaf_is_live_accepts_inherited_live_method() -> None:
    """An inherited cited method that asserts for real is live and must not fail the check."""
    _assert_leaf_is_live(_ConcreteLiveProbe, "test_probe", "fake_ref")


def test_assert_leaf_is_live_skips_directly_defined_method() -> None:
    """A method defined on the concrete class itself is out of scope for the inherited-skip check."""
    _assert_leaf_is_live(_ConcreteOwnProbe, "test_probe", "fake_ref")


def test_cited_capability_mixin_refs_are_live() -> None:
    """The frame_aggregate agg-type entry cites a capability-hook test that is live today."""
    from mloda.community.feature_groups.data_operations.row_preserving.frame_aggregate.tests.test_sqlite import (
        TestSqliteFrameAggregate,
    )

    _assert_leaf_is_live(TestSqliteFrameAggregate, "test_mixin_capability_hook_rejects", "ref")


def test_resolve_test_ref_checks_pinned_row_suffix() -> None:
    """A `[row id]` suffix is accepted only on `test_mixin_pinned_row` and only for a row the twin pins."""
    from mloda.community.feature_groups.data_operations.row_preserving.rank.tests.test_python_dict import (
        TestPythonDictRank,
    )

    row_id = "3-order_tiers-o__row_number_ranked"
    assert row_id in TestPythonDictRank.pinned_row_cases()
    path = "mloda/community/feature_groups/data_operations/row_preserving/rank/tests/test_python_dict.py"
    base = f"{path}::TestPythonDictRank::test_mixin_pinned_row"
    _resolve_test_ref(f"{base}[{row_id}]")
    with pytest.raises(AssertionError, match="unknown pinned row id"):
        _resolve_test_ref(f"{base}[no-such-row]")
    with pytest.raises(AssertionError, match="only allowed on"):
        _resolve_test_ref(f"{path}::TestPythonDictRank::test_mixin_pinned_divergences_name_rows[{row_id}]")
    with pytest.raises(AssertionError, match="only allowed on"):
        _resolve_test_ref(f"{path}::test_mixin_pinned_row[{row_id}]")
    base_path = "mloda/testing/feature_groups/data_operations/row_preserving/rank/rank.py"
    with pytest.raises(AssertionError, match="only allowed on"):
        _resolve_test_ref(f"{base_path}::RankTestBase::test_mixin_pinned_row[{row_id}]")


# --- every pinned row is declared --------------------------------------------


def _node_id(cls: type) -> str:
    return cls.__module__.replace(".", "/") + f".py::{cls.__name__}::test_mixin_pinned_row"


def _pins(cls: type) -> Any:
    return cls.pinned_divergences()  # type: ignore[attr-defined]


# Row refs pinned only under ``duckdb_below_2()``, so stale on DuckDB 2.x.
DUCKDB1_ONLY_ROW_REFS: frozenset[str] = frozenset(
    {
        "mloda/community/feature_groups/data_operations/aggregation/tests/test_duckdb.py"
        "::TestDuckdbAggregation::test_mixin_pinned_row[6-signed_zero-v__count_agg]",
        "mloda/community/feature_groups/data_operations/row_changing/resample/tests/test_duckdb.py"
        "::TestDuckdbResample::test_mixin_pinned_row[27-partition_keys-v__resample_1_hour_count]",
    }
)

_ROW_REF_RE = re.compile(r".*::test_mixin_pinned_row\[.+\]")


def pinned_row_coverage(twins: Iterable[type], named_refs: set[str]) -> tuple[list[str], list[str]]:
    """Return ``(undeclared, stale)``: pinned row ids no ref covers, and row refs covering no pinned row."""
    undeclared: list[str] = []
    live: set[str] = set()
    for twin in twins:
        covering = [c for c in twin.__mro__ if c is twin or c.__name__.startswith("Test")]
        covering = [c for c in covering if issubclass(c, PinnedRowTestMixin)]
        for row_id, pin in _pins(twin).items():
            candidates = {
                f"{_node_id(c)}[{row_id}]"
                for c in covering
                if row_id in _pins(c) and repr(_pins(c)[row_id]) == repr(pin)
            }
            live |= candidates
            if not candidates & named_refs:
                undeclared.append(f"{_node_id(twin)}[{row_id}]")
    stale = sorted(ref for ref in named_refs if _ROW_REF_RE.fullmatch(ref) and ref not in live)
    return undeclared, stale


def _discovered_twins() -> list[type]:
    twins: list[type] = []
    for spec in TWIN_SPECS.values():
        for tests_dir in importlib.import_module(spec.tests_pkg).__path__:
            for path in sorted(Path(tests_dir).glob("test_*.py")):
                if is_artifact_path(path.relative_to(tests_dir)):
                    continue
                try:
                    mod = importlib.import_module(f"{spec.tests_pkg}.{path.stem}")
                except pytest.skip.Exception:
                    continue
                twins += [
                    obj
                    for _, obj in inspect.getmembers(mod, inspect.isclass)
                    if obj.__module__ == mod.__name__
                    and obj.__name__.startswith("Test")
                    and issubclass(obj, PinnedRowTestMixin)
                ]
    return twins


def _doc_coverage() -> tuple[list[str], list[str]]:
    """Return ``pinned_row_coverage`` of the discovered twins against the doc's regression_test refs."""
    twins = _discovered_twins()
    assert any(t.__name__ == "TestPandasRank" for t in twins), "twin discovery found no known pinned twin"
    named = {ref for _title, data in _collected_entries() for ref in data.get("regression_test", [])}
    return pinned_row_coverage(twins, named)


def test_every_pinned_row_is_declared() -> None:
    """Every pinned row is named by an entry's `regression_test` (its own or an identical-pin ancestor's row)."""
    missing = _doc_coverage()[0]
    assert missing == [], (
        "pinned rows with no entry naming them; add each to an entry's regression_test:\n  " + "\n  ".join(missing)
    )


def test_every_pinned_row_ref_names_a_pinned_row() -> None:
    """Every row-suffixed ref in the doc covers a pinned row, except refs pinned only under DuckDB 1.x."""
    stale = _doc_coverage()[1]
    # A stale ref into a module that skips on import (missing backend) skips the test here instead of failing.
    for ref in stale:
        _resolve_test_ref(ref)
    expected = frozenset() if duckdb_below_2() else DUCKDB1_ONLY_ROW_REFS
    unexpected = sorted(set(stale) - expected)
    not_stale = sorted(expected - set(stale))
    assert not unexpected, (
        "row refs naming no pinned row; remove the ref (and its DUCKDB1_ONLY_ROW_REFS entry, if any), "
        "restore the pin, or if the pin is DuckDB 1.x-only add it to DUCKDB1_ONLY_ROW_REFS:\n  "
        + "\n  ".join(unexpected)
    )
    assert not not_stale, (
        "DUCKDB1_ONLY_ROW_REFS entries that are not stale or not in the doc; drop them from DUCKDB1_ONLY_ROW_REFS:\n  "
        + "\n  ".join(not_stale)
    )


def test_pinned_row_coverage_rule() -> None:
    """Unnamed pinned rows and row refs covering no pinned row are reported; a bare node id declares nothing.

    Identical inherited rows are covered by the parent's row ref; extra or changed rows are not.

    The probes are local so the module-level ``Test*`` scans in the mixin isolation checks skip them."""

    class _PinsProbe(PinnedRowTestMixin):
        _probe_pins: dict[str, dict[str, list[Any]]] = {}

        @classmethod
        def pinned_divergences(cls) -> dict[str, dict[str, list[Any]]]:
            return cls._probe_pins

    class TestProbeNamed(_PinsProbe):
        _probe_pins = {"0-a-f": {"x": [float("nan")]}}

    class TestProbeSame(TestProbeNamed):
        pass

    class TestProbeExtra(TestProbeNamed):
        _probe_pins = {"0-a-f": {"x": [float("nan")]}, "1-a-f": {"x": [1]}}

    class TestProbeChanged(TestProbeNamed):
        _probe_pins = {"0-a-f": {"x": [2.0]}}

    class TestProbeNoPins(_PinsProbe):
        pass

    def row(cls: type, r: str) -> str:
        return _node_id(cls) + f"[{r}]"

    named = {row(TestProbeNamed, "0-a-f")}
    assert pinned_row_coverage([TestProbeNamed], set())[0] == [row(TestProbeNamed, "0-a-f")]
    assert pinned_row_coverage([TestProbeNamed], {_node_id(TestProbeNamed)})[0] == [row(TestProbeNamed, "0-a-f")]
    assert pinned_row_coverage([TestProbeNamed], named)[0] == []
    assert pinned_row_coverage([TestProbeSame], named)[0] == []
    assert pinned_row_coverage([TestProbeExtra], named)[0] == [row(TestProbeExtra, "1-a-f")]
    assert pinned_row_coverage([TestProbeChanged], named)[0] == [row(TestProbeChanged, "0-a-f")]
    assert pinned_row_coverage([TestProbeNoPins], set())[0] == []
    assert pinned_row_coverage([TestProbeNoPins], set())[1] == []

    def stale(twins: list[type], refs: set[str]) -> list[str]:
        return pinned_row_coverage(twins, refs)[1]

    assert stale([TestProbeNamed], named) == []
    assert stale([TestProbeSame], named) == []
    assert stale([TestProbeNamed], {row(TestProbeNamed, "0-a-f"), row(TestProbeNamed, "1-a-f")}) == [
        row(TestProbeNamed, "1-a-f")
    ]
    assert stale([TestProbeSame], {row(TestProbeNamed, "0-a-f"), row(TestProbeSame, "0-a-f")}) == []
    assert stale([TestProbeChanged], named) == [row(TestProbeNamed, "0-a-f")]
    assert stale([TestProbeNoPins], named) == [row(TestProbeNamed, "0-a-f")]
    assert stale([TestProbeChanged], {row(TestProbeChanged, "0-a-f")}) == []
    assert stale([TestProbeExtra], {row(TestProbeExtra, "1-a-f")}) == []
    assert stale([TestProbeNamed], {_node_id(TestProbeNamed)}) == []
    assert stale([TestProbeNamed], {_node_id(TestProbeNamed).rsplit("::", 1)[0] + "::test_other[x]"}) == []
