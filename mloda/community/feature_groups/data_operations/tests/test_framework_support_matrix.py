"""Drift check: the framework support matrix doc must match DataOperationsCatalog.

The source of truth for ``docs/guides/data-operation-patterns/framework-support-matrix.md``
is each operation group's built-in Implementations, queried via ``DataOperationsCatalog``.
The summary also names, per operation, the frameworks that declare divergence records.
When ``test_framework_support_matrix_is_in_sync`` fails, regenerate the block between the
``BEGIN GENERATED`` / ``END GENERATED`` markers so it matches what this module renders,
then rerun.
"""

from __future__ import annotations

from pathlib import Path
from types import MappingProxyType

from mloda.provider import Cause, Divergence, DivergenceKind

from mloda.community.feature_groups.data_operations import DataOperationsCatalog, OperationInfo

REPO_ROOT = Path(__file__).resolve().parents[5]
DOC_PATH = REPO_ROOT / "docs" / "guides" / "data-operation-patterns" / "framework-support-matrix.md"
DATA_OPERATIONS_ROOT = REPO_ROOT / "mloda" / "community" / "feature_groups" / "data_operations"

BEGIN_MARKER = "<!-- BEGIN GENERATED: framework-support-matrix -->"
END_MARKER = "<!-- END GENERATED: framework-support-matrix -->"

#: Build artifact directory names skipped by tree walks; scripts/generate_pyproject.py excludes these too.
ARTIFACT_DIR_PARTS = frozenset({"build", "dist", ".tox", ".venv", "__pycache__"})


def is_artifact_path(rel_path: Path) -> bool:
    """True when any part of *rel_path* is a build artifact directory (or an ``*.egg-info``)."""
    return any(part in ARTIFACT_DIR_PARTS or part.endswith(".egg-info") for part in rel_path.parts)


#: Doc column order: (framework key, doc column label).
FRAMEWORKS: list[tuple[str, str]] = [
    ("pyarrow", "PyArrow"),
    ("pandas", "Pandas"),
    ("polars_lazy", "Polars lazy"),
    ("duckdb", "DuckDB"),
    ("sqlite", "SQLite"),
    ("python_dict", "Python dict"),
]

#: Catalog framework key (``OperationInfo.frameworks``) per framework key.
FRAMEWORK_CATALOG_KEYS: dict[str, str] = {
    "pyarrow": "PyArrowTable",
    "pandas": "PandasDataFrame",
    "polars_lazy": "PolarsLazyDataFrame",
    "duckdb": "DuckDBFramework",
    "sqlite": "SqliteFramework",
    "python_dict": "PythonDictFramework",
}

#: Doc display order for operations. ``DataOperationsCatalog.list()`` is
#: name-sorted; the doc keeps its historical grouping instead.
OPERATIONS: list[str] = [
    "aggregation",
    "binning",
    "datetime",
    "frame_aggregate",
    "offset",
    "percentile",
    "rank",
    "scalar_aggregate",
    "scalar_arithmetic",
    "point_arithmetic",
    "time_bucketization",
    "ffill",
    "lookup",
    "ema",
    "sessionization",
    "window_aggregation",
    "string",
    "resample",
]


def ordered_operations() -> list[OperationInfo]:
    """Catalog entries in doc display order; fails loudly on any name mismatch."""
    infos = {info.name: info for info in DataOperationsCatalog.list()}
    missing = sorted(name for name in OPERATIONS if name not in infos)
    extra = sorted(name for name in infos if name not in OPERATIONS)
    if missing or extra:
        raise RuntimeError(f"OPERATIONS is out of sync with DataOperationsCatalog: missing={missing} extra={extra}")
    return [infos[name] for name in OPERATIONS]


def _framework_supported(info: OperationInfo, fw_key: str) -> frozenset[str] | None:
    """The catalog's supported-subtype set for *fw_key*, or None when absent or subtype-less."""
    return info.frameworks.get(FRAMEWORK_CATALOG_KEYS[fw_key])


def _diverging_labels(info: OperationInfo) -> str:
    """Doc labels of the frameworks whose Implementation declares divergence records, or ``none``."""
    labels = [label for fw_key, label in FRAMEWORKS if info.divergences.get(FRAMEWORK_CATALOG_KEYS[fw_key])]
    return ", ".join(labels) if labels else "none"


def render_summary_table(infos: list[OperationInfo]) -> list[str]:
    header = "| Operation | " + " | ".join(label for _, label in FRAMEWORKS) + " | Declared divergences |"
    sep = "|" + "|".join(["---"] * (len(FRAMEWORKS) + 2)) + "|"
    lines = [header, sep]
    for info in infos:
        cells: list[str] = [info.name]
        for fw_key, _label in FRAMEWORKS:
            if FRAMEWORK_CATALOG_KEYS[fw_key] not in info.frameworks:
                cells.append("--")
                continue
            supported = _framework_supported(info, fw_key)
            if info.subtypes is None or supported is None or set(supported) == set(info.subtypes):
                cells.append("full")
            else:
                cells.append(f"partial ({len(supported)}/{len(info.subtypes)})")
        cells.append(_diverging_labels(info))
        lines.append("| " + " | ".join(cells) + " |")
    return lines


def render_detail_table(info: OperationInfo) -> list[str]:
    header_cells = [info.subtype_label.capitalize()] + [label for _, label in FRAMEWORKS]
    header = "| " + " | ".join(header_cells) + " |"
    sep = "|" + "|".join(["---"] * len(header_cells)) + "|"
    lines = [f"### {info.name}", ""]

    if info.subtypes is None:
        # Single-row table: either the framework ships an implementation or it does not.
        row = ["(all)"]
        for fw_key, _label in FRAMEWORKS:
            row.append("✓" if FRAMEWORK_CATALOG_KEYS[fw_key] in info.frameworks else "--")
        lines += [header, sep, "| " + " | ".join(row) + " |"]
        return lines

    lines += [header, sep]
    for subtype in info.subtypes:
        row = [f"`{subtype}`"]
        for fw_key, _label in FRAMEWORKS:
            if FRAMEWORK_CATALOG_KEYS[fw_key] not in info.frameworks:
                row.append("--")
                continue
            supported = _framework_supported(info, fw_key)
            row.append("✓" if supported is None or subtype in supported else "✗")
        lines.append("| " + " | ".join(row) + " |")
    return lines


def render_generated_block(infos: list[OperationInfo]) -> str:
    out: list[str] = [BEGIN_MARKER, ""]
    out.append("## Summary")
    out.append("")
    out.append(
        "Cells reflect each operation group's Implementations, queryable via `DataOperationsCatalog`: "
        "the frameworks are those the built-in Implementations serve, and per-subtype support is each "
        "Implementation's `supported` and `accepts`, which the group's `supports_compute_framework` "
        "checks at match time. `full` means the framework's production implementation declares "
        "support for every subtype this operation defines. `partial (k/n)` means it declares k of "
        "the n subtypes and rejects the rest. `--` means no implementation ships for this framework. "
        "`Declared divergences` lists the frameworks whose Implementation declares divergence records, "
        "see [known-divergences.md](known-divergences.md#declared-divergence-records)."
    )
    out.append("")
    out.extend(render_summary_table(infos))
    out.append("")
    out.append("## Per-operation detail")
    out.append("")
    out.append(
        "✓ = the framework's production implementation declares support for this subtype. "
        "✗ = the implementation rejects it. `--` = no implementation ships for this framework."
    )
    out.append("")
    for info in infos:
        out.extend(render_detail_table(info))
        out.append("")
    out.append(END_MARKER)
    return "\n".join(out) + "\n"


def splice_into_doc(
    doc_text: str, generated: str, begin_marker: str = BEGIN_MARKER, end_marker: str = END_MARKER
) -> str:
    if begin_marker not in doc_text or end_marker not in doc_text:
        raise RuntimeError(f"Markers missing from the doc. Expected both {begin_marker!r} and {end_marker!r}.")
    begin = doc_text.index(begin_marker)
    end = doc_text.index(end_marker) + len(end_marker)
    # Preserve any trailing newline right after END_MARKER.
    trailing = doc_text[end:]
    return doc_text[:begin] + generated.rstrip("\n") + trailing


def discover_operation_dirs_on_disk(root: Path = DATA_OPERATIONS_ROOT) -> set[str]:
    """Operation directory names that carry per-framework twin test modules.

    A directory counts when its ``tests`` subpackage contains at least one
    ``test_<framework>.py`` file. Guards against a new data operation landing
    on disk without a catalog entry. Build artifact copies are skipped.
    """
    ops: set[str] = set()
    if not root.exists():
        return ops
    for tests_dir in root.rglob("tests"):
        if not tests_dir.is_dir():
            continue
        if is_artifact_path(tests_dir.relative_to(root)):
            continue
        if not any((tests_dir / f"test_{fw_key}.py").exists() for fw_key, _label in FRAMEWORKS):
            continue
        ops.add(tests_dir.parent.name)
    return ops


_REGENERATION_HINT = (
    "Regenerate the block between the `BEGIN GENERATED` / `END GENERATED` markers in\n"
    f"{DOC_PATH.relative_to(REPO_ROOT)}\n"
    "so it matches render_generated_block(ordered_operations()) from this module, then rerun."
)


def test_framework_support_matrix_is_in_sync() -> None:
    generated = render_generated_block(ordered_operations())

    current = DOC_PATH.read_text(encoding="utf-8")
    expected = splice_into_doc(current, generated)

    assert expected == current, (
        "framework-support-matrix.md is out of sync with DataOperationsCatalog.\n" + _REGENERATION_HINT
    )


def operation_info(name: str, divergences: dict[str, tuple[Divergence, ...]]) -> OperationInfo:
    """Hand-built operation with one framework per key of the given divergences."""
    frameworks: dict[str, frozenset[str] | None] = dict.fromkeys(divergences, frozenset({"a", "b"}))
    return OperationInfo(
        name=name,
        prefix_pattern=r".*",
        subtype_label="op",
        subtypes=("a", "b"),
        frameworks=MappingProxyType(frameworks),
        divergences=MappingProxyType(divergences),
    )


def test_summary_table_lists_diverging_frameworks_in_doc_order() -> None:
    record = Divergence(kind=DivergenceKind.VALUE, cause=Cause.BACKEND, reason="differs")
    with_records = operation_info("op_a", {"PyArrowTable": (), "PandasDataFrame": (record,)})
    both = operation_info("op_b", {"PyArrowTable": (record,), "PandasDataFrame": (record,)})
    none = operation_info("op_c", {"PyArrowTable": (), "PandasDataFrame": ()})
    lines = render_summary_table([with_records, both, none])
    assert lines[0].endswith("| Python dict | Declared divergences |")
    assert lines[1] == "|" + "|".join(["---"] * 8) + "|"
    assert lines[2].endswith("| full | full | -- | -- | -- | -- | Pandas |")
    assert lines[3].endswith("| full | full | -- | -- | -- | -- | PyArrow, Pandas |")
    assert lines[4].endswith("| full | full | -- | -- | -- | -- | none |")


def test_generated_block_explains_declared_divergences_column() -> None:
    block = render_generated_block([operation_info("op_a", {"PyArrowTable": (), "PandasDataFrame": ()})])
    assert "`Declared divergences` lists the frameworks whose Implementation declares divergence records" in block
    assert "known-divergences.md#declared-divergence-records" in block


def test_splice_into_doc_accepts_other_markers() -> None:
    doc = "a\n<!-- B -->\nold\n<!-- E -->\nz\n"
    assert splice_into_doc(doc, "<!-- B -->\nnew\n<!-- E -->\n", "<!-- B -->", "<!-- E -->") == (
        "a\n<!-- B -->\nnew\n<!-- E -->\nz\n"
    )


def test_operations_list_covers_every_data_operation_on_disk() -> None:
    catalog_names = {info.name for info in DataOperationsCatalog.list()}
    assert sorted(OPERATIONS) == sorted(catalog_names), (
        f"OPERATIONS does not match DataOperationsCatalog.list() names: "
        f"missing={sorted(catalog_names - set(OPERATIONS))} extra={sorted(set(OPERATIONS) - catalog_names)}"
    )
    on_disk = discover_operation_dirs_on_disk()
    uncovered = sorted(on_disk - catalog_names)
    assert uncovered == [], (
        "DataOperationsCatalog is missing entries for these data-operation directories "
        "(each has test_<framework>.py twin files):\n  " + "\n  ".join(uncovered)
    )
    unbacked = sorted(catalog_names - on_disk)
    assert unbacked == [], (
        "These DataOperationsCatalog entries have no twin test directories on disk (an over-broad "
        "build-artifact skip in discover_operation_dirs_on_disk would hide them):\n  " + "\n  ".join(unbacked)
    )


def test_discover_operation_dirs_on_disk_counts_planted_operation(tmp_path: Path) -> None:
    """A planted <op>/tests/test_<framework>.py twin file counts its operation directory."""
    twin = tmp_path / "my_op" / "tests" / "test_pandas.py"
    twin.parent.mkdir(parents=True)
    twin.write_text("", encoding="utf-8")
    assert discover_operation_dirs_on_disk(root=tmp_path) == {"my_op"}


def test_discover_operation_dirs_on_disk_skips_build_artifact_dirs(tmp_path: Path) -> None:
    """A twin-file tree under build/lib is not counted as an operation directory."""
    copy = tmp_path / "build" / "lib" / "my_op" / "tests" / "test_pandas.py"
    copy.parent.mkdir(parents=True)
    copy.write_text("", encoding="utf-8")
    assert discover_operation_dirs_on_disk(root=tmp_path) == set()
