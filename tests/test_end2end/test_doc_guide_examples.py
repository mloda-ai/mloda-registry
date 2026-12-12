"""Validate the examples embedded in the FeatureConfig guide (issue #516) and the backend-families guide.

``scripts/lint_docs.py`` checks docs for broken links and raw-dict ``PROPERTY_MAPPING``
values, but never executes the config snippets themselves. A FeatureConfig example once
shipped with a feature name suffix (``_aggr``) that ``AggregationFeatureGroup.PREFIX_PATTERN``
never matched, and no ``partition_by``, so the example could never actually resolve; it took
two independent full reviews to catch it. This module extracts every FeatureConfig JSON block
from the guide, runs it through the real ``load_features_from_config`` parser, and for every
data-operation feature name (containing ``__``) checks that a real ``FeatureGroup`` subclass
actually accepts it via ``match_feature_group_criteria`` (the real runtime matcher).

``extract_config_blocks``, ``build_feature_group_registry`` and ``find_unresolved_features`` are
small, named, importable helpers so the regression tests below can feed the two historical-bug
variants through the exact same validation logic used against the real guide, instead of
re-implementing the check inline.

It also runs every discovered doc's python blocks in its own process, with their tests under pytest,
except the docs in ``SKIPPED_DOCS``.
"""

from __future__ import annotations

import ast
import contextlib
import importlib
import json
import os
import pkgutil
import re
import select
import signal
import subprocess  # nosec
import sys
import tempfile
import textwrap
from collections.abc import Callable, Iterable, Sequence
from functools import lru_cache
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import Mock, create_autospec, patch

import pytest
from mloda.core.abstract_plugins.components.feature import Feature
from mloda.core.abstract_plugins.components.utils import get_all_subclasses
from mloda.core.abstract_plugins.compute_framework import ComputeFramework
from mloda.core.abstract_plugins.feature_group import FeatureGroup
from mloda.provider import DataCreatorFeatureGroup, FeatureSet, ImplementationPinError
from mloda.steward import resolve_feature
from mloda.user import DataAccessCollection, Options, PluginCollector, load_features_from_config
from mloda.user import mloda as real_mloda
from mloda.user.pandas import PandasDataFrame
from mloda.user.pyarrow import PyArrowTable
from mloda.user.python_dict import PythonDictFramework

import mloda.community.feature_groups.data_operations as data_operations
from tests.script_loader import load_script
from tests.test_end2end.test_binary_backed_features_guide import _section

REPO_ROOT = Path(__file__).resolve().parents[2]
FEATURE_CONFIG_GUIDE = REPO_ROOT / "docs" / "guides" / "feature-group-patterns" / "22-feature-config.md"
BACKEND_FAMILIES_GUIDE = REPO_ROOT / "docs" / "guides" / "feature-group-patterns" / "28-backend-families.md"
PANDAS_AGGREGATION_PIN = (
    "mloda.community.feature_groups.data_operations.aggregation.pandas_aggregation:PandasAggregation"
)
WAY_2_HEADING = "## Way 2: Discriminator Option (Sibling FeatureGroups)"
WAY_2_MODULE = "guide_28_way_2"
WAY_3_HEADING = "## Way 3: Reader Delegation (Sibling Readers)"
WAY_3_MODULE = "guide_28_way_3"
TEST_HEADING = "\n## Test\n"
FRAMEWORK_SPECIFIC_GUIDE = REPO_ROOT / "docs" / "guides" / "feature-group-patterns" / "09-framework-specific.md"
TESTING_GUIDE = REPO_ROOT / "docs" / "guides" / "feature-group-patterns" / "10-testing-guide.md"
CFW_TESTING_GUIDE = REPO_ROOT / "docs" / "guides" / "compute-framework-patterns" / "09-testing-guide.md"
INPUT_DATA_READERS_GUIDE = REPO_ROOT / "docs" / "guides" / "feature-group-patterns" / "27-input-data-readers.md"
REFERENCE_CONTRACT_HEADING = "## Reference Contract and Divergence"
REFERENCE_CONTRACT_MODULE = "guide_09_reference_contract"
OPTIONS_GUIDE = REPO_ROOT / "docs" / "guides" / "feature-group-patterns" / "11-options.md"
CREDENTIAL_EXAMPLE = (
    REPO_ROOT / "mloda" / "community" / "feature_groups" / "example" / "credential_example_feature_group.py"
)
CONFORMANCE_HEADING = "## Operation Groups: Conformance to the Reference Contract"
EXTENDER_GUIDE = REPO_ROOT / "docs" / "guides" / "11-create-extender.md"
KIT_MAP_HEADING = "## Start from the Shipped Kit"
KIT_MAP_LINKS = (
    "27-input-data-readers.md",
    "../data-operation-patterns/10-adding-new-operation.md",
    "29-binary-backed-features.md",
    "../11-create-extender.md",
    "../compute-framework-patterns/09-testing-guide.md",
)
IMPORT_HEADING = "## Testing What an Import Loads"

_FENCE_RE = re.compile(r"```(json|python|py)\n(.*?)```", re.DOTALL)
_CONFIG_STRING_RE = re.compile(r'config\s*=\s*"""(.*?)"""', re.DOTALL)


def extract_config_blocks(markdown: str) -> list[list[dict[str, Any]]]:
    """FeatureConfig-shaped JSON lists from ``json``/``python``/``py`` fences in *markdown*.

    A ``json`` fence body is parsed directly; a ``python``/``py`` fence is scanned for
    ``config = \"\"\"...\"\"\"`` assignments (the guide's convention for embedding config JSON in
    executable prose). Anything that fails to parse as JSON is skipped. A bare dict is wrapped
    in a one-item list. Only lists containing at least one dict with a ``"name"`` key are kept,
    which filters out unrelated fences (e.g. plain Python snippets that aren't config blocks).
    """
    blocks: list[list[dict[str, Any]]] = []
    for fence_match in _FENCE_RE.finditer(markdown):
        lang, body = fence_match.group(1), fence_match.group(2)
        candidates = [body] if lang == "json" else [m.group(1) for m in _CONFIG_STRING_RE.finditer(body)]
        for candidate in candidates:
            try:
                parsed = json.loads(candidate)
            except json.JSONDecodeError:
                continue
            if isinstance(parsed, dict):
                parsed = [parsed]
            if isinstance(parsed, list) and any(isinstance(item, dict) and "name" in item for item in parsed):
                blocks.append(parsed)
    return blocks


@lru_cache(maxsize=1)
def build_feature_group_registry() -> dict[str, type[FeatureGroup]]:
    """Every concrete ``FeatureGroup`` subclass under ``data_operations``, keyed by class name.

    Every submodule is imported directly via ``pkgutil.walk_packages`` (skipping ``.tests``
    subpackages) before collecting subclasses, so the registry does not depend on which
    workspace members' entry points happen to be installed in the venv.
    """
    prefix = data_operations.__name__ + "."
    for module_info in pkgutil.walk_packages(data_operations.__path__, prefix=prefix):
        if ".tests" in module_info.name:
            continue
        importlib.import_module(module_info.name)
    return {cls.get_class_name(): cls for cls in get_all_subclasses(FeatureGroup)}


def find_unresolved_features(
    block: list[dict[str, Any]],
    registry: dict[str, type[FeatureGroup]],
    source: str,
) -> list[str]:
    """Diagnostic messages for every data-operation feature in *block* that can't be resolved.

    Loads *block* through the real ``load_features_from_config`` parser (which alone must not
    raise). For every non-string ``Feature`` whose name contains ``__``: if it claims a
    ``feature_group_scope``, that class must exist in *registry* and accept the name via
    ``match_feature_group_criteria``; otherwise some registered class must accept it. Each
    failure message names *source*, the feature name, and (if claimed) the feature_group, so a
    regression is diagnosable without re-deriving this check.
    """
    features = load_features_from_config(json.dumps(block))
    problems: list[str] = []
    for feature in features:
        if isinstance(feature, str):
            continue
        assert isinstance(feature, Feature)
        name = str(feature.name)
        if "__" not in name:
            continue
        scope = feature.feature_group_scope
        if scope:
            cls = registry.get(str(scope))
            if cls is None:
                problems.append(
                    f"{source}: feature {name!r} claims feature_group {scope!r}, which is not a "
                    "registered FeatureGroup subclass"
                )
            elif not cls.match_feature_group_criteria(feature.name, feature.options):
                problems.append(
                    f"{source}: feature {name!r} does not match feature_group {scope!r}'s "
                    "match_feature_group_criteria (PREFIX_PATTERN or required options mismatch)"
                )
        elif not any(cls.match_feature_group_criteria(feature.name, feature.options) for cls in registry.values()):
            problems.append(f"{source}: feature {name!r} is not matched by any registered FeatureGroup subclass")
    return problems


def test_feature_config_guide_blocks_are_resolvable() -> None:
    markdown = FEATURE_CONFIG_GUIDE.read_text(encoding="utf-8")
    blocks = extract_config_blocks(markdown)
    assert blocks, "no FeatureConfig blocks were extracted from the guide; the extraction regex may be stale"
    registry = build_feature_group_registry()
    problems = [
        problem
        for index, block in enumerate(blocks)
        for problem in find_unresolved_features(block, registry, f"{FEATURE_CONFIG_GUIDE.name}[block {index}]")
    ]
    assert problems == [], "\n".join(problems)


def test_feature_config_guide_scopes_aggregation_to_its_group_and_pins_an_implementation() -> None:
    """Per-framework aggregation classes are Implementations: scope to the group, pin with ``implementation``."""
    markdown = FEATURE_CONFIG_GUIDE.read_text(encoding="utf-8")
    assert "| `implementation` |" in markdown, "the field table must document `implementation`"
    items = [item for block in extract_config_blocks(markdown) for item in block if isinstance(item, dict)]
    scopes = {item["feature_group"] for item in items if "feature_group" in item}
    assert "AggregationFeatureGroup" in scopes
    assert "PandasAggregation" not in scopes, "PandasAggregation is an Implementation, not a feature_group scope"

    pinned = [item for item in items if item.get("implementation") == PANDAS_AGGREGATION_PIN]
    assert len(pinned) == 1, "the guide must show exactly one implementation pin example"
    assert pinned[0].get("feature_group") == "AggregationFeatureGroup"
    (feature,) = load_features_from_config(json.dumps([pinned[0]]))
    assert isinstance(feature, Feature)
    assert feature.implementation_pin == (PANDAS_AGGREGATION_PIN,)


def test_wrong_suffix_regression_is_rejected() -> None:
    """Historical bug: ``_aggr`` never matched ``AggregationFeatureGroup.PREFIX_PATTERN`` (``_agg``)."""
    block = [
        {
            "name": "sales__sum_aggr",
            "feature_group": "AggregationFeatureGroup",
            "context_options": {"partition_by": ["region"]},
        }
    ]
    registry = build_feature_group_registry()
    problems = find_unresolved_features(block, registry, "synthetic[wrong_suffix]")
    assert problems != [], "wrong-suffix regression was not caught; the validation logic is vacuous"
    assert "sales__sum_aggr" in problems[0]
    assert "AggregationFeatureGroup" in problems[0]


def test_missing_partition_by_regression_is_rejected() -> None:
    """Historical bug: no ``partition_by`` means AggregationFeatureGroup's required option is absent."""
    block = [{"name": "sales__sum_agg", "feature_group": "AggregationFeatureGroup"}]
    registry = build_feature_group_registry()
    problems = find_unresolved_features(block, registry, "synthetic[missing_partition_by]")
    assert problems != [], "missing-partition_by regression was not caught; the validation logic is vacuous"
    assert "sales__sum_agg" in problems[0]
    assert "AggregationFeatureGroup" in problems[0]


def _python_fences(
    heading: str, guide: Path = BACKEND_FAMILIES_GUIDE, tags: tuple[str, ...] = ("python",)
) -> list[str]:
    section = _section(guide.read_text(encoding="utf-8"), heading, ("\n## ",))
    return [m.group(2) for m in _FENCE_RE.finditer(section) if m.group(1) in tags]


@lru_cache(maxsize=None)
def _load_namespace(heading: str, module: str, guide: Path = BACKEND_FAMILIES_GUIDE) -> dict[str, Any]:
    """Run the first python block of the guide section under *heading* once and return its namespace."""
    fences = _python_fences(heading, guide)
    assert fences, f"no python block found in the {heading!r} section of {guide.name}"
    code = compile(fences[0], f"<{guide.name} {module}>", "exec", dont_inherit=True)
    namespace: dict[str, Any] = {"__name__": module}
    exec(code, namespace)  # nosec
    return namespace


@pytest.mark.parametrize(
    "url",
    [
        "https://api.example.org:8443/airdata/v4",
        "https://api.reader:userinfo-secret@api.example.org:8443/airdata/v4",
        "https://api.example.org:8443/airdata/v4?token=query-secret",
        "https://api.example.org:8443/airdata/v4#fragment-secret",
        "https://api.example.org:8443/airdata/v4;token=path-secret",
        "https://api.reader:userinfo-secret@api.example.org:8443/airdata/v4;token=path-secret"
        "?token=query-secret#fragment-secret",
    ],
    ids=["ordinary", "userinfo", "query", "fragment", "path-parameter", "combined"],
)
def test_http_source_guide_keeps_credentials_in_access_only(url: str) -> None:
    namespace = _load_namespace("## Non-File / HTTP Sources", "guide_27_http", INPUT_DATA_READERS_GUIDE)
    reader = namespace["UbaAirFG"]
    (match,) = reader.find_sources(reader.CLAIM_ROUTES[0], "pm10_value", Options(group={"UbaAirFG": url}), None)
    assert match.access == url
    assert match.source.startswith("https://api.example.org:8443/airdata/v4")
    if url == "https://api.example.org:8443/airdata/v4":
        assert match.source == url
    for secret in ("api.reader", "userinfo-secret", "query-secret", "fragment-secret", "path-secret"):
        assert secret not in match.source
    assert "?" not in match.source
    assert "#" not in match.source


def load_way_2_usage_feature() -> Feature:
    """Evaluate the second python block of the Way 2 section (the usage expression) against its namespace."""
    fences = _python_fences(WAY_2_HEADING)
    assert len(fences) >= 2, "the Way 2 section no longer has a second python block with the usage expression"
    code = compile(fences[1], f"<{BACKEND_FAMILIES_GUIDE.name} Way 2 usage>", "eval", dont_inherit=True)
    feature = eval(code, {**_load_namespace(WAY_2_HEADING, WAY_2_MODULE), "Feature": Feature})  # nosec
    assert isinstance(feature, Feature), f"the Way 2 usage block no longer evaluates to a Feature: {feature!r}"
    return feature


def load_way_3_usage_call() -> tuple[Feature, DataAccessCollection, set[type[ComputeFramework]]]:
    """Run the second python block of the Way 3 section against a mock ``mloda`` and return what it passed."""
    fences = _python_fences(WAY_3_HEADING)
    assert len(fences) >= 2, "the Way 3 section no longer has a second python block with the run_all call"
    code = compile(fences[1], f"<{BACKEND_FAMILIES_GUIDE.name} Way 3 usage>", "exec", dont_inherit=True)
    mloda = Mock(spec_set=["run_all"])
    mloda.run_all = create_autospec(real_mloda.run_all)
    exec(code, {**_load_namespace(WAY_3_HEADING, WAY_3_MODULE), "Feature": Feature, "mloda": mloda})  # nosec
    assert mloda.run_all.call_count == 1, "the Way 3 usage block no longer calls mloda.run_all exactly once"
    args, kwargs = mloda.run_all.call_args
    assert len(args) == 1 and len(args[0]) == 1, "the Way 3 run_all call no longer passes a single feature"
    collection = kwargs.get("data_access_collection")
    assert isinstance(collection, DataAccessCollection), (
        "the Way 3 run_all call no longer passes data_access_collection"
    )
    frameworks = kwargs.get("compute_frameworks")
    assert frameworks, "the Way 3 run_all call no longer passes compute_frameworks"
    return args[0][0], collection, set(frameworks)


def _guide_feature_groups(namespace: dict[str, Any], module: str) -> set[type[FeatureGroup]]:
    found = {
        v for v in namespace.values() if isinstance(v, type) and issubclass(v, FeatureGroup) and v.__module__ == module
    }
    assert found, f"the guide block for {module} no longer defines any FeatureGroup"
    return found


def _resolve_way_2(feature: str | Feature) -> tuple[dict[str, Any], Any]:
    namespace = _load_namespace(WAY_2_HEADING, WAY_2_MODULE)
    for name in ("Bm25Retriever", "FaissRetriever"):
        assert name in namespace, f"the Way 2 block no longer defines {name}"
    result = resolve_feature(
        feature,
        plugin_collector=PluginCollector.enabled_feature_groups(_guide_feature_groups(namespace, WAY_2_MODULE)),
        compute_frameworks={PythonDictFramework},
    )
    return namespace, result


def _resolve_way_3(
    feature: Feature, data_access_collection: DataAccessCollection, compute_frameworks: set[type[ComputeFramework]]
) -> tuple[dict[str, Any], Any]:
    namespace = _load_namespace(WAY_3_HEADING, WAY_3_MODULE)
    assert "RdfLibSparqlFeatureGroup" in namespace, "the Way 3 block no longer defines RdfLibSparqlFeatureGroup"
    result = resolve_feature(
        feature,
        plugin_collector=PluginCollector.enabled_feature_groups(_guide_feature_groups(namespace, WAY_3_MODULE)),
        compute_frameworks=compute_frameworks,
        data_access_collection=data_access_collection,
    )
    return namespace, result


@pytest.mark.parametrize(
    "group, expected",
    [
        ({"retrieve_backend": "faiss"}, "FaissRetriever"),
        ({"retrieve_backend": "bm25"}, "Bm25Retriever"),
    ],
)
def test_way_2_discriminator_resolves_to_exactly_one_sibling(group: dict[str, str], expected: str) -> None:
    namespace, result = _resolve_way_2(Feature("retrieved_passages", options=Options(group=group)))
    assert result.feature_group is namespace[expected], result.error
    assert result.candidates == [namespace[expected]]


def test_way_2_guide_usage_line_resolves_to_exactly_one_sibling() -> None:
    namespace, result = _resolve_way_2(load_way_2_usage_feature())
    assert result.feature_group is namespace["FaissRetriever"], result.error
    assert result.candidates == [namespace["FaissRetriever"]]


@pytest.mark.parametrize(
    "group, code, value",
    [
        ({}, "[code: required_option_absent]", None),
        ({"retrieve_backend": "fiass"}, "[code: option_value_rejected]", "'fiass'"),
    ],
)
def test_way_2_absent_or_unknown_discriminator_resolves_to_nothing(
    group: dict[str, str], code: str, value: str | None
) -> None:
    _, result = _resolve_way_2(Feature("retrieved_passages", options=Options(group=group)))
    assert result.feature_group is None
    assert result.candidates == []
    error = str(result.error)
    assert "No feature groups found" in error
    if value is not None:
        assert value in error
    lines = error.splitlines()
    for sibling in ("Bm25Retriever", "FaissRetriever"):
        assert any(sibling in line and "retrieve_backend" in line and code in line for line in lines), error
    assert "BaseRetriever" not in error


def test_way_3_guide_usage_resolves_to_the_reader_sibling() -> None:
    feature, collection, frameworks = load_way_3_usage_call()
    namespace, result = _resolve_way_3(feature, collection, frameworks)
    assert result.feature_group is namespace["RdfLibSparqlFeatureGroup"], result.error
    assert result.candidates == [namespace["RdfLibSparqlFeatureGroup"]]


def test_way_3_collection_without_the_slot_resolves_to_nothing() -> None:
    feature, _, frameworks = load_way_3_usage_call()
    collection = DataAccessCollection(credentials=[{"no_such_connector": {"locator": "graph.ttl"}}])
    _, result = _resolve_way_3(feature, collection, frameworks)
    assert result.feature_group is None, result.feature_group
    assert result.candidates == []
    assert "No feature groups found" in str(result.error)


def _exec_section_tests(fence: str, label: str, base_namespace: dict[str, Any], what: str) -> list[Callable[..., Any]]:
    """Exec *fence* in a copy of *base_namespace* and return the ``test_`` callables it newly defines."""
    namespace = dict(base_namespace)
    before = set(namespace)
    exec(compile(fence, f"<{label}>", "exec", dont_inherit=True), namespace)  # nosec
    tests = [v for k, v in namespace.items() if k not in before and k.startswith("test_") and callable(v)]
    assert tests, f"the {what} python block no longer defines a test_ function"
    return tests


def test_test_section_sibling_test_passes_against_the_way_2_example() -> None:
    fences = _python_fences(TEST_HEADING)
    assert fences, "the Test section of the guide no longer has a python block with a sibling test"
    with patch("mloda.steward.resolve_feature", wraps=resolve_feature) as spy:
        tests = _exec_section_tests(
            fences[0],
            f"{BACKEND_FAMILIES_GUIDE.name} Test",
            _load_namespace(WAY_2_HEADING, WAY_2_MODULE),
            "Test section",
        )
        for sibling_test in tests:
            sibling_test()
        assert spy.called, "the Test section sibling test no longer calls resolve_feature"
        for call in spy.call_args_list:
            assert "plugin_collector" in call.kwargs, "the Test section no longer passes plugin_collector"
            assert "compute_frameworks" in call.kwargs, "the Test section no longer passes compute_frameworks"
        spy.return_value = SimpleNamespace(feature_group=None, candidates=[], error=None)
        spy.side_effect = None
        for sibling_test in tests:
            with pytest.raises(AssertionError):
                sibling_test()


@lru_cache(maxsize=1)
def _price_source() -> type[FeatureGroup]:
    """Pandas-only source of a ``price`` column with a NaN, built on first use so nothing registers at import."""

    class PriceSource(DataCreatorFeatureGroup):
        @classmethod
        def feature_names_supported(cls) -> set[str]:
            return {"price"}

        @classmethod
        def calculate_feature(cls, data: Any, features: FeatureSet) -> Any:
            return {"price": [1.0, float("nan"), 3.0]}

        @classmethod
        def compute_framework_rule(cls) -> set[type[ComputeFramework]]:
            return {PandasDataFrame}

    return PriceSource


def _column_total_request(feature: str | Feature) -> tuple[dict[str, Any], dict[str, Any]]:
    """The guide 09 namespace and the shared ``explain``/``run_all`` keyword arguments for *feature*."""
    namespace = _load_namespace(REFERENCE_CONTRACT_HEADING, REFERENCE_CONTRACT_MODULE, FRAMEWORK_SPECIFIC_GUIDE)
    assert "ColumnTotal" in namespace, "the Reference Contract block no longer defines ColumnTotal"
    kwargs: dict[str, Any] = {
        "compute_frameworks": [PandasDataFrame, PyArrowTable],
        "plugin_collector": PluginCollector.enabled_feature_groups({_price_source(), namespace["ColumnTotal"]}),
    }
    return namespace, kwargs


def _column_total_step(feature: str | Feature) -> tuple[dict[str, Any], Any]:
    namespace, kwargs = _column_total_request(feature)
    steps = real_mloda.explain([feature], **kwargs)
    matching = [s for s in steps if s.feature_group is namespace["ColumnTotal"] and s.implementation is not None]
    assert len(matching) == 1, f"expected exactly one ColumnTotal compute step with an implementation: {steps!r}"
    return namespace, matching[0]


def _operation_groups_usage_feature() -> Feature:
    fences = _python_fences(REFERENCE_CONTRACT_HEADING, FRAMEWORK_SPECIFIC_GUIDE)
    assert len(fences) >= 2, (
        "the Reference Contract section no longer has a second python block with the pin expression"
    )
    code = compile(fences[1], f"<{FRAMEWORK_SPECIFIC_GUIDE.name} pin>", "eval", dont_inherit=True)
    feature = eval(code, {"Feature": Feature})  # nosec
    assert isinstance(feature, Feature), f"the pin block no longer evaluates to a Feature: {feature!r}"
    return feature


def test_operation_group_unpinned_prefers_the_matching_version() -> None:
    namespace, step = _column_total_step("price__sum_total")
    assert step.implementation is namespace["PyArrowColumnTotal"], step.implementation
    assert "prefers a matching version" in str(step.compute_framework_reason), step.compute_framework_reason


def test_operation_group_guide_pin_selects_the_divergent_version() -> None:
    namespace, step = _column_total_step(_operation_groups_usage_feature())
    reason = str(step.compute_framework_reason)
    assert step.implementation is namespace["PandasColumnTotal"], step.implementation
    assert "pinned" in reason, reason
    assert "runs a version that differs: skips NaN in sum" in reason, reason


def _column_total_values(feature: str | Feature, column: str) -> list[Any]:
    """Run *feature* for real and return *column* of the (pandas or pyarrow) result as a python list."""
    _, kwargs = _column_total_request(feature)
    results = real_mloda.run_all([feature], **kwargs)
    assert len(results) == 1, f"expected one result frame, got {len(results)}"
    return list(results[0][column].to_pylist() if hasattr(results[0][column], "to_pylist") else results[0][column])


def _is_missing(value: Any) -> bool:
    return value is None or value != value  # noqa: PLR0124


def test_operation_group_unpinned_sum_propagates_the_missing_value() -> None:
    values = _column_total_values("price__sum_total", "price__sum_total")
    assert len(values) == 3 and all(_is_missing(v) for v in values), values


def test_operation_group_guide_pin_sums_skipping_the_missing_value() -> None:
    feature = _operation_groups_usage_feature()
    assert _column_total_values(feature, "price__sum_total") == [4.0, 4.0, 4.0]


def test_operation_group_unpinned_max_skips_the_missing_value() -> None:
    assert _column_total_values("price__max_total", "price__max_total") == [3.0, 3.0, 3.0]


def test_operation_group_unknown_pin_raises() -> None:
    with pytest.raises(ImplementationPinError):
        _column_total_step(Feature("price__sum_total", implementation="Nope"))


def test_conformance_section_test_passes_against_the_operation_group_example(tmp_path: Path) -> None:
    # The block is a py fence: it needs guide 09's classes, so the two fences run together in one doc.
    fences = _python_fences(CONFORMANCE_HEADING, TESTING_GUIDE, tags=("python", "py"))
    assert fences, "the Conformance section of the testing guide no longer has a python block"
    contract = _python_fences(REFERENCE_CONTRACT_HEADING, FRAMEWORK_SPECIFIC_GUIDE)[0]
    doc = tmp_path / "conformance.md"
    doc.write_text(f"```python\n{contract}```\n\n```python\n{fences[0]}```\n", encoding="utf-8")
    started = run_md_files_isolated([doc], cwd=tmp_path)
    name = "test_result_differs_from_the_reference_exactly_when_declared"
    assert started == [
        *(f"{name}[{op}-{impl}]" for op in ("sum", "max") for impl in ("PandasColumnTotal", "PyArrowColumnTotal")),
        "test_column_total_shape",
    ], "the Conformance section must run the kit's operation group shape check after the reference cases"


@pytest.mark.parametrize(
    ("guide", "module", "names"),
    [
        (TESTING_GUIDE, "mloda.testing.base", ("FeatureGroupTestBase",)),
        (TESTING_GUIDE, "mloda.testing.feature_group_shape", ("assert_feature_group_shape",)),
        (TESTING_GUIDE, "mloda.testing.operation_group_shape", ("assert_operation_group_shape",)),
        (TESTING_GUIDE, "mloda.testing.subclass_scope", ("assert_subclass_scope",)),
        (TESTING_GUIDE, "mloda.testing.value_fit", ("check_values_fit",)),
        (TESTING_GUIDE, "mloda.testing.time_rule", ("assert_time_rule",)),
        (TESTING_GUIDE, "mloda.testing.compute_framework.time_window_suite", ("TimeWindowRuleSuite",)),
        (BACKEND_FAMILIES_GUIDE, "mloda.testing.subclass_scope", ("assert_sibling_scope",)),
        (CFW_TESTING_GUIDE, "mloda.testing.compute_framework.frame_suite", ("SeedSuite",)),
        (CFW_TESTING_GUIDE, "mloda.testing.compute_framework_shape", ("serves_seed",)),
        (
            TESTING_GUIDE,
            "mloda.testing.import_isolation",
            (
                "block_root",
                "evict_root",
                "evict_package",
                "evict_entry_points",
                "fresh_import_report",
                "ImportReport",
                "assert_imports_with_base_deps",
                "base_import_names",
            ),
        ),
        (
            INPUT_DATA_READERS_GUIDE,
            "mloda.testing.source.column_discovery_suite",
            ("ColumnDiscoveryContractTestMixin",),
        ),
        (
            INPUT_DATA_READERS_GUIDE,
            "mloda.testing.source.loads_into_framework_suite",
            (
                "FileLoadsIntoFrameworkTestMixin",
                "FileLoaderNameTestMixin",
                "DatabaseLoadsIntoFrameworkTestMixin",
                "DocumentLoadsIntoFrameworkTestMixin",
            ),
        ),
        (EXTENDER_GUIDE, "mloda.testing.optional_dependency", ("OptionalDependencyPackageTestMixin",)),
    ],
    ids=[
        "testing-base",
        "testing-feature-group-shape",
        "testing-operation-group-shape",
        "testing-subclass-scope",
        "testing-value-fit",
        "testing-time-rule",
        "testing-time-window-suite",
        "backend-families-sibling-scope",
        "cfw-testing-seed-suite",
        "cfw-testing-serves-seed",
        "testing-import-isolation",
        "readers-column-discovery",
        "readers-loads-into-framework",
        "extender-optional-dependency",
    ],
)
def test_guide_names_the_shipped_kit_piece(guide: Path, module: str, names: tuple[str, ...]) -> None:
    text = guide.read_text(encoding="utf-8")
    assert module in text, f"{guide.name} no longer names the module {module}"
    for name in names:
        assert name in text, f"{guide.name} no longer names {name}"
        assert hasattr(importlib.import_module(module), name), f"{module} has no {name}"


def test_testing_guide_opens_with_the_kit_map() -> None:
    text = TESTING_GUIDE.read_text(encoding="utf-8")
    assert KIT_MAP_HEADING in text, f"the testing guide no longer has the {KIT_MAP_HEADING!r} section"
    assert "\n## Testing Levels" in text, "the testing guide no longer has the Testing Levels section"
    assert text.index(KIT_MAP_HEADING) < text.index("\n## Testing Levels"), (
        "the kit map must come before the Testing Levels section"
    )
    section = _section(text, KIT_MAP_HEADING, ("\n## ",))
    for target in KIT_MAP_LINKS:
        assert target in section, f"the kit map no longer links {target}"


kit_map = load_script("kit_modules", REPO_ROOT / "scripts" / "kit_modules.py")
KIT_ROOT = "mloda.testing"
DATA_OPERATIONS_ROOT = "mloda.testing.feature_groups.data_operations."
NON_FAMILY_PARENTS = {"mixins", "row_preserving", "row_changing"}
FAMILY_SHARED_STEMS = {"reference", "pinning_rows"}
UNNAMED_KIT_MODULES: dict[str, str] = {
    "mloda.testing.binary_model.arrow": "Arrow IPC helpers for the binary-model conformance kit and the binary-model mixin's own tests",
    "mloda.testing.binary_model.arrow_arrays": "builds output arrays for the shipped fake binaries",
    "mloda.testing.extenders.uri_source": "fixture source group the extender contract and runners load; the audit extender tests import it directly",
    "mloda.testing.source.reclaim": "suite machinery that reclaims the test-local subclasses a suite builds",
}


def _public_kit_modules() -> list[str]:
    names = [name for modules in kit_map.kit_modules().values() for name in modules]
    # package __init__ modules are skipped; the guides name packages through their modules
    return sorted(n for n in names if not (REPO_ROOT.joinpath(*n.split(".")).is_dir()))


def _unnamed_kit_modules(modules: Iterable[str], guide_text: str) -> set[str]:
    paragraphs = re.split(r"\n\s*\n", guide_text)
    unnamed: set[str] = set()
    for module in modules:
        parts = module.split(".")
        if any(part.startswith("_") for part in parts):
            continue
        path = "/".join(parts) + ".py"
        if re.search(rf"{re.escape(module)}(?!\w)", guide_text) or re.search(rf"{re.escape(path)}(?!\w)", guide_text):
            continue
        stem = parts[-1]
        parent = parts[:-1]
        if module.startswith(DATA_OPERATIONS_ROOT):
            family = module[len(DATA_OPERATIONS_ROOT) :].split(".")[:-1]
            if family and not (len(family) == 1 and family[0] in NON_FAMILY_PARENTS):
                if (stem == family[-1] or stem in FAMILY_SHARED_STEMS) and re.search(
                    rf"(?<!\w){re.escape(family[-1])}/", guide_text
                ):
                    continue
        if parent == KIT_ROOT.split("."):
            unnamed.add(module)
            continue
        token = re.compile(rf"`{re.escape(stem)}(?:\.py)?`")
        named_parent = re.compile(rf"(?:{re.escape('.'.join(parent))}|{re.escape('/'.join(parent))})(?!\w)")
        if any(token.search(par) and named_parent.search(par) for par in paragraphs):
            continue
        unnamed.add(module)
    return unnamed


def test_every_public_kit_module_is_named_in_a_guide() -> None:
    text = "\n\n".join(g.read_text(encoding="utf-8") for g in sorted((REPO_ROOT / "docs" / "guides").rglob("*.md")))
    public = _public_kit_modules()
    unnamed = _unnamed_kit_modules(public, text)
    allowed = set(UNNAMED_KIT_MODULES)
    stale = sorted(allowed - unnamed)
    assert unnamed == allowed, (
        f"no guide names these mloda.testing modules (name them in a guide or allowlist them with a reason): "
        f"{sorted(unnamed - allowed)}; allowlist entries that are now named or no longer exist: {stale}"
    )
    empty = [m for m, reason in UNNAMED_KIT_MODULES.items() if not reason.strip()]
    assert not empty, f"allowlist entries need a reason: {empty}"


_FAMILY = "mloda.testing.feature_groups.data_operations.row_preserving.widget"


@pytest.mark.parametrize(
    ("module", "text", "expected_named"),
    [
        pytest.param("mloda.testing.a.b", "see mloda.testing.a.b here", True, id="dotted-path"),
        pytest.param("mloda.testing.a.b", "see mloda/testing/a/b.py here", True, id="file-path"),
        pytest.param("mloda.testing.a.b", "the b helper lives in mloda.testing.a", False, id="bare-word"),
        pytest.param("mloda.testing.a.b", "`mloda.testing.a` ships `b`", True, id="code-token-with-ancestor"),
        pytest.param(
            "mloda.testing.a.b", "`mloda.testing.a` ships stuff\n\nuse `b` alone", False, id="ancestor-other-paragraph"
        ),
        pytest.param("mloda.testing.result", "use `result` here", False, id="top-level-code-token-only"),
        pytest.param(f"{_FAMILY}.widget", "see `row_preserving/widget/`", True, id="family-stem"),
        pytest.param(f"{_FAMILY}.reference", "see `row_preserving/widget/`", True, id="family-reference"),
        pytest.param(f"{_FAMILY}.pinning_rows", "see `row_preserving/widget/`", True, id="family-pinning-rows"),
        pytest.param(f"{_FAMILY}.other", "nothing", False, id="family-other-stem"),
        pytest.param(
            "mloda.testing.feature_groups.data_operations.row_preserving.reference",
            "nothing",
            False,
            id="row-preserving-not-family",
        ),
        pytest.param(
            "mloda.testing.feature_groups.data_operations.helpers", "nothing", False, id="data-operations-top-level"
        ),
        pytest.param(
            "mloda.testing.a.b", "`mloda/testing/a` ships `b.py`", True, id="code-token-py-with-path-ancestor"
        ),
        pytest.param(
            "mloda.testing.feature_groups.data_operations.mixins.reference", "nothing", False, id="mixins-reference"
        ),
        pytest.param("mloda.testing._private.thing", "nothing", True, id="private-skipped"),
        pytest.param("mloda.testing.a.b", "see mloda.testing.a.b_c here", False, id="prefix-of-longer-module"),
        pytest.param("mloda.testing.a.b.c", "`mloda.testing.a` ships `c`", False, id="grandparent-only-ancestor"),
        pytest.param("mloda.testing.a.b.c", "`mloda/testing/a/b` ships `c`", True, id="parent-as-path"),
        pytest.param("mloda.testing.a.b", "`mloda.testing.a` ships x.b` here", False, id="dot-prefixed-token"),
        pytest.param("mloda.testing.a.b", "`mloda.testing.a` calls `b()`", False, id="token-is-a-call"),
        pytest.param(f"{_FAMILY}.widget", "nothing", False, id="family-unnamed"),
    ],
)
def test_unnamed_kit_modules_rule(module: str, text: str, expected_named: bool) -> None:
    assert (module not in _unnamed_kit_modules([module], text)) is expected_named


def test_import_section_check_fails_when_the_helper_imports_mloda(tmp_path: Path) -> None:
    fences = _python_fences(IMPORT_HEADING, TESTING_GUIDE)
    assert fences, "the Testing What an Import Loads section of the testing guide no longer has a python block"
    fence = fences[0]
    live = tmp_path / "live.md"
    live.write_text(f"```python\n{fence}```\n", encoding="utf-8")
    started = run_md_files_isolated([live], cwd=tmp_path)
    assert "test_helper_import_loads_no_mloda" in started, started
    mutated = fence.replace("def parse(", "import mloda.user\\ndef parse(")
    assert mutated != fence, "the import check block no longer writes a stand-in helper containing def parse("
    broken = tmp_path / "broken.md"
    broken.write_text(f"```python\n{mutated}```\n", encoding="utf-8")
    with pytest.raises(AssertionError) as excinfo:
        run_md_files_isolated([broken], cwd=tmp_path)
    first = str(excinfo.value).splitlines()[0]
    assert "test_helper_import_loads_no_mloda failed" in first, first
    assert "ModuleNotFoundError" in str(excinfo.value), "the mutated run must fail because mloda is blocked"


def test_secrets_section_shows_the_credential_example_module_source() -> None:
    """Guide 11's Secrets block is the credential example module minus its docstring."""
    module = ast.parse(CREDENTIAL_EXAMPLE.read_text(encoding="utf-8"))
    docstring = module.body[0]
    assert isinstance(docstring, ast.Expr) and isinstance(getattr(docstring, "value", None), ast.Constant)
    lines = CREDENTIAL_EXAMPLE.read_text(encoding="utf-8").splitlines()
    source = "\n".join(lines[docstring.end_lineno :]).strip()
    section = _section(OPTIONS_GUIDE.read_text(encoding="utf-8"), "## Secrets", ("\n## ",))
    blocks = [m.group(2).strip() for m in _FENCE_RE.finditer(section) if m.group(1) == "python"]
    assert source in blocks, "the Secrets section needs a python block equal to the example module source"


_DOC_GLOBS = ("*.md", "docs/**/*.md", "mloda/**/*.md")


def _has_python_fence(text: str) -> bool:
    return any(m.group(1) == "python" for m in _FENCE_RE.finditer(text))


def _discover_docs() -> list[str]:
    found = {path for pattern in _DOC_GLOBS for path in REPO_ROOT.glob(pattern) if path.is_file()}
    return sorted(
        path.relative_to(REPO_ROOT).as_posix() for path in found if _has_python_fence(path.read_text(encoding="utf-8"))
    )


DISCOVERED_DOCS = _discover_docs()

# Each doc runs in its own process and must also pass on every supported Python.
SKIPPED_DOCS: dict[str, str] = {
    "docs/guides/feature-group-patterns/29-binary-backed-features.md": (
        "needs a master.key; run by tests/test_end2end/test_binary_backed_features_guide.py"
    ),
    "docs/guides/12-export-telemetry.md": "needs the OpenTelemetry OTLP exporter, which is not a dependency",
    "mloda/enterprise/README.md": (
        "needs the PII key environment variable; run up to the license check by "
        "test_enterprise_readme_quick_start_runs_up_to_the_license_or_wheel_check in "
        "tests/test_end2end/test_binary_backed_features_guide.py"
    ),
}

_MARKER_PREFIX = "@@mloda-doc-runner-7f3a@@ "
_FORK_SUPPORTED = sys.platform == "linux"
_FORK_GRACE = 30  # seconds past the doc timeout before the parent kills an unresponsive server
_FORK_STARTUP = 300  # seconds to wait for the server to load and report READY


def _marker_line(kind: str, text: str) -> str:
    return f"{_MARKER_PREFIX}{kind} {text}"


_DOC_CHECK_BODY = """\
import os
import shutil
import sys
import tempfile
import types
from pathlib import Path
import mktestdocs
import pytest

_MARKER_PREFIX = __MARKER_PREFIX__


def _marker_line(kind, text):
    return f"{_MARKER_PREFIX}{kind} {text}"


class _DocPlugin:
    def __init__(self, module):
        self.module = module
        self.failed = False

    def _mark(self, kind, text):
        # leading newline: the terminal reporter may have left a partial line
        print("\\n" + _marker_line(kind, text), flush=True)

    @pytest.hookimpl(tryfirst=True)
    def pytest_pycollect_makemodule(self, module_path, parent):
        module = self.module

        class DocModule(pytest.Module):
            def _getobj(self):
                return module

        return DocModule.from_parent(parent, path=module_path)

    @pytest.hookimpl(tryfirst=True)
    def pytest_pycollect_makeitem(self, collector, name, obj):
        # module-level imported tests stay uncollected; inherited methods of doc classes are kept
        if isinstance(collector, pytest.Module) and getattr(obj, "__module__", None) != "__main__":
            return []
        return None

    def pytest_runtest_logstart(self, nodeid, location):
        self._mark("CALLING", nodeid.partition("::")[2])

    def pytest_runtest_logreport(self, report):
        if report.failed:
            self.failed = True
            self._mark("FAILED", report.nodeid.partition("::")[2])

    def pytest_collectreport(self, report):
        if report.failed:
            self.failed = True
            part = report.nodeid.partition("::")[2]
            self._mark("FAILED", part or str(report.longrepr).strip().splitlines()[-1])


def _run_python(source):
    work = tempfile.mkdtemp(dir=os.getcwd())
    path = os.path.join(work, "doc.py")
    ini = os.path.join(work, "pytest.ini")
    Path(path).write_text(source, encoding="utf-8")
    Path(ini).write_text("", encoding="utf-8")
    module = types.ModuleType("__main__")
    module.__file__ = path
    # inspect.getsource on classes with __init__ looks the module up via sys.modules["__main__"]
    sys.modules["__main__"] = module
    exec(compile(source, path, "exec", dont_inherit=True), module.__dict__)
    os.environ["PYTEST_DISABLE_PLUGIN_AUTOLOAD"] = "1"
    os.environ.pop("PYTEST_ADDOPTS", None)
    os.environ.pop("PYTEST_PLUGINS", None)
    plugin = _DocPlugin(module)
    args = [path, "-q", "-s", "-x", "-p", "no:cacheprovider", "--rootdir", work, "-c", ini]
    args += ["-W", "error::pytest.PytestCollectionWarning"]
    try:
        code = int(pytest.main([*args, f"--basetemp={work}/basetemp"], plugins=[plugin]))
    finally:
        shutil.rmtree(work, ignore_errors=True)
    if code not in (0, 5):
        if not plugin.failed:
            plugin._mark("FAILED", f"pytest exited with code {code}")
        sys.exit(1)


mktestdocs.register_executor("python", _run_python)
if sys.argv[1] == "1":
    from mloda.user import PluginLoader

    PluginLoader.all()


def _check(paths):
    for path in paths:
        print(_marker_line("CHECKING", path), flush=True)
        mktestdocs.check_md_file(fpath=Path(path), memory=True)
    print(_marker_line("DONE", ""), flush=True)
""".replace("__MARKER_PREFIX__", repr(_MARKER_PREFIX))

_DOC_CHECK_DRIVER = _DOC_CHECK_BODY + "\n_check(sys.argv[2:])\n"

# Warm parent: loads plugins once, then forks one child per request; the child always leaves via os._exit.
_DOC_FORK_SERVER = (
    "import os\nproto = os.dup(1)\nos.dup2(2, 1)\n"
    + _DOC_CHECK_BODY
    + """
import json
import signal
import traceback
import warnings

sys.stdout.flush()
os.write(proto, b"READY\\n")


def _child(request):
    code = 0
    try:
        os.close(proto)
        os.chdir(request["cwd"])
        os.dup2(os.open(os.devnull, os.O_RDONLY), 0)
        os.dup2(os.open(request["stdout"], os.O_WRONLY | os.O_CREAT | os.O_TRUNC), 1)
        os.dup2(os.open(request["stderr"], os.O_WRONLY | os.O_CREAT | os.O_TRUNC), 2)
        sys.argv = ["-c", sys.argv[1], *request["paths"]]
        signal.alarm(request["timeout"])
        _check(request["paths"])
    except SystemExit as exc:
        if exc.code is None:
            code = 0
        elif isinstance(exc.code, int):
            code = exc.code
        else:
            print(exc.code, file=sys.stderr)
            code = 1
    except BaseException:
        traceback.print_exc()
        code = 1
    sys.stdout.flush()
    sys.stderr.flush()
    # os._exit: interpreter shutdown can hang on native threads that do not survive fork
    os._exit(code)


for line in sys.stdin:
    request = json.loads(line)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", DeprecationWarning)
        pid = os.fork()
    if pid == 0:
        _child(request)
    _, status = os.waitpid(pid, 0)
    os.write(proto, f"{os.waitstatus_to_exitcode(status)}\\n".encode())
"""
)


def _display_path(path: str) -> str:
    if Path(path).is_relative_to(REPO_ROOT):
        return Path(path).relative_to(REPO_ROOT).as_posix()
    return path


def _parse_stdout(stdout: str | bytes | None) -> tuple[str, str, str, bool, list[str]]:
    """Return the last marker, the last checked file, whether the run finished and the started test ids."""
    if isinstance(stdout, bytes):
        stdout = stdout.decode(errors="replace")
    kind, text, checked, done, started = "CHECKING", "", "<before the first file>", False, []
    for line in (stdout or "").splitlines():
        if not line.startswith(_MARKER_PREFIX):
            continue
        kind, _, text = line.removeprefix(_MARKER_PREFIX).partition(" ")
        if kind == "CHECKING":
            checked = _display_path(text)
        elif kind == "CALLING":
            started.append(text)
        elif kind == "DONE":
            done = True
    return kind, text, checked, done, started


def _read_text(path: Path) -> str:
    return path.read_bytes().decode(errors="replace") if path.exists() else ""


class _ForkServer:
    def __init__(self, load_plugins: bool) -> None:
        self.load_plugins = load_plugins
        self.stderr = tempfile.TemporaryFile()
        self.cwd = tempfile.TemporaryDirectory()
        self.cmd = [sys.executable, "-c", _DOC_FORK_SERVER, "1" if load_plugins else "0"]
        self.proc: subprocess.Popen[str] = subprocess.Popen(  # nosec
            self.cmd,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=self.stderr,
            text=True,
            cwd=self.cwd.name,
            start_new_session=True,
            encoding="utf-8",
        )
        assert self.proc.stdout is not None
        if not select.select([self.proc.stdout], [], [], _FORK_STARTUP)[0] or self.proc.stdout.readline() != "READY\n":
            raise self._died("fork server failed to start")

    def _kill(self) -> None:
        if sys.platform == "win32":
            raise RuntimeError("the fork doc runner is linux only")
        if _FORK_SERVERS.get(self.load_plugins) is self:
            del _FORK_SERVERS[self.load_plugins]
        with contextlib.suppress(ProcessLookupError):
            os.killpg(self.proc.pid, signal.SIGKILL)
        self.proc.wait()
        for pipe in (self.proc.stdin, self.proc.stdout):
            with contextlib.suppress(OSError):
                assert pipe is not None
                pipe.close()
        self.cwd.cleanup()

    def _died(self, message: str) -> RuntimeError:
        self._kill()
        self.stderr.seek(0)
        return RuntimeError(f"{message}\nserver stderr:\n{self.stderr.read().decode(errors='replace')}")

    def run(self, paths: Sequence[Path], cwd: Path, timeout: int) -> subprocess.CompletedProcess[str]:
        if sys.platform == "win32":
            raise RuntimeError("the fork doc runner is linux only")
        assert self.proc.stdin is not None and self.proc.stdout is not None
        with tempfile.TemporaryDirectory() as out_dir:
            out, err = Path(out_dir) / "stdout", Path(out_dir) / "stderr"
            request = {"paths": [str(p) for p in paths], "cwd": str(cwd), "stdout": str(out), "stderr": str(err)}
            try:
                self.proc.stdin.write(json.dumps({**request, "timeout": timeout}) + "\n")
                self.proc.stdin.flush()
                ready = select.select([self.proc.stdout], [], [], timeout + _FORK_GRACE)[0]
                line = self.proc.stdout.readline() if ready else None
            except BaseException:
                self._kill()
                raise
            if line is None:
                self._kill()
                raise subprocess.TimeoutExpired(self.cmd, timeout, output=_read_text(out))
            if not line:
                names = ", ".join(_display_path(str(p)) for p in paths)
                raise self._died(f"{names}: fork server died")
            code = int(line)
            stdout, stderr = _read_text(out), _read_text(err)
        if code == -signal.SIGALRM:
            raise subprocess.TimeoutExpired(self.cmd, timeout, output=stdout)
        return subprocess.CompletedProcess(self.cmd, code, stdout, stderr)


_FORK_SERVERS: dict[bool, _ForkServer] = {}


def _fork_server(load_plugins: bool) -> _ForkServer:
    server = _FORK_SERVERS.get(load_plugins)
    if server is not None and server.proc.poll() is not None:
        server._kill()
        server = None
    if server is None:
        server = _FORK_SERVERS[load_plugins] = _ForkServer(load_plugins)
    return server


def run_md_files_isolated(
    paths: Sequence[Path], cwd: Path, *, load_plugins: bool = True, fork: bool | None = None, timeout: int = 300
) -> list[str]:
    """Run the python blocks of *paths* in a fresh process (forked unless fork is False); return the started test ids."""
    if fork is None:
        fork = _FORK_SUPPORTED and os.environ.get("MLODA_DOC_RUNNER") != "subprocess"
    try:
        if fork:
            result = _fork_server(load_plugins).run(paths, cwd, timeout)
        else:
            cmd = [sys.executable, "-c", _DOC_CHECK_DRIVER, "1" if load_plugins else "0", *map(str, paths)]
            result = subprocess.run(cmd, cwd=cwd, capture_output=True, text=True, timeout=timeout, encoding="utf-8")  # nosec
    except subprocess.TimeoutExpired as exc:
        kind, text, where, *_ = _parse_stdout(exc.stdout)
        who = f"{text} " if kind == "CALLING" else ""
        raise AssertionError(f"{where}: {who}timed out after {exc.timeout}s") from exc
    kind, text, where, done, started = _parse_stdout(result.stdout)
    if result.returncode == 0:
        if done:
            return started
        head = f"{where}: exited before the doc runner finished"
    elif kind in ("CALLING", "FAILED"):
        head = f"{where}: {text} failed"
    else:
        head = f"{where}: python block failed"
    tail = "\n".join(result.stdout.splitlines()[-50:])
    raise AssertionError(f"{head}\nstdout (tail):\n{tail}\nstderr:\n{result.stderr}")


def _doc_params() -> list[Any]:
    return [
        pytest.param(doc, id=doc, marks=pytest.mark.xfail(reason=SKIPPED_DOCS[doc], strict=True))
        if doc in SKIPPED_DOCS
        else pytest.param(doc, id=doc)
        for doc in DISCOVERED_DOCS
    ]


@pytest.mark.parametrize("doc", _doc_params())
def test_doc_python_blocks_execute(doc: str, tmp_path: Path) -> None:
    run_md_files_isolated([REPO_ROOT / doc], cwd=tmp_path)


def test_skipped_docs_are_discovered_docs_with_reasons() -> None:
    assert set(SKIPPED_DOCS) <= set(DISCOVERED_DOCS), sorted(set(SKIPPED_DOCS) - set(DISCOVERED_DOCS))
    assert all(reason.strip() for reason in SKIPPED_DOCS.values())


_FIXED_TMP = "/tmp/"  # nosec B108


def test_doc_python_blocks_do_not_write_to_fixed_tmp_paths() -> None:
    offenders = [
        doc
        for doc in DISCOVERED_DOCS
        for m in _FENCE_RE.finditer((REPO_ROOT / doc).read_text(encoding="utf-8"))
        if m.group(1) in ("python", "py") and _FIXED_TMP in m.group(2)
    ]
    assert offenders == [], f"use a temp directory instead of a /tmp/ literal in: {sorted(set(offenders))}"


def _duplicate_test_names(markdown: str) -> list[str]:
    """Top-level ``test_*`` functions and ``Test*`` classes defined more than once across a doc's python fences.

    The doc runner joins all ``python`` fences of a guide into one module, so a later definition
    silently replaces an earlier one and the earlier test never runs.
    """
    # dedent: a fence inside a list item is indented.
    source = "\n".join(textwrap.dedent(m.group(2)) for m in _FENCE_RE.finditer(markdown) if m.group(1) == "python")
    names = [
        node.name
        for node in ast.parse(source).body
        if (isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name.startswith("test_"))
        or (isinstance(node, ast.ClassDef) and node.name.startswith("Test"))
    ]
    return sorted({name for name in names if names.count(name) > 1})


def test_doc_python_blocks_do_not_redefine_a_test() -> None:
    duplicates: dict[str, list[str]] = {}
    for doc in DISCOVERED_DOCS:
        try:
            dupes = _duplicate_test_names((REPO_ROOT / doc).read_text(encoding="utf-8"))
        except SyntaxError as exc:
            pytest.fail(f"{doc}: its python fences do not parse as one module: {exc}")
        if dupes:
            duplicates[doc] = dupes
    assert duplicates == {}, f"rename the later definition, it hides the earlier test: {duplicates}"


def test_duplicate_test_names_finds_a_redefined_function_and_class() -> None:
    markdown = (
        "```python\ndef test_shape():\n    pass\n\nclass TestHost:\n    pass\n```\n\n"
        "```py\ndef test_shape():\n    pass\n```\n\n"
        "```python\ndef test_shape():\n    pass\n\nclass TestHost:\n    pass\n\ndef helper():\n    pass\n```\n"
    )
    assert _duplicate_test_names(markdown) == ["TestHost", "test_shape"]
    assert _duplicate_test_names("```python\ndef test_one():\n    pass\n```\n") == []


@pytest.fixture(params=[True, False], ids=["fork", "subprocess"])
def fork(request: pytest.FixtureRequest) -> bool:
    if request.param and not _FORK_SUPPORTED:
        pytest.skip("the fork doc runner is linux only")
    return bool(request.param)


def test_failing_python_block_names_the_file(tmp_path: Path, fork: bool) -> None:
    good = tmp_path / "good.md"
    bad = tmp_path / "bad.md"
    good.write_text("```python\nassert True\n```\n", encoding="utf-8")
    bad.write_text(
        "```py\nraise RuntimeError('not run')\n```\n\n```python\nraise RuntimeError('boom')\n```\n", encoding="utf-8"
    )
    with pytest.raises(AssertionError) as excinfo:
        run_md_files_isolated([good, bad], cwd=tmp_path, load_plugins=False, fork=fork)
    message = str(excinfo.value)
    assert message.startswith(str(bad)), message
    assert "boom" in message
    assert "not run" not in message


@pytest.mark.parametrize(
    ("source", "head", "helper"),
    [
        (
            "def test_ok():\n    assert True\n\ndef test_broken():\n    raise RuntimeError('boom')\n",
            "test_broken failed",
            None,
        ),
        (
            "import pytest\n\n@pytest.mark.parametrize('x', ['a', 'b'])\ndef test_p(x):\n    assert x == 'a', 'boom'\n",
            "test_p[b] failed",
            None,
        ),
        (
            "class TestThing:\n    def test_method(self):\n        raise RuntimeError('boom')\n",
            "TestThing::test_method failed",
            None,
        ),
        (
            "class Base:\n    def test_method(self):\n        raise RuntimeError('boom')\n\n"
            "class TestFromMixin(Base):\n    pass\n",
            "TestFromMixin::test_method failed",
            None,
        ),
        (
            "import sys\nsys.path.insert(0, '.')\nfrom helper import Base\n\nclass TestFromImportedBase(Base):\n    pass\n",
            "TestFromImportedBase::test_m failed",
            "class Base:\n    def test_m(self):\n        raise RuntimeError('boom')\n",
        ),
    ],
)
def test_doc_test_functions_are_called(tmp_path: Path, fork: bool, source: str, head: str, helper: str | None) -> None:
    if helper is not None:
        (tmp_path / "helper.py").write_text(helper, encoding="utf-8")
    doc = tmp_path / "broken_test.md"
    doc.write_text(f"```python\n{source}```\n", encoding="utf-8")
    with pytest.raises(AssertionError) as excinfo:
        run_md_files_isolated([doc], cwd=tmp_path, load_plugins=False, fork=fork)
    message = str(excinfo.value)
    assert message.startswith(f"{doc}: {head}"), message
    assert "boom" in message


@pytest.mark.parametrize(
    ("source", "expected_ids", "log"),
    [
        (
            "import pytest\n\n@pytest.mark.skipif(True, reason='x')\ndef test_skipped():\n    raise RuntimeError('no')\n",
            ["test_skipped"],
            None,
        ),
        (
            "import pytest\n\n@pytest.mark.parametrize('x', ['a', pytest.param('b', marks=pytest.mark.skipif(True, reason='x'))])\n"
            "def test_p(x):\n    assert x == 'a'\n",
            ["test_p[a]", "test_p[b]"],
            None,
        ),
        (
            "import pytest\n\n@pytest.mark.parametrize('x', ['a', 'b', 'c'])\n"
            "def test_p(x):\n    open('order.log', 'a').write(x)\n",
            ["test_p[a]", "test_p[b]", "test_p[c]"],
            "abc",
        ),
        (
            "import pytest\n\n@pytest.mark.skipif(False, reason='x')\n"
            "def test_runs():\n    open('order.log', 'a').write('r')\n",
            ["test_runs"],
            "r",
        ),
        (
            "def test_tmp(tmp_path):\n    (tmp_path / 'f').write_text('x')\n    assert (tmp_path / 'f').exists()\n",
            ["test_tmp"],
            None,
        ),
    ],
)
def test_doc_test_marks_and_fixtures_are_honored(
    tmp_path: Path, fork: bool, source: str, expected_ids: list[str], log: str | None
) -> None:
    doc = tmp_path / "marks.md"
    doc.write_text(f"```python\n{source}```\n", encoding="utf-8")
    started = run_md_files_isolated([doc], cwd=tmp_path, load_plugins=False, fork=fork)
    assert started == expected_ids
    if log is not None:
        assert (tmp_path / "order.log").read_text(encoding="utf-8") == log


def test_doc_runner_scrubs_pytest_env(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, fork: bool) -> None:
    monkeypatch.setenv("PYTEST_ADDOPTS", "--no-such-flag")
    monkeypatch.setenv("PYTEST_PLUGINS", "no_such_plugin_module")
    doc = tmp_path / "env.md"
    doc.write_text("```python\ndef test_ok():\n    assert True\n```\n", encoding="utf-8")
    if False in _FORK_SERVERS:
        _FORK_SERVERS[False]._kill()  # a warm server must start after the setenv
    try:
        run_md_files_isolated([doc], cwd=tmp_path, load_plugins=False, fork=fork)
    finally:
        if False in _FORK_SERVERS:
            _FORK_SERVERS[False]._kill()  # do not leak the polluted env into later tests


def test_doc_runner_runs_blocks_in_utf8(tmp_path: Path, fork: bool) -> None:
    doc = tmp_path / "utf8.md"
    doc.write_text(
        "```python\nimport sys\n\n"
        "assert sys.flags.utf8_mode == 1, f'utf8_mode={sys.flags.utf8_mode}'\n"
        "assert sys.stdout.encoding.lower() == 'utf-8', f'stdout={sys.stdout.encoding}'\n```\n",
        encoding="utf-8",
    )
    run_md_files_isolated([doc], cwd=tmp_path, load_plugins=False, fork=fork)


def test_doc_runner_leaves_no_entries_in_the_cwd(tmp_path: Path, fork: bool) -> None:
    cwd = tmp_path / "cwd"
    cwd.mkdir()
    doc = tmp_path / "clean.md"
    doc.write_text("```python\ndef test_ok():\n    assert True\n```\n", encoding="utf-8")
    run_md_files_isolated([doc], cwd=cwd, load_plugins=False, fork=fork)
    assert os.listdir(cwd) == []


def test_pytest_exit_without_a_failing_report_names_the_reason(tmp_path: Path, fork: bool) -> None:
    doc = tmp_path / "exit.md"
    doc.write_text(
        "```python\nimport pytest\n\ndef test_stop():\n    pytest.exit('stop', returncode=3)\n```\n", encoding="utf-8"
    )
    with pytest.raises(AssertionError) as excinfo:
        run_md_files_isolated([doc], cwd=tmp_path, load_plugins=False, fork=fork)
    first = str(excinfo.value).splitlines()[0]
    assert first.startswith(f"{doc}: "), first
    assert "pytest exited with code 3" in first, first


def test_imported_test_functions_are_not_called(tmp_path: Path, fork: bool) -> None:
    (tmp_path / "helper.py").write_text("def test_imported():\n    raise RuntimeError('imported')\n", encoding="utf-8")
    doc = tmp_path / "imports_test.md"
    doc.write_text(
        "```python\nimport sys\nsys.path.insert(0, '.')\nfrom helper import test_imported\n```\n",
        encoding="utf-8",
    )
    run_md_files_isolated([doc], cwd=tmp_path, load_plugins=False, fork=fork)


@pytest.mark.parametrize(
    ("source", "name"),
    [
        ("def test_needs_arg(x):\n    pass\n", "test_needs_arg"),
        ("async def test_async():\n    pass\n", "test_async"),
        ("def test_gen():\n    yield\n", "test_gen"),
        ("class TestInit:\n    def __init__(self):\n        pass\n\n    def test_m(self):\n        pass\n", "TestInit"),
    ],
)
def test_uncallable_doc_tests_fail_loudly(tmp_path: Path, fork: bool, source: str, name: str) -> None:
    doc = tmp_path / "uncallable.md"
    doc.write_text(f"```python\n{source}```\n", encoding="utf-8")
    with pytest.raises(AssertionError) as excinfo:
        run_md_files_isolated([doc], cwd=tmp_path, load_plugins=False, fork=fork)
    message = str(excinfo.value)
    assert message.startswith(f"{doc}: "), message
    assert name in message.splitlines()[0], message
    assert message.splitlines()[0].endswith("failed"), message


def test_doc_output_cannot_fake_a_marker(tmp_path: Path, fork: bool) -> None:
    doc = tmp_path / "fake_marker.md"
    doc.write_text('```python\nprint("CALLING not_me")\nraise RuntimeError("boom")\n```\n', encoding="utf-8")
    with pytest.raises(AssertionError) as excinfo:
        run_md_files_isolated([doc], cwd=tmp_path, load_plugins=False, fork=fork)
    message = str(excinfo.value)
    assert message.startswith(f"{doc}: python block failed"), message
    assert "not_me" not in message.splitlines()[0], message


def test_doc_cannot_pass_by_exiting_early(tmp_path: Path, fork: bool) -> None:
    doc = tmp_path / "early_exit.md"
    doc.write_text(
        '```python\nimport sys\ndef test_never():\n    raise RuntimeError("x")\nsys.exit(0)\n```\n',
        encoding="utf-8",
    )
    with pytest.raises(AssertionError) as excinfo:
        run_md_files_isolated([doc], cwd=tmp_path, load_plugins=False, fork=fork)
    assert str(excinfo.value).startswith(f"{doc}: "), str(excinfo.value)


@pytest.mark.parametrize(
    ("kwargs", "expected"), [({}, True), ({"load_plugins": False}, False)], ids=["default", "opt-out"]
)
def test_doc_runner_loads_plugins_unless_opted_out(
    tmp_path: Path, fork: bool, kwargs: dict[str, bool], expected: bool
) -> None:
    doc = tmp_path / "plugins.md"
    doc.write_text(
        f'```python\nimport sys\nassert any(m.startswith("mloda.community.") for m in sys.modules) is {expected}\n```\n',
        encoding="utf-8",
    )
    run_md_files_isolated([doc], cwd=tmp_path, fork=fork, **kwargs)


def test_timeout_in_a_doc_test_names_the_function(tmp_path: Path) -> None:
    doc = tmp_path / "slow.md"
    doc.write_text("```python\ndef test_slow():\n    pass\n```\n", encoding="utf-8")
    output = _marker_line("CHECKING", str(doc)) + "\n" + _marker_line("CALLING", "test_slow") + "\n"
    expired = subprocess.TimeoutExpired(cmd="x", timeout=300, output=output)
    with patch("tests.test_end2end.test_doc_guide_examples.subprocess.run", side_effect=expired):
        with pytest.raises(AssertionError) as excinfo:
            run_md_files_isolated([doc], cwd=tmp_path, fork=False)
    assert str(excinfo.value).startswith(f"{doc}: test_slow timed out"), str(excinfo.value)


@pytest.mark.skipif(not _FORK_SUPPORTED, reason="the fork doc runner is linux only")
def test_fork_timeout_in_a_doc_test_names_the_function_and_server_survives(tmp_path: Path) -> None:
    doc = tmp_path / "slow.md"
    doc.write_text("```python\nimport time\ndef test_slow():\n    time.sleep(60)\n```\n", encoding="utf-8")
    with pytest.raises(AssertionError) as excinfo:
        run_md_files_isolated([doc], cwd=tmp_path, load_plugins=False, fork=True, timeout=1)
    assert str(excinfo.value).startswith(f"{doc}: test_slow timed out"), str(excinfo.value)
    good = tmp_path / "good.md"
    good.write_text("```python\nassert True\n```\n", encoding="utf-8")
    run_md_files_isolated([good], cwd=tmp_path, load_plugins=False, fork=True)


@pytest.mark.skipif(not _FORK_SUPPORTED, reason="the fork doc runner is linux only")
def test_fork_server_is_replaced_after_it_dies(tmp_path: Path) -> None:
    doc = tmp_path / "good.md"
    doc.write_text("```python\nassert True\n```\n", encoding="utf-8")
    run_md_files_isolated([doc], cwd=tmp_path, load_plugins=False, fork=True)
    server = _FORK_SERVERS[False]
    server.proc.kill()
    server.proc.wait()
    run_md_files_isolated([doc], cwd=tmp_path, load_plugins=False, fork=True)


@pytest.mark.skipif(not _FORK_SUPPORTED, reason="the fork doc runner is linux only")
def test_fork_timeout_is_enforced_when_the_doc_ignores_sigalrm(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(sys.modules[__name__], "_FORK_GRACE", 1)
    doc = tmp_path / "stubborn.md"
    doc.write_text(
        "```python\nimport signal, time\n"
        "def test_slow():\n    signal.signal(signal.SIGALRM, signal.SIG_IGN)\n    time.sleep(60)\n```\n",
        encoding="utf-8",
    )
    with pytest.raises(AssertionError) as excinfo:
        run_md_files_isolated([doc], cwd=tmp_path, load_plugins=False, fork=True, timeout=1)
    assert str(excinfo.value).startswith(f"{doc}: test_slow timed out"), str(excinfo.value)
    good = tmp_path / "good.md"
    good.write_text("```python\nassert True\n```\n", encoding="utf-8")
    run_md_files_isolated([good], cwd=tmp_path, load_plugins=False, fork=True)


def test_doc_runs_do_not_leak_state_into_later_runs(tmp_path: Path, fork: bool) -> None:
    leak = tmp_path / "leak.md"
    leak.write_text(
        "```python\nimport mloda.user\nfrom mloda.provider import FeatureGroup\n"
        "mloda.user._doc_runner_leak = 1\nclass LeakedFeatureGroup(FeatureGroup):\n    pass\n```\n",
        encoding="utf-8",
    )
    check = tmp_path / "check.md"
    check.write_text(
        "```python\nimport mloda.user\nfrom mloda.provider import FeatureGroup\n"
        "from mloda.core.abstract_plugins.components.utils import get_all_subclasses\n"
        'assert not hasattr(mloda.user, "_doc_runner_leak")\n'
        'assert "LeakedFeatureGroup" not in {c.__name__ for c in get_all_subclasses(FeatureGroup)}\n```\n',
        encoding="utf-8",
    )
    run_md_files_isolated([leak], cwd=tmp_path, load_plugins=False, fork=fork)
    run_md_files_isolated([check], cwd=tmp_path, load_plugins=False, fork=fork)
