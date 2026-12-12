"""Tests for LineageFacetsExtender: contract compliance plus the facets it adds to the community emitter. Facet
tests run local feature groups through mloda.run_all; direct __call__ tests use a manually built HookContext."""

from __future__ import annotations

import hashlib
import importlib.metadata
import json
import logging
import re
import uuid
from collections.abc import Callable, Iterator, Sequence
from pathlib import Path
from typing import Any, ClassVar

import pytest
from mloda.provider import (
    ComputeFramework,
    DataCreatorFeatureGroup,
    FeatureGroup,
    FeatureSet,
    PropertySpec,
    SourceFeatureGroup,
    SourceMatch,
)
from mloda.steward import Extender, ExtenderHook, verified_context
from mloda.user import DataType, Feature, FeatureName, Options, PluginCollector, mloda
from mloda.user.pyarrow import PyArrowTable
from mloda_plugins.feature_group.input_data.file_formats.csv_fg import CsvFG
from openlineage.client.client import OpenLineageClient
from openlineage.client.event_v2 import InputDataset, OutputDataset, RunEvent, RunState
from openlineage.client.facet_v2 import (
    column_lineage_dataset,
    data_quality_assertions_dataset,
    ownership_dataset,
    parent_run,
    tags_dataset,
)
from openlineage.client.serde import Serde

from mloda.community.extenders.openlineage._facets import MlodaDeclaredDatasetFacet
from mloda.community.extenders.openlineage.openlineage_extender import OpenLineageExtender
from mloda.community.extenders.shared.classification import CLASSIFICATION_KEY
from mloda.enterprise.extenders.lineage import lineage_extender as lineage_extender_module
from mloda.enterprise.extenders.lineage.lineage_extender import LineageFacetsExtender, MlodaRunFacet
from mloda.testing.extenders.hook_context import make_hook_context
from mloda.testing.extenders.openlineage import (
    FileTransport,
    OpenLineageExtenderTestMixin,
    RecordingTransport,
    assert_openlineage_extender_seams,
    make_recording_client,
)

_LINEAGE_PRODUCER = "https://github.com/mloda-ai/mloda-registry/tree/main/mloda/enterprise/extenders/lineage"
_CUSTOM_PRODUCER = "https://example.invalid/custom-lineage-producer"
_STEP_LEVEL_MARKER = "step-level declared inputs"
_ROW_VALUE_MARKER = "SENSITIVE_ROW_VALUE_xyz123"

_VALIDATE_INPUT = "validate_input_features"
_VALIDATE_OUTPUT = "validate_output_features"
_VALIDATION_JOB_SUFFIXES = (f".{_VALIDATE_INPUT}", f".{_VALIDATE_OUTPUT}")

_ROOT = "lineage_facets_root"
_ROOT_A = "lineage_facets_root_a"
_ROOT_B = "lineage_facets_root_b"
_ROOT_DEFAULTED = "lineage_facets_root_defaulted"

_SOURCE_COLUMN = "lineage_source_column"
_LOADED = "data.csv"
_DEFAULT_FEATURE_GROUP_CLASS = "mloda.testing.DummyFeatureGroup"


class _Root(DataCreatorFeatureGroup):
    """Root step: no inputs and no dataset load, so no column lineage."""

    @classmethod
    def feature_names_supported(cls) -> set[str]:
        return {_ROOT, _ROOT_A, _ROOT_B}

    @classmethod
    def compute_framework_rule(cls) -> set[type[ComputeFramework]]:
        return {PyArrowTable}

    @classmethod
    def calculate_feature(cls, data: Any, features: FeatureSet) -> Any:
        return {name: [1, 2, 3] for name in features.get_all_names()}


class _RootWithOptionDefault(_Root):
    """Root step declaring a concrete option default, so core rebuilds the Options it receives."""

    PROPERTY_MAPPING: ClassVar[dict[str, PropertySpec] | None] = {
        "knob": PropertySpec("a knob", default="x", context=True)
    }

    @classmethod
    def feature_names_supported(cls) -> set[str]:
        return {_ROOT_DEFAULTED}


class _Derived(FeatureGroup):
    """Derived step with the default validators: one column per requested output, computed from `inputs`."""

    outputs: ClassVar[tuple[str, ...]] = ("lineage_facets_derived",)
    inputs: ClassVar[tuple[str, ...]] = (_ROOT,)

    @classmethod
    def feature_names_supported(cls) -> set[str]:
        return set(cls.outputs)

    def input_features(self, options: Options, feature_name: FeatureName) -> set[Feature] | None:
        return {Feature(name) for name in self.inputs}

    @classmethod
    def compute_framework_rule(cls) -> set[type[ComputeFramework]]:
        return {PyArrowTable}

    @classmethod
    def calculate_feature(cls, data: Any, features: FeatureSet) -> Any:
        return {name: [1, 2, 3] for name in features.get_all_names()}


class _TwoInputs(_Derived):
    outputs = ("lineage_facets_two_inputs",)
    inputs = (_ROOT_B, _ROOT_A)


class _MultiOutput(_Derived):
    outputs = tuple(f"lineage_facets_multi_{suffix}" for suffix in "fcaebd")


class _PerOutputInputs(_Derived):
    """Two outputs whose input_features differ per output: the first reads only _ROOT_A, the second only _ROOT_B."""

    outputs = ("lineage_facets_per_output_a", "lineage_facets_per_output_b")
    inputs = (_ROOT_A, _ROOT_B)

    def input_features(self, options: Options, feature_name: FeatureName) -> set[Feature] | None:
        by_output = dict(zip(self.outputs, self.inputs, strict=True))
        return {Feature(by_output[str(feature_name)])}


class _MaskedByAttribute(_Derived):
    outputs = ("lineage_facets_masked_attribute",)
    masking = True


class _MaskedByStringAttribute(_Derived):
    outputs = ("lineage_facets_masked_string_attribute",)
    masking = "true"


class _MaskedByPropertyMappingDefault(_Derived):
    """Declares masking via a `PROPERTY_MAPPING` default, materialized by core rather than requested."""

    outputs = ("lineage_facets_masked_property_default",)
    PROPERTY_MAPPING: ClassVar[dict[str, PropertySpec] | None] = {
        "masking": PropertySpec("masking flag", default=True, context=True)
    }


class _MidStep(_Derived):
    outputs = ("lineage_facets_limit_mid",)


class _TopRequestingMaskedMid(_Derived):
    """Requests its mid-step input with its own fresh `Options(context={"masking": True})`."""

    outputs = ("lineage_facets_limit_top",)
    inputs = _MidStep.outputs

    def input_features(self, options: Options, feature_name: FeatureName) -> set[Feature] | None:
        return {Feature(name, options=Options(context={"masking": True})) for name in self.inputs}


class _OtherTopRequestingMid(_Derived):
    """Requests its mid-step input with the default `input_features`, so a propagated masking key on its own
    request forwards to the mid instead of the mid owning it."""

    outputs = ("lineage_facets_limit_top_other",)
    inputs = _MidStep.outputs


class _SharingOptionsWithInputs(_Derived):
    """Hands its own Options object to its input features instead of a fresh one."""

    outputs = ("lineage_facets_limit_shared",)

    def input_features(self, options: Options, feature_name: FeatureName) -> set[Feature] | None:
        return {Feature(name, options=options) for name in self.inputs}


class _SharingOptionsWithDefaultedInputs(_SharingOptionsWithInputs):
    outputs = ("lineage_facets_shared_defaulted",)
    inputs = (_ROOT_DEFAULTED,)


class _PassingValidators(_Derived):
    outputs = ("lineage_facets_passing_a", "lineage_facets_passing_b")
    inputs = (_ROOT_B, _ROOT_A)

    @classmethod
    def validate_input_features(cls, data: Any, features: FeatureSet) -> None:
        return None

    @classmethod
    def validate_output_features(cls, data: Any, features: FeatureSet) -> None:
        return None


class _InputValidatorOnly(_Derived):
    outputs = ("lineage_facets_input_only",)

    @classmethod
    def validate_input_features(cls, data: Any, features: FeatureSet) -> None:
        return None


class _FailingInputValidator(_Derived):
    outputs = ("lineage_facets_failing_input",)

    @classmethod
    def validate_input_features(cls, data: Any, features: FeatureSet) -> None:
        raise ValueError(f"invalid value found: {_ROW_VALUE_MARKER}")


class _FailingOutputValidator(_Derived):
    outputs = ("lineage_facets_failing_output",)

    @classmethod
    def validate_output_features(cls, data: Any, features: FeatureSet) -> None:
        raise ValueError(f"invalid value found: {_ROW_VALUE_MARKER}")


class _Interrupt(BaseException):
    pass


class _InterruptedValidator(_Derived):
    outputs = ("lineage_facets_interrupted",)

    @classmethod
    def validate_output_features(cls, data: Any, features: FeatureSet) -> None:
        raise _Interrupt(f"interrupted: {_ROW_VALUE_MARKER}")


class _Loading(FeatureGroup):
    """Root step that loads through `data`; tests fire the nested INPUT_DATA_LOAD hooks themselves."""

    @classmethod
    def calculate_feature(cls, data: Any, features: FeatureSet) -> Any:
        return data()


class _SourceByDict(_Loading):
    lineage_source_column = {"out": "src"}


class _SourceByTwoColumnDict(_Loading):
    lineage_source_column = {"out": "src_out", "second": "src_second"}


class _SourceByEmptyEntry(_Loading):
    lineage_source_column = {"out": ""}


class _SourceByTrue(_Loading):
    lineage_source_column = True


class _SourceByFalse(_Loading):
    lineage_source_column = False


class _SourceByOne(_Loading):
    lineage_source_column = 1


class _SourceByString(_Loading):
    lineage_source_column = "src"


class _MaskedSourceByDict(_SourceByDict):
    masking = True


class _CustomProducerLineageExtender(LineageFacetsExtender):
    producer = _CUSTOM_PRODUCER


class _DescribingReader(SourceFeatureGroup):
    """Abstract test source group whose describe_columns returns a configurable value, well-formed or not."""

    described: ClassVar[Any] = {}
    describe_calls: ClassVar[int] = 0
    received_data_access: ClassVar[list[Any]] = []

    @classmethod
    def load_neutral(cls, match: SourceMatch, features: Any) -> Any:
        return "loaded"

    @classmethod
    def describe_columns(cls, match: Any, *, options: Options | None = None) -> Any:
        cls.describe_calls += 1
        cls.received_data_access.append(match)
        return cls.described


def _describing_reader(described: Any) -> type[_DescribingReader]:
    """A fresh subclass per call, so `describe_calls`/`received_data_access` never leak between tests."""
    return type(
        "_DescribingReaderCase",
        (_DescribingReader,),
        {"described": described, "describe_calls": 0, "received_data_access": []},
    )


class _RaisingReader(SourceFeatureGroup):
    """Abstract test source group whose describe_columns always fails; describe_calls counts the attempts."""

    exception: ClassVar[type[Exception]] = NotImplementedError
    describe_calls: ClassVar[int] = 0

    @classmethod
    def load_neutral(cls, match: SourceMatch, features: Any) -> Any:
        return "loaded"

    @classmethod
    def describe_columns(cls, match: Any, *, options: Options | None = None) -> dict[str, DataType | None]:
        cls.describe_calls += 1
        raise cls.exception("cannot describe columns")


def _raising_reader(exception: type[Exception]) -> type[_RaisingReader]:
    """A fresh subclass per call, so `describe_calls` never leaks between tests."""
    return type("_RaisingReaderCase", (_RaisingReader,), {"exception": exception, "describe_calls": 0})


_UNDESCRIBABLE_EXCEPTIONS = [NotImplementedError, OSError, ValueError, ImportError, RuntimeError]
_MALFORMED_DESCRIBE_RESULTS = [
    pytest.param({0: None}, id="non-str key"),
    pytest.param(["src"], id="list, not a mapping"),
    pytest.param("src", id="str, not a mapping"),
]


def _job(feature_group: type[FeatureGroup], suffix: str = "") -> str:
    return f"{feature_group.__module__}.{feature_group.__qualname__}{suffix}"


def _step_events(events: list[RunEvent]) -> list[RunEvent]:
    """Drops the parent run's events (job mloda.run_all)."""
    return [event for event in events if event.job.name != "mloda.run_all"]


def _calculate_run_events(events: list[RunEvent]) -> list[RunEvent]:
    return [event for event in _step_events(events) if not event.job.name.endswith(_VALIDATION_JOB_SUFFIXES)]


def _run(
    extender: LineageFacetsExtender, features: Sequence[Feature | str], *feature_groups: type[FeatureGroup]
) -> None:
    mloda.run_all(
        list(features),
        compute_frameworks=[PyArrowTable],
        plugin_collector=PluginCollector.enabled_feature_groups({_Root, *feature_groups}),
        function_extender={extender},
    )


def _events_for(events: list[RunEvent], job: str) -> list[RunEvent]:
    return [event for event in events if event.job.name == job]


def _complete(events: list[RunEvent], job: str) -> RunEvent:
    (event,) = [e for e in _events_for(events, job) if e.eventType == RunState.COMPLETE]
    return event


def _parent(event: RunEvent) -> parent_run.ParentRunFacet:
    parent = (event.run.facets or {}).get("parent")
    assert isinstance(parent, parent_run.ParentRunFacet)
    return parent


def _parent_run_id(event: RunEvent) -> str:
    return _parent(event).run.runId


def _root_run_id(events: list[RunEvent]) -> str:
    return _parent_run_id(_events_for(events, _job(_Root))[0])


def _run_facet(event: RunEvent) -> MlodaRunFacet:
    facet = (event.run.facets or {}).get("mloda")
    assert isinstance(facet, MlodaRunFacet)
    return facet


def _output(event: RunEvent, name: str) -> OutputDataset:
    (dataset,) = [output for output in event.outputs or [] if output.name == name]
    return dataset


def _column_lineage(event: RunEvent, name: str) -> column_lineage_dataset.ColumnLineageDatasetFacet:
    facet = (_output(event, name).facets or {}).get("columnLineage")
    assert isinstance(facet, column_lineage_dataset.ColumnLineageDatasetFacet)
    return facet


def _transformations(event: RunEvent, name: str) -> list[column_lineage_dataset.Transformation]:
    fields = _column_lineage(event, name).fields[name]
    return [t for input_field in fields.inputFields for t in input_field.transformations or []]


def _has_column_lineage(event: RunEvent, name: str) -> bool:
    return "columnLineage" in (_output(event, name).facets or {})


def _module_warnings(caplog: pytest.LogCaptureFixture) -> list[str]:
    """WARNING messages from the lineage module's own logger; counting every logger is flaky."""
    return [
        record.getMessage()
        for record in caplog.records
        if record.name == lineage_extender_module.__name__ and record.levelno == logging.WARNING
    ]


def _root_edge(
    dataset: str, field: str, masking: bool | None = None, namespace: str = "lineage-ds"
) -> column_lineage_dataset.Fields:
    """The one DIRECT edge of a root output; it never has a step-level description."""
    transformation = column_lineage_dataset.Transformation(type="DIRECT", masking=masking)
    return column_lineage_dataset.Fields(
        inputFields=[
            column_lineage_dataset.InputField(
                namespace=namespace, name=dataset, field=field, transformations=[transformation]
            )
        ]
    )


def _inherited_source_column_options() -> Options:
    """Forwarded from a consumer, so core marks the key inherited."""
    options = Options()
    options.inherit_from(Options(context={_SOURCE_COLUMN: True}), inherit_context_keys=frozenset({_SOURCE_COLUMN}))
    return options


def _written_after_lock(key: str, value: Any) -> Options:
    """Stands in for a matcher's write: added after own-key tracking is locked, so it never counts as own."""
    options = Options()
    options.lock_own_keys()
    options.add_to_context(key, value)
    return options


def _calculate_loading_step(
    ol_capture: tuple[OpenLineageClient, RecordingTransport],
    feature_group: type[_Loading],
    options_by_feature: dict[str, Options],
    *,
    loaded: Sequence[str] = (_LOADED,),
    input_features: frozenset[str] | None = None,
    consumer_options: Options | None = None,
    reader: type[SourceFeatureGroup] | Sequence[type[SourceFeatureGroup] | None] | None = None,
    raw_args: Sequence[Any] | None = None,
) -> RunEvent:
    """Run one calculate call directly, firing a load hook per identity in `loaded`, optionally via `reader`
    (one reader, or a sequence matched to `loaded`) instead of the plain `extender(lambda: ...)` path.
    `raw_args` is what args[0] carries per load; it defaults to `loaded`."""
    client, transport = ol_capture
    extender = LineageFacetsExtender(client=client, dataset_namespace="lineage-ds")
    step_features = [Feature(name, options=options) for name, options in options_by_feature.items()]
    for feature in step_features:
        feature.child_options = consumer_options  # before the set is built: the hash includes child_options
    features = FeatureSet(step_features)
    readers: Sequence[type[SourceFeatureGroup] | None] = (
        reader if isinstance(reader, Sequence) else [reader] * len(loaded)
    )
    raws: Sequence[Any] = raw_args if raw_args is not None else loaded

    def load() -> str:
        for identity, one_reader, raw in zip(loaded, readers, raws, strict=True):
            load_context = make_hook_context(
                hook=ExtenderHook.INPUT_DATA_LOAD, data_access_identity=identity, reader_class=one_reader
            )
            with load_context.activate():
                if one_reader is not None:
                    assert extender(one_reader.load_neutral, raw, features) == "loaded"
                else:
                    assert extender(lambda *_: "loaded", raw) == "loaded"
        return "data"

    context = make_hook_context(
        feature_names=tuple(options_by_feature),
        input_features=input_features,
        output_schema=tuple((name, "int64") for name in options_by_feature),
    )
    with context.activate():
        extender(feature_group.calculate_feature, load, features)

    event = transport.events[-1]
    assert event.eventType == RunState.COMPLETE
    return event


def _assertions(dataset: InputDataset) -> list[tuple[str, bool]]:
    facet = (dataset.inputFacets or {}).get("dataQualityAssertions")
    assert isinstance(facet, data_quality_assertions_dataset.DataQualityAssertionsDatasetFacet)
    return [(assertion.assertion, assertion.success) for assertion in facet.assertions]


def _own_facet_producers(event: RunEvent) -> list[tuple[str, str]]:
    """(facet key, _producer) of every facet the extender builds, not client-injected run facets."""
    payload = json.loads(Serde.to_json(event))
    run_facets = (payload.get("run") or {}).get("facets") or {}
    found = [(key, run_facets[key]["_producer"]) for key in ("parent", "mloda") if key in run_facets]
    for dataset in (payload.get("inputs") or []) + (payload.get("outputs") or []):
        for group in ("facets", "inputFacets"):
            found.extend((key, facet["_producer"]) for key, facet in (dataset.get(group) or {}).items())
    return found


def _expected_structure_hash(
    *,
    feature_group_class: str,
    feature_group_version: str,
    plugin_version: str | None,
    compute_framework: str,
    feature_names: list[str],
    input_features: list[str],
    masked_features: list[str],
    source_columns: list[list[str]] | None = None,
) -> str:
    structure: list[Any] = [
        feature_group_class,
        feature_group_version,
        plugin_version,
        compute_framework,
        feature_names,
        input_features,
        masked_features,
    ]
    if source_columns:
        structure.append(source_columns)
    return hashlib.sha256(json.dumps(structure, sort_keys=True, separators=(",", ":")).encode("utf-8")).hexdigest()


def _expected_loading_step_hash(
    options_by_feature: dict[str, Options],
    *,
    input_features: frozenset[str] = frozenset(),
    source_columns: list[list[str]] | None = None,
) -> str:
    """Expected hash of a `_calculate_loading_step` run (make_hook_context defaults)."""
    return _expected_structure_hash(
        feature_group_class=_DEFAULT_FEATURE_GROUP_CLASS,
        feature_group_version="1",
        plugin_version=None,
        compute_framework="PyArrowTable",
        feature_names=sorted(options_by_feature),
        input_features=sorted(input_features),
        masked_features=[],
        source_columns=source_columns,
    )


def _structure_hash(func: Callable[..., Any] | None = None, args: tuple[Any, ...] = (), **context: Any) -> str:
    client, transport = make_recording_client()
    with make_hook_context(**context).activate():
        LineageFacetsExtender(client=client)(func or (lambda: None), *args)
    return _run_facet(transport.events[0]).structureHash


@pytest.fixture
def ol_capture() -> Iterator[tuple[OpenLineageClient, RecordingTransport]]:
    """A fresh, isolated (client, transport) pair per test. The transport drops the parent run's events (job
    mloda.run_all), so these step-level tests see only step runs."""
    client, transport = make_recording_client()
    record = transport.emit

    def emit_steps_only(event: Any) -> None:
        if event.job.name != "mloda.run_all":
            record(event)

    transport.emit = emit_steps_only  # type: ignore[method-assign]
    yield client, transport


class TestLineageFacetsExtenderContract(OpenLineageExtenderTestMixin):
    """LineageFacetsExtender must satisfy the shared Extender contract and the OpenLineage RunEvent contract."""

    @classmethod
    def extender_class(cls) -> type[LineageFacetsExtender]:
        return LineageFacetsExtender

    def make_openlineage_extender(
        self, client: OpenLineageClient, *, raise_on_error: bool | None = None
    ) -> LineageFacetsExtender:
        if raise_on_error is None:
            return LineageFacetsExtender(client=client)
        return LineageFacetsExtender(client=client, raise_on_error=raise_on_error)

    @classmethod
    def expected_hooks(cls) -> set[ExtenderHook] | None:
        return {
            ExtenderHook.FEATURE_GROUP_CALCULATE_FEATURE,
            ExtenderHook.INPUT_DATA_LOAD,
            ExtenderHook.VALIDATE_INPUT_FEATURE,
            ExtenderHook.VALIDATE_OUTPUT_FEATURE,
        }

    @classmethod
    def emits_schema_facets(cls) -> bool:
        return True

    @classmethod
    def supports_real_worker_sink(cls) -> bool:
        return True

    def make_real_worker_extender_and_marker(self, tmp_path: Path) -> tuple[Extender, Path]:
        marker_path = tmp_path / "lineage_real_worker_events.txt"
        client = OpenLineageClient(transport=FileTransport(marker_path))
        extender = self.make_openlineage_extender(client)
        return extender, marker_path

    def calculate_run_events(self, events: list[RunEvent]) -> list[RunEvent]:
        return _calculate_run_events(events)


class TestLineageFacetsColumnLineage:
    """One columnLineage facet per COMPLETE output of a step that declares input features."""

    def test_derived_output_carries_direct_lineage_from_its_declared_input(
        self, ol_capture: tuple[OpenLineageClient, RecordingTransport]
    ) -> None:
        client, transport = ol_capture
        extender = LineageFacetsExtender(client=client, dataset_namespace="lineage-ds")

        _run(extender, ["lineage_facets_derived"], _Derived)

        complete = _complete(transport.events, _job(_Derived))
        expected = column_lineage_dataset.Fields(
            inputFields=[
                column_lineage_dataset.InputField(
                    namespace="lineage-ds",
                    name=_ROOT,
                    field=_ROOT,
                    transformations=[column_lineage_dataset.Transformation(type="DIRECT")],
                )
            ]
        )
        assert _column_lineage(complete, "lineage_facets_derived").fields == {"lineage_facets_derived": expected}
        assert {"schema", "columnLineage"} <= set(_output(complete, "lineage_facets_derived").facets or {})

    def test_input_fields_are_sorted_by_name(self, ol_capture: tuple[OpenLineageClient, RecordingTransport]) -> None:
        client, transport = ol_capture
        names = {f"input_{index}" for index in (5, 2, 7, 1, 9, 3, 8, 0)}

        with make_hook_context(feature_names=("out",), input_features=frozenset(names)).activate():
            LineageFacetsExtender(client=client)(lambda: None)

        input_fields = _column_lineage(transport.events[-1], "out").fields["out"].inputFields
        assert [input_field.name for input_field in input_fields] == sorted(names)
        assert [input_field.field for input_field in input_fields] == sorted(names)

    def test_run_all_lists_the_declared_inputs_sorted(
        self, ol_capture: tuple[OpenLineageClient, RecordingTransport]
    ) -> None:
        client, transport = ol_capture

        _run(LineageFacetsExtender(client=client), list(_TwoInputs.outputs), _TwoInputs)

        complete = _complete(transport.events, _job(_TwoInputs))
        input_fields = _column_lineage(complete, _TwoInputs.outputs[0]).fields[_TwoInputs.outputs[0]].inputFields
        assert [input_field.name for input_field in input_fields] == [_ROOT_A, _ROOT_B]

    def test_root_step_has_no_column_lineage(self, ol_capture: tuple[OpenLineageClient, RecordingTransport]) -> None:
        client, transport = ol_capture

        _run(LineageFacetsExtender(client=client), ["lineage_facets_derived"], _Derived)

        outputs = _complete(transport.events, _job(_Root)).outputs or []
        assert [output.name for output in outputs] == [_ROOT]
        assert "schema" in (outputs[0].facets or {})
        assert "columnLineage" not in (outputs[0].facets or {})

    @pytest.mark.parametrize("input_features", [None, frozenset[str]()])
    def test_no_column_lineage_without_declared_inputs(
        self, ol_capture: tuple[OpenLineageClient, RecordingTransport], input_features: frozenset[str] | None
    ) -> None:
        client, transport = ol_capture

        with make_hook_context(feature_names=("out",), input_features=input_features).activate():
            LineageFacetsExtender(client=client)(lambda: None)

        assert "columnLineage" not in (_output(transport.events[-1], "out").facets or {})

    @pytest.mark.parametrize(
        ("feature_names", "description"),
        [(("one",), None), (("one", "two"), _STEP_LEVEL_MARKER)],
        ids=["single output", "multi output"],
    )
    def test_step_level_marker_is_set_only_on_multi_output_steps(
        self,
        ol_capture: tuple[OpenLineageClient, RecordingTransport],
        feature_names: tuple[str, ...],
        description: str | None,
    ) -> None:
        client, transport = ol_capture

        with make_hook_context(feature_names=feature_names, input_features=frozenset({"src"})).activate():
            LineageFacetsExtender(client=client)(lambda: None)

        for name in feature_names:
            assert _transformations(transport.events[-1], name) == [
                column_lineage_dataset.Transformation(type="DIRECT", description=description)
            ]

    @pytest.mark.parametrize(
        ("feature_group", "expected_inputs_by_output"),
        [
            pytest.param(_MultiOutput, dict.fromkeys(_MultiOutput.outputs, (_ROOT,)), id="shared input"),
            pytest.param(
                _PerOutputInputs,
                dict(zip(_PerOutputInputs.outputs, ((_ROOT_A,), (_ROOT_B,)), strict=True)),
                id="distinct inputs per output",
            ),
        ],
    )
    def test_run_all_multi_output_step_gives_each_output_its_own_declared_edge(
        self,
        ol_capture: tuple[OpenLineageClient, RecordingTransport],
        feature_group: type[_Derived],
        expected_inputs_by_output: dict[str, tuple[str, ...]],
    ) -> None:
        """Each output's edges come from input_feature_edges, so there is no step-level marker."""
        client, transport = ol_capture

        _run(LineageFacetsExtender(client=client), list(feature_group.outputs), feature_group)

        complete = _complete(transport.events, _job(feature_group))
        assert sorted(output.name for output in complete.outputs or []) == sorted(feature_group.outputs)
        for name, expected_inputs in expected_inputs_by_output.items():
            assert set(_column_lineage(complete, name).fields) == {name}
            input_fields = _column_lineage(complete, name).fields[name].inputFields
            assert [input_field.name for input_field in input_fields] == list(expected_inputs)
            assert _transformations(complete, name) == [
                column_lineage_dataset.Transformation(type="DIRECT") for _ in expected_inputs
            ]

    @pytest.mark.parametrize(
        ("edges", "expected_by_output"),
        [
            pytest.param(
                {"a__sum": ("a",), "b__sum": ("b",)},
                {"a__sum": (("a",), None), "b__sum": (("b",), None)},
                id="full map",
            ),
            pytest.param(
                {"a__sum": ("a",)},
                {"a__sum": (("a",), None), "b__sum": (("a", "b"), _STEP_LEVEL_MARKER)},
                id="partial map falls back for the missing output",
            ),
            pytest.param(
                {"a__sum": (), "b__sum": ("b",)},
                {"a__sum": (("a", "b"), _STEP_LEVEL_MARKER), "b__sum": (("b",), None)},
                id="empty-tuple entry falls back too",
            ),
        ],
    )
    def test_input_feature_edges_apply_only_where_declared(
        self,
        ol_capture: tuple[OpenLineageClient, RecordingTransport],
        edges: dict[str, tuple[str, ...]],
        expected_by_output: dict[str, tuple[tuple[str, ...], str | None]],
    ) -> None:
        """An output with a non-empty entry gets exactly those edges; otherwise it falls back to step-wide inputs."""
        client, transport = ol_capture

        with make_hook_context(
            feature_names=("a__sum", "b__sum"),
            input_features=frozenset({"a", "b"}),
            input_feature_edges=edges,
        ).activate():
            LineageFacetsExtender(client=client)(lambda: None)

        for output, (expected_inputs, description) in expected_by_output.items():
            input_fields = _column_lineage(transport.events[-1], output).fields[output].inputFields
            assert [input_field.name for input_field in input_fields] == list(expected_inputs)
            assert _transformations(transport.events[-1], output) == [
                column_lineage_dataset.Transformation(type="DIRECT", description=description) for _ in expected_inputs
            ]


_MASKED_CASES = [
    pytest.param(_MaskedByAttribute, lambda: Options(), id="class attribute"),
    pytest.param(_Derived, lambda: Options(context={"masking": True}), id="own context option"),
]

_NOT_MASKED_CASES = [
    pytest.param(_Derived, lambda: Options(), id="undeclared"),
    pytest.param(_Derived, lambda: Options(group={"masking": True}), id="group key"),
    pytest.param(_Derived, lambda: Options(context={"masking": "true"}), id="context string"),
    pytest.param(_Derived, lambda: Options(context={"masking": False}), id="context false"),
    pytest.param(_MaskedByStringAttribute, lambda: Options(), id="class attribute string"),
    pytest.param(_Derived, lambda: _written_after_lock("masking", True), id="written after own keys are locked"),
    pytest.param(_MaskedByPropertyMappingDefault, lambda: Options(), id="property mapping default"),
]

_SHARING_CASES = [
    pytest.param(_SharingOptionsWithInputs, _Root, id="plain root"),
    pytest.param(_SharingOptionsWithDefaultedInputs, _RootWithOptionDefault, id="root with option default"),
]

_CONSUMER_HELD_CASES = [
    pytest.param(
        lambda: Options(context={"masking": True}, propagate_context_keys=frozenset({"masking"})),
        True,
        id="propagated",
    ),
    pytest.param(lambda: Options(context={"masking": True}), True, id="same value not propagated"),
    pytest.param(lambda: Options(), False, id="consumer without the key"),
]

_SEVERAL_CONSUMERS_ORDERS = [
    pytest.param((_TopRequestingMaskedMid, _OtherTopRequestingMid), id="own-request first"),
    pytest.param((_OtherTopRequestingMid, _TopRequestingMaskedMid), id="propagated-request first"),
]


class TestLineageFacetsMasking:
    """Masking is declared, never inferred: a class attribute or the feature's own context option, both `is True`."""

    @pytest.mark.parametrize(("feature_group", "make_options"), _MASKED_CASES)
    def test_declared_masking_is_listed_but_sets_no_standard_masking(
        self,
        ol_capture: tuple[OpenLineageClient, RecordingTransport],
        feature_group: type[_Derived],
        make_options: Callable[[], Options],
    ) -> None:
        client, transport = ol_capture
        name = feature_group.outputs[0]

        _run(LineageFacetsExtender(client=client), [Feature(name, options=make_options())], feature_group)

        events = _events_for(transport.events, _job(feature_group))
        assert [event.eventType for event in events] == [RunState.START, RunState.COMPLETE]
        assert [t.masking for t in _transformations(events[-1], name)] == [None]
        assert all(_run_facet(event).declaredMasking == [name] for event in events)
        assert all(_run_facet(event).declaredMasking == [] for event in _events_for(transport.events, _job(_Root)))

    def test_a_declared_masking_option_does_not_lower_the_classification_tag(
        self, ol_capture: tuple[OpenLineageClient, RecordingTransport], monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr(
            _Root, "declared_attributes", classmethod(lambda cls, features: {CLASSIFICATION_KEY: "pii"})
        )
        client, transport = ol_capture
        name = _Derived.outputs[0]
        options = Options(context={"masking": True})

        _run(
            LineageFacetsExtender(client=client, classification_undeclared="public"),
            [Feature(name, options=options)],
            _Derived,
        )

        complete = _complete(transport.events, _job(_Derived))
        assert _run_facet(complete).declaredMasking == [name]
        tags = (_output(complete, name).facets or {}).get("tags")
        assert isinstance(tags, tags_dataset.TagsDatasetFacet)
        assert [(t.key, t.value, t.source) for t in tags.tags or []] == [(CLASSIFICATION_KEY, "pii", "mloda")]
        assert _has_column_lineage(complete, name)
        declared = (_output(complete, name).facets or {}).get("mlodaDeclared")
        assert isinstance(declared, MlodaDeclaredDatasetFacet)
        assert declared.attributes == {}
        assert declared.conflicts == []
        assert declared._producer == _LINEAGE_PRODUCER
        root_complete = _complete(transport.events, _job(_Root))
        root_declared = (_output(root_complete, _ROOT).facets or {}).get("mlodaDeclared")
        assert isinstance(root_declared, MlodaDeclaredDatasetFacet)
        assert root_declared.attributes == {CLASSIFICATION_KEY: "pii"}

    @pytest.mark.parametrize(("feature_group", "make_options"), _NOT_MASKED_CASES)
    def test_undeclared_or_misdeclared_masking_is_ignored(
        self,
        ol_capture: tuple[OpenLineageClient, RecordingTransport],
        feature_group: type[_Derived],
        make_options: Callable[[], Options],
    ) -> None:
        client, transport = ol_capture
        name = feature_group.outputs[0]

        _run(LineageFacetsExtender(client=client), [Feature(name, options=make_options())], feature_group)

        events = _events_for(transport.events, _job(feature_group))
        assert [event.eventType for event in events] == [RunState.START, RunState.COMPLETE]
        assert [t.masking for t in _transformations(events[-1], name)] == [None]
        assert all(_run_facet(event).declaredMasking == [] for event in events)
        assert all(_run_facet(event).declaredMasking == [] for event in _events_for(transport.events, _job(_Root)))

    def test_a_forwarded_context_key_masks_only_the_declaring_step(
        self, ol_capture: tuple[OpenLineageClient, RecordingTransport]
    ) -> None:
        """propagate_context_keys copies the key onto the input feature's request, but the root only receives it
        after own-key tracking is locked, so it is never the root's own key and only the declaring step is masked."""
        client, transport = ol_capture
        name = _Derived.outputs[0]
        options = Options(context={"masking": True}, propagate_context_keys=frozenset({"masking"}))

        _run(LineageFacetsExtender(client=client), [Feature(name, options=options)], _Derived)

        derived_events = _events_for(transport.events, _job(_Derived))
        assert [t.masking for t in _transformations(derived_events[-1], name)] == [None]
        assert all(_run_facet(event).declaredMasking == [name] for event in derived_events)
        assert all(_run_facet(event).declaredMasking == [] for event in _events_for(transport.events, _job(_Root)))

    @pytest.mark.parametrize(("make_options", "top_masked"), _CONSUMER_HELD_CASES)
    def test_a_steps_own_option_counts_even_when_its_consumer_holds_it(
        self,
        ol_capture: tuple[OpenLineageClient, RecordingTransport],
        make_options: Callable[[], Options],
        top_masked: bool,
    ) -> None:
        """`_MidStep` does not declare masking itself; `_TopRequestingMaskedMid` requests it with its own fresh
        Options declaring masking, so the mid is masked regardless of what the consumer's own request holds."""
        client, transport = ol_capture
        top = _TopRequestingMaskedMid.outputs[0]
        mid = _MidStep.outputs[0]

        _run(
            LineageFacetsExtender(client=client),
            [Feature(top, options=make_options())],
            _TopRequestingMaskedMid,
            _MidStep,
        )

        mid_events = _events_for(transport.events, _job(_MidStep))
        assert [event.eventType for event in mid_events] == [RunState.START, RunState.COMPLETE]
        assert all(_run_facet(event).declaredMasking == [mid] for event in mid_events)
        assert [t.masking for t in _transformations(mid_events[-1], mid)] == [None]
        top_events = _events_for(transport.events, _job(_TopRequestingMaskedMid))
        assert all(_run_facet(event).declaredMasking == ([top] if top_masked else []) for event in top_events)

    @pytest.mark.parametrize("order", _SEVERAL_CONSUMERS_ORDERS)
    def test_several_consumers_own_key_counts_regardless_of_request_order(
        self,
        ol_capture: tuple[OpenLineageClient, RecordingTransport],
        order: tuple[type[_Derived], type[_Derived]],
    ) -> None:
        """Two consumers request the same value-equal mid feature: one owns masking through its own fresh
        Options, the other only propagates it. The merged mid request is masked in either request order."""
        client, transport = ol_capture
        mid = _MidStep.outputs[0]
        top_options = {
            _TopRequestingMaskedMid: Options(),
            _OtherTopRequestingMid: Options(context={"masking": True}, propagate_context_keys=frozenset({"masking"})),
        }
        features = [Feature(feature_group.outputs[0], options=top_options[feature_group]) for feature_group in order]

        _run(LineageFacetsExtender(client=client), features, _TopRequestingMaskedMid, _OtherTopRequestingMid, _MidStep)

        mid_events = _events_for(transport.events, _job(_MidStep))
        assert [event.eventType for event in mid_events] == [RunState.START, RunState.COMPLETE]
        assert all(_run_facet(event).declaredMasking == [mid] for event in mid_events)
        assert [t.masking for t in _transformations(mid_events[-1], mid)] == [None]

    @pytest.mark.parametrize(("sharing", "root"), _SHARING_CASES)
    def test_input_features_sharing_the_consumer_options_are_masked_by_them_too(
        self,
        ol_capture: tuple[OpenLineageClient, RecordingTransport],
        sharing: type[_SharingOptionsWithInputs],
        root: type[_Root],
    ) -> None:
        """A consumer that hands its own Options object to an input feature, or has it rebuilt as a copy for its
        option default, declares its own keys on the input too, so the root step is masked along with the consumer."""
        client, transport = ol_capture
        name = sharing.outputs[0]
        root_name = sharing.inputs[0]

        _run(
            LineageFacetsExtender(client=client),
            [Feature(name, options=Options(context={"masking": True}))],
            sharing,
            root,
        )

        root_events = _events_for(transport.events, _job(root))
        assert [event.eventType for event in root_events] == [RunState.START, RunState.COMPLETE]
        assert all(_run_facet(event).declaredMasking == [root_name] for event in root_events)
        sharing_events = _events_for(transport.events, _job(sharing))
        assert all(_run_facet(event).declaredMasking == [name] for event in sharing_events)

    def test_masking_is_declared_per_feature_within_a_step(
        self, ol_capture: tuple[OpenLineageClient, RecordingTransport]
    ) -> None:
        client, transport = ol_capture
        plain = "lineage_facets_multi_b"
        masked = [name for name in _MultiOutput.outputs if name != plain]
        features: list[Feature | str] = [Feature(name, options=Options(context={"masking": True})) for name in masked]
        features.append(Feature(plain))

        _run(LineageFacetsExtender(client=client), features, _MultiOutput)

        events = _events_for(transport.events, _job(_MultiOutput))
        assert [event.eventType for event in events] == [RunState.START, RunState.COMPLETE]
        assert all(_run_facet(event).declaredMasking == sorted(masked) for event in events)
        for name in masked:
            assert [t.masking for t in _transformations(events[-1], name)] == [None]
        assert [t.masking for t in _transformations(events[-1], plain)] == [None]

    def test_class_attribute_masks_every_feature_of_the_step_sorted(
        self, ol_capture: tuple[OpenLineageClient, RecordingTransport]
    ) -> None:
        client, transport = ol_capture

        with make_hook_context(feature_names=("zeta", "alpha"), input_features=frozenset({"src"})).activate():
            LineageFacetsExtender(client=client)(_MaskedByAttribute.calculate_feature, None, FeatureSet())

        assert all(_run_facet(event).declaredMasking == ["alpha", "zeta"] for event in transport.events)
        for name in ("alpha", "zeta"):
            assert [t.masking for t in _transformations(transport.events[-1], name)] == [None]


_DECLARED_CASES = [
    pytest.param(_SourceByDict, lambda: {"out": Options()}, {"out": "src"}, id="class dict"),
    pytest.param(_SourceByTrue, lambda: {"out": Options()}, {"out": "out"}, id="class true"),
    pytest.param(_Loading, lambda: {"out": Options(context={_SOURCE_COLUMN: "src"})}, {"out": "src"}, id="option str"),
    pytest.param(_Loading, lambda: {"out": Options(context={_SOURCE_COLUMN: True})}, {"out": "out"}, id="option true"),
    pytest.param(
        _SourceByDict,
        lambda: {"out": Options(context={_SOURCE_COLUMN: "option_src"})},
        {"out": "option_src"},
        id="option beats class dict",
    ),
    pytest.param(
        _SourceByTrue,
        lambda: {"out": Options(context={_SOURCE_COLUMN: "option_src"})},
        {"out": "option_src"},
        id="option beats class true",
    ),
    pytest.param(
        _SourceByTrue,
        lambda: {"out": Options(context={_SOURCE_COLUMN: False})},
        {"out": "out"},
        id="class true, option false falls back",
    ),
    pytest.param(
        _SourceByDict,
        lambda: {"out": _inherited_source_column_options()},
        {"out": "src"},
        id="class dict, inherited option falls back",
    ),
    pytest.param(
        _Loading,
        lambda: {
            "out": Options(context={_SOURCE_COLUMN: "src_out"}),
            "second": Options(context={_SOURCE_COLUMN: "src_second"}),
        },
        {"out": "src_out", "second": "src_second"},
        id="multi output options",
    ),
    pytest.param(
        _SourceByTwoColumnDict,
        lambda: {"out": Options(), "second": Options()},
        {"out": "src_out", "second": "src_second"},
        id="multi output class dict",
    ),
    pytest.param(
        _SourceByDict,
        lambda: {"out": Options(), "second": Options()},
        {"out": "src"},
        id="class dict names one of two",
    ),
    pytest.param(
        _SourceByDict,
        lambda: {"out": Options(), "second": Options(context={_SOURCE_COLUMN: "option_second"})},
        {"out": "src", "second": "option_second"},
        id="class dict and option on different features",
    ),
]

_NOT_DECLARED_CASES = [
    pytest.param(_Loading, lambda: Options(), id="undeclared"),
    pytest.param(_Loading, lambda: Options(group={_SOURCE_COLUMN: "src"}), id="group key"),
    pytest.param(_Loading, _inherited_source_column_options, id="inherited key"),
    pytest.param(_Loading, lambda: Options(context={_SOURCE_COLUMN: False}), id="context false"),
    pytest.param(_Loading, lambda: Options(context={_SOURCE_COLUMN: ""}), id="context empty string"),
    pytest.param(_Loading, lambda: Options(context={_SOURCE_COLUMN: 1}), id="context int"),
    pytest.param(_Loading, lambda: Options(context={_SOURCE_COLUMN: ["src"]}), id="context list"),
    pytest.param(_SourceByString, lambda: Options(), id="class attribute string"),
    pytest.param(_SourceByFalse, lambda: Options(), id="class attribute false"),
    pytest.param(_SourceByOne, lambda: Options(), id="class attribute int"),
    pytest.param(_SourceByEmptyEntry, lambda: Options(), id="class attribute empty entry"),
    pytest.param(_Loading, lambda: _written_after_lock(_SOURCE_COLUMN, "src"), id="written after own keys are locked"),
]

_EDGE_LOADS = [
    pytest.param((_LOADED,), id="one dataset"),
    pytest.param((_LOADED, _LOADED), id="same dataset twice"),
]

_NO_EDGE_LOADS = [
    pytest.param((), id="no dataset"),
    pytest.param((_LOADED, "other.csv"), id="two distinct datasets"),
    pytest.param((_LOADED, "other.csv", _LOADED), id="two distinct datasets, one repeated"),
]

_DERIVED_CASES = [
    pytest.param(_SourceByDict, lambda: {"out": Options()}, id="class attribute"),
    pytest.param(_Loading, lambda: {"out": Options(context={_SOURCE_COLUMN: "src"})}, id="own option"),
    pytest.param(_SourceByTwoColumnDict, lambda: {"out": Options(), "second": Options()}, id="multi output"),
]

_DERIVED_INPUTS = [
    pytest.param(frozenset({"b_in", "a_in"}), (_LOADED,), id="two inputs and a load"),
    pytest.param(frozenset({"a_in"}), (), id="one input, no load"),
]

_MASKED_ROOT_CASES = [
    pytest.param(_MaskedSourceByDict, lambda: Options(), None, id="class attribute"),
    pytest.param(_SourceByDict, lambda: Options(context={"masking": True}), None, id="own context option"),
    pytest.param(_SourceByDict, lambda: Options(), None, id="not masked"),
]


class TestLineageFacetsRootSourceColumns:
    """A root step gets columnLineage from its one loaded dataset only for a feature declaring its source column."""

    def test_run_all_reader_root_step_links_its_output_to_the_loaded_csv(
        self,
        ol_capture: tuple[OpenLineageClient, RecordingTransport],
        tmp_path: Path,
        caplog: pytest.LogCaptureFixture,
    ) -> None:
        client, transport = ol_capture
        path = tmp_path / "data.csv"
        path.write_text("alpha,beta\n1,2\n3,4\n", encoding="utf-8")
        options = Options(group={CsvFG.__name__: str(path)}, context={_SOURCE_COLUMN: True})

        with caplog.at_level(logging.WARNING):
            _run(
                LineageFacetsExtender(client=client, dataset_namespace="lineage-ds"),
                [Feature("alpha", options=options)],
                CsvFG,
            )

        complete = _complete(transport.events, _job(CsvFG))
        fields = _column_lineage(complete, "alpha").fields
        name = "/" + path.as_posix().lstrip("/")
        assert fields == {"alpha": _root_edge(name, "alpha", namespace="file")}
        assert _module_warnings(caplog) == []

    def test_run_all_reader_root_step_with_a_mistyped_source_column_has_no_edge_and_warns(
        self,
        ol_capture: tuple[OpenLineageClient, RecordingTransport],
        tmp_path: Path,
        caplog: pytest.LogCaptureFixture,
    ) -> None:
        """CsvFG describes columns via `column_names`, so a column absent from the header is caught."""
        client, transport = ol_capture
        path = tmp_path / "data.csv"
        path.write_text("alpha,beta\n1,2\n3,4\n", encoding="utf-8")
        options = Options(group={CsvFG.__name__: str(path)}, context={_SOURCE_COLUMN: "not_a_column"})

        with caplog.at_level(logging.WARNING):
            _run(
                LineageFacetsExtender(client=client, dataset_namespace="lineage-ds"),
                [Feature("alpha", options=options)],
                CsvFG,
            )

        complete = _complete(transport.events, _job(CsvFG))
        assert not _has_column_lineage(complete, "alpha")
        warnings = _module_warnings(caplog)
        assert len(warnings) == 1
        assert "not_a_column" in warnings[0]
        assert str(path) not in warnings[0]

    def test_run_all_data_creator_root_step_has_no_column_lineage_even_when_declared(
        self, ol_capture: tuple[OpenLineageClient, RecordingTransport]
    ) -> None:
        client, transport = ol_capture
        feature = Feature(_ROOT, options=Options(context={_SOURCE_COLUMN: True}))

        _run(LineageFacetsExtender(client=client), [feature])

        outputs = _complete(transport.events, _job(_Root)).outputs or []
        assert [output.name for output in outputs] == [_ROOT]
        assert "schema" in (outputs[0].facets or {})
        assert "columnLineage" not in (outputs[0].facets or {})

    @pytest.mark.parametrize("verified", [False, True], ids=["unverified", "verified"])
    @pytest.mark.parametrize(("feature_group", "make_options", "sources"), _DECLARED_CASES)
    def test_declared_source_column_gives_each_declared_feature_its_own_root_edge(
        self,
        ol_capture: tuple[OpenLineageClient, RecordingTransport],
        caplog: pytest.LogCaptureFixture,
        feature_group: type[_Loading],
        make_options: Callable[[], dict[str, Options]],
        sources: dict[str, str],
        verified: bool,
    ) -> None:
        options = make_options()
        # A reader describing every declared column keeps every edge unchanged; unverified keeps today's behavior.
        reader = _describing_reader(dict.fromkeys(sources.values())) if verified else None

        with caplog.at_level(logging.WARNING):
            event = _calculate_loading_step(ol_capture, feature_group, options, reader=reader)

        for name in options:
            assert "schema" in (_output(event, name).facets or {})
            if name in sources:
                assert _column_lineage(event, name).fields == {name: _root_edge(_LOADED, sources[name])}
            else:
                assert not _has_column_lineage(event, name)
        assert _STEP_LEVEL_MARKER not in Serde.to_json(event)
        assert _module_warnings(caplog) == []

    @pytest.mark.parametrize(("feature_group", "make_options"), _NOT_DECLARED_CASES)
    def test_undeclared_or_misdeclared_source_column_is_ignored(
        self,
        ol_capture: tuple[OpenLineageClient, RecordingTransport],
        feature_group: type[_Loading],
        make_options: Callable[[], Options],
    ) -> None:
        event = _calculate_loading_step(ol_capture, feature_group, {"out": make_options()})

        assert "schema" in (_output(event, "out").facets or {})
        assert not _has_column_lineage(event, "out")

    def test_a_mapped_load_identity_keeps_its_root_edge_in_the_mapped_namespace(
        self, ol_capture: tuple[OpenLineageClient, RecordingTransport], caplog: pytest.LogCaptureFixture
    ) -> None:
        with caplog.at_level(logging.WARNING):
            event = _calculate_loading_step(
                ol_capture, _SourceByDict, {"out": Options()}, loaded=("s3://bucket/data.csv",)
            )

        assert _column_lineage(event, "out").fields == {"out": _root_edge("data.csv", "src", namespace="s3://bucket")}
        assert [(i.namespace, i.name) for i in event.inputs or []] == [("s3://bucket", "data.csv")]
        assert _module_warnings(caplog) == []

    @pytest.mark.parametrize("consumer_value", ["src", "other"], ids=["consumer holds it equally", "consumer differs"])
    def test_a_source_column_the_step_declares_is_its_own_regardless_of_what_the_consumer_holds(
        self, ol_capture: tuple[OpenLineageClient, RecordingTransport], consumer_value: str
    ) -> None:
        options = {"out": Options(context={_SOURCE_COLUMN: "src"})}

        event = _calculate_loading_step(
            ol_capture, _Loading, options, consumer_options=Options(context={_SOURCE_COLUMN: consumer_value})
        )

        assert _column_lineage(event, "out").fields == {"out": _root_edge(_LOADED, "src")}

    @pytest.mark.parametrize("loaded", _EDGE_LOADS)
    def test_one_distinct_loaded_dataset_gives_an_edge(
        self, ol_capture: tuple[OpenLineageClient, RecordingTransport], loaded: tuple[str, ...]
    ) -> None:
        event = _calculate_loading_step(ol_capture, _SourceByDict, {"out": Options()}, loaded=loaded)

        assert _column_lineage(event, "out").fields == {"out": _root_edge(_LOADED, "src")}

    def test_the_context_identity_is_used_for_the_dataset_and_edge_even_when_raw_args_differ(
        self, ol_capture: tuple[OpenLineageClient, RecordingTransport]
    ) -> None:
        raw = "host=db user=u password=hunter2"
        context_identity = "SourceMatch"

        event = _calculate_loading_step(
            ol_capture, _SourceByDict, {"out": Options()}, loaded=(context_identity,), raw_args=(raw,)
        )

        assert _column_lineage(event, "out").fields == {"out": _root_edge(context_identity, "src")}
        assert (event.inputs or [])[0].name == context_identity
        assert "hunter2" not in Serde.to_json(event)

    @pytest.mark.parametrize(
        ("context_kwargs", "facet_key", "field", "expected"),
        [
            ({"data_access_identity_is_fallback": True}, "mlodaDataAccess", "identityIsFallback", True),
            (
                {"declared_attributes": {"license": "dl-de/by-2-0"}},
                "mlodaDeclared",
                "attributes",
                {"license": "dl-de/by-2-0"},
            ),
        ],
        ids=["fallback", "declared"],
    )
    def test_load_emits_its_custom_dataset_facet_with_the_enterprise_producer(
        self,
        ol_capture: tuple[OpenLineageClient, RecordingTransport],
        context_kwargs: dict[str, Any],
        facet_key: str,
        field: str,
        expected: Any,
    ) -> None:
        client, transport = ol_capture
        extender = LineageFacetsExtender(client=client, dataset_namespace="lineage-ds")

        def load() -> str:
            context = make_hook_context(hook=ExtenderHook.INPUT_DATA_LOAD, data_access_identity="str", **context_kwargs)
            with context.activate():
                assert extender(lambda *_: "loaded", "host=db") == "loaded"
            return "data"

        with make_hook_context(feature_names=("out",), output_schema=(("out", "int64"),)).activate():
            extender(_SourceByDict.calculate_feature, load, FeatureSet([Feature("out")]))

        payload = json.loads(Serde.to_json(transport.events[-1]))
        facet = payload["inputs"][0]["facets"][facet_key]
        assert facet[field] == expected
        assert type(facet[field]) is type(expected)
        assert facet["_producer"] == _LINEAGE_PRODUCER

    def test_dataset_owners_emit_the_ownership_facet_on_a_mapped_load_input(
        self, ol_capture: tuple[OpenLineageClient, RecordingTransport]
    ) -> None:
        client, transport = ol_capture
        extender = LineageFacetsExtender(
            client=client, dataset_namespace="lineage-ds", dataset_owners={("s3://bucket", "key.parquet"): "team:fraud"}
        )

        def load() -> str:
            context = make_hook_context(
                hook=ExtenderHook.INPUT_DATA_LOAD, data_access_identity="s3://bucket/key.parquet"
            )
            with context.activate():
                extender(lambda *_: "loaded")
            return "data"

        with make_hook_context(feature_names=("out",), output_schema=(("out", "int64"),)).activate():
            extender(_SourceByDict.calculate_feature, load, FeatureSet([Feature("out")]))

        dataset = (transport.events[-1].inputs or [])[0]
        facet = (dataset.facets or {}).get("ownership")
        assert isinstance(facet, ownership_dataset.OwnershipDatasetFacet)
        assert [owner.name for owner in facet.owners or []] == ["team:fraud"]

    def test_two_sources_with_equal_core_identity_but_different_raw_args_merge_into_one_dataset(
        self, ol_capture: tuple[OpenLineageClient, RecordingTransport]
    ) -> None:
        raw_one = "host=db user=u password=one"
        raw_two = "Server=x;Uid=u;Pwd=two;"
        context_identity = "SourceMatch"

        event = _calculate_loading_step(
            ol_capture,
            _SourceByDict,
            {"out": Options()},
            loaded=(context_identity, context_identity),
            raw_args=(raw_one, raw_two),
        )

        assert [i.name for i in event.inputs or []] == [context_identity]

    def test_reader_describe_columns_gets_the_raw_data_access_not_the_context_identity(
        self, ol_capture: tuple[OpenLineageClient, RecordingTransport]
    ) -> None:
        raw = "host=db user=u password=hunter2"
        context_identity = "SourceMatch"
        reader = _describing_reader({"src": None})

        event = _calculate_loading_step(
            ol_capture, _SourceByDict, {"out": Options()}, loaded=(context_identity,), raw_args=(raw,), reader=reader
        )

        assert reader.received_data_access == [raw]
        assert (event.inputs or [])[0].name == context_identity
        assert "hunter2" not in Serde.to_json(event)

    @pytest.mark.parametrize("loaded", _NO_EDGE_LOADS)
    def test_no_or_several_distinct_loaded_datasets_give_no_edge(
        self, ol_capture: tuple[OpenLineageClient, RecordingTransport], loaded: tuple[str, ...]
    ) -> None:
        event = _calculate_loading_step(ol_capture, _SourceByDict, {"out": Options()}, loaded=loaded)

        assert "schema" in (_output(event, "out").facets or {})
        assert not _has_column_lineage(event, "out")

    @pytest.mark.parametrize(("input_features", "loaded"), _DERIVED_INPUTS)
    @pytest.mark.parametrize(("feature_group", "make_options"), _DERIVED_CASES)
    def test_a_step_with_declared_inputs_keeps_the_edges_from_them_only(
        self,
        ol_capture: tuple[OpenLineageClient, RecordingTransport],
        feature_group: type[_Loading],
        make_options: Callable[[], dict[str, Options]],
        input_features: frozenset[str],
        loaded: tuple[str, ...],
    ) -> None:
        options = make_options()

        event = _calculate_loading_step(
            ol_capture, feature_group, options, loaded=loaded, input_features=input_features
        )

        description = _STEP_LEVEL_MARKER if len(options) > 1 else None
        expected = column_lineage_dataset.Fields(
            inputFields=[
                column_lineage_dataset.InputField(
                    namespace="lineage-ds",
                    name=name,
                    field=name,
                    transformations=[column_lineage_dataset.Transformation(type="DIRECT", description=description)],
                )
                for name in sorted(input_features)
            ]
        )
        for name in options:
            assert _column_lineage(event, name).fields == {name: expected}

    @pytest.mark.parametrize(("feature_group", "make_options", "masking"), _MASKED_ROOT_CASES)
    def test_declared_masking_sets_no_standard_masking_on_the_root_edge_transformation(
        self,
        ol_capture: tuple[OpenLineageClient, RecordingTransport],
        feature_group: type[_Loading],
        make_options: Callable[[], Options],
        masking: bool | None,
    ) -> None:
        event = _calculate_loading_step(ol_capture, feature_group, {"out": make_options()})

        assert [t.masking for t in _transformations(event, "out")] == [masking]
        assert _column_lineage(event, "out").fields == {"out": _root_edge(_LOADED, "src", masking)}

    def test_masking_is_declared_per_feature_on_root_edges(
        self, ol_capture: tuple[OpenLineageClient, RecordingTransport]
    ) -> None:
        options = {"out": Options(context={"masking": True}), "second": Options()}

        event = _calculate_loading_step(ol_capture, _SourceByTwoColumnDict, options)

        assert _column_lineage(event, "out").fields == {"out": _root_edge(_LOADED, "src_out")}
        assert _column_lineage(event, "second").fields == {"second": _root_edge(_LOADED, "src_second")}

    @pytest.mark.parametrize(("feature_group", "make_options", "sources"), _DECLARED_CASES)
    def test_structure_hash_includes_the_declared_source_column(
        self,
        ol_capture: tuple[OpenLineageClient, RecordingTransport],
        feature_group: type[_Loading],
        make_options: Callable[[], dict[str, Options]],
        sources: dict[str, str],
    ) -> None:
        options = make_options()

        event = _calculate_loading_step(ol_capture, feature_group, options)

        assert _run_facet(event).structureHash == _expected_loading_step_hash(
            options, source_columns=[[name, column] for name, column in sorted(sources.items())]
        )

    @pytest.mark.parametrize("loaded", _NO_EDGE_LOADS)
    def test_structure_hash_includes_the_declared_source_column_even_without_an_edge(
        self, ol_capture: tuple[OpenLineageClient, RecordingTransport], loaded: tuple[str, ...]
    ) -> None:
        options = {"out": Options()}

        event = _calculate_loading_step(ol_capture, _SourceByDict, options, loaded=loaded)

        assert _run_facet(event).structureHash == _expected_loading_step_hash(options, source_columns=[["out", "src"]])

    @pytest.mark.parametrize(("feature_group", "make_options"), _NOT_DECLARED_CASES)
    def test_structure_hash_ignores_an_undeclared_or_misdeclared_source_column(
        self,
        ol_capture: tuple[OpenLineageClient, RecordingTransport],
        feature_group: type[_Loading],
        make_options: Callable[[], Options],
    ) -> None:
        options = {"out": make_options()}

        event = _calculate_loading_step(ol_capture, feature_group, options)

        assert _run_facet(event).structureHash == _expected_loading_step_hash(options)

    @pytest.mark.parametrize(("input_features", "loaded"), _DERIVED_INPUTS)
    @pytest.mark.parametrize(("feature_group", "make_options"), _DERIVED_CASES)
    def test_structure_hash_of_a_step_with_declared_inputs_ignores_the_source_column(
        self,
        ol_capture: tuple[OpenLineageClient, RecordingTransport],
        feature_group: type[_Loading],
        make_options: Callable[[], dict[str, Options]],
        input_features: frozenset[str],
        loaded: tuple[str, ...],
    ) -> None:
        options = make_options()

        event = _calculate_loading_step(
            ol_capture, feature_group, options, loaded=loaded, input_features=input_features
        )

        assert _run_facet(event).structureHash == _expected_loading_step_hash(options, input_features=input_features)

    @pytest.mark.parametrize("described", [{}, {"other": None}], ids=["empty", "unrelated column"])
    def test_declared_source_column_missing_from_the_described_columns_gives_no_edge_and_warns(
        self,
        ol_capture: tuple[OpenLineageClient, RecordingTransport],
        caplog: pytest.LogCaptureFixture,
        described: dict[str, DataType | None],
    ) -> None:
        options = {"out": Options()}
        reader = _describing_reader(described)

        with caplog.at_level(logging.WARNING):
            event = _calculate_loading_step(ol_capture, _SourceByDict, options, reader=reader)

        assert "schema" in (_output(event, "out").facets or {})
        assert not _has_column_lineage(event, "out")
        assert _run_facet(event).structureHash == _expected_loading_step_hash(options, source_columns=[["out", "src"]])
        warnings = _module_warnings(caplog)
        assert len(warnings) == 1
        message = warnings[0]
        # No dataset identity: it may carry credentials (e.g. a keyword DSN).
        assert "LineageFacetsExtender" in message
        assert _DEFAULT_FEATURE_GROUP_CLASS in message
        assert "out" in message
        assert "src" in message
        assert _LOADED not in message

    def test_describe_columns_receives_the_load_options_so_an_option_dependent_reader_is_checked(
        self, ol_capture: tuple[OpenLineageClient, RecordingTransport], caplog: pytest.LogCaptureFixture
    ) -> None:
        def describe_columns(cls: type[_DescribingReader], match: Any, *, options: Options | None = None) -> Any:
            if options is not None and options.get("columns_key") is not None:
                return {options.get("columns_key"): None}
            return {"other": None}

        reader = type(
            "_OptionDescribingReaderCase",
            (_DescribingReader,),
            {"describe_columns": classmethod(describe_columns)},
        )

        with caplog.at_level(logging.WARNING):
            event = _calculate_loading_step(
                ol_capture, _SourceByDict, {"out": Options(group={"columns_key": "src"})}, reader=reader
            )

        assert _column_lineage(event, "out").fields == {"out": _root_edge(_LOADED, "src")}
        assert _module_warnings(caplog) == []

    def test_a_describe_columns_override_without_the_options_keyword_keeps_the_edge_unverified(
        self, ol_capture: tuple[OpenLineageClient, RecordingTransport], caplog: pytest.LogCaptureFixture
    ) -> None:
        """The extender passes options=; a pre-0.23 override raises TypeError, which counts as undescribable."""
        reader = type(
            "_LegacyDescribingReaderCase",
            (_DescribingReader,),
            {"describe_columns": classmethod(lambda cls, match: {"other": None})},
        )

        with caplog.at_level(logging.WARNING):
            event = _calculate_loading_step(ol_capture, _SourceByDict, {"out": Options()}, reader=reader)

        assert _column_lineage(event, "out").fields == {"out": _root_edge(_LOADED, "src")}
        assert _module_warnings(caplog) == []

    def test_a_load_wrapped_without_self_is_still_described_from_the_reader_class(
        self, ol_capture: tuple[OpenLineageClient, RecordingTransport], caplog: pytest.LogCaptureFixture
    ) -> None:
        """The reader comes from the context, so a wrapper that does not copy __self__ does not hide it."""
        client, transport = ol_capture
        extender = LineageFacetsExtender(client=client, dataset_namespace="lineage-ds")
        reader = _describing_reader({"other": None})
        features = FeatureSet([Feature("out")])

        def load() -> str:
            load_context = make_hook_context(
                hook=ExtenderHook.INPUT_DATA_LOAD, data_access_identity=_LOADED, reader_class=reader
            )
            with load_context.activate():
                assert extender(lambda raw, fs: reader.load_neutral(raw, fs), _LOADED, features) == "loaded"
            return "data"

        context = make_hook_context(feature_names=("out",), output_schema=(("out", "int64"),))
        with caplog.at_level(logging.WARNING):
            with context.activate():
                extender(_SourceByDict.calculate_feature, load, features)

        event = transport.events[-1]
        assert not _has_column_lineage(event, "out")
        assert len(_module_warnings(caplog)) == 1
        assert reader.describe_calls == 1

    def test_multi_output_only_the_verified_column_keeps_its_edge(
        self, ol_capture: tuple[OpenLineageClient, RecordingTransport], caplog: pytest.LogCaptureFixture
    ) -> None:
        options = {"out": Options(), "second": Options()}
        reader = _describing_reader({"src_out": None})

        with caplog.at_level(logging.WARNING):
            event = _calculate_loading_step(ol_capture, _SourceByTwoColumnDict, options, reader=reader)

        assert _column_lineage(event, "out").fields == {"out": _root_edge(_LOADED, "src_out")}
        assert not _has_column_lineage(event, "second")
        warnings = _module_warnings(caplog)
        assert len(warnings) == 1
        assert "second" in warnings[0]
        assert "src_second" in warnings[0]
        assert _DEFAULT_FEATURE_GROUP_CLASS in warnings[0]
        assert _LOADED not in warnings[0]

    @pytest.mark.parametrize("exception", _UNDESCRIBABLE_EXCEPTIONS)
    def test_a_reader_that_cannot_describe_columns_keeps_the_edge_without_a_warning(
        self,
        ol_capture: tuple[OpenLineageClient, RecordingTransport],
        caplog: pytest.LogCaptureFixture,
        exception: type[Exception],
    ) -> None:
        options = {"out": Options()}
        reader = _raising_reader(exception)

        with caplog.at_level(logging.WARNING):
            event = _calculate_loading_step(ol_capture, _SourceByDict, options, reader=reader)

        assert _column_lineage(event, "out").fields == {"out": _root_edge(_LOADED, "src")}
        assert _module_warnings(caplog) == []
        assert reader.describe_calls == 1

    @pytest.mark.parametrize("described", _MALFORMED_DESCRIBE_RESULTS)
    def test_a_malformed_describe_result_keeps_the_edge_without_a_warning(
        self, ol_capture: tuple[OpenLineageClient, RecordingTransport], caplog: pytest.LogCaptureFixture, described: Any
    ) -> None:
        """Not a mapping, or a mapping with a non-str key, counts as undescribable, just like a raising reader."""
        options = {"out": Options()}
        reader = _describing_reader(described)

        with caplog.at_level(logging.WARNING):
            event = _calculate_loading_step(ol_capture, _SourceByDict, options, reader=reader)

        assert _column_lineage(event, "out").fields == {"out": _root_edge(_LOADED, "src")}
        assert _module_warnings(caplog) == []

    @pytest.mark.parametrize(
        ("first_described", "second_described", "edge_kept"),
        [
            pytest.param({"other": None}, {"src": None}, True, id="union contains the column"),
            pytest.param({"a": None}, {"b": None}, False, id="union lacks the column"),
        ],
    )
    def test_same_identity_loaded_twice_uses_the_union_of_described_columns(
        self,
        ol_capture: tuple[OpenLineageClient, RecordingTransport],
        first_described: dict[str, DataType | None],
        second_described: dict[str, DataType | None],
        edge_kept: bool,
    ) -> None:
        readers = (_describing_reader(first_described), _describing_reader(second_described))

        event = _calculate_loading_step(
            ol_capture, _SourceByDict, {"out": Options()}, loaded=(_LOADED, _LOADED), reader=readers
        )

        if edge_kept:
            assert _column_lineage(event, "out").fields == {"out": _root_edge(_LOADED, "src")}
        else:
            assert not _has_column_lineage(event, "out")

    def test_same_identity_loaded_twice_one_undescribable_load_keeps_the_edge(
        self, ol_capture: tuple[OpenLineageClient, RecordingTransport]
    ) -> None:
        """One load can't describe at all, so the identity counts as undescribed and the edge is kept unverified."""
        readers = (_describing_reader({"other": None}), _raising_reader(NotImplementedError))

        event = _calculate_loading_step(
            ol_capture, _SourceByDict, {"out": Options()}, loaded=(_LOADED, _LOADED), reader=readers
        )

        assert _column_lineage(event, "out").fields == {"out": _root_edge(_LOADED, "src")}

    def test_describe_columns_stops_after_the_first_undescribable_load_of_an_identity(
        self, ol_capture: tuple[OpenLineageClient, RecordingTransport]
    ) -> None:
        reader = _raising_reader(NotImplementedError)

        event = _calculate_loading_step(
            ol_capture, _SourceByDict, {"out": Options()}, loaded=(_LOADED, _LOADED, _LOADED), reader=reader
        )

        assert _column_lineage(event, "out").fields == {"out": _root_edge(_LOADED, "src")}
        assert reader.describe_calls == 1

    def test_describe_columns_is_called_once_for_a_multi_output_step_sharing_one_dataset(
        self, ol_capture: tuple[OpenLineageClient, RecordingTransport]
    ) -> None:
        reader = _describing_reader({"src_out": None, "src_second": None})

        event = _calculate_loading_step(
            ol_capture, _SourceByTwoColumnDict, {"out": Options(), "second": Options()}, reader=reader
        )

        assert _column_lineage(event, "out").fields == {"out": _root_edge(_LOADED, "src_out")}
        assert _column_lineage(event, "second").fields == {"second": _root_edge(_LOADED, "src_second")}
        assert reader.describe_calls == 1

    def test_describe_columns_is_never_called_without_a_declared_source_column(
        self, ol_capture: tuple[OpenLineageClient, RecordingTransport]
    ) -> None:
        reader = _describing_reader({})

        _calculate_loading_step(ol_capture, _Loading, {"out": Options()}, reader=reader)

        assert reader.describe_calls == 0

    def test_describe_columns_is_never_called_for_a_step_with_declared_inputs(
        self, ol_capture: tuple[OpenLineageClient, RecordingTransport]
    ) -> None:
        reader = _describing_reader({"src": None})

        _calculate_loading_step(
            ol_capture,
            _SourceByDict,
            {"out": Options()},
            reader=reader,
            input_features=frozenset({"a_in"}),
        )

        assert reader.describe_calls == 0

    def test_describe_columns_is_never_called_when_several_distinct_datasets_are_loaded(
        self, ol_capture: tuple[OpenLineageClient, RecordingTransport], caplog: pytest.LogCaptureFixture
    ) -> None:
        """No single dataset can hold the edge, so describing any of them would be wasted I/O."""
        reader = _describing_reader({"src": None})

        with caplog.at_level(logging.WARNING):
            event = _calculate_loading_step(
                ol_capture, _SourceByDict, {"out": Options()}, loaded=(_LOADED, "other.csv"), reader=reader
            )

        assert not _has_column_lineage(event, "out")
        assert _module_warnings(caplog) == []
        assert reader.describe_calls == 0

    def test_describe_columns_is_never_called_when_the_calculate_call_fails_after_loading(
        self, ol_capture: tuple[OpenLineageClient, RecordingTransport]
    ) -> None:
        """No output facets are ever built on a FAIL, so describing the load would be wasted I/O."""
        client, transport = ol_capture
        extender = LineageFacetsExtender(client=client, dataset_namespace="lineage-ds")
        reader = _describing_reader({"src": None})
        features = FeatureSet([Feature("out")])

        def failing() -> str:
            load_context = make_hook_context(
                hook=ExtenderHook.INPUT_DATA_LOAD, data_access_identity=_LOADED, reader_class=reader
            )
            with load_context.activate():
                assert extender(reader.load_neutral, _LOADED, features) == "loaded"
            raise RuntimeError("boom after load")

        context = make_hook_context(feature_names=("out",), output_schema=(("out", "int64"),))
        with context.activate():
            with pytest.raises(RuntimeError, match="boom after load"):
                extender(_SourceByDict.calculate_feature, failing, features)

        assert [event.eventType for event in transport.events] == [RunState.START, RunState.FAIL]
        assert reader.describe_calls == 0

    def test_nested_calculate_is_unaffected_by_an_inner_steps_load(
        self, ol_capture: tuple[OpenLineageClient, RecordingTransport]
    ) -> None:
        """An inner calculate loading a different identity does not affect the outer step's own edge or describe call."""
        client, transport = ol_capture
        extender = LineageFacetsExtender(client=client, dataset_namespace="lineage-ds")
        outer_class = "mloda.testing.OuterFeatureGroup"
        inner_class = "mloda.testing.InnerFeatureGroup"
        outer_reader = _describing_reader({"src": None})
        inner_reader = _describing_reader({"inner_col": None})
        outer_features = FeatureSet([Feature("out")])

        def inner_body() -> str:
            inner_context = make_hook_context(
                hook=ExtenderHook.INPUT_DATA_LOAD, data_access_identity="other.csv", reader_class=inner_reader
            )
            with inner_context.activate():
                assert extender(inner_reader.load_neutral, "other.csv", FeatureSet()) == "loaded"
            return "inner"

        def outer_load() -> str:
            with make_hook_context(feature_group_class=inner_class).activate():
                extender(inner_body)
            outer_context = make_hook_context(
                hook=ExtenderHook.INPUT_DATA_LOAD, data_access_identity=_LOADED, reader_class=outer_reader
            )
            with outer_context.activate():
                assert extender(outer_reader.load_neutral, _LOADED, outer_features) == "loaded"
            return "outer"

        context = make_hook_context(
            feature_group_class=outer_class, feature_names=("out",), output_schema=(("out", "int64"),)
        )
        with context.activate():
            extender(_SourceByDict.calculate_feature, outer_load, outer_features)

        complete_by_job = {e.job.name: e for e in transport.events if e.eventType == RunState.COMPLETE}
        assert _column_lineage(complete_by_job[outer_class], "out").fields == {"out": _root_edge(_LOADED, "src")}
        assert outer_reader.describe_calls == 1
        assert inner_reader.describe_calls == 0


class TestLineageFacetsValidationRuns:
    """An overridden validator is its own nested Run carrying a dataQualityAssertions facet; a default no-op emits none."""

    def test_calculate_run_events_drops_the_validation_runs(
        self, ol_capture: tuple[OpenLineageClient, RecordingTransport]
    ) -> None:
        client, transport = ol_capture

        _run(LineageFacetsExtender(client=client), list(_PassingValidators.outputs), _PassingValidators)

        assert {event.job.name for event in _step_events(transport.events)} == {
            _job(_Root),
            _job(_PassingValidators),
            _job(_PassingValidators, f".{_VALIDATE_INPUT}"),
            _job(_PassingValidators, f".{_VALIDATE_OUTPUT}"),
        }
        assert {event.job.name for event in _calculate_run_events(transport.events)} == {
            _job(_Root),
            _job(_PassingValidators),
        }

    def test_validation_runs_carry_no_mloda_trace_even_under_an_otel_extender(
        self, ol_capture: tuple[OpenLineageClient, RecordingTransport]
    ) -> None:
        pytest.importorskip("opentelemetry.sdk.trace")
        from mloda.community.extenders.otel.otel_extender import OtelExtender
        from mloda.testing.extenders.otel import make_span_capture

        client, transport = ol_capture
        provider, _ = make_span_capture()
        extender = LineageFacetsExtender(client=client)

        mloda.run_all(
            list(_PassingValidators.outputs),
            compute_frameworks=[PyArrowTable],
            plugin_collector=PluginCollector.enabled_feature_groups({_Root, _PassingValidators}),
            function_extender={OtelExtender(tracer_provider=provider), extender},
        )

        validation_events = [e for e in transport.events if e.job.name.endswith(_VALIDATION_JOB_SUFFIXES)]
        assert validation_events
        for event in validation_events:
            assert "mlodaTrace" not in (event.run.facets or {})
            assert "mlodaStep" not in (event.run.facets or {})

    def test_default_validators_emit_no_validation_run(
        self, ol_capture: tuple[OpenLineageClient, RecordingTransport]
    ) -> None:
        client, transport = ol_capture

        _run(LineageFacetsExtender(client=client), ["lineage_facets_derived"], _Derived)

        assert [event.job.name for event in transport.events] == [_job(_Root)] * 2 + [_job(_Derived)] * 2

    def test_only_an_overridden_validator_emits_a_run(
        self, ol_capture: tuple[OpenLineageClient, RecordingTransport]
    ) -> None:
        client, transport = ol_capture

        _run(LineageFacetsExtender(client=client), list(_InputValidatorOnly.outputs), _InputValidatorOnly)

        validation_jobs = {
            event.job.name for event in transport.events if event.job.name.endswith(_VALIDATION_JOB_SUFFIXES)
        }
        assert validation_jobs == {_job(_InputValidatorOnly, f".{_VALIDATE_INPUT}")}

    @pytest.mark.parametrize("method", [_VALIDATE_INPUT, _VALIDATE_OUTPUT])
    def test_passing_validator_emits_a_nested_run_with_a_passing_assertion_per_feature(
        self, ol_capture: tuple[OpenLineageClient, RecordingTransport], method: str
    ) -> None:
        client, transport = ol_capture
        extender = LineageFacetsExtender(client=client, job_namespace="lineage-jobs", dataset_namespace="lineage-ds")
        validated = {_VALIDATE_INPUT: [_ROOT_A, _ROOT_B], _VALIDATE_OUTPUT: sorted(_PassingValidators.outputs)}

        _run(extender, list(_PassingValidators.outputs), _PassingValidators)

        run_events = _events_for(transport.events, _job(_PassingValidators, f".{method}"))
        assert [event.eventType for event in run_events] == [RunState.START, RunState.COMPLETE]
        start, complete = run_events
        root_run_id = _root_run_id(transport.events)
        calculate_run_id = _events_for(transport.events, _job(_PassingValidators))[0].run.runId
        assert start.run.runId == complete.run.runId
        assert start.run.runId not in {root_run_id, calculate_run_id}
        for event in run_events:
            assert event.job.namespace == "lineage-jobs"
            assert _parent_run_id(event) == root_run_id
            assert (_parent(event).job.namespace, _parent(event).job.name) == ("lineage-jobs", "mloda.run_all")
        assert start.inputs == []
        datasets = complete.inputs or []
        assert sorted((dataset.namespace, dataset.name) for dataset in datasets) == [
            ("lineage-ds", name) for name in validated[method]
        ]
        assert all(_assertions(dataset) == [(method, True)] for dataset in datasets)

    def test_input_validation_falls_back_to_feature_names_without_declared_inputs(
        self, ol_capture: tuple[OpenLineageClient, RecordingTransport]
    ) -> None:
        client, transport = ol_capture
        context = make_hook_context(
            hook=ExtenderHook.VALIDATE_INPUT_FEATURE,
            feature_group_class=_job(_PassingValidators),
            feature_names=("y", "x"),
            input_features=None,
        )

        with context.activate():
            LineageFacetsExtender(client=client)(_PassingValidators.validate_input_features, None, FeatureSet())

        complete = transport.events[-1]
        assert complete.eventType == RunState.COMPLETE
        assert sorted(dataset.name for dataset in complete.inputs or []) == ["x", "y"]
        assert all(_assertions(dataset) == [(_VALIDATE_INPUT, True)] for dataset in complete.inputs or [])

    @pytest.mark.parametrize(
        ("hook", "feature_group", "method"),
        [
            (ExtenderHook.VALIDATE_INPUT_FEATURE, _PassingValidators.validate_input_features, _VALIDATE_INPUT),
            (ExtenderHook.VALIDATE_OUTPUT_FEATURE, _PassingValidators.validate_output_features, _VALIDATE_OUTPUT),
        ],
        ids=["input", "output"],
    )
    def test_record_tenant_puts_the_tenant_facet_on_validator_runs_never_the_principal(
        self,
        ol_capture: tuple[OpenLineageClient, RecordingTransport],
        hook: ExtenderHook,
        feature_group: Any,
        method: str,
    ) -> None:
        client, transport = ol_capture
        principal = "principal-never-exported-xyz"
        context = make_hook_context(
            hook=hook,
            feature_group_class=_job(_PassingValidators),
            feature_names=("x",),
            input_features=None,
            tenant_id="tenant-a",
            project_id="project-b",
            principal=principal,
        )

        with verified_context(tenant_id="tenant-a", project_id="project-b", principal=principal):
            with context.activate():
                LineageFacetsExtender(client=client, record_tenant=True)(feature_group, None, FeatureSet())

        assert transport.events
        for event in transport.events:
            facet = json.loads(Serde.to_json(event))["run"]["facets"]["mlodaTenant"]
            assert (facet["tenantId"], facet["projectId"]) == ("tenant-a", "project-b")
            assert principal not in Serde.to_json(event)

    @pytest.mark.parametrize(
        ("hook", "feature_group"),
        [
            (ExtenderHook.VALIDATE_INPUT_FEATURE, _PassingValidators.validate_input_features),
            (ExtenderHook.VALIDATE_OUTPUT_FEATURE, _PassingValidators.validate_output_features),
        ],
        ids=["input", "output"],
    )
    def test_record_option_hashes_puts_the_twin_facet_on_validator_runs(
        self, ol_capture: tuple[OpenLineageClient, RecordingTransport], hook: ExtenderHook, feature_group: Any
    ) -> None:
        client, transport = ol_capture
        context = make_hook_context(
            hook=hook,
            feature_group_class=_job(_PassingValidators),
            feature_names=("x",),
            input_features=None,
            twin_key="0123456789ab",
        )

        with context.activate():
            LineageFacetsExtender(client=client, record_option_hashes=True)(feature_group, None, FeatureSet())

        assert [event.eventType for event in transport.events] == [RunState.START, RunState.COMPLETE]
        for event in transport.events:
            assert json.loads(Serde.to_json(event))["run"]["facets"]["mlodaTwin"]["twinKey"] == "0123456789ab"

    @pytest.mark.parametrize(
        ("feature_group", "method"),
        [(_FailingInputValidator, _VALIDATE_INPUT), (_FailingOutputValidator, _VALIDATE_OUTPUT)],
        ids=["input", "output"],
    )
    def test_failing_validator_ends_in_fail_reraises_and_never_leaks_the_message(
        self,
        ol_capture: tuple[OpenLineageClient, RecordingTransport],
        feature_group: type[_Derived],
        method: str,
    ) -> None:
        client, transport = ol_capture

        with pytest.raises(ValueError, match=_ROW_VALUE_MARKER):
            _run(LineageFacetsExtender(client=client), list(feature_group.outputs), feature_group)

        run_events = _events_for(transport.events, _job(feature_group, f".{method}"))
        assert [event.eventType for event in run_events] == [RunState.START, RunState.FAIL]
        assert all(_parent_run_id(event) == _root_run_id(transport.events) for event in run_events)
        datasets = run_events[-1].inputs or []
        assert datasets
        assert all(_assertions(dataset) == [(method, False)] for dataset in datasets)
        for event in transport.events:
            assert _ROW_VALUE_MARKER not in Serde.to_json(event)

    def test_interrupted_validator_ends_in_abort_and_propagates(
        self, ol_capture: tuple[OpenLineageClient, RecordingTransport]
    ) -> None:
        client, transport = ol_capture
        context = make_hook_context(
            hook=ExtenderHook.VALIDATE_OUTPUT_FEATURE,
            feature_group_class=_job(_InterruptedValidator),
            feature_names=("out",),
            run_id=str(uuid.uuid4()),
        )

        with context.activate():
            with pytest.raises(_Interrupt):
                LineageFacetsExtender(client=client)(_InterruptedValidator.validate_output_features, None, FeatureSet())

        assert [event.eventType for event in transport.events] == [RunState.START, RunState.ABORT]
        datasets = transport.events[-1].inputs or []
        assert [dataset.name for dataset in datasets] == ["out"]
        assert _assertions(datasets[0]) == [(_VALIDATE_OUTPUT, False)]
        for event in transport.events:
            assert _ROW_VALUE_MARKER not in Serde.to_json(event)

    @pytest.mark.parametrize("hook", [ExtenderHook.VALIDATE_INPUT_FEATURE, ExtenderHook.VALIDATE_OUTPUT_FEATURE])
    def test_bare_validator_hook_call_passes_through_without_events(
        self, ol_capture: tuple[OpenLineageClient, RecordingTransport], hook: ExtenderHook
    ) -> None:
        client, transport = ol_capture

        with make_hook_context(hook=hook).activate():
            assert LineageFacetsExtender(client=client)(lambda: 42) == 42

        assert transport.events == []


class TestLineageFacetsRunFacet:
    """The custom `mloda` run facet: declared masking plus a deterministic structure hash."""

    def test_record_option_hashes_puts_the_twin_facet_on_calculate_runs(
        self, ol_capture: tuple[OpenLineageClient, RecordingTransport]
    ) -> None:
        client, transport = ol_capture

        with make_hook_context(twin_key="0123456789ab").activate():
            LineageFacetsExtender(client=client, record_option_hashes=True)(lambda: None)

        assert [event.eventType for event in transport.events] == [RunState.START, RunState.COMPLETE]
        for event in transport.events:
            assert json.loads(Serde.to_json(event))["run"]["facets"]["mlodaTwin"]["twinKey"] == "0123456789ab"

    @pytest.mark.parametrize("plugin_version", ["2.5.0", None])
    def test_present_on_start_and_terminal_events_with_the_context_values_on_mloda_step(
        self, ol_capture: tuple[OpenLineageClient, RecordingTransport], plugin_version: str | None
    ) -> None:
        client, transport = ol_capture
        run_id = str(uuid.uuid4())
        context = make_hook_context(
            run_id=run_id,
            feature_group_version="7",
            plugin_version=plugin_version,
            compute_framework_name="MyFramework",
            feature_names=("beta", "alpha"),
            input_features=frozenset({"src"}),
        )

        with context.activate():
            LineageFacetsExtender(client=client)(lambda: None)

        assert [event.eventType for event in transport.events] == [RunState.START, RunState.COMPLETE]
        for event in transport.events:
            facet = _run_facet(event)
            assert facet.declaredMasking == []
            assert _parent_run_id(event) == run_id
            facets = json.loads(Serde.to_json(event))["run"]["facets"]
            assert set(facets["mloda"]) == {"_producer", "_schemaURL", "declaredMasking", "structureHash"}
            assert facets["mloda"]["structureHash"] == facet.structureHash
            assert facets["mlodaStep"]["featureGroupVersion"] == "7"
            assert facets["mlodaStep"]["computeFramework"] == "MyFramework"
            if plugin_version is None:
                assert "pluginVersion" not in facets["mlodaStep"]
            else:
                assert facets["mlodaStep"]["pluginVersion"] == plugin_version
        assert _run_facet(transport.events[0]).structureHash == _run_facet(transport.events[1]).structureHash

    def test_present_on_the_fail_event(self, ol_capture: tuple[OpenLineageClient, RecordingTransport]) -> None:
        client, transport = ol_capture

        def failing() -> None:
            raise RuntimeError("calculate boom")

        with make_hook_context().activate():
            with pytest.raises(RuntimeError, match="calculate boom"):
                LineageFacetsExtender(client=client)(failing)

        assert [event.eventType for event in transport.events] == [RunState.START, RunState.FAIL]
        assert _run_facet(transport.events[0]).structureHash == _run_facet(transport.events[1]).structureHash

    def test_unresolved_version_and_framework_are_omitted_never_the_string_none(
        self, ol_capture: tuple[OpenLineageClient, RecordingTransport]
    ) -> None:
        client, transport = ol_capture

        extender = LineageFacetsExtender(client=client)
        with make_hook_context(
            feature_group_class=None, feature_group_version=None, compute_framework_name=None
        ).activate():
            extender(lambda: None)
        validator_context = make_hook_context(
            hook=ExtenderHook.VALIDATE_INPUT_FEATURE,
            feature_group_class=None,
            feature_group_version=None,
            compute_framework_name=None,
            feature_names=("x",),
        )
        with validator_context.activate():
            extender(_PassingValidators.validate_input_features, None, FeatureSet())

        assert transport.events
        for event in _calculate_run_events(transport.events):
            facets = json.loads(Serde.to_json(event))["run"]["facets"]
            assert not {"featureGroupVersion", "pluginVersion", "computeFramework"} & set(facets["mloda"])
            assert "featureGroupVersion" not in facets["mlodaStep"]
            assert "computeFramework" not in facets["mlodaStep"]
        for event in transport.events:
            assert "None" not in Serde.to_json(event)
            assert "None" not in event.job.name

    def test_schema_url_names_the_module_at_the_installed_release_tag(self) -> None:
        url = MlodaRunFacet._get_schema()
        version = importlib.metadata.version("mloda-enterprise")
        module_path = MlodaRunFacet.__module__.replace(".", "/") + ".py"
        expected = f"https://github.com/mloda-ai/mloda-registry/blob/{version}/{module_path}"
        repo_root = Path(__file__).resolve().parents[5]

        assert (repo_root / module_path).is_file()
        assert url.startswith("https://")
        assert "mloda/enterprise/extenders/lineage" in url
        assert url != "https://openlineage.io/spec/2-0-2/OpenLineage.json#/$defs/RunFacet"
        assert url == expected
        assert "/blob/main/" not in url

    def test_structure_hash_is_the_sha256_of_the_canonical_structure(self) -> None:
        actual = _structure_hash(
            feature_group_class="pkg.Fg",
            feature_group_version="v3",
            plugin_version="1.2.3",
            compute_framework_name="PyArrowTable",
            feature_names=("b", "a"),
            input_features=frozenset({"y", "x", "z"}),
        )

        assert re.fullmatch(r"[0-9a-f]{64}", actual)
        assert actual == _expected_structure_hash(
            feature_group_class="pkg.Fg",
            feature_group_version="v3",
            plugin_version="1.2.3",
            compute_framework="PyArrowTable",
            feature_names=["a", "b"],
            input_features=["x", "y", "z"],
            masked_features=[],
        )
        assert actual == "1aa6899e9e54c2423cc91db39e491c3e2d1cf05e15a4bc31234bfd474a5735e8"

    def test_structure_hash_includes_the_declared_masking(self) -> None:
        actual = _structure_hash(
            _MaskedByAttribute.calculate_feature,
            (None, FeatureSet()),
            feature_group_class="pkg.Fg",
            feature_group_version="1",
            plugin_version=None,
            compute_framework_name="PyArrowTable",
            feature_names=("b", "a"),
            input_features=frozenset({"src"}),
        )

        assert actual == _expected_structure_hash(
            feature_group_class="pkg.Fg",
            feature_group_version="1",
            plugin_version=None,
            compute_framework="PyArrowTable",
            feature_names=["a", "b"],
            input_features=["src"],
            masked_features=["a", "b"],
        )

    def test_structure_hash_ignores_run_identity(self) -> None:
        first = _structure_hash(run_id=str(uuid.uuid4()), tenant_id="tenant-1", principal="alice", worker_index=0)
        second = _structure_hash(run_id=str(uuid.uuid4()), tenant_id="tenant-2", principal="bob", worker_index=3)

        assert first == second

    def test_structure_hash_is_stable_across_run_all_runs(self) -> None:
        def start_hashes() -> dict[str, str]:
            client, transport = make_recording_client()
            _run(LineageFacetsExtender(client=client), ["lineage_facets_derived"], _Derived)
            return {
                event.job.name: _run_facet(event).structureHash
                for event in transport.events
                if event.eventType == RunState.START and event.job.name != "mloda.run_all"
            }

        first, second = start_hashes(), start_hashes()

        assert set(first) == {_job(_Root), _job(_Derived)}
        assert first == second
        assert first[_job(_Root)] != first[_job(_Derived)]

    @pytest.mark.parametrize(
        ("field", "changed"),
        [
            ("feature_group_class", "pkg.Other"),
            ("feature_group_version", "2"),
            ("plugin_version", "1.0.1"),
            ("compute_framework_name", "PandasDataFrame"),
            ("feature_names", ("out", "extra")),
            ("input_features", frozenset({"src", "extra_src"})),
        ],
    )
    def test_structure_hash_differs_when_the_structure_differs(self, field: str, changed: Any) -> None:
        base: dict[str, Any] = {
            "feature_group_class": "pkg.Fg",
            "feature_group_version": "1",
            "plugin_version": "1.0.0",
            "compute_framework_name": "PyArrowTable",
            "feature_names": ("out",),
            "input_features": frozenset({"src"}),
        }

        assert _structure_hash(**base) != _structure_hash(**{**base, field: changed})

    def test_structure_hash_differs_when_a_feature_is_masked(self) -> None:
        context: dict[str, Any] = {"feature_names": ("out",), "input_features": frozenset({"src"})}

        unmasked = _structure_hash(**context)
        masked = _structure_hash(_MaskedByAttribute.calculate_feature, (None, FeatureSet()), **context)

        assert unmasked != masked


class TestLineageFacetsProducer:
    """Every event and every facet the class builds carries the extender's own producer."""

    @pytest.mark.parametrize(
        ("extender_class", "producer"),
        [(LineageFacetsExtender, _LINEAGE_PRODUCER), (_CustomProducerLineageExtender, _CUSTOM_PRODUCER)],
        ids=["default", "custom"],
    )
    def test_every_event_and_facet_uses_the_extender_producer(
        self,
        ol_capture: tuple[OpenLineageClient, RecordingTransport],
        extender_class: type[LineageFacetsExtender],
        producer: str,
    ) -> None:
        client, transport = ol_capture

        _run(extender_class(client=client), list(_PassingValidators.outputs), _PassingValidators)

        assert extender_class.producer == producer
        assert transport.events
        assert all(event.producer == producer for event in transport.events)
        facets = [facet for event in transport.events for facet in _own_facet_producers(event)]
        assert {key for key, _ in facets} >= {"parent", "mloda", "schema", "columnLineage", "dataQualityAssertions"}
        assert {facet_producer for _, facet_producer in facets} == {producer}

    def test_extender_builds_only_on_the_community_subclass_seams(self) -> None:
        assert_openlineage_extender_seams(LineageFacetsExtender, OpenLineageExtender)

    def test_orchestrator_parent_is_on_the_root_run_and_the_step_root(self) -> None:
        client, transport = make_recording_client()
        parent_run_id = "00000000-0000-4000-8000-00000000000a"
        root_run_id = "00000000-0000-4000-8000-00000000000b"

        _run(
            LineageFacetsExtender(
                client=client,
                parent_id=f"airflow/dag.task/{parent_run_id}",
                root_parent_id=f"airflow/dag/{root_run_id}",
            ),
            list(_PassingValidators.outputs),
            _PassingValidators,
        )

        events = list(transport.events)
        (root_start,) = [e for e in events if e.job.name == "mloda.run_all" and e.eventType == RunState.START]
        root_parent = _parent(root_start)
        assert root_parent.run.runId == parent_run_id
        assert (root_parent.job.namespace, root_parent.job.name) == ("airflow", "dag.task")
        for parent in (root_parent, _parent(_events_for(events, _job(_Root))[0])):
            assert parent.root is not None
            assert parent.root.run.runId == root_run_id
            assert (parent.root.job.namespace, parent.root.job.name) == ("airflow", "dag")


class TestLineageFacetsBareCalls:
    """A bare callable under a HookContext without a FeatureSet must never break a facet builder."""

    def test_bare_calculate_call_builds_every_facet_without_a_feature_set(
        self, ol_capture: tuple[OpenLineageClient, RecordingTransport], caplog: pytest.LogCaptureFixture
    ) -> None:
        client, transport = ol_capture

        with caplog.at_level(logging.WARNING):
            with make_hook_context(feature_names=("out",), input_features=frozenset({"src"})).activate():
                assert LineageFacetsExtender(client=client)(lambda: None) is None

        assert [event.eventType for event in transport.events] == [RunState.START, RunState.COMPLETE]
        assert all(_run_facet(event).declaredMasking == [] for event in transport.events)
        assert [t.masking for t in _transformations(transport.events[-1], "out")] == [None]
        assert [record for record in caplog.records if record.levelno >= logging.WARNING] == []
