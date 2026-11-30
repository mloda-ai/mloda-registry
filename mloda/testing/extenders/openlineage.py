"""In-memory OpenLineage transport capture plus a contract mixin for extenders that emit RunEvents."""

from __future__ import annotations

import ast
import importlib.metadata
import inspect
import json
import logging
import os
import pickle  # nosec
import sys
import textwrap
import threading
import uuid
from collections.abc import Callable, Iterable, Iterator
from contextlib import AbstractContextManager, contextmanager
from pathlib import Path
from typing import Any
from unittest.mock import patch
from uuid import UUID

import pyarrow as pa
import pytest
from mloda.steward import CompositeExtender, Extender, ExtenderHook, HookContext, verified_context
from openlineage.client.client import Event, OpenLineageClient
from openlineage.client.event_v2 import InputDataset, OutputDataset, RunEvent, RunState
from openlineage.client.facet_v2 import parent_run
from openlineage.client.serde import Serde
from openlineage.client.transport.file import FileConfig
from openlineage.client.transport.transport import Config, Transport

from mloda.testing.extenders.contract import ExtenderContractTestMixin
from mloda.testing.extenders.hook_context import make_hook_context
from mloda.testing.extenders.runners import (
    failing_feature_group,
    prepare_value_int,
    run_csv_feature,
    run_failing_feature,
    run_two_features,
)


class RecordingTransport(Transport):
    """Records every emitted RunEvent in memory instead of sending it anywhere."""

    kind = "recording"
    config_class = Config

    def __init__(self, config: Config | None = None) -> None:
        self.events: list[RunEvent] = []
        self.close_calls = 0

    def emit(self, event: Event) -> None:
        if not isinstance(event, RunEvent):
            raise TypeError(f"RecordingTransport only records RunEvent, got {type(event).__name__}")
        self.events.append(event)

    def close(self, timeout: float = -1.0) -> bool:
        self.close_calls += 1
        return True


class _SharedCaptureTransport(RecordingTransport):
    """Records into class state so a transport rebuilt by unpickling still appends to the list
    `injected_sink_capture()` returns."""

    kind = "shared-capture"
    captured: list[RunEvent] = []

    def emit(self, event: Event) -> None:
        if not isinstance(event, RunEvent):
            raise TypeError(f"_SharedCaptureTransport only records RunEvent, got {type(event).__name__}")
        type(self).captured.append(event)


class LockHoldingTransport(Transport):
    """A Transport whose lock attribute cannot survive plain pickling. Records emitted events, though
    a worker-side copy's events live only in the worker's own memory and are never visible here."""

    kind = "lock-holding"
    config_class = Config

    def __init__(self) -> None:
        self.lock = threading.Lock()
        self.events: list[Event] = []

    def emit(self, event: Event) -> None:
        self.events.append(event)


def _event_type_line(owner: str, event: Event) -> str | None:
    """The one line a file-backed transport appends per emitted event's type; None means nothing to
    write (event.eventType unset). Shared by FileTransport and BufferingFileTransport so both reject
    a non-RunEvent and skip an eventType-less event identically."""
    if not isinstance(event, RunEvent):
        raise TypeError(f"{owner} only records RunEvent, got {type(event).__name__}")
    if event.eventType is None:
        return None
    return f"{event.eventType.value}\n"


class FileTransport(Transport):
    """Appends one line per emitted event's type to marker_path, so an event can be observed from
    inside a real spawned worker process."""

    kind = "file-transport"
    config_class = Config

    def __init__(self, marker_path: Path) -> None:
        self._marker_path = marker_path

    def emit(self, event: Event) -> None:
        line = _event_type_line(type(self).__name__, event)
        if line is None:
            return
        with open(self._marker_path, "a", encoding="utf-8") as handle:
            handle.write(line)


class BufferingFileTransport(Transport):
    """Buffers each emitted event's type in memory and appends it to marker_path only on close(), so
    a marker only exists once close() actually ran with something to write (proving a worker's
    graceful-exit flush drained real buffered content, not merely that close() was called)."""

    kind = "buffering-file-transport"
    config_class = Config

    def __init__(self, marker_path: Path) -> None:
        self._marker_path = marker_path
        self._buffer: list[str] = []

    def emit(self, event: Event) -> None:
        line = _event_type_line(type(self).__name__, event)
        if line is None:
            return
        self._buffer.append(line)

    def close(self, timeout: float = -1.0) -> bool:
        if not self._buffer:
            return True
        with open(self._marker_path, "a", encoding="utf-8") as handle:
            for line in self._buffer:
                handle.write(line)
        self._buffer = []
        return True


class _PidTaggedFileTransport(Transport):
    """Like FileTransport, but tags each line with the emitting pid to prove a spawned worker (not
    the parent) emitted; selected via OPENLINEAGE__TRANSPORT__TYPE for a lazily-built client."""

    kind = "pid-tagged-file"
    config_class = FileConfig

    def __init__(self, config: FileConfig) -> None:
        self._marker_path = Path(config.log_file_path)

    def emit(self, event: Event) -> None:
        if not isinstance(event, RunEvent):
            raise TypeError(f"_PidTaggedFileTransport only records RunEvent, got {type(event).__name__}")
        if event.eventType is None:
            return
        with open(self._marker_path, "a", encoding="utf-8") as handle:
            handle.write(f"{os.getpid()}:{event.eventType.value}\n")


@contextmanager
def _injected_sink_capture() -> Iterator[list[Any]]:
    """Every RecordingTransport built by make_recording_client() during this context is a _SharedCaptureTransport."""
    _SharedCaptureTransport.captured = []
    with patch("mloda.testing.extenders.openlineage.RecordingTransport", _SharedCaptureTransport):
        yield _SharedCaptureTransport.captured


def make_recording_client() -> tuple[OpenLineageClient, RecordingTransport]:
    """An OpenLineageClient wired to a fresh RecordingTransport. OPENLINEAGE_DISABLED and any
    config-file or env-declared filters are cleared for the constructor call, since
    OpenLineageClient otherwise swaps in its own noop transport or drops events before the
    recording transport sees them."""
    transport = RecordingTransport()
    with patch.dict(os.environ):
        os.environ.pop("OPENLINEAGE_DISABLED", None)
        os.environ.pop("OPENLINEAGE_CONFIG", None)
        for key in [name for name in os.environ if name.startswith("OPENLINEAGE__")]:
            os.environ.pop(key, None)
        client = OpenLineageClient(transport=transport)
    if client.transport is not transport:
        raise RuntimeError("OPENLINEAGE_DISABLED swapped the recording transport for a noop one")
    return client, transport


@contextmanager
def _client_init_resolution_spy() -> Iterator[list[Any]]:
    """Forces a fresh RecordingTransport so the SDK-defaults path never hits the network."""
    calls: list[Any] = []
    original_init = OpenLineageClient.__init__
    signature = inspect.signature(original_init)

    def spy_init(self: OpenLineageClient, *args: Any, **kwargs: Any) -> None:
        bound = signature.bind_partial(self, *args, **kwargs)
        if bound.arguments.get("transport") is None:
            transport = RecordingTransport()
            calls.append(transport)
            bound.arguments["transport"] = transport
        original_init(*bound.args, **bound.kwargs)

    with patch.object(OpenLineageClient, "__init__", spy_init):
        yield calls


def _collect_values_for_key(obj: Any, key: str) -> list[Any]:
    """Recursively collect every value stored under `key` anywhere in a nested dict/list structure."""
    found: list[Any] = []
    if isinstance(obj, dict):
        for k, v in obj.items():
            if k == key:
                found.append(v)
            found.extend(_collect_values_for_key(v, key))
    elif isinstance(obj, list):
        for item in obj:
            found.extend(_collect_values_for_key(item, key))
    return found


ROOT_JOB_NAME = "mloda.run_all"


def _expected_step_run_id(
    run_id: str | None, job_name: str, feature_names: Iterable[str], compute_framework_name: str | None, step_uuid: UUID
) -> str:
    """The step RunEvent runId: uuid5 of the root run id over the step key."""
    key = json.dumps([job_name, sorted(feature_names), compute_framework_name, str(step_uuid)])
    return str(uuid.uuid5(uuid.UUID(str(run_id)), key))


class _CalculateContextProbe(Extender):
    """Records the HookContext of every calculate step it wraps, so a test can derive the expected step run ids."""

    def __init__(self) -> None:
        self.raise_on_error = False
        self.priority = 200
        self.contexts: list[HookContext] = []

    def wraps(self) -> set[ExtenderHook]:
        return {ExtenderHook.FEATURE_GROUP_CALCULATE_FEATURE}

    def __call__(self, func: Any, *args: Any, **kwargs: Any) -> Any:
        context = HookContext.current()
        if context is not None:
            self.contexts.append(context)
        return func(*args, **kwargs)


def _root_events(events: list[RunEvent]) -> list[RunEvent]:
    return [event for event in events if event.job.name == ROOT_JOB_NAME]


def _run_facet(event: RunEvent, name: str) -> dict[str, Any] | None:
    payload = json.loads(Serde.to_json(event))
    facet: dict[str, Any] | None = ((payload.get("run") or {}).get("facets") or {}).get(name)
    return facet


def _mloda_plan_field(event: RunEvent, name: str) -> Any:
    return (_run_facet(event, "mlodaPlan") or {}).get(name)


class OpenLineageExtenderTestMixin(ExtenderContractTestMixin, suite_base=True):
    """Contract for OpenLineage-emitting extenders. Host provides extender_class and make_openlineage_extender."""

    def make_openlineage_extender(self, client: OpenLineageClient, *, raise_on_error: bool | None = None) -> Extender:
        raise NotImplementedError(f"{type(self).__name__} must provide make_openlineage_extender")

    @classmethod
    def raise_on_error_default(cls) -> bool:
        return False

    @classmethod
    def emits_schema_facets(cls) -> bool:
        """True when the host attaches a schema facet to output datasets; default False."""
        return False

    @classmethod
    def has_backend_sink(cls) -> bool:
        return True

    def ambient_sink_environment(self) -> AbstractContextManager[Any]:
        return patch.dict(os.environ, {"OPENLINEAGE_URL": "http://poisoned.invalid"})

    def sink_resolution_spy(self) -> AbstractContextManager[list[Any]]:
        return _client_init_resolution_spy()

    def ambient_sink_captured(self, spy: list[Any]) -> list[Any] | None:
        return [event for transport in spy for event in transport.events]

    @classmethod
    def supports_pickled_sink_capture(cls) -> bool:
        return True

    def injected_sink_capture(self) -> AbstractContextManager[list[Any]]:
        return _injected_sink_capture()

    def make_injected_and_sdk_defaults_extender(self) -> Extender:
        client, _ = make_recording_client()
        return self.extender_class()(client=client, use_sdk_defaults=True)  # type: ignore[call-arg]

    @classmethod
    def injected_and_sdk_defaults_sink_survives_pickling(cls) -> bool:
        """make_recording_client()'s RecordingTransport-backed client is picklable, so the injected
        client here survives pickling intact and the copy keeps using it directly."""
        return True

    def make_extender(self, *, raise_on_error: bool | None = None) -> Extender:
        client, _ = make_recording_client()
        return self.make_openlineage_extender(client, raise_on_error=raise_on_error)

    def make_extender_with_sink_probe(self) -> tuple[Extender, Callable[[], Any]]:
        client, transport = make_recording_client()
        extender = self.make_openlineage_extender(client)
        return extender, lambda: [event.eventType.value for event in transport.events if event.eventType is not None]

    def make_extender_with_identity_probe(self) -> tuple[Extender, Callable[[], tuple[list[str], str]]] | None:
        client, transport = make_recording_client()
        extender = self.make_openlineage_extender(client)

        def probe() -> tuple[list[str], str]:
            events = self.calculate_run_events(transport.events)
            names = {dataset.name for event in events for dataset in event.inputs or []}
            return sorted(names), "".join(Serde.to_json(event) for event in transport.events)

        return extender, probe

    def sink_probe_expected_content(self) -> set[str] | None:
        return {"START", "COMPLETE"}

    def calculate_run_events(self, events: list[RunEvent]) -> list[RunEvent]:
        """The events of the calculate runs only: drops the parent run's events (job ROOT_JOB_NAME); override to
        drop the events of any other run the host emits."""
        return [event for event in events if event.job.name != ROOT_JOB_NAME]

    def own_failure(self) -> AbstractContextManager[Any]:
        return patch.object(OpenLineageClient, "emit", side_effect=RuntimeError("openlineage instrumentation boom"))

    def make_unpicklable_sink_extender(self) -> Extender:
        client = OpenLineageClient(transport=LockHoldingTransport())
        return self.make_openlineage_extender(client)

    @classmethod
    def supports_unpicklable_sink_degrade(cls) -> bool:
        return True

    @classmethod
    def sink_noun(cls) -> str | None:
        return "client"

    def test_openlineage_no_ambient_context_emits_nothing(self) -> None:
        client, transport = make_recording_client()
        extender = self.make_openlineage_extender(client)
        calls = 0

        def func() -> int:
            nonlocal calls
            calls += 1
            return 42

        result = extender(func)

        assert result == 42
        assert calls == 1
        assert transport.events == []

    def test_openlineage_success_emits_start_then_complete(self) -> None:
        client, transport = make_recording_client()
        extender = self.make_openlineage_extender(client)

        with make_hook_context(hook=ExtenderHook.FEATURE_GROUP_CALCULATE_FEATURE).activate():
            extender(lambda: None)

        assert len(transport.events) == 2
        assert transport.events[0].eventType == RunState.START
        assert transport.events[1].eventType == RunState.COMPLETE

    def test_openlineage_start_event_precedes_wrapped_call(self) -> None:
        client, transport = make_recording_client()
        extender = self.make_openlineage_extender(client)
        observed: list[int] = []

        def func() -> None:
            observed.append(len(transport.events))

        with make_hook_context(hook=ExtenderHook.FEATURE_GROUP_CALCULATE_FEATURE).activate():
            extender(func)

        assert observed == [1]

    def test_openlineage_complete_event_has_output_per_feature_name(self) -> None:
        client, transport = make_recording_client()
        extender = self.make_openlineage_extender(client)
        feature_names = ("value_int", "value_str")

        with make_hook_context(
            hook=ExtenderHook.FEATURE_GROUP_CALCULATE_FEATURE, feature_names=feature_names
        ).activate():
            extender(lambda: None)

        complete_event = transport.events[1]
        assert complete_event.outputs is not None
        assert [output.name for output in complete_event.outputs] == list(feature_names)
        for output in complete_event.outputs:
            assert isinstance(output, OutputDataset)

    def test_openlineage_wrapped_failure_emits_start_then_fail_and_propagates(self) -> None:
        client, transport = make_recording_client()
        extender = self.make_openlineage_extender(client)

        def func() -> None:
            raise RuntimeError("inner boom")

        with make_hook_context(hook=ExtenderHook.FEATURE_GROUP_CALCULATE_FEATURE).activate():
            with pytest.raises(RuntimeError, match="inner boom"):
                extender(func)

        assert len(transport.events) == 2
        assert transport.events[0].eventType == RunState.START
        assert transport.events[1].eventType == RunState.FAIL
        assert transport.events[1].outputs == []

    def test_openlineage_base_exception_emits_abort_and_propagates(self) -> None:
        client, transport = make_recording_client()
        extender = self.make_openlineage_extender(client)

        class _Boom(BaseException):
            pass

        def func() -> None:
            raise _Boom("base exception boom")

        with make_hook_context(hook=ExtenderHook.FEATURE_GROUP_CALCULATE_FEATURE).activate():
            with pytest.raises(_Boom):
                extender(func)

        assert transport.events[-1].eventType == RunState.ABORT

    def test_openlineage_keyboard_interrupt_emits_abort_and_propagates(self) -> None:
        client, transport = make_recording_client()
        extender = self.make_openlineage_extender(client)

        def func() -> None:
            raise KeyboardInterrupt()

        with make_hook_context(hook=ExtenderHook.FEATURE_GROUP_CALCULATE_FEATURE).activate():
            with pytest.raises(KeyboardInterrupt):
                extender(func)

        abort_event = transport.events[-1]
        assert abort_event.eventType == RunState.ABORT
        assert abort_event.outputs == []

    def test_openlineage_fail_emit_error_never_masks_wrapped_exception(
        self, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
    ) -> None:
        client, transport = make_recording_client()
        extender = self.make_openlineage_extender(client)
        original_emit = client.emit
        calls = 0

        def flaky_emit(event: Event) -> None:
            nonlocal calls
            calls += 1
            if calls == 1:
                original_emit(event)
                return
            raise RuntimeError("transport boom")

        monkeypatch.setattr(client, "emit", flaky_emit)

        def func() -> None:
            raise ValueError("inner boom")

        with make_hook_context(hook=ExtenderHook.FEATURE_GROUP_CALCULATE_FEATURE).activate():
            with caplog.at_level(logging.WARNING):
                with pytest.raises(ValueError, match="inner boom"):
                    extender(func)

        assert "transport boom" not in caplog.text

    def test_openlineage_wrapped_failure_logs_warning_naming_extender(self, caplog: pytest.LogCaptureFixture) -> None:
        client, _ = make_recording_client()
        extender = self.make_openlineage_extender(client)

        secret = "403 for https://user:password@bucket.example/key?X-Amz-Signature=SIGMARKER row=Jane Doe"  # nosec B105

        def func() -> None:
            raise RuntimeError(secret)

        with make_hook_context(hook=ExtenderHook.FEATURE_GROUP_CALCULATE_FEATURE).activate():
            with caplog.at_level(logging.WARNING):
                with pytest.raises(RuntimeError, match="SIGMARKER row=Jane Doe"):
                    extender(func)

        extender_name = self.extender_class().__name__
        warnings = [r.message for r in caplog.records if r.levelno >= logging.WARNING]
        assert any(extender_name in message and "RuntimeError" in message for message in warnings)
        for part in ("user:password", "SIGMARKER", "Jane Doe", "bucket.example"):
            assert part not in caplog.text

    def test_openlineage_exception_message_never_leaks_into_events(self) -> None:
        client, transport = make_recording_client()
        extender = self.make_openlineage_extender(client)
        marker = "SENSITIVE_ROW_VALUE_xyz123"

        def func() -> None:
            raise ValueError(f"invalid value found: {marker}")

        with make_hook_context(hook=ExtenderHook.FEATURE_GROUP_CALCULATE_FEATURE).activate():
            with pytest.raises(ValueError):
                extender(func)

        assert transport.events
        for event in transport.events:
            assert marker not in Serde.to_json(event)

    def test_openlineage_start_emit_failure_still_runs_func_when_raise_on_error_false(
        self, caplog: pytest.LogCaptureFixture, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        if not self.supports_warning_only():
            pytest.skip("extender is breaking-only")
        client, _ = make_recording_client()
        original_emit = client.emit
        calls = 0

        def flaky_emit(event: Event) -> None:
            nonlocal calls
            calls += 1
            if calls == 1:
                raise RuntimeError("start boom")
            original_emit(event)

        monkeypatch.setattr(client, "emit", flaky_emit)
        extender = self.make_openlineage_extender(client, raise_on_error=False)
        composite = CompositeExtender([extender])
        func_calls = 0

        def func() -> int:
            nonlocal func_calls
            func_calls += 1
            return 42

        with make_hook_context(hook=ExtenderHook.FEATURE_GROUP_CALCULATE_FEATURE).activate():
            with caplog.at_level(logging.WARNING):
                result = composite(func)

        assert result == 42
        assert func_calls == 1
        extender_name = self.extender_class().__name__
        warnings = [r.message for r in caplog.records if r.levelno >= logging.WARNING]
        assert any(extender_name in message for message in warnings)

    def test_openlineage_keyboard_interrupt_never_leaks_message(self) -> None:
        client, transport = make_recording_client()
        extender = self.make_openlineage_extender(client)
        marker = "SENSITIVE_ROW_VALUE_xyz123"

        def func() -> None:
            raise KeyboardInterrupt(f"interrupted: {marker}")

        with make_hook_context(hook=ExtenderHook.FEATURE_GROUP_CALCULATE_FEATURE).activate():
            with pytest.raises(KeyboardInterrupt):
                extender(func)

        assert transport.events
        for event in transport.events:
            assert marker not in Serde.to_json(event)

    def test_openlineage_parent_facet_run_id_matches_context(self) -> None:
        client, transport = make_recording_client()
        extender = self.make_openlineage_extender(client)
        run_id = "018f1e4a-7c3b-7c3b-8c3b-1234567890ab"

        with make_hook_context(hook=ExtenderHook.FEATURE_GROUP_CALCULATE_FEATURE, run_id=run_id).activate():
            extender(lambda: None)

        first_event = transport.events[0]
        assert first_event.run.facets is not None
        parent = first_event.run.facets.get("parent")
        assert isinstance(parent, parent_run.ParentRunFacet)
        assert parent.run.runId == run_id

        client_no_run, transport_no_run = make_recording_client()
        extender_no_run = self.make_openlineage_extender(client_no_run)
        with make_hook_context(hook=ExtenderHook.FEATURE_GROUP_CALCULATE_FEATURE, run_id=None).activate():
            extender_no_run(lambda: None)

        first_event_no_run = transport_no_run.events[0]
        run_facets = first_event_no_run.run.facets or {}
        assert "parent" not in run_facets

    def test_openlineage_nested_input_data_load_becomes_input(self) -> None:
        client, transport = make_recording_client()
        extender = self.make_openlineage_extender(client)
        if ExtenderHook.INPUT_DATA_LOAD not in extender.wraps():
            pytest.skip("extender does not wrap INPUT_DATA_LOAD")

        inner_context = make_hook_context(
            hook=ExtenderHook.INPUT_DATA_LOAD, data_access_identity="s3://bucket/key.parquet"
        )

        def outer_func() -> None:
            with inner_context.activate():
                extender(lambda: "loaded-data")

        with make_hook_context(hook=ExtenderHook.FEATURE_GROUP_CALCULATE_FEATURE).activate():
            extender(outer_func)

        complete_event = transport.events[1]
        assert complete_event.eventType == RunState.COMPLETE
        assert complete_event.inputs is not None
        assert len(complete_event.inputs) == 1
        input_dataset = complete_event.inputs[0]
        assert isinstance(input_dataset, InputDataset)
        assert (input_dataset.namespace, input_dataset.name) == ("s3://bucket", "key.parquet")
        assert len(transport.events) == 2

    def test_openlineage_input_data_load_query_string_never_reaches_events(self) -> None:
        client, transport = make_recording_client()
        extender = self.make_openlineage_extender(client)
        if ExtenderHook.INPUT_DATA_LOAD not in extender.wraps():
            pytest.skip("extender does not wrap INPUT_DATA_LOAD")
        marker = "SENSITIVE_QUERY_VALUE_xyz123"
        userinfo_marker = "SENSITIVE_USERINFO_VALUE_xyz123"
        context_identity = "s3://bucket/key.parquet"
        # A different path than the context identity, so an extender that records raw args[0] is caught too.
        param_marker = "SENSITIVE_PATH_PARAM_VALUE_xyz123"
        encoded_marker = "SENSITIVE_ENCODED_PARAM_VALUE_xyz123"
        raw = (
            f"s3://{userinfo_marker}:{userinfo_marker}@bucket/raw;token={param_marker}"
            f"/sub%3Btoken={encoded_marker}/key.parquet?X-Amz-Signature={marker}"
        )

        inner_context = make_hook_context(hook=ExtenderHook.INPUT_DATA_LOAD, data_access_identity=context_identity)

        def outer_func() -> None:
            with inner_context.activate():
                # Core passes the raw data access as arg 0; a correct extender records the context identity, never it.
                extender(lambda *_: "loaded-data", raw)

        with make_hook_context(hook=ExtenderHook.FEATURE_GROUP_CALCULATE_FEATURE).activate():
            extender(outer_func)

        for event in transport.events:
            assert marker not in Serde.to_json(event), "URI query string reached an event"
            assert userinfo_marker not in Serde.to_json(event), "URI user information reached an event"
            assert param_marker not in Serde.to_json(event), "URI path parameter reached an event"
            assert encoded_marker not in Serde.to_json(event), "percent-encoded path parameter reached an event"
        input_names = [
            (dataset.namespace, dataset.name) for event in transport.events for dataset in event.inputs or []
        ]
        assert ("s3://bucket", "key.parquet") in input_names, (
            f"the data load was not attributed as an input named by the context's data_access_identity "
            f"({context_identity!r}); input_names={input_names!r}"
        )

    def test_openlineage_fail_event_carries_nested_inputs(self) -> None:
        client, transport = make_recording_client()
        extender = self.make_openlineage_extender(client)
        if ExtenderHook.INPUT_DATA_LOAD not in extender.wraps():
            pytest.skip("extender does not wrap INPUT_DATA_LOAD")

        inner_context = make_hook_context(
            hook=ExtenderHook.INPUT_DATA_LOAD, data_access_identity="s3://bucket/key.parquet"
        )

        def outer_func() -> None:
            with inner_context.activate():
                extender(lambda: "loaded-data")
            raise RuntimeError("inner boom")

        with make_hook_context(hook=ExtenderHook.FEATURE_GROUP_CALCULATE_FEATURE).activate():
            with pytest.raises(RuntimeError, match="inner boom"):
                extender(outer_func)

        fail_event = transport.events[-1]
        assert fail_event.eventType == RunState.FAIL
        assert fail_event.inputs is not None
        assert [(i.namespace, i.name) for i in fail_event.inputs] == [("s3://bucket", "key.parquet")]

    def test_openlineage_fail_event_carries_input_features(self) -> None:
        client, transport = make_recording_client()
        extender = self.make_openlineage_extender(client)

        def func() -> None:
            raise RuntimeError("inner boom")

        with make_hook_context(
            hook=ExtenderHook.FEATURE_GROUP_CALCULATE_FEATURE, input_features=frozenset({"text", "other"})
        ).activate():
            with pytest.raises(RuntimeError, match="inner boom"):
                extender(func)

        fail_event = transport.events[-1]
        assert fail_event.eventType == RunState.FAIL
        assert fail_event.inputs is not None
        assert sorted(i.name for i in fail_event.inputs) == ["other", "text"]

    def test_openlineage_failing_input_data_load_is_still_attributed_on_fail(self) -> None:
        client, transport = make_recording_client()
        extender = self.make_openlineage_extender(client)
        if ExtenderHook.INPUT_DATA_LOAD not in extender.wraps():
            pytest.skip("extender does not wrap INPUT_DATA_LOAD")

        inner_context = make_hook_context(
            hook=ExtenderHook.INPUT_DATA_LOAD, data_access_identity="s3://bucket/key.parquet"
        )

        def failing_load() -> str:
            raise RuntimeError("load boom")

        def outer_func() -> None:
            with inner_context.activate():
                extender(failing_load)

        with make_hook_context(hook=ExtenderHook.FEATURE_GROUP_CALCULATE_FEATURE).activate():
            with pytest.raises(RuntimeError, match="load boom"):
                extender(outer_func)

        fail_event = transport.events[-1]
        assert fail_event.eventType == RunState.FAIL
        assert fail_event.inputs is not None
        assert [(i.namespace, i.name) for i in fail_event.inputs] == [("s3://bucket", "key.parquet")]

    def test_openlineage_completion_emit_failure_keeps_result(self, monkeypatch: pytest.MonkeyPatch) -> None:
        client, _ = make_recording_client()
        extender = self.make_openlineage_extender(client)
        original_emit = client.emit
        calls = 0

        def flaky_emit(event: Event) -> None:
            nonlocal calls
            calls += 1
            original_emit(event)
            if calls == 2:
                raise RuntimeError("transport boom")

        monkeypatch.setattr(client, "emit", flaky_emit)
        func_calls = 0

        def func() -> list[int]:
            nonlocal func_calls
            func_calls += 1
            return [1, 2, 3]

        with make_hook_context(hook=ExtenderHook.FEATURE_GROUP_CALCULATE_FEATURE).activate():
            result = extender(func)

        assert result == [1, 2, 3]
        assert func_calls == 1

    def test_openlineage_raise_on_error_never_applies_the_breaker(self, monkeypatch: pytest.MonkeyPatch) -> None:
        client, _ = make_recording_client()
        extender = self.make_openlineage_extender(client, raise_on_error=True)
        original_emit = client.emit
        calls = 0

        def flaky_emit(event: Event) -> None:
            nonlocal calls
            calls += 1
            if calls == 1:
                original_emit(event)
                return
            raise ConnectionError("transport boom")

        monkeypatch.setattr(client, "emit", flaky_emit)
        run_id = "00000000-0000-4000-8000-0000000000c1"
        hook = ExtenderHook.FEATURE_GROUP_CALCULATE_FEATURE

        with make_hook_context(hook=hook, run_id=run_id).activate():
            result = extender(lambda: [1, 2, 3])
        assert result == [1, 2, 3]

        func_calls = 0

        def func() -> int:
            nonlocal func_calls
            func_calls += 1
            return 1

        with make_hook_context(hook=hook, run_id=run_id).activate():
            with pytest.raises(ConnectionError):
                extender(func)
        assert func_calls == 0

    def test_openlineage_run_all_events_share_one_parent_run_id(self) -> None:
        client, transport = make_recording_client()
        run_two_features(self.make_openlineage_extender(client))

        events = self.calculate_run_events(transport.events)
        start_events = [event for event in events if event.eventType == RunState.START]
        assert len(start_events) >= 2

        parent_run_ids = set()
        for event in events:
            run_facets = event.run.facets or {}
            parent = run_facets.get("parent")
            assert isinstance(parent, parent_run.ParentRunFacet)
            parent_run_ids.add(parent.run.runId)
        assert len(parent_run_ids) == 1

        run_ids = {event.run.runId for event in start_events}
        assert len(run_ids) >= 2

    def test_openlineage_run_all_emits_one_parent_run_start_and_complete(self) -> None:
        client, transport = make_recording_client()
        run_two_features(self.make_openlineage_extender(client))

        root_events = _root_events(transport.events)
        assert [event.eventType for event in root_events] == [RunState.START, RunState.COMPLETE]
        assert {event.run.runId for event in root_events} == {root_events[0].run.runId}
        step_events = self.calculate_run_events(transport.events)
        parent_run_ids = set()
        for event in step_events:
            parent = (event.run.facets or {})["parent"]
            assert isinstance(parent, parent_run.ParentRunFacet)
            assert parent.job.name == ROOT_JOB_NAME
            parent_run_ids.add(parent.run.runId)
        assert parent_run_ids == {root_events[0].run.runId}
        assert _mloda_plan_field(root_events[0], "planId") is not None
        assert _mloda_plan_field(root_events[1], "planId") == _mloda_plan_field(root_events[0], "planId")
        assert not any(_mloda_plan_field(event, "planId") for event in step_events)
        for event in root_events:
            engine = _run_facet(event, "processingEngine")
            assert engine is not None
            assert engine["name"] == "mloda"
            assert engine["version"] == importlib.metadata.version("mloda")
            assert engine["_producer"] == event.producer
            assert "potentialNanNullLoss" not in (_run_facet(event, "mlodaPlan") or {})

    def test_openlineage_failing_run_all_emits_a_parent_run_fail(self) -> None:
        client, transport = make_recording_client()
        feature_group = failing_feature_group("mloda_testing_ol_parent_fail")

        with pytest.raises(Exception):
            run_failing_feature(feature_group, self.make_openlineage_extender(client))

        root_events = _root_events(transport.events)
        assert [event.eventType for event in root_events] == [RunState.START, RunState.FAIL]
        assert _mloda_plan_field(root_events[1], "planId") == _mloda_plan_field(root_events[0], "planId")

    def test_openlineage_prepared_plan_run_twice_emits_two_parent_runs_with_one_plan_id(self) -> None:
        client, transport = make_recording_client()
        session = prepare_value_int(self.make_openlineage_extender(client))

        session.run()
        session.run()

        root_events = _root_events(transport.events)
        assert [event.eventType for event in root_events] == [
            RunState.START,
            RunState.COMPLETE,
            RunState.START,
            RunState.COMPLETE,
        ]
        assert root_events[0].run.runId == root_events[1].run.runId
        assert root_events[2].run.runId == root_events[3].run.runId
        assert root_events[0].run.runId != root_events[2].run.runId
        plan_ids = {_mloda_plan_field(event, "planId") for event in root_events}
        assert len(plan_ids) == 1
        assert None not in plan_ids
        structure_hashes = {_mloda_plan_field(event, "structureHash") for event in root_events}
        assert len(structure_hashes) == 1
        assert all(structure_hashes)

    def test_openlineage_run_all_lists_a_flagged_result_conversion_in_potential_nan_null_loss(self) -> None:
        pytest.importorskip("pandas")
        from mloda.user.pandas import PandasDataFrame

        client, transport = make_recording_client()
        session = prepare_value_int(self.make_openlineage_extender(client), output_framework=PandasDataFrame)

        plan = session.resolved_plan()
        assert len(plan) == 1
        assert plan[0].potential_nan_null_loss is True

        session.run()

        root_events = _root_events(transport.events)
        assert [event.eventType for event in root_events] == [RunState.START, RunState.COMPLETE]
        for event in root_events:
            assert _mloda_plan_field(event, "potentialNanNullLoss") == [
                {
                    "stepIndex": 0,
                    "stepKind": "compute",
                    "computeFramework": "PyArrowTable",
                    "resultFramework": "PandasDataFrame",
                }
            ]

    def test_openlineage_run_all_step_run_ids_are_derived_from_the_parent_run_id(self) -> None:
        client, transport = make_recording_client()
        probe = _CalculateContextProbe()
        run_two_features(self.make_openlineage_extender(client), probe)

        root_run_id = _root_events(transport.events)[0].run.runId
        assert probe.contexts
        expected = set()
        for context in probe.contexts:
            assert context.feature_group_class is not None
            assert context.step_uuid is not None
            expected.add(
                _expected_step_run_id(
                    root_run_id,
                    context.feature_group_class,
                    context.feature_names,
                    context.compute_framework_name,
                    context.step_uuid,
                )
            )
        step_start_ids = {
            event.run.runId
            for event in self.calculate_run_events(transport.events)
            if event.eventType == RunState.START
        }
        assert step_start_ids == expected

        contexts_by_run_id = {
            _expected_step_run_id(
                root_run_id, c.feature_group_class, c.feature_names, c.compute_framework_name, c.step_uuid
            ): c
            for c in probe.contexts
            if c.feature_group_class is not None and c.step_uuid is not None
        }
        for event in self.calculate_run_events(transport.events):
            context = contexts_by_run_id[event.run.runId]
            step_facet = _run_facet(event, "mlodaStep")
            assert step_facet is not None, event.eventType
            assert step_facet.get("featureGroupVersion") == context.feature_group_version
            assert step_facet.get("computeFramework") == context.compute_framework_name
            assert step_facet.get("pluginVersion") == context.plugin_version
            if event.eventType == RunState.COMPLETE:
                for output in json.loads(Serde.to_json(event))["outputs"]:
                    assert output["outputFacets"]["outputStatistics"]["rowCount"] == context.rows_out

    def test_openlineage_run_all_reader_backed_feature_reports_input_dataset(self, tmp_path: Path) -> None:
        client, transport = make_recording_client()
        extender = self.make_openlineage_extender(client)
        if ExtenderHook.INPUT_DATA_LOAD not in extender.wraps():
            pytest.skip("extender does not wrap INPUT_DATA_LOAD")

        assert run_csv_feature(tmp_path, extender) == [1, 3]

        csv_paths = list(tmp_path.glob("*.csv"))
        assert len(csv_paths) == 1

        complete_events = [
            event for event in self.calculate_run_events(transport.events) if event.eventType == RunState.COMPLETE
        ]
        assert len(complete_events) == 1
        complete_event = complete_events[0]
        assert complete_event.inputs is not None
        assert len(complete_event.inputs) == 1
        dataset = complete_event.inputs[0]
        assert dataset.name == str(csv_paths[0])
        # A Windows path falls back to the extender namespace by design.
        if os.name == "posix":
            assert dataset.namespace == "file"
        else:
            assert dataset.namespace != "file"

    def test_openlineage_run_all_derived_feature_reports_input_feature(self) -> None:
        client, transport = make_recording_client()
        run_two_features(self.make_openlineage_extender(client))

        complete_events = [
            event for event in self.calculate_run_events(transport.events) if event.eventType == RunState.COMPLETE
        ]
        assert len(complete_events) == 2
        derived_events = [event for event in complete_events if event.inputs]
        assert len(derived_events) == 1
        assert sorted(i.name for i in derived_events[0].inputs or []) == ["value_int"]

    @pytest.mark.parametrize("outcome", ["complete", "fail"])
    def test_openlineage_calculate_events_carry_the_recording_span_ids_as_mloda_trace(self, outcome: str) -> None:
        pytest.importorskip("opentelemetry.sdk.trace")
        from mloda.testing.extenders.otel import make_span_capture

        client, transport = make_recording_client()
        extender = self.make_openlineage_extender(client)

        def func() -> None:
            if outcome == "fail":
                raise RuntimeError("trace boom")

        job_name = "mloda.testing.TraceFeatureGroup"
        context = make_hook_context(
            hook=ExtenderHook.FEATURE_GROUP_CALCULATE_FEATURE,
            run_id=str(uuid.uuid4()),
            feature_group_class=job_name,
            step_uuid=uuid.uuid4(),
        )
        assert context.step_uuid is not None
        step_id = _expected_step_run_id(
            context.run_id, job_name, context.feature_names, context.compute_framework_name, context.step_uuid
        )
        provider, _ = make_span_capture()
        tracer = provider.get_tracer("openlineage-trace-test")
        with tracer.start_as_current_span("step", attributes={"mloda.step.run_id": step_id}) as span:
            ctx = span.get_span_context()
            with context.activate():
                if outcome == "fail":
                    with pytest.raises(RuntimeError, match="trace boom"):
                        extender(func)
                else:
                    extender(func)

        expected_type = RunState.FAIL if outcome == "fail" else RunState.COMPLETE
        assert [e.eventType for e in transport.events] == [RunState.START, expected_type]
        for event in transport.events:
            trace_facet = (event.run.facets or {}).get("mlodaTrace")
            assert trace_facet is not None, event.eventType
            assert trace_facet.traceId == format(ctx.trace_id, "032x")  # type: ignore[attr-defined]
            assert trace_facet.spanId == format(ctx.span_id, "016x")  # type: ignore[attr-defined]

    def test_openlineage_calculate_events_have_no_mloda_trace_for_a_span_of_another_step(self) -> None:
        pytest.importorskip("opentelemetry.sdk.trace")
        from mloda.testing.extenders.otel import make_span_capture

        client, transport = make_recording_client()
        extender = self.make_openlineage_extender(client)
        provider, _ = make_span_capture()
        tracer = provider.get_tracer("openlineage-trace-test")

        with tracer.start_as_current_span("other", attributes={"mloda.step.run_id": "another-step"}):
            with make_hook_context(
                hook=ExtenderHook.FEATURE_GROUP_CALCULATE_FEATURE, run_id=str(uuid.uuid4())
            ).activate():
                extender(lambda: None)

        assert [e.eventType for e in transport.events] == [RunState.START, RunState.COMPLETE]
        for event in transport.events:
            assert "mlodaTrace" not in (event.run.facets or {})

    @pytest.mark.parametrize("current", ["non_recording_span", "no_span"])
    def test_openlineage_calculate_events_have_no_mloda_trace_without_a_recording_span(self, current: str) -> None:
        pytest.importorskip("opentelemetry.sdk.trace")
        from opentelemetry import trace

        from mloda.testing.extenders.otel import make_non_recording_span

        client, transport = make_recording_client()
        extender = self.make_openlineage_extender(client)

        with make_hook_context(hook=ExtenderHook.FEATURE_GROUP_CALCULATE_FEATURE).activate():
            if current == "non_recording_span":
                with trace.use_span(make_non_recording_span()):
                    extender(lambda: None)
            else:
                extender(lambda: None)

        assert [e.eventType for e in transport.events] == [RunState.START, RunState.COMPLETE]
        for event in transport.events:
            assert "mlodaTrace" not in (event.run.facets or {})

    def test_openlineage_calculate_still_emits_without_trace_facet_when_otel_is_unimportable(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        for name in [m for m in sys.modules if m == "opentelemetry" or m.startswith("opentelemetry.")]:
            monkeypatch.setitem(sys.modules, name, None)
        monkeypatch.setitem(sys.modules, "opentelemetry", None)
        client, transport = make_recording_client()
        extender = self.make_openlineage_extender(client)

        with make_hook_context(hook=ExtenderHook.FEATURE_GROUP_CALCULATE_FEATURE).activate():
            extender(lambda: None)

        assert [e.eventType for e in transport.events] == [RunState.START, RunState.COMPLETE]
        for event in transport.events:
            assert "mlodaTrace" not in (event.run.facets or {})

    def test_openlineage_facet_producers_match_event_producer(self) -> None:
        client, transport = make_recording_client()
        extender = self.make_openlineage_extender(client)
        if ExtenderHook.INPUT_DATA_LOAD not in extender.wraps():
            pytest.skip("extender does not wrap INPUT_DATA_LOAD")
        run_id = "018f1e4a-7c3b-7c3b-8c3b-1234567890ab"

        inner_context = make_hook_context(
            hook=ExtenderHook.INPUT_DATA_LOAD, data_access_identity="s3://bucket/key.parquet"
        )

        def outer_func() -> pa.Table:
            with inner_context.activate():
                extender(lambda: "loaded-data")
            return pa.Table.from_pydict({"value_int": [1, 2]})

        with make_hook_context(
            hook=ExtenderHook.FEATURE_GROUP_CALCULATE_FEATURE,
            run_id=run_id,
            feature_names=("value_int",),
            output_schema=(("value_int", "int64"),),
            declared_attributes={"mloda.owner": "team:fraud"},
            rows_out=2,
        ).activate():
            extender(outer_func)

        assert transport.events
        complete_outputs = transport.events[-1].outputs or []
        assert any("schema" in (output.facets or {}) for output in complete_outputs) or not self.emits_schema_facets()
        for output in complete_outputs:
            assert json.loads(Serde.to_json(output))["outputFacets"]["outputStatistics"]["rowCount"] == 2
        for event in transport.events:
            payload = json.loads(Serde.to_json(event))
            producer = payload["producer"]
            # Client-injected run facets (e.g. its "tags" facet) keep the client's own producer,
            # so only the facets the extender itself builds are checked here.
            facet_groups = []
            parent_facet = (payload.get("run") or {}).get("facets") or {}
            if "parent" in parent_facet:
                facet_groups.append(parent_facet["parent"])
            assert "mlodaStep" in parent_facet
            facet_groups.append(parent_facet["mlodaStep"])
            facet_groups.append((payload.get("job") or {}).get("facets") or {})
            facet_groups.extend((dataset.get("facets") or {}) for dataset in payload.get("inputs") or [])
            facet_groups.extend((dataset.get("facets") or {}) for dataset in payload.get("outputs") or [])
            facet_groups.extend((dataset.get("outputFacets") or {}) for dataset in payload.get("outputs") or [])
            offending = [
                value
                for facets in facet_groups
                for value in _collect_values_for_key(facets, "_producer")
                if value != producer
            ]
            assert not offending, offending

    _PRINCIPAL = "principal-never-exported-xyz"

    @classmethod
    def supports_record_tenant(cls) -> bool:
        """True when the host's extender takes a record_tenant parameter; override to opt out."""
        return "record_tenant" in inspect.signature(cls.extender_class()).parameters

    def make_tenant_extender(self, client: OpenLineageClient, **options: Any) -> Extender:
        """The extender built with the record_tenant flag; skips when the host's extender has no such parameter."""
        if not self.supports_record_tenant():
            pytest.skip("host does not support record_tenant")
        return self.extender_class()(client=client, **options)  # type: ignore[call-arg]

    def _step_tenant_facets(self, extender: Extender, transport: RecordingTransport, **identity: Any) -> list[Any]:
        with make_hook_context(hook=ExtenderHook.FEATURE_GROUP_CALCULATE_FEATURE, **identity).activate():
            extender(lambda: None)
        assert len(transport.events) == 2
        return [_run_facet(event, "mlodaTenant") for event in transport.events]

    def test_openlineage_record_tenant_adds_tenant_facet_to_step_events(self) -> None:
        client, transport = make_recording_client()
        extender = self.make_tenant_extender(client, record_tenant=True)
        identity = {"tenant_id": "tenant-a", "project_id": "project-b", "principal": self._PRINCIPAL}
        facets = self._step_tenant_facets(extender, transport, **identity)
        for facet in facets:
            assert facet is not None
            assert facet["tenantId"] == "tenant-a"
            assert facet["projectId"] == "project-b"
        assert self._PRINCIPAL not in "".join(Serde.to_json(event) for event in transport.events)

    @pytest.mark.parametrize("blank", [None, "", "   "])
    def test_openlineage_record_tenant_omits_blank_fields_and_the_facet_when_both_are_blank(
        self, blank: str | None
    ) -> None:
        client, transport = make_recording_client()
        extender = self.make_tenant_extender(client, record_tenant=True)
        facets = self._step_tenant_facets(extender, transport, tenant_id=blank, project_id="project-b")
        for facet in facets:
            assert facet is not None
            assert facet.get("tenantId") is None
            assert facet["projectId"] == "project-b"

        client, transport = make_recording_client()
        extender = self.make_tenant_extender(client, record_tenant=True)
        assert self._step_tenant_facets(extender, transport, tenant_id=blank, project_id=blank) == [None, None]

    def test_openlineage_record_tenant_is_off_by_default(self) -> None:
        client, transport = make_recording_client()
        extender = self.make_tenant_extender(client)
        identity = {"tenant_id": "tenant-a", "project_id": "project-b", "principal": self._PRINCIPAL}
        assert self._step_tenant_facets(extender, transport, **identity) == [None, None]
        assert self._PRINCIPAL not in "".join(Serde.to_json(event) for event in transport.events)

    def test_openlineage_record_tenant_step_facet_survives_a_calculate_facets_override(self) -> None:
        client, transport = make_recording_client()
        base = self.extender_class()
        if not self.supports_record_tenant():
            pytest.skip("host does not support record_tenant")

        class _NoSeamFacets(base):  # type: ignore[valid-type, misc]
            def _calculate_run_facets(self, context: HookContext, func: Any, args: tuple[Any, ...]) -> dict[str, Any]:
                return {}

        extender = _NoSeamFacets(client=client, record_tenant=True)
        facets = self._step_tenant_facets(extender, transport, tenant_id="tenant-a", project_id="project-b")
        assert [facet and facet["tenantId"] for facet in facets] == ["tenant-a", "tenant-a"]

    def test_openlineage_record_tenant_run_all_tags_parent_and_step_events(self) -> None:
        client, transport = make_recording_client()
        extender = self.make_tenant_extender(client, record_tenant=True)
        with verified_context(tenant_id="tenant-a", project_id="project-b", principal=self._PRINCIPAL):
            run_two_features(extender)
        roots = _root_events(transport.events)
        steps = self.calculate_run_events(transport.events)
        assert {event.eventType for event in roots} >= {RunState.START, RunState.COMPLETE}
        assert steps
        for event in [*roots, *steps]:
            facet = _run_facet(event, "mlodaTenant")
            assert facet is not None, (event.job.name, event.eventType)
            assert facet["tenantId"] == "tenant-a"
            assert facet["projectId"] == "project-b"
        assert self._PRINCIPAL not in "".join(Serde.to_json(event) for event in transport.events)

    def test_openlineage_record_tenant_run_all_is_off_by_default(self) -> None:
        client, transport = make_recording_client()
        extender = self.make_tenant_extender(client)
        with verified_context(tenant_id="tenant-a", project_id="project-b", principal=self._PRINCIPAL):
            run_two_features(extender)
        assert transport.events
        assert all(_run_facet(event, "mlodaTenant") is None for event in transport.events)
        assert self._PRINCIPAL not in "".join(Serde.to_json(event) for event in transport.events)

    def test_openlineage_record_tenant_never_changes_the_structure_hash(self) -> None:
        hashes: list[Any] = []
        for tenant in ("tenant-a", "tenant-b"):
            client, transport = make_recording_client()
            extender = self.make_tenant_extender(client, record_tenant=True)
            with verified_context(tenant_id=tenant, project_id="project-b"):
                run_two_features(extender)
            hashes.append({_mloda_plan_field(event, "structureHash") for event in _root_events(transport.events)})
        assert hashes[0] == hashes[1]
        assert None not in hashes[0]

    def test_openlineage_record_tenant_survives_pickling(self) -> None:
        with self.injected_sink_capture() as captured:
            client, _ = make_recording_client()
            copy = pickle.loads(pickle.dumps(self.make_tenant_extender(client, record_tenant=True)))  # nosec
            with make_hook_context(
                hook=ExtenderHook.FEATURE_GROUP_CALCULATE_FEATURE, tenant_id="tenant-a", project_id="project-b"
            ).activate():
                copy(lambda: None)
            assert captured
            payloads = [json.loads(Serde.to_json(event)) for event in captured]
        for payload in payloads:
            assert payload["run"]["facets"]["mlodaTenant"]["tenantId"] == "tenant-a"


_POSITIONAL = inspect.Parameter.POSITIONAL_OR_KEYWORD
_VAR_POSITIONAL = inspect.Parameter.VAR_POSITIONAL
_VAR_KEYWORD = inspect.Parameter.VAR_KEYWORD
_KEYWORD_ONLY = inspect.Parameter.KEYWORD_ONLY

_Param = tuple[str, inspect._ParameterKind, bool]


def _p(name: str, kind: inspect._ParameterKind = _POSITIONAL, has_default: bool = False) -> _Param:
    return (name, kind, has_default)


# Each parameter is (name, kind, has_default). A seam change needs a `minor:` PR title and commit (enforced by
# scripts/check_seam_release_type.py): mloda-enterprise pins mloda-community-openlineage~={version}.
OPENLINEAGE_EXTENDER_SEAMS: dict[str, tuple[_Param, ...]] = {
    "_dispatch": (_p("self"), _p("context"), _p("func"), _p("args"), _p("kwargs")),
    "_call_input_data_load": (
        _p("self"),
        _p("context"),
        _p("func"),
        _p("args", _VAR_POSITIONAL),
        _p("kwargs", _VAR_KEYWORD),
    ),
    "_call_calculate_feature": (
        _p("self"),
        _p("context"),
        _p("func"),
        _p("args", _VAR_POSITIONAL),
        _p("kwargs", _VAR_KEYWORD),
    ),
    "_calculate_run_facets": (_p("self"), _p("context"), _p("func"), _p("args")),
    "_calculate_output_facets": (_p("self"), _p("context"), _p("func"), _p("args"), _p("name"), _p("inputs")),
    "_run_with_events": (
        _p("self"),
        _p("func"),
        _p("args"),
        _p("kwargs"),
        _p("job", _KEYWORD_ONLY),
        _p("run_facets", _KEYWORD_ONLY),
        _p("declared_inputs", _KEYWORD_ONLY),
        _p("build_inputs", _KEYWORD_ONLY, True),
        _p("build_outputs", _KEYWORD_ONLY, True),
    ),
}

OPENLINEAGE_EXTENDER_ATTRIBUTE_SEAMS: tuple[str, ...] = ("producer", "job_namespace", "dataset_namespace")


_DUNDER_OVERRIDE_DENY_LIST = (
    "__getstate__",
    "__setstate__",
    "__call__",
    "__reduce__",
    "__reduce_ex__",
    "__copy__",
    "__deepcopy__",
    "__getattr__",
    "__getattribute__",
    "__setattr__",
    "__delattr__",
    "__del__",
)


def _is_private(name: str) -> bool:
    return name.startswith("_") and not name.startswith("__") and not name.endswith("__")


def _assert_no_private_access(klass: type, base: type, private_names: set[str]) -> None:
    """Fail if klass's body touches a private base member or module internal that is not a seam, or reassigns a
    private base name in the class body (class body only; getattr with a string is not seen)."""
    try:
        tree = ast.parse(textwrap.dedent(inspect.getsource(klass)))
    except (OSError, TypeError) as exc:
        raise AssertionError(f"cannot read the source of {klass.__name__} to check its private access: {exc}") from exc
    base_module = sys.modules[base.__module__]
    klass_globals = sys.modules[klass.__module__].__dict__
    for class_def in tree.body:
        if not isinstance(class_def, ast.ClassDef):
            continue
        for statement in class_def.body:
            targets = statement.targets if isinstance(statement, ast.Assign) else []
            if isinstance(statement, ast.AnnAssign):
                targets = [statement.target]
            for assigned in targets:
                if isinstance(assigned, ast.Name) and assigned.id in private_names:
                    raise AssertionError(f"{klass.__name__} assigns {assigned.id}, a private member of {base.__name__}")
    for node in ast.walk(tree):
        if isinstance(node, ast.Attribute) and _is_private(node.attr):
            target = node.value
            if node.attr in private_names:
                raise AssertionError(f"{klass.__name__} uses {node.attr}, a private member of {base.__name__}")
            if isinstance(target, ast.Name) and klass_globals.get(target.id) is base_module:
                raise AssertionError(f"{klass.__name__} uses {target.id}.{node.attr}, a private name of its module")
        elif isinstance(node, ast.Name) and isinstance(node.ctx, ast.Load) and _is_private(node.id):
            internal = base_module.__dict__.get(node.id)
            if internal is not None and klass_globals.get(node.id) is internal:
                raise AssertionError(f"{klass.__name__} uses {node.id}, a private name of the {base.__name__} module")


def assert_openlineage_extender_seams(cls: type, base: type) -> None:
    """Assert cls keeps every seam and overrides no other private base member; cls() must work with no arguments."""
    for name, expected in OPENLINEAGE_EXTENDER_SEAMS.items():
        method = getattr(cls, name, None)
        assert callable(method), f"{cls.__name__} is missing the method seam {name}"
        actual = tuple(
            _p(p.name, p.kind, p.default is not inspect.Parameter.empty)
            for p in inspect.signature(method).parameters.values()
        )
        assert actual == expected, f"{cls.__name__}.{name} changed its parameters: expected {expected}, got {actual}"

    instance = cls()
    for attribute in OPENLINEAGE_EXTENDER_ATTRIBUTE_SEAMS:
        assert hasattr(instance, attribute), f"{cls.__name__}() is missing the attribute seam {attribute}"

    private_names = {
        name for name in {*dir(base), *vars(base())} if _is_private(name) and name not in OPENLINEAGE_EXTENDER_SEAMS
    }
    for klass in cls.__mro__:
        if klass is base:
            break
        _assert_no_private_access(klass, base, private_names)
        for name in _DUNDER_OVERRIDE_DENY_LIST:
            if name in vars(klass):
                raise AssertionError(f"{klass.__name__} overrides {name}, which a subclass must not override")
        for name, value in vars(klass).items():
            is_private = _is_private(name)
            is_member = callable(value) or isinstance(value, (property, classmethod, staticmethod))
            if is_private and is_member and hasattr(base, name) and name not in OPENLINEAGE_EXTENDER_SEAMS:
                raise AssertionError(
                    f"{klass.__name__} overrides {name}, which is not a declared seam of {base.__name__}"
                )
