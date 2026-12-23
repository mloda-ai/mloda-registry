"""In-memory OTel span and metric capture plus a contract mixin for extenders that emit OpenTelemetry spans."""

from __future__ import annotations

import inspect
import json
import logging
import math
import pickle  # nosec
import uuid
from collections.abc import Callable, Iterator, Mapping, Sequence
from contextlib import AbstractContextManager, contextmanager, nullcontext
from pathlib import Path
from typing import Any, ClassVar
from unittest.mock import patch

import pytest
from mloda.steward import Extender, ExtenderHook, HookContext, verified_context
from opentelemetry import propagate
from opentelemetry.metrics import Meter
from opentelemetry.metrics import MeterProvider as ApiMeterProvider
from opentelemetry.sdk.metrics import MeterProvider
from opentelemetry.sdk.metrics.export import (
    InMemoryMetricReader,
    MetricExporter,
    MetricExportResult,
    MetricsData,
    PeriodicExportingMetricReader,
)
from opentelemetry.sdk.trace import ReadableSpan, TracerProvider
from opentelemetry.sdk.trace.export import BatchSpanProcessor, SimpleSpanProcessor, SpanExporter, SpanExportResult
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter
from opentelemetry.trace import NonRecordingSpan, SpanContext, StatusCode, TraceFlags, Tracer
from opentelemetry.trace import TracerProvider as ApiTracerProvider

from mloda.testing.data_creator.pyarrow import PyArrowDataOpsTestDataCreator
from mloda.testing.extenders.contract import ExtenderContractTestMixin
from mloda.testing.extenders.hook_context import make_hook_context
from mloda.testing.extenders.runners import run_two_features

BATCH_SCHEDULE_DELAY_MILLIS = 600_000
"""Long enough that a BatchSpanProcessor's own scheduled flush never fires within a test's lifetime;
only an explicit force_flush() (e.g. via close(), which core calls on graceful worker exit) drains it."""


def make_span_capture() -> tuple[TracerProvider, InMemorySpanExporter]:
    """SDK TracerProvider wired to an in-memory span exporter via a SimpleSpanProcessor."""
    exporter = InMemorySpanExporter()
    provider = TracerProvider(shutdown_on_exit=False)
    provider.add_span_processor(SimpleSpanProcessor(exporter))
    return provider, exporter


def make_metric_capture() -> tuple[MeterProvider, InMemoryMetricReader]:
    """SDK MeterProvider wired to an in-memory metric reader; collect with reader.get_metrics_data()."""
    reader = InMemoryMetricReader()
    return MeterProvider(metric_readers=[reader], shutdown_on_exit=False), reader


def metric_names(data: MetricsData | None) -> list[str]:
    """Every metric name in a collected MetricsData (empty for None, what a reader returns before any recording)."""
    if data is None:
        return []
    return [m.name for rm in data.resource_metrics for sm in rm.scope_metrics for m in sm.metrics]


def make_non_recording_span() -> NonRecordingSpan:
    """A valid, sampled, non-recording span with fixed trace and span ids."""
    span_context = SpanContext(
        trace_id=0x1234567890ABCDEF1234567890ABCDEF,
        span_id=0x1234567890ABCDEF,
        is_remote=False,
        trace_flags=TraceFlags(TraceFlags.SAMPLED),
    )
    return NonRecordingSpan(span_context)


def single_span(exporter: InMemorySpanExporter) -> ReadableSpan:
    """Assert exactly one finished span exists and return it."""
    spans = exporter.get_finished_spans()
    assert len(spans) == 1, spans
    return spans[0]


def single_span_attributes(exporter: InMemorySpanExporter) -> Mapping[str, Any]:
    """Attributes of the single finished span."""
    attributes = single_span(exporter).attributes
    assert attributes is not None
    return attributes


def read_span_records(path: Path) -> list[dict[str, Any]]:
    """Parse the JSON-lines file written by a records=True FileSpanExporter/RebuildingSpanCaptureProvider."""
    with open(path, encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def inject_parent_carrier() -> tuple[dict[str, str], int, int]:
    """Start a span on a throwaway capture provider and inject it into a W3C traceparent carrier."""
    provider, _ = make_span_capture()
    tracer = provider.get_tracer("mloda-testing-otel-carrier")
    carrier: dict[str, str] = {}
    with tracer.start_as_current_span("carrier-parent") as span:
        propagate.inject(carrier)
        span_context = span.get_span_context()
        trace_id = span_context.trace_id
        span_id = span_context.span_id
    return carrier, trace_id, span_id


def assert_well_formed_trace(spans: Sequence[ReadableSpan], caller_span_id: int | None = None) -> ReadableSpan:
    """One trace id; exactly one span without a parent (or whose parent is caller_span_id), returned as the
    root; every other span's parent span id is among the spans' ids."""
    contexts = [span.context for span in spans]
    assert all(context is not None for context in contexts), spans
    assert len({context.trace_id for context in contexts if context is not None}) == 1, spans
    span_ids = {context.span_id for context in contexts if context is not None}
    roots = [
        span
        for span in spans
        if span.parent is None or (caller_span_id is not None and span.parent.span_id == caller_span_id)
    ]
    assert len(roots) == 1, [(span.name, span.parent) for span in spans]
    for span in spans:
        if span is not roots[0]:
            assert span.parent is not None and span.parent.span_id in span_ids, (span.name, span.parent)
    return roots[0]


@contextmanager
def tracer_provider_resolution_spy() -> Iterator[list[Any]]:
    """trace.get_tracer only falls through to get_tracer_provider when tracer_provider is None."""
    calls: list[Any] = []
    provider, exporter = make_span_capture()

    def spy_get_tracer_provider() -> TracerProvider:
        calls.append(exporter)
        return provider

    with patch("opentelemetry.trace.get_tracer_provider", side_effect=spy_get_tracer_provider):
        yield calls


@contextmanager
def meter_provider_resolution_spy() -> Iterator[list[Any]]:
    """Records each ambient meter provider resolution (the reader behind the provider it hands out)."""
    calls: list[Any] = []
    provider, reader = make_metric_capture()

    def spy_get_meter_provider() -> MeterProvider:
        calls.append(reader)
        return provider

    with patch("opentelemetry.metrics.get_meter_provider", side_effect=spy_get_meter_provider):
        yield calls


class FileSpanExporter(SpanExporter):
    """Appends one line per finished span to marker_path, so a span can be observed from inside a real
    spawned worker process. records=True writes a JSON record instead of the bare span name."""

    def __init__(self, marker_path: Path, records: bool = False) -> None:
        self._marker_path = marker_path
        self._records = records

    def export(self, spans: Sequence[ReadableSpan]) -> SpanExportResult:
        lines = []
        for span in spans:
            if self._records:
                context = span.context
                parent = span.parent
                record = {
                    "name": span.name,
                    "trace_id": context.trace_id if context is not None else None,
                    "span_id": context.span_id if context is not None else None,
                    "parent_span_id": parent.span_id if parent is not None else None,
                    "attributes": dict(span.attributes) if span.attributes is not None else {},
                }
                lines.append(f"{json.dumps(record)}\n")
            else:
                lines.append(f"{span.name}\n")
        with open(self._marker_path, "a", encoding="utf-8") as handle:
            handle.write("".join(lines))
        return SpanExportResult.SUCCESS

    def shutdown(self) -> None:
        pass


class FileMetricExporter(MetricExporter):
    """Appends one line per exported metric name to marker_path, so a metric can be observed from inside a
    real spawned worker process."""

    def __init__(self, marker_path: Path) -> None:
        super().__init__()
        self._marker_path = marker_path

    def export(self, metrics_data: MetricsData, timeout_millis: float = 10_000, **kwargs: Any) -> MetricExportResult:
        lines = [f"{name}\n" for name in metric_names(metrics_data)]
        with open(self._marker_path, "a", encoding="utf-8") as handle:
            handle.write("".join(lines))
        return MetricExportResult.SUCCESS

    def force_flush(self, timeout_millis: float = 10_000) -> bool:
        return True

    def shutdown(self, timeout_millis: float = 30_000, **kwargs: Any) -> None:
        pass


class _ClassAccumulatorSpanExporter(SpanExporter):
    """Appends finished span names to class state, so a pickled copy (a new object) still appends
    to the list the test holds."""

    captured: ClassVar[list[str]] = []

    def export(self, spans: Sequence[ReadableSpan]) -> SpanExportResult:
        for span in spans:
            type(self).captured.append(span.name)
        return SpanExportResult.SUCCESS

    def shutdown(self) -> None:
        pass


class RebuildingSpanCaptureProvider(ApiTracerProvider):
    """Picklable custom TracerProvider (implements the opentelemetry.trace ABC directly, unlike the
    SDK's TracerProvider, which holds locks). Lazily builds a real SDK provider on the first
    get_tracer() call, wired to a file exporter when marker_path is set, else a class-level
    accumulator. __getstate__ drops the live SDK provider, so instances always pickle cleanly.

    batch=True wires a BatchSpanProcessor with a schedule_delay_millis (BATCH_SCHEDULE_DELAY_MILLIS)
    long enough to never fire within a test, so a span stays buffered until an explicit force_flush()
    drains it, proving a real worker's close() actually flushed rather than merely emitted.

    records=True writes each finished span as a JSON record (see FileSpanExporter) instead of a bare name."""

    def __init__(self, marker_path: Path | None = None, batch: bool = False, records: bool = False) -> None:
        self._marker_path = marker_path
        self._batch = batch
        self._records = records
        self._sdk_provider: TracerProvider | None = None

    def get_tracer(
        self,
        instrumenting_module_name: str,
        instrumenting_library_version: str | None = None,
        schema_url: str | None = None,
        attributes: Any = None,
        **_kwargs: Any,
    ) -> Tracer:
        if self._sdk_provider is None:
            self._sdk_provider = TracerProvider(shutdown_on_exit=False)
            exporter: SpanExporter = (
                FileSpanExporter(self._marker_path, records=self._records)
                if self._marker_path is not None
                else _ClassAccumulatorSpanExporter()
            )
            processor = (
                BatchSpanProcessor(exporter, schedule_delay_millis=BATCH_SCHEDULE_DELAY_MILLIS)
                if self._batch
                else SimpleSpanProcessor(exporter)
            )
            self._sdk_provider.add_span_processor(processor)
        return self._sdk_provider.get_tracer(
            instrumenting_module_name, instrumenting_library_version, schema_url, attributes
        )

    def force_flush(self, timeout_millis: int = 30000) -> bool:
        """Delegates to the SDK provider once one has been built; True (nothing to flush yet) before that."""
        if self._sdk_provider is None:
            return True
        return self._sdk_provider.force_flush(timeout_millis=timeout_millis)

    def __getstate__(self) -> dict[str, Any]:
        return {"_marker_path": self._marker_path, "_batch": self._batch, "_records": self._records}

    def __setstate__(self, state: dict[str, Any]) -> None:
        self._marker_path = state["_marker_path"]
        self._batch = state.get("_batch", False)
        self._records = state.get("_records", False)
        self._sdk_provider = None


class RebuildingMetricCaptureProvider(ApiMeterProvider):
    """Picklable custom MeterProvider. Lazily builds an SDK provider whose reader never exports on its own,
    so only force_flush() writes metric names to marker_path. Pickling drops the live SDK provider."""

    def __init__(self, marker_path: Path) -> None:
        self._marker_path = marker_path
        self._sdk_provider: MeterProvider | None = None

    def get_meter(
        self,
        name: str,
        version: str | None = None,
        schema_url: str | None = None,
        attributes: Any = None,
        **_kwargs: Any,
    ) -> Meter:
        if self._sdk_provider is None:
            reader = PeriodicExportingMetricReader(
                FileMetricExporter(self._marker_path), export_interval_millis=math.inf
            )
            self._sdk_provider = MeterProvider(metric_readers=[reader], shutdown_on_exit=False)
        return self._sdk_provider.get_meter(name, version, schema_url, attributes)

    def force_flush(self, timeout_millis: float = 10_000) -> bool:
        if self._sdk_provider is None:
            return True
        return self._sdk_provider.force_flush(timeout_millis=timeout_millis)

    def __getstate__(self) -> dict[str, Any]:
        return {"_marker_path": self._marker_path}

    def __setstate__(self, state: dict[str, Any]) -> None:
        self._marker_path = state["_marker_path"]
        self._sdk_provider = None


def make_picklable_span_capture() -> tuple[RebuildingSpanCaptureProvider, list[str]]:
    """Picklable TracerProvider wired to a class-level span-name accumulator, reset for this call."""
    _ClassAccumulatorSpanExporter.captured = []
    return RebuildingSpanCaptureProvider(), _ClassAccumulatorSpanExporter.captured


@contextmanager
def _injected_sink_capture() -> Iterator[list[Any]]:
    """Every make_span_capture() call during this context builds a RebuildingSpanCaptureProvider
    instead of the real SDK provider."""
    _ClassAccumulatorSpanExporter.captured = []

    def picklable_span_capture() -> tuple[RebuildingSpanCaptureProvider, None]:
        return RebuildingSpanCaptureProvider(), None

    with patch("mloda.testing.extenders.otel.make_span_capture", side_effect=picklable_span_capture):
        yield _ClassAccumulatorSpanExporter.captured


class OtelExtenderTestMixin(ExtenderContractTestMixin, suite_base=True):
    """Contract for extenders that emit OTel spans. Host provides extender_class and make_otel_extender."""

    def make_otel_extender(self, tracer_provider: TracerProvider, *, raise_on_error: bool | None = None) -> Extender:
        raise NotImplementedError(f"{type(self).__name__} must provide make_otel_extender")

    @classmethod
    def expected_span_names(cls) -> dict[ExtenderHook, str] | None:
        """None skips the per-hook span name check; override to pin the span name for each wrapped hook."""
        return None

    @classmethod
    def expected_span_name(cls, context: HookContext) -> str | None:
        """Span name expected for this hook context; None skips it. Override when names depend on the context."""
        names = cls.expected_span_names()
        return None if names is None else names.get(context.hook)

    @classmethod
    def trace_id_from_run_id(cls, run_id: str) -> int | None:
        """The cross-process correlation mapping; return None to skip the derivation test."""
        return uuid.UUID(run_id).int

    @classmethod
    def raise_on_error_default(cls) -> bool:
        return False

    @classmethod
    def has_backend_sink(cls) -> bool:
        return True

    def ambient_sink_environment(self) -> AbstractContextManager[Any]:
        return nullcontext()

    def sink_resolution_spy(self) -> AbstractContextManager[list[Any]]:
        return tracer_provider_resolution_spy()

    def ambient_sink_captured(self, spy: list[Any]) -> list[Any] | None:
        return [span for exporter in spy for span in exporter.get_finished_spans()]

    @classmethod
    def supports_pickled_sink_capture(cls) -> bool:
        return True

    def injected_sink_capture(self) -> AbstractContextManager[list[Any]]:
        return _injected_sink_capture()

    def make_injected_and_sdk_defaults_extender(self) -> Extender:
        provider, _ = make_span_capture()
        return self.extender_class()(tracer_provider=provider, use_sdk_defaults=True)  # type: ignore[call-arg]

    def make_extender(self, *, raise_on_error: bool | None = None) -> Extender:
        provider, _ = make_span_capture()
        return self.make_otel_extender(provider, raise_on_error=raise_on_error)

    def make_extender_with_sink_probe(self) -> tuple[Extender, Callable[[], Any]]:
        provider, exporter = make_span_capture()
        extender = self.make_otel_extender(provider)
        return extender, lambda: [span.name for span in exporter.get_finished_spans()]

    def make_extender_with_identity_probe(self) -> tuple[Extender, Callable[[], tuple[list[str], str]]] | None:
        provider, exporter = make_span_capture()
        extender = self.make_otel_extender(provider)

        def probe() -> tuple[list[str], str]:
            spans = exporter.get_finished_spans()
            identities = [
                str(span.attributes["mloda.data_access.identity"])
                for span in spans
                if span.name == "mloda.load" and span.attributes and "mloda.data_access.identity" in span.attributes
            ]
            return identities, str([span.attributes for span in spans])

        return extender, probe

    def sink_probe_expected_content(self) -> set[str] | None:
        if self.expected_span_names() is None:
            return None
        # The sink probe and real-worker markers observe real runs, whose calculate step is the data creator.
        creator = PyArrowDataOpsTestDataCreator
        context = make_hook_context(
            hook=self.context_hook(), feature_group_class=f"{creator.__module__}.{creator.__qualname__}"
        )
        name = self.expected_span_name(context)
        return None if name is None else {name}

    def own_failure(self) -> AbstractContextManager[Any]:
        return patch.object(TracerProvider, "get_tracer", side_effect=RuntimeError("otel instrumentation boom"))

    def make_unpicklable_sink_extender(self) -> Extender:
        provider, _ = make_span_capture()
        return self.make_otel_extender(provider)

    @classmethod
    def supports_unpicklable_sink_degrade(cls) -> bool:
        return True

    @classmethod
    def sink_noun(cls) -> str | None:
        return "tracer_provider"

    def test_otel_one_span_per_call(self) -> None:
        provider, exporter = make_span_capture()
        extender = self.make_otel_extender(provider)

        with make_hook_context(hook=self.context_hook()).activate():
            extender(lambda: None)

        single_span(exporter)

    def test_otel_span_names_per_hook(self) -> None:
        expected = self.expected_span_names()
        if expected is None:
            pytest.skip("no expected_span_names declared")
        wraps = self.make_extender().wraps()
        assert set(expected) <= wraps

        for hook in expected:
            context = make_hook_context(hook=hook)
            name = self.expected_span_name(context)
            assert name is not None
            provider, exporter = make_span_capture()
            extender = self.make_otel_extender(provider)
            with context.activate():
                extender(lambda: None)
            assert single_span(exporter).name == name

    def test_otel_wrapped_failure_marks_span_error_and_propagates(self) -> None:
        provider, exporter = make_span_capture()
        extender = self.make_otel_extender(provider)

        def func() -> None:
            raise RuntimeError("inner boom")

        with make_hook_context(hook=self.context_hook()).activate():
            with pytest.raises(RuntimeError, match="inner boom"):
                extender(func)

        span = single_span(exporter)
        assert span.status.status_code == StatusCode.ERROR
        assert span.attributes is not None
        assert "error.type" in span.attributes

    def test_otel_interrupt_marks_span_cancelled_and_propagates(self, caplog: pytest.LogCaptureFixture) -> None:
        provider, exporter = make_span_capture()
        extender = self.make_otel_extender(provider)
        marker = "SENSITIVE_ROW_VALUE_xyz123"

        class _Boom(BaseException):
            pass

        def func() -> None:
            raise _Boom(f"base exception boom: {marker}")

        with make_hook_context(hook=self.context_hook()).activate():
            with caplog.at_level(logging.WARNING):
                with pytest.raises(_Boom):
                    extender(func)

        span = single_span(exporter)
        assert span.status.status_code == StatusCode.UNSET
        assert span.attributes is not None
        assert "error.type" not in span.attributes
        assert span.attributes["mloda.cancel.type"] == f"{_Boom.__module__}.{_Boom.__qualname__}"
        assert marker not in repr(dict(span.attributes))
        assert marker not in (span.status.description or "")
        assert marker not in caplog.text

    def test_otel_wrapped_failure_logs_warning_naming_extender(self, caplog: pytest.LogCaptureFixture) -> None:
        provider, _ = make_span_capture()
        extender = self.make_otel_extender(provider)

        secret = "403 for https://user:password@bucket.example/key?X-Amz-Signature=SIGMARKER row=Jane Doe"  # nosec B105

        def func() -> None:
            raise RuntimeError(secret)

        with make_hook_context(hook=self.context_hook()).activate():
            with caplog.at_level(logging.WARNING):
                with pytest.raises(RuntimeError, match="SIGMARKER row=Jane Doe"):
                    extender(func)

        extender_name = self.extender_class().__name__
        warnings = [r.message for r in caplog.records if r.levelno >= logging.WARNING]
        assert any(extender_name in message and "RuntimeError" in message for message in warnings)
        for part in ("user:password", "SIGMARKER", "Jane Doe", "bucket.example"):
            assert part not in caplog.text

    def test_otel_exception_message_never_leaks_into_span(self) -> None:
        provider, exporter = make_span_capture()
        extender = self.make_otel_extender(provider)
        marker = "SENSITIVE_ROW_VALUE_xyz123"

        def func() -> None:
            raise ValueError(f"invalid value found: {marker}")

        with make_hook_context(hook=self.context_hook()).activate():
            with pytest.raises(ValueError):
                extender(func)

        span = single_span(exporter)
        assert span.attributes is not None
        for value in span.attributes.values():
            assert marker not in str(value)
        for event in span.events:
            if event.attributes is None:
                continue
            for value in event.attributes.values():
                assert marker not in str(value)
        assert marker not in (span.status.description or "")

    def test_otel_carrier_parents_span(self) -> None:
        carrier, trace_id, span_id = inject_parent_carrier()
        provider, exporter = make_span_capture()
        extender = self.make_otel_extender(provider)

        with make_hook_context(hook=self.context_hook(), carrier=carrier).activate():
            extender(lambda: None)

        span = single_span(exporter)
        assert span.context is not None
        assert span.context.trace_id == trace_id
        assert span.parent is not None
        assert span.parent.span_id == span_id

    def test_otel_empty_carrier_falls_through(self) -> None:
        provider, exporter = make_span_capture()
        extender = self.make_otel_extender(provider)

        with make_hook_context(hook=self.context_hook(), carrier={}).activate():
            extender(lambda: None)

        single_span(exporter)

    def test_otel_run_id_derives_trace_id_without_carrier(self) -> None:
        run_id = "018f1e4a-7c3b-7c3b-8c3b-1234567890ab"
        expected_trace_id = self.trace_id_from_run_id(run_id)
        if expected_trace_id is None:
            pytest.skip("no run_id trace id mapping declared")
        provider, exporter = make_span_capture()
        extender = self.make_otel_extender(provider)

        with make_hook_context(hook=self.context_hook(), run_id=run_id, carrier=None).activate():
            extender(lambda: None)

        span = single_span(exporter)
        assert span.context is not None
        assert span.context.trace_id == expected_trace_id

    def test_otel_carrier_wins_over_run_id(self) -> None:
        run_id = "018f1e4a-7c3b-7c3b-8c3b-1234567890ab"
        expected_trace_id = self.trace_id_from_run_id(run_id)
        carrier, carrier_trace_id, _ = inject_parent_carrier()
        if expected_trace_id is not None:
            assert carrier_trace_id != expected_trace_id

        provider, exporter = make_span_capture()
        extender = self.make_otel_extender(provider)

        with make_hook_context(hook=self.context_hook(), run_id=run_id, carrier=carrier).activate():
            extender(lambda: None)

        span = single_span(exporter)
        assert span.context is not None
        assert span.context.trace_id == carrier_trace_id

    def test_otel_input_data_load_query_string_never_reaches_span_attributes(self) -> None:
        provider, exporter = make_span_capture()
        extender = self.make_otel_extender(provider)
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

        with make_hook_context(hook=self.context_hook()).activate():
            extender(outer_func)

        spans = exporter.get_finished_spans()
        assert len(spans) == 2, spans  # the outer call's span plus the nested load span
        for span in spans:
            assert span.attributes is not None
            for value in span.attributes.values():
                assert marker not in str(value), span.attributes
                assert userinfo_marker not in str(value), (
                    f"URI user information reached a span attribute: {span.attributes}"
                )
                assert param_marker not in str(value), f"URI path parameter reached a span attribute: {span.attributes}"
                assert encoded_marker not in str(value), (
                    f"percent-encoded path parameter reached a span attribute: {span.attributes}"
                )
            identity_attribute = span.attributes.get("mloda.data_access.identity")
            if identity_attribute is not None:
                assert identity_attribute == context_identity, span.attributes

    @pytest.mark.parametrize("parenting", ["run_id", "carrier"])
    def test_otel_load_nested_in_calculate_is_child_of_the_calculate_span(self, parenting: str) -> None:
        provider, exporter = make_span_capture()
        extender = self.make_otel_extender(provider)
        wraps = extender.wraps()
        if ExtenderHook.INPUT_DATA_LOAD not in wraps:
            pytest.skip("extender does not wrap INPUT_DATA_LOAD")
        if ExtenderHook.FEATURE_GROUP_CALCULATE_FEATURE not in wraps:
            pytest.skip("extender does not wrap FEATURE_GROUP_CALCULATE_FEATURE")

        # Both contexts share the same correlation (run_id or carrier), so the load span's trace id
        # would match the calculate span's trace id even without a parent-child relationship; the
        # assertions below on span.parent are what actually pin the nesting.
        shared_kwargs: dict[str, Any] = (
            {"run_id": "018f1e4a-7c3b-7c3b-8c3b-1234567890ab"}
            if parenting == "run_id"
            else {"carrier": inject_parent_carrier()[0]}
        )

        outer_context = make_hook_context(hook=ExtenderHook.FEATURE_GROUP_CALCULATE_FEATURE, **shared_kwargs)
        inner_context = make_hook_context(hook=ExtenderHook.INPUT_DATA_LOAD, **shared_kwargs)

        def outer_func() -> None:
            with inner_context.activate():
                extender(lambda: "loaded-data")

        with outer_context.activate():
            extender(outer_func)

        spans = exporter.get_finished_spans()
        assert len(spans) == 2, spans

        expected = self.expected_span_names()
        if expected is not None and ExtenderHook.INPUT_DATA_LOAD in expected:
            load_span = next(span for span in spans if span.name == expected[ExtenderHook.INPUT_DATA_LOAD])
            calculate_span = next(span for span in spans if span is not load_span)
        else:
            span_ids = {span.context.span_id for span in spans if span.context is not None}
            load_span = next(span for span in spans if span.parent is not None and span.parent.span_id in span_ids)
            calculate_span = next(span for span in spans if span is not load_span)

        assert calculate_span.context is not None
        assert load_span.context is not None
        assert load_span.context.trace_id == calculate_span.context.trace_id
        assert load_span.parent is not None
        assert load_span.parent.span_id == calculate_span.context.span_id

    def test_otel_run_all_spans_share_one_trace_id(self) -> None:
        provider, exporter = make_span_capture()
        run_two_features(self.make_otel_extender(provider))

        spans = exporter.get_finished_spans()
        assert len(spans) >= 2
        assert_well_formed_trace(spans)

        names = self.expected_span_names()
        if names is not None and ExtenderHook.FEATURE_GROUP_CALCULATE_FEATURE in names:
            calculate = [s for s in spans if (s.attributes or {}).get("mloda.operation.name") == "calculate"]
            assert calculate, [s.name for s in spans]
            for span in calculate:
                group = (span.attributes or {}).get("mloda.feature_group.name")
                assert isinstance(group, str), span.attributes
                context = make_hook_context(
                    hook=ExtenderHook.FEATURE_GROUP_CALCULATE_FEATURE, feature_group_class=group
                )
                assert span.name == self.expected_span_name(context)

    _TENANT_KEY = "mloda.tenant.id"
    _PROJECT_KEY = "mloda.project.id"
    _PRINCIPAL = "principal-never-exported-xyz"

    @classmethod
    def supports_record_tenant(cls) -> bool:
        """True when the host's extender takes a record_tenant parameter; override to opt out."""
        return "record_tenant" in inspect.signature(cls.extender_class()).parameters

    def make_tenant_extender(self, tracer_provider: Any, **options: Any) -> Extender:
        """The extender built with the record_tenant flag; skips when the host's extender has no such parameter."""
        if not self.supports_record_tenant():
            pytest.skip("host does not support record_tenant")
        return self.extender_class()(tracer_provider=tracer_provider, **options)  # type: ignore[call-arg]

    def _identity_attributes(self, **identity: str | None) -> Mapping[str, Any]:
        provider, exporter = make_span_capture()
        extender = self.make_tenant_extender(provider, record_tenant=True)
        with make_hook_context(hook=self.context_hook(), **identity).activate():
            extender(lambda: None)
        return single_span_attributes(exporter)

    def test_otel_record_tenant_sets_tenant_and_project_on_step_span(self) -> None:
        attributes = self._identity_attributes(tenant_id="tenant-a", project_id="project-b", principal=self._PRINCIPAL)
        assert attributes[self._TENANT_KEY] == "tenant-a"
        assert attributes[self._PROJECT_KEY] == "project-b"
        assert self._PRINCIPAL not in repr(dict(attributes))

    @pytest.mark.parametrize("blank", [None, "", "   "])
    def test_otel_record_tenant_omits_blank_tenant_and_project_independently(self, blank: str | None) -> None:
        attributes = self._identity_attributes(tenant_id=blank, project_id="project-b")
        assert self._TENANT_KEY not in attributes
        assert attributes[self._PROJECT_KEY] == "project-b"
        attributes = self._identity_attributes(tenant_id="tenant-a", project_id=blank)
        assert attributes[self._TENANT_KEY] == "tenant-a"
        assert self._PROJECT_KEY not in attributes

    def test_otel_record_tenant_is_off_by_default(self) -> None:
        provider, exporter = make_span_capture()
        extender = self.make_tenant_extender(provider)
        identity = {"tenant_id": "tenant-a", "project_id": "project-b", "principal": self._PRINCIPAL}
        with make_hook_context(hook=self.context_hook(), **identity).activate():
            extender(lambda: None)
        attributes = single_span_attributes(exporter)
        assert self._TENANT_KEY not in attributes
        assert self._PROJECT_KEY not in attributes
        assert self._PRINCIPAL not in repr(dict(attributes))

    def test_otel_record_tenant_run_all_tags_run_plan_and_step_spans(self) -> None:
        provider, exporter = make_span_capture()
        extender = self.make_tenant_extender(provider, record_tenant=True, trace_scope="plan")
        with verified_context(tenant_id="tenant-a", project_id="project-b", principal=self._PRINCIPAL):
            run_two_features(extender)
        spans = exporter.get_finished_spans()
        by_name: dict[str, list[ReadableSpan]] = {}
        for span in spans:
            by_name.setdefault(span.name, []).append(span)
        assert by_name.get("mloda.run") and by_name.get("mloda.plan"), [span.name for span in spans]
        steps = [span for span in spans if span.name not in ("mloda.run", "mloda.plan")]
        assert steps
        for span in spans:
            attributes = span.attributes or {}
            assert attributes.get(self._TENANT_KEY) == "tenant-a", (span.name, dict(attributes))
            assert attributes.get(self._PROJECT_KEY) == "project-b", (span.name, dict(attributes))
            assert self._PRINCIPAL not in repr(dict(attributes))

    def test_otel_record_tenant_run_all_is_off_by_default(self) -> None:
        provider, exporter = make_span_capture()
        extender = self.make_tenant_extender(provider, trace_scope="plan")
        with verified_context(tenant_id="tenant-a", project_id="project-b", principal=self._PRINCIPAL):
            run_two_features(extender)
        spans = exporter.get_finished_spans()
        assert spans
        for span in spans:
            attributes = dict(span.attributes or {})
            assert self._TENANT_KEY not in attributes and self._PROJECT_KEY not in attributes, (span.name, attributes)
            assert self._PRINCIPAL not in repr(attributes)

    def test_otel_record_tenant_survives_pickling(self, tmp_path: Path) -> None:
        marker = tmp_path / "spans.jsonl"
        extender = self.make_tenant_extender(RebuildingSpanCaptureProvider(marker, records=True), record_tenant=True)
        copy = pickle.loads(pickle.dumps(extender))  # nosec
        identity = {"tenant_id": "tenant-a", "project_id": "project-b"}
        with make_hook_context(hook=self.context_hook(), **identity).activate():
            copy(lambda: None)
        attributes = read_span_records(marker)[0]["attributes"]
        assert attributes[self._TENANT_KEY] == "tenant-a"
        assert attributes[self._PROJECT_KEY] == "project-b"
