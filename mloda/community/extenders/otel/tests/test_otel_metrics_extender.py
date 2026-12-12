"""Tests for OtelMetricsExtender: contract compliance via ExtenderContractTestMixin, plus metric-specific
instrument, attribute, resolution, failure, pickling and close checks.

Direct __call__ tests wrap calls in a manually built HookContext.activate() scope; each gets its own
isolated (MeterProvider, InMemoryMetricReader) pair via the metric_capture fixture.
"""

from __future__ import annotations

import ast
import datetime
import importlib
import inspect
import logging
import pickle  # nosec
import time
import uuid
from collections.abc import Callable, Iterator
from contextlib import AbstractContextManager
from pathlib import Path
from typing import Any
from unittest.mock import Mock, patch

import pytest
from mloda.provider import FailedRows, instrument
from mloda.steward import (
    CompositeExtender,
    Extender,
    ExtenderHook,
    HookContext,
    LifecycleOutcome,
    RunContext,
    pickle_failure_reason,
)
from opentelemetry import metrics, trace
from opentelemetry.sdk.metrics import MeterProvider
from opentelemetry.sdk.metrics.export import Histogram, InMemoryMetricReader, Sum
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter

from mloda.community.extenders.otel import OtelExtender, OtelMetricsExtender
from mloda.community.extenders.otel import otel_extender as otel_extender_module
from mloda.community.extenders.otel import otel_metrics_extender as otel_metrics_extender_module
from mloda.community.extenders.otel.tests.provider_warnings import (
    AmbientProvider,
    ProviderWarningTestMixin,
    patch_ambient_provider,
)
from mloda.community.extenders.shared.teardown import CLOSE_TIMEOUT
from mloda.testing.extenders.contract import ExtenderContractTestMixin
from mloda.testing.extenders.flush import ProviderCloseTestMixin
from mloda.testing.extenders.hook_context import make_hook_context
from mloda.testing.extenders.otel import (
    RebuildingMetricCaptureProvider,
    make_metric_capture,
    meter_provider_resolution_spy,
    metric_names,
    single_span,
)
from mloda.testing.extenders.runners import expected_value_int, run_twin_features, run_value_int

_RUN_DURATION = "mloda.run.duration"
_STEP_DURATION = "mloda.step.duration"
_ROWS_IN = "mloda.step.rows.in"
_ROWS_OUT = "mloda.step.rows.out"
_FAILED_ROWS = "mloda.step.failed_rows"
_RESULT = "mloda.step.result"
_RESULT_KEY = "mloda.result.key"
_STEP_ATTRIBUTES = {"mloda.operation.name", "mloda.feature_group.name", "mloda.compute_framework.name"}
_METRIC_ATTRIBUTE_ALLOWLIST = _STEP_ATTRIBUTES | {"error.type", "mloda.cancel.type", "mloda.run.status"}
_DURATION_BUCKETS = (0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1, 2.5, 5, 10, 30, 60, 120, 300, 600, 1800, 3600)


@pytest.fixture
def metric_capture() -> Iterator[tuple[MeterProvider, InMemoryMetricReader]]:
    """A fresh, isolated (provider, reader) pair per test; never touches the global meter provider."""
    provider, reader = make_metric_capture()
    yield provider, reader
    provider.shutdown()


@pytest.fixture
def ambient_provider(monkeypatch: pytest.MonkeyPatch) -> AmbientProvider:
    """Patch get_meter_provider so no test installs a real global meter provider; starts as the real API default."""
    return patch_ambient_provider(monkeypatch, "opentelemetry.metrics.get_meter_provider", metrics.get_meter_provider())


def _call_once(otel: OtelMetricsExtender, context: HookContext | None = None) -> Any:
    with (context or make_hook_context()).activate():
        return otel(lambda: 42)


def _complete_run(
    otel: OtelMetricsExtender,
    run_id: str | None,
    status: Any = "succeeded",
    error_type: str | None = None,
    started_at: datetime.datetime | None = None,
) -> None:
    otel.on_run_complete(
        RunContext(run_id=run_id, started_at=started_at), LifecycleOutcome(status=status, error_type=error_type)
    )


def _join_context(**kwargs: Any) -> HookContext:
    """Mirrors core's JOIN context shape: no feature group, no feature names."""
    return make_hook_context(
        hook=ExtenderHook.JOIN, feature_group_class=None, feature_group_version=None, feature_names=(), **kwargs
    )


class TestOtelMetricsExtenderContract(ExtenderContractTestMixin, ProviderCloseTestMixin, ProviderWarningTestMixin):
    """OtelMetricsExtender must satisfy the shared Extender contract."""

    @classmethod
    def extender_class(cls) -> type[OtelMetricsExtender]:
        return OtelMetricsExtender

    def make_extender(self, *, raise_on_error: bool | None = None) -> OtelMetricsExtender:
        provider, _ = make_metric_capture()
        if raise_on_error is None:
            return OtelMetricsExtender(meter_provider=provider)
        return OtelMetricsExtender(meter_provider=provider, raise_on_error=raise_on_error)

    def own_failure(self) -> AbstractContextManager[Any]:
        return patch.object(MeterProvider, "get_meter", side_effect=RuntimeError("otel metrics boom"))

    @classmethod
    def raise_on_error_default(cls) -> bool:
        return False

    @classmethod
    def expected_hooks(cls) -> set[ExtenderHook] | None:
        return {
            ExtenderHook.FEATURE_GROUP_CALCULATE_FEATURE,
            ExtenderHook.VALIDATE_INPUT_FEATURE,
            ExtenderHook.VALIDATE_OUTPUT_FEATURE,
            ExtenderHook.INPUT_DATA_LOAD,
            ExtenderHook.JOIN,
        }

    @classmethod
    def has_backend_sink(cls) -> bool:
        return True

    def sink_resolution_spy(self) -> AbstractContextManager[list[Any]]:
        return meter_provider_resolution_spy()

    def ambient_sink_captured(self, spy: list[Any]) -> list[Any] | None:
        return [name for reader in spy for name in metric_names(reader.get_metrics_data())]

    def make_extender_with_sink_probe(self) -> tuple[Extender, Callable[[], Any]]:
        provider, reader = make_metric_capture()
        return OtelMetricsExtender(meter_provider=provider), lambda: metric_names(reader.get_metrics_data())

    def sink_probe_expected_content(self) -> set[str] | None:
        return {_STEP_DURATION}

    def make_injected_and_sdk_defaults_extender(self) -> Extender:
        provider, _ = make_metric_capture()
        return OtelMetricsExtender(meter_provider=provider, use_sdk_defaults=True)

    @classmethod
    def supports_unpicklable_sink_degrade(cls) -> bool:
        return True

    def make_unpicklable_sink_extender(self) -> Extender:
        provider, _ = make_metric_capture()
        return OtelMetricsExtender(meter_provider=provider)

    @classmethod
    def supports_real_worker_sink(cls) -> bool:
        return True

    def make_real_worker_extender_and_marker(self, tmp_path: Path) -> tuple[Extender, Path]:
        # Metrics export only on flush: the marker appears via the worker's close().
        marker_path = tmp_path / "otel_real_worker_metrics.txt"
        provider = RebuildingMetricCaptureProvider(marker_path=marker_path)
        return OtelMetricsExtender(meter_provider=provider), marker_path

    @classmethod
    def sink_noun(cls) -> str | None:
        return "meter_provider"

    @classmethod
    def ambient_provider_getter(cls) -> str:
        return "opentelemetry.metrics.get_meter_provider"

    @classmethod
    def flushed_signal(cls) -> str:
        return "metrics"

    def make_proxy_provider(self) -> metrics.MeterProvider:
        # The real API default (the proxy has no public class), read before the ambient getter is patched.
        return metrics.get_meter_provider()

    def make_noop_provider(self) -> metrics.MeterProvider:
        return metrics.NoOpMeterProvider()

    def api_default_in_effect(self) -> bool:
        return type(metrics.get_meter_provider()).__module__.startswith("opentelemetry.metrics")

    def no_sdk_marker(self) -> str:
        return "found no OpenTelemetry SDK meter provider"

    def module_logger(self) -> logging.Logger:
        return otel_metrics_extender_module.logger

    def inert_guidance_substrings(self) -> tuple[str, ...]:
        return ("use_sdk_defaults=True and configure", "SDK meter provider")

    def make_real_provider_and_signal_check(self) -> tuple[Any, Callable[[], None]]:
        provider, reader = make_metric_capture()
        return provider, lambda: self._assert_step_duration(reader)

    @staticmethod
    def _assert_step_duration(reader: InMemoryMetricReader) -> None:
        assert _STEP_DURATION in metric_names(reader.get_metrics_data())


class TestOtelMetricsResultAttributesContract(TestOtelMetricsExtenderContract):
    """The result-counter option preserves the shared execution and worker contract."""

    def make_extender(self, *, raise_on_error: bool | None = None) -> OtelMetricsExtender:
        provider, _ = make_metric_capture()
        return OtelMetricsExtender(
            meter_provider=provider,
            raise_on_error=False if raise_on_error is None else raise_on_error,
            record_result_attributes=True,
        )

    def make_real_worker_extender_and_marker(self, tmp_path: Path) -> tuple[Extender, Path]:
        marker_path = tmp_path / "otel_real_worker_metrics.txt"
        provider = RebuildingMetricCaptureProvider(marker_path=marker_path)
        return OtelMetricsExtender(meter_provider=provider, record_result_attributes=True), marker_path


class TestOtelMetricsExtenderModule:
    """Both extender modules read shared constants from _constants; the metrics module never imports otel_extender."""

    def test_both_extenders_share_the_constants_module_objects(self) -> None:
        constants_module = importlib.import_module("mloda.community.extenders.otel._constants")
        for name in ("OPERATION_NAMES", "DECLARABLE_HOOKS", "TRACER_NAME"):
            expected = getattr(constants_module, name)
            assert getattr(otel_extender_module, name) is expected, name
            assert getattr(otel_metrics_extender_module, name) is expected, name

    def test_the_instrumentation_scope_name_is_pinned(self) -> None:
        """Renaming the scope breaks trace and metric consumers."""
        constants_module = importlib.import_module("mloda.community.extenders.otel._constants")

        assert constants_module.TRACER_NAME == "mloda_community_otel"

    def test_metrics_module_imports_nothing_from_otel_extender(self) -> None:
        tree = ast.parse(Path(otel_metrics_extender_module.__file__ or "").read_text(encoding="utf-8"))
        imported = [node.module or "" for node in ast.walk(tree) if isinstance(node, ast.ImportFrom)] + [
            alias.name for node in ast.walk(tree) if isinstance(node, ast.Import) for alias in node.names
        ]
        from_names = [
            f"{node.module}.{alias.name}"
            for node in ast.walk(tree)
            if isinstance(node, ast.ImportFrom)
            for alias in node.names
        ]

        assert [name for name in imported + from_names if name.endswith("otel_extender")] == []

    def test_no_import_from_the_private_opentelemetry_metrics_internal_module(self) -> None:
        tree = ast.parse(Path(otel_metrics_extender_module.__file__ or "").read_text(encoding="utf-8"))
        imported = [node.module or "" for node in ast.walk(tree) if isinstance(node, ast.ImportFrom)] + [
            alias.name for node in ast.walk(tree) if isinstance(node, ast.Import) for alias in node.names
        ]

        assert [name for name in imported if name.startswith("opentelemetry.metrics._internal")] == []

    def test_otel_extender_has_no_metrics_surface(self) -> None:
        assert "meter_provider" not in inspect.signature(OtelExtender.__init__).parameters
        assert "otel_metrics" not in Path(otel_extender_module.__file__ or "").read_text(encoding="utf-8")


class TestOtelMetricsExtenderConstructorOptions:
    def test_meter_provider_is_stored_on_construction(
        self, metric_capture: tuple[MeterProvider, InMemoryMetricReader]
    ) -> None:
        provider, _ = metric_capture
        assert OtelMetricsExtender(meter_provider=provider)._meter_provider is provider

    def test_default_meter_provider_is_none(self) -> None:
        assert OtelMetricsExtender()._meter_provider is None

    def test_constructor_parameters(self) -> None:
        parameters = list(inspect.signature(OtelMetricsExtender.__init__).parameters)
        assert parameters == [
            "self",
            "raise_on_error",
            "meter_provider",
            "use_sdk_defaults",
            "record_result_attributes",
            "record_option_hashes",
        ]

    def test_defaults_match_otel_extender_priority_and_close_timeout(self) -> None:
        otel = OtelMetricsExtender()
        assert otel.priority == OtelExtender().priority
        assert otel.close_timeout == CLOSE_TIMEOUT
        assert otel.raise_on_error is False
        assert otel.use_sdk_defaults is False
        assert otel.record_result_attributes is False
        assert otel.record_option_hashes is False


class TestOtelMetricsExtenderPickling:
    @pytest.mark.parametrize("enabled", [False, True])
    def test_result_attribute_option_survives_pickling(self, enabled: bool) -> None:
        otel = OtelMetricsExtender(meter_provider=metrics.NoOpMeterProvider(), record_result_attributes=enabled)

        copy = pickle.loads(pickle.dumps(otel))  # nosec

        assert copy.record_result_attributes is enabled

    @pytest.mark.parametrize("enabled", [False, True])
    def test_record_option_hashes_option_survives_pickling(self, enabled: bool) -> None:
        otel = OtelMetricsExtender(meter_provider=metrics.NoOpMeterProvider(), record_option_hashes=enabled)

        copy = pickle.loads(pickle.dumps(otel))  # nosec

        assert copy.record_option_hashes is enabled

    def test_unpicklable_meter_provider_is_dropped_with_the_documented_warning(
        self, metric_capture: tuple[MeterProvider, InMemoryMetricReader], caplog: pytest.LogCaptureFixture
    ) -> None:
        provider, _ = metric_capture
        reason = pickle_failure_reason(provider)
        otel = OtelMetricsExtender(meter_provider=provider)

        with caplog.at_level(logging.WARNING):
            copy = pickle.loads(pickle.dumps(otel))  # nosec
            pickle.dumps(otel)  # nosec

        warnings = [r.getMessage() for r in caplog.records if r.levelno == logging.WARNING]
        assert warnings == [
            f"OtelMetricsExtender drops an injected meter_provider when pickled or copied because it isn't "
            f"picklable ({reason}); the copy is inert unless use_sdk_defaults=True, which lets it resolve a "
            "provider installed in its own process, e.g. via child_bootstrap under MULTIPROCESSING."
        ]
        assert copy._meter_provider is None

    def test_picklable_provider_is_kept_without_a_warning(self, caplog: pytest.LogCaptureFixture) -> None:
        otel = OtelMetricsExtender(meter_provider=metrics.NoOpMeterProvider())

        with caplog.at_level(logging.WARNING):
            copy = pickle.loads(pickle.dumps(otel))  # nosec

        assert isinstance(copy._meter_provider, metrics.NoOpMeterProvider)
        assert [r for r in caplog.records if r.levelno == logging.WARNING] == []

    def test_pickling_leaves_the_original_provider_in_place(
        self, metric_capture: tuple[MeterProvider, InMemoryMetricReader]
    ) -> None:
        provider, _ = metric_capture
        otel = OtelMetricsExtender(meter_provider=provider)

        pickle.dumps(otel)  # nosec

        assert otel._meter_provider is provider


class _RaisingMeterProvider(metrics.MeterProvider):
    """Picklable meter provider whose get_meter always raises; counts the attempts per instance."""

    def __init__(self, error: Exception) -> None:
        self.error = error
        self.get_meter_calls = 0

    def get_meter(self, *args: Any, **kwargs: Any) -> metrics.Meter:
        self.get_meter_calls += 1
        raise self.error


class _BrokenInstrument:
    def record(self, *args: Any, **kwargs: Any) -> None:
        raise RuntimeError("record boom")

    add = record


class _BrokenMeter:
    def create_histogram(self, *args: Any, **kwargs: Any) -> _BrokenInstrument:
        return _BrokenInstrument()

    create_counter = create_histogram


class _BrokenInstrumentMeterProvider(metrics.MeterProvider):
    """Picklable meter provider whose instruments raise on every record, so only post-call recording fails."""

    def get_meter(self, *args: Any, **kwargs: Any) -> Any:
        return _BrokenMeter()


class _StepBoom(Exception):
    pass


class _Halt(BaseException):
    pass


def _rows_context() -> HookContext:
    return make_hook_context(rows_in=3, rows_out=2)


def _failing_step(otel: OtelMetricsExtender, error: BaseException, context: HookContext | None = None) -> None:
    def func() -> None:
        raise error

    with (context or make_hook_context()).activate():
        with pytest.raises(type(error)) as caught:
            otel(func)
    assert caught.value is error


class TestOtelMetricsExtenderFailureHandling:
    """A failure resolving the meter follows core's raise_on_error; post-call recording never changes the step."""

    @pytest.mark.parametrize("error_class", [RuntimeError, TypeError])
    def test_a_raising_meter_provider_falls_back_with_a_warning_when_raise_on_error_is_false(
        self, caplog: pytest.LogCaptureFixture, error_class: type[Exception]
    ) -> None:
        meter_provider = _RaisingMeterProvider(error_class("meter boom"))
        composite = CompositeExtender([OtelMetricsExtender(meter_provider=meter_provider, raise_on_error=False)])
        calls = 0

        def func() -> int:
            nonlocal calls
            calls += 1
            return 42

        with caplog.at_level(logging.WARNING):
            with make_hook_context().activate():
                assert composite(func) == 42

        assert calls == 1
        assert meter_provider.get_meter_calls == 1
        warnings = [r.getMessage() for r in caplog.records if r.levelno >= logging.WARNING]
        assert any("OtelMetricsExtender" in message for message in warnings), warnings

    def test_a_raising_meter_provider_propagates_before_the_step_when_raise_on_error_is_true(self) -> None:
        meter_provider = _RaisingMeterProvider(RuntimeError("meter boom"))
        composite = CompositeExtender([OtelMetricsExtender(meter_provider=meter_provider, raise_on_error=True)])
        ran = Mock()

        with make_hook_context().activate():
            with pytest.raises(RuntimeError, match="meter boom"):
                composite(ran)

        ran.assert_not_called()

    @pytest.mark.parametrize("raise_on_error", [False, True])
    def test_a_raising_instrument_never_breaks_the_call_and_warns_once(
        self, caplog: pytest.LogCaptureFixture, raise_on_error: bool
    ) -> None:
        otel = OtelMetricsExtender(meter_provider=_BrokenInstrumentMeterProvider(), raise_on_error=raise_on_error)

        with caplog.at_level(logging.WARNING):
            assert _call_once(otel, _rows_context()) == 42
            assert _call_once(otel, _rows_context()) == 42
            _complete_run(otel, "r", started_at=datetime.datetime.now(datetime.timezone.utc))

        messages = [r.getMessage() for r in caplog.records if "metric recording failed" in r.getMessage()]
        assert messages == ["OtelMetricsExtender metric recording failed: RuntimeError"], messages
        assert "record boom" not in caplog.text

    def test_a_raising_instrument_never_replaces_the_steps_own_exception(
        self, caplog: pytest.LogCaptureFixture
    ) -> None:
        otel = OtelMetricsExtender(meter_provider=_BrokenInstrumentMeterProvider(), raise_on_error=True)
        error = _StepBoom("step boom")

        with caplog.at_level(logging.WARNING):
            _failing_step(otel, error)
            _failing_step(otel, _Halt("halt"))

        assert "OtelMetricsExtender metric recording failed: RuntimeError" in caplog.text

    def test_a_raising_instrument_in_on_run_complete_never_raises(self, caplog: pytest.LogCaptureFixture) -> None:
        otel = OtelMetricsExtender(meter_provider=_BrokenInstrumentMeterProvider(), raise_on_error=True)

        with caplog.at_level(logging.WARNING):
            _complete_run(otel, "r", started_at=datetime.datetime.now(datetime.timezone.utc))

        assert "OtelMetricsExtender metric recording failed: RuntimeError" in caplog.text

    def test_recording_failure_warns_once_per_instance(self, caplog: pytest.LogCaptureFixture) -> None:
        otel = OtelMetricsExtender(meter_provider=_BrokenInstrumentMeterProvider())

        with caplog.at_level(logging.WARNING):
            _call_once(otel)
            _call_once(otel)
            assert len(self._failure_records(caplog)) == 1, caplog.records

            copy = pickle.loads(pickle.dumps(otel))  # nosec
            _call_once(copy)
            _call_once(copy)

        assert len(self._failure_records(caplog)) == 2, caplog.records

    @staticmethod
    def _failure_records(caplog: pytest.LogCaptureFixture) -> list[logging.LogRecord]:
        return [r for r in caplog.records if "metric recording failed" in r.getMessage()]


def _collected(reader: InMemoryMetricReader) -> dict[str, Any]:
    data = reader.get_metrics_data()
    if data is None:
        return {}
    return {m.name: m for rm in data.resource_metrics for sm in rm.scope_metrics for m in sm.metrics}


def _points(reader: InMemoryMetricReader, name: str) -> list[Any]:
    metric = _collected(reader).get(name)
    return [] if metric is None else list(metric.data.data_points)


def _single_point(reader: InMemoryMetricReader, name: str) -> Any:
    points = _points(reader, name)
    assert len(points) == 1, (name, points)
    return points[0]


def _failure_type(exc_type: type[BaseException]) -> str:
    return f"{exc_type.__module__}.{exc_type.__qualname__}"


class TestOtelMetricsExtenderMetrics:
    """Metrics emitted through opentelemetry.metrics (API only): step and run durations plus row counters."""

    def test_exactly_five_instruments_with_kinds_units_and_bucket_advisory(
        self, metric_capture: tuple[MeterProvider, InMemoryMetricReader]
    ) -> None:
        provider, reader = metric_capture

        _call_once(OtelMetricsExtender(meter_provider=provider), _rows_context())

        collected = _collected(reader)
        assert set(collected) == {_STEP_DURATION, _ROWS_IN, _ROWS_OUT, _FAILED_ROWS}
        otel = OtelMetricsExtender(meter_provider=provider)
        _complete_run(otel, "r", started_at=datetime.datetime.now(datetime.timezone.utc), status="succeeded")
        collected = _collected(reader)
        assert set(collected) == {_RUN_DURATION, _STEP_DURATION, _ROWS_IN, _ROWS_OUT, _FAILED_ROWS}
        for name in (_RUN_DURATION, _STEP_DURATION):
            assert isinstance(collected[name].data, Histogram), name
            assert collected[name].unit == "s", name
            assert tuple(collected[name].data.data_points[0].explicit_bounds) == _DURATION_BUCKETS, name
        for name in (_ROWS_IN, _ROWS_OUT, _FAILED_ROWS):
            assert isinstance(collected[name].data, Sum), name
            assert collected[name].data.is_monotonic, name
            assert collected[name].unit == "{row}", name

    @pytest.mark.parametrize(
        ("context", "operation", "has_feature_group"),
        [
            (make_hook_context(hook=ExtenderHook.FEATURE_GROUP_CALCULATE_FEATURE), "calculate", True),
            (make_hook_context(hook=ExtenderHook.VALIDATE_INPUT_FEATURE), "validate", True),
            (make_hook_context(hook=ExtenderHook.VALIDATE_OUTPUT_FEATURE), "validate", True),
            (make_hook_context(hook=ExtenderHook.INPUT_DATA_LOAD), "load", True),
            (_join_context(join_type="inner"), "join", False),
        ],
        ids=["calculate", "validate_input", "validate_output", "load", "join"],
    )
    def test_step_duration_attributes_per_hook(
        self,
        metric_capture: tuple[MeterProvider, InMemoryMetricReader],
        context: HookContext,
        operation: str,
        has_feature_group: bool,
    ) -> None:
        provider, reader = metric_capture

        _call_once(OtelMetricsExtender(meter_provider=provider), context)

        point = _single_point(reader, _STEP_DURATION)
        expected = {"mloda.operation.name": operation, "mloda.compute_framework.name": "PyArrowTable"}
        if has_feature_group:
            expected["mloda.feature_group.name"] = "mloda.testing.DummyFeatureGroup"
        assert dict(point.attributes) == expected
        assert point.count == 1
        assert point.sum >= 0

    def test_failure_adds_error_type_records_the_duration_and_propagates(
        self, metric_capture: tuple[MeterProvider, InMemoryMetricReader]
    ) -> None:
        provider, reader = metric_capture
        error = _StepBoom("boom")

        _failing_step(OtelMetricsExtender(meter_provider=provider), error, make_hook_context(rows_in=3, rows_out=2))

        point = _single_point(reader, _STEP_DURATION)
        assert point.attributes["error.type"] == _failure_type(_StepBoom)
        assert point.attributes["mloda.operation.name"] == "calculate"
        assert _points(reader, _ROWS_IN) == []
        assert _points(reader, _ROWS_OUT) == []

    def test_twin_key_attribute_rides_every_step_metric_when_the_switch_is_on(
        self, metric_capture: tuple[MeterProvider, InMemoryMetricReader]
    ) -> None:
        provider, reader = metric_capture
        context = make_hook_context(
            rows_in=3,
            rows_out=2,
            failed_rows=(FailedRows("G", "price", (1,), "parse_error"),),
            twin_key="0123456789ab",
        )

        _call_once(OtelMetricsExtender(meter_provider=provider, record_option_hashes=True), context)

        for name in (_STEP_DURATION, _ROWS_IN, _ROWS_OUT, _FAILED_ROWS):
            assert _single_point(reader, name).attributes["mloda.step.twin_key"] == "0123456789ab", name

    def test_twin_key_attribute_rides_the_failed_step_duration_when_the_switch_is_on(
        self, metric_capture: tuple[MeterProvider, InMemoryMetricReader]
    ) -> None:
        provider, reader = metric_capture

        _failing_step(
            OtelMetricsExtender(meter_provider=provider, record_option_hashes=True),
            _StepBoom("boom"),
            make_hook_context(twin_key="0123456789ab"),
        )

        point = _single_point(reader, _STEP_DURATION)
        assert point.attributes["mloda.step.twin_key"] == "0123456789ab"
        assert point.attributes["error.type"] == _failure_type(_StepBoom)

    @pytest.mark.parametrize(
        ("record_option_hashes", "twin_key"),
        [(False, "0123456789ab"), (True, None)],
        ids=["switch_off", "key_none"],
    )
    def test_twin_key_attribute_is_absent_when_off_or_none(
        self,
        metric_capture: tuple[MeterProvider, InMemoryMetricReader],
        record_option_hashes: bool,
        twin_key: str | None,
    ) -> None:
        provider, reader = metric_capture
        context = make_hook_context(
            rows_in=3,
            rows_out=2,
            failed_rows=(FailedRows("G", "price", (1,), "parse_error"),),
            twin_key=twin_key,
        )

        _call_once(OtelMetricsExtender(meter_provider=provider, record_option_hashes=record_option_hashes), context)

        for name in (_STEP_DURATION, _ROWS_IN, _ROWS_OUT, _FAILED_ROWS):
            assert "mloda.step.twin_key" not in _single_point(reader, name).attributes, name

    def test_base_exception_is_counted_and_propagates(
        self, metric_capture: tuple[MeterProvider, InMemoryMetricReader]
    ) -> None:
        provider, reader = metric_capture

        _failing_step(OtelMetricsExtender(meter_provider=provider), _Halt("halt"))

        attributes = _single_point(reader, _STEP_DURATION).attributes
        assert attributes["mloda.cancel.type"] == _failure_type(_Halt)
        assert "error.type" not in attributes

    def test_success_has_no_error_type(self, metric_capture: tuple[MeterProvider, InMemoryMetricReader]) -> None:
        provider, reader = metric_capture

        _call_once(OtelMetricsExtender(meter_provider=provider), _rows_context())

        assert "error.type" not in _single_point(reader, _STEP_DURATION).attributes

    @pytest.mark.parametrize(
        ("hook", "rows_in", "rows_out", "expected_in", "expected_out"),
        [
            (ExtenderHook.FEATURE_GROUP_CALCULATE_FEATURE, 7, 5, 7, 5),
            (ExtenderHook.FEATURE_GROUP_CALCULATE_FEATURE, None, 5, None, 5),
            (ExtenderHook.FEATURE_GROUP_CALCULATE_FEATURE, None, None, None, None),
            (ExtenderHook.INPUT_DATA_LOAD, None, 9, None, 9),
            (ExtenderHook.VALIDATE_INPUT_FEATURE, 7, 5, None, None),
            (ExtenderHook.VALIDATE_OUTPUT_FEATURE, 7, 5, None, None),
            (ExtenderHook.JOIN, 7, 5, None, None),
        ],
        ids=["calculate", "calculate_no_in", "calculate_no_rows", "load", "validate_in", "validate_out", "join"],
    )
    def test_rows_are_recorded_only_for_calculate_and_load_when_known(
        self,
        metric_capture: tuple[MeterProvider, InMemoryMetricReader],
        hook: ExtenderHook,
        rows_in: int | None,
        rows_out: int | None,
        expected_in: int | None,
        expected_out: int | None,
    ) -> None:
        provider, reader = metric_capture

        _call_once(
            OtelMetricsExtender(meter_provider=provider),
            make_hook_context(hook=hook, rows_in=rows_in, rows_out=rows_out),
        )

        for name, expected in ((_ROWS_IN, expected_in), (_ROWS_OUT, expected_out)):
            if expected is None:
                assert _points(reader, name) == [], name
            else:
                point = _single_point(reader, name)
                assert point.value == expected, name
                assert set(point.attributes) == _STEP_ATTRIBUTES, name

    @pytest.mark.parametrize(
        ("hook", "entries", "expected"),
        [
            (
                ExtenderHook.FEATURE_GROUP_CALCULATE_FEATURE,
                (FailedRows("G", "price", (1, 2), "parse_error"), FailedRows("G", "qty", (2, 5), "null_input")),
                3,
            ),
            (ExtenderHook.FEATURE_GROUP_CALCULATE_FEATURE, (), 0),
            (ExtenderHook.INPUT_DATA_LOAD, (FailedRows("G", "price", (1,), "parse_error"),), None),
            (ExtenderHook.VALIDATE_OUTPUT_FEATURE, (FailedRows("G", "price", (1,), "parse_error"),), None),
        ],
        ids=["calculate_distinct", "calculate_none_records_zero", "load", "validate_out"],
    )
    def test_failed_rows_are_recorded_only_for_calculate(
        self,
        metric_capture: tuple[MeterProvider, InMemoryMetricReader],
        hook: ExtenderHook,
        entries: tuple[FailedRows, ...],
        expected: int | None,
    ) -> None:
        provider, reader = metric_capture

        _call_once(OtelMetricsExtender(meter_provider=provider), make_hook_context(hook=hook, failed_rows=entries))

        if expected is None:
            assert _points(reader, _FAILED_ROWS) == []
        else:
            point = _single_point(reader, _FAILED_ROWS)
            assert point.value == expected
            assert dict(point.attributes) == {
                "mloda.operation.name": "calculate",
                "mloda.feature_group.name": "mloda.testing.DummyFeatureGroup",
                "mloda.compute_framework.name": "PyArrowTable",
            }

    def test_failed_rows_are_not_recorded_when_the_step_fails(
        self, metric_capture: tuple[MeterProvider, InMemoryMetricReader]
    ) -> None:
        provider, reader = metric_capture
        context = make_hook_context(failed_rows=(FailedRows("G", "price", (1,), "parse_error"),))

        _failing_step(OtelMetricsExtender(meter_provider=provider), _StepBoom("boom"), context)

        assert _points(reader, _FAILED_ROWS) == []

    def test_attributes_stay_within_the_allowlist_and_leak_no_identifiers(
        self, metric_capture: tuple[MeterProvider, InMemoryMetricReader]
    ) -> None:
        provider, reader = metric_capture
        otel = OtelMetricsExtender(meter_provider=provider)
        step_uuid = uuid.uuid4()
        secrets = (
            "run-id-secret",
            "plan-id-secret",
            "identity-secret",
            "tenant-secret",
            "feature-secret",
            str(step_uuid),
        )
        for hook in (ExtenderHook.FEATURE_GROUP_CALCULATE_FEATURE, ExtenderHook.INPUT_DATA_LOAD, ExtenderHook.JOIN):
            context = make_hook_context(
                hook=hook,
                rows_in=1,
                rows_out=2,
                run_id="run-id-secret",
                plan_id="plan-id-secret",
                step_uuid=step_uuid,
                worker_index=3,
                data_access_identity="identity-secret",
                data_access_format="csv",
                feature_names=("feature-secret",),
                plugin_version="9.9.9",
                feature_group_version="7",
                tenant_id="tenant-secret",
                project_id="project-secret",
                principal="principal-secret",
                join_type="inner",
                join_keys=("key-secret",),
                declared_attributes={"declared": "declared-secret"},
            )
            _call_once(otel, context)
        _failing_step(
            otel, _StepBoom("boom"), make_hook_context(run_id="run-id-secret", feature_names=("feature-secret",))
        )
        _complete_run(
            otel,
            "run-id-secret",
            started_at=datetime.datetime.now(datetime.timezone.utc),
            status="failed",
            error_type="RuntimeError",
        )

        collected = _collected(reader)
        assert collected
        for name, metric in collected.items():
            for point in metric.data.data_points:
                assert set(point.attributes) <= _METRIC_ATTRIBUTE_ALLOWLIST, (name, dict(point.attributes))
                for value in point.attributes.values():
                    assert not any(secret in str(value) for secret in secrets), (name, dict(point.attributes))
                    assert str(value) not in ("9.9.9", "3", "csv", "key-secret"), (name, dict(point.attributes))

    def test_no_hook_context_records_no_metrics(
        self, metric_capture: tuple[MeterProvider, InMemoryMetricReader]
    ) -> None:
        provider, reader = metric_capture

        assert OtelMetricsExtender(meter_provider=provider)(lambda: 42) == 42

        assert _collected(reader) == {}

    def test_step_duration_times_only_the_wrapped_call(
        self, metric_capture: tuple[MeterProvider, InMemoryMetricReader]
    ) -> None:
        provider, reader = metric_capture

        with make_hook_context().activate():
            OtelMetricsExtender(meter_provider=provider)(lambda: time.sleep(0.05))

        assert 0.05 <= _single_point(reader, _STEP_DURATION).sum < 5

    @pytest.mark.parametrize(
        ("status", "error_type"),
        [
            ("succeeded", None),
            ("failed", "ValueError"),
            ("cancelled", "builtins.SystemExit"),
            ("cancelled", None),
        ],
        ids=["succeeded", "failed", "cancelled", "cancelled_without_type"],
    )
    def test_run_duration_is_recorded_with_the_run_status(
        self, metric_capture: tuple[MeterProvider, InMemoryMetricReader], status: Any, error_type: str | None
    ) -> None:
        provider, reader = metric_capture
        started_at = datetime.datetime.now(datetime.timezone.utc) - datetime.timedelta(seconds=2)

        _complete_run(
            OtelMetricsExtender(meter_provider=provider),
            str(uuid.uuid4()),
            started_at=started_at,
            status=status,
            error_type=error_type,
        )

        point = _single_point(reader, _RUN_DURATION)
        expected: dict[str, str] = {"mloda.run.status": status}
        if error_type is not None:
            expected["mloda.cancel.type" if status == "cancelled" else "error.type"] = error_type
        assert dict(point.attributes) == expected
        assert 2 <= point.sum < 60

    def test_failed_run_without_an_error_type_omits_the_attribute(
        self, metric_capture: tuple[MeterProvider, InMemoryMetricReader]
    ) -> None:
        provider, reader = metric_capture

        _complete_run(
            OtelMetricsExtender(meter_provider=provider),
            "r",
            started_at=datetime.datetime.now(datetime.timezone.utc),
            status="failed",
        )

        assert dict(_single_point(reader, _RUN_DURATION).attributes) == {"mloda.run.status": "failed"}

    def test_run_without_started_at_records_no_duration(
        self, metric_capture: tuple[MeterProvider, InMemoryMetricReader]
    ) -> None:
        provider, reader = metric_capture

        _complete_run(OtelMetricsExtender(meter_provider=provider), "r")

        assert _points(reader, _RUN_DURATION) == []

    def test_run_without_run_id_still_records_the_duration(
        self, metric_capture: tuple[MeterProvider, InMemoryMetricReader]
    ) -> None:
        provider, reader = metric_capture

        _complete_run(
            OtelMetricsExtender(meter_provider=provider),
            None,
            started_at=datetime.datetime.now(datetime.timezone.utc),
            status="succeeded",
        )

        assert _single_point(reader, _RUN_DURATION).count == 1

    def test_run_started_in_the_future_is_clamped_to_zero(
        self, metric_capture: tuple[MeterProvider, InMemoryMetricReader]
    ) -> None:
        provider, reader = metric_capture
        started_at = datetime.datetime.now(datetime.timezone.utc) + datetime.timedelta(hours=1)

        _complete_run(OtelMetricsExtender(meter_provider=provider), "r", started_at=started_at, status="succeeded")

        assert _single_point(reader, _RUN_DURATION).sum == 0

    def test_injected_meter_provider_wins_over_the_ambient_one_end_to_end(
        self, metric_capture: tuple[MeterProvider, InMemoryMetricReader], ambient_provider: AmbientProvider
    ) -> None:
        provider, reader = metric_capture
        ambient, ambient_reader = make_metric_capture()
        ambient_provider.provider = ambient

        _call_once(OtelMetricsExtender(meter_provider=provider, use_sdk_defaults=True), _rows_context())

        assert _single_point(reader, _STEP_DURATION).count == 1
        assert _collected(ambient_reader) == {}

    def test_one_meter_is_created_per_provider_across_extender_instances(
        self, metric_capture: tuple[MeterProvider, InMemoryMetricReader], monkeypatch: pytest.MonkeyPatch
    ) -> None:
        provider, reader = metric_capture
        spy = Mock(wraps=provider.get_meter)
        monkeypatch.setattr(provider, "get_meter", spy)

        for _ in range(5):
            otel = OtelMetricsExtender(meter_provider=provider)
            _call_once(otel, _rows_context())
            _complete_run(otel, "r", started_at=datetime.datetime.now(datetime.timezone.utc), status="succeeded")

        spy.assert_called_once()
        assert spy.call_args.args[0] == "mloda_community_otel"
        assert _single_point(reader, _STEP_DURATION).count == 5

    def test_repeated_recordings_on_the_api_proxy_meter_provider_add_one_meter(
        self, ambient_provider: AmbientProvider
    ) -> None:
        proxy: Any = ambient_provider.provider
        if not hasattr(proxy, "_meters"):
            pytest.skip("global meter provider already installed in this process")
        before = len(proxy._meters)

        for _ in range(5):
            otel = OtelMetricsExtender(use_sdk_defaults=True)
            _call_once(otel, _rows_context())
            _complete_run(otel, "r", started_at=datetime.datetime.now(datetime.timezone.utc))

        assert len(proxy._meters) - before <= 1


class TestOtelMetricsResultAttributes:
    def test_result_attributes_are_not_recorded_by_default(
        self, metric_capture: tuple[MeterProvider, InMemoryMetricReader]
    ) -> None:
        provider, reader = metric_capture

        _call_once(OtelMetricsExtender(meter_provider=provider), make_hook_context(result_attributes={"documents": 3}))

        assert _points(reader, _RESULT) == []
        assert _single_point(reader, _STEP_DURATION).count == 1

    def test_counts_read_the_final_attributes_published_during_calculation(
        self, metric_capture: tuple[MeterProvider, InMemoryMetricReader]
    ) -> None:
        provider, reader = metric_capture
        otel = OtelMetricsExtender(meter_provider=provider, record_result_attributes=True)
        context = make_hook_context(rows_in=3)

        def calculate() -> list[int]:
            HookContext.publish_result_attributes({"documents": 2})
            HookContext.publish_result_attributes({"documents": 5, "empty": 0})
            assert _points(reader, _RESULT) == []
            return [1, 2]

        with context.activate():
            assert otel(instrument(context, calculate)) == [1, 2]

        collected = _collected(reader)
        assert set(collected) == {_RESULT, _STEP_DURATION, _ROWS_IN, _ROWS_OUT, _FAILED_ROWS}
        metric = collected[_RESULT]
        assert isinstance(metric.data, Sum)
        assert metric.data.is_monotonic
        assert metric.unit == "1"
        points = {}
        for point in metric.data.data_points:
            assert point.attributes is not None
            points[point.attributes[_RESULT_KEY]] = point
        assert {key: point.value for key, point in points.items()} == {"documents": 5, "empty": 0}
        for key, point in points.items():
            assert point.attributes is not None
            assert dict(point.attributes) == {
                "mloda.operation.name": "calculate",
                "mloda.feature_group.name": "mloda.testing.DummyFeatureGroup",
                "mloda.compute_framework.name": "PyArrowTable",
                _RESULT_KEY: key,
            }
        assert context.result_attributes == {"documents": 5, "empty": 0}
        assert _single_point(reader, _ROWS_IN).value == 3
        assert _single_point(reader, _ROWS_OUT).value == 2

    def test_counts_accumulate_without_enabling_other_instances_sharing_the_provider(
        self, metric_capture: tuple[MeterProvider, InMemoryMetricReader]
    ) -> None:
        provider, reader = metric_capture
        enabled = OtelMetricsExtender(meter_provider=provider, record_result_attributes=True)
        disabled = OtelMetricsExtender(meter_provider=provider)

        for extender, value in ((disabled, 100), (enabled, 2), (disabled, 100), (enabled, 3)):
            _call_once(extender, make_hook_context(result_attributes={"documents": value}))

        assert _single_point(reader, _RESULT).value == 5
        assert _single_point(reader, _STEP_DURATION).count == 4

    def test_business_keys_and_feature_groups_remain_separate_series(
        self, metric_capture: tuple[MeterProvider, InMemoryMetricReader]
    ) -> None:
        provider, reader = metric_capture
        otel = OtelMetricsExtender(meter_provider=provider, record_result_attributes=True)

        for group, key, value in (("GroupA", "person", 2), ("GroupA", "place", 3), ("GroupB", "person", 4)):
            _call_once(otel, make_hook_context(feature_group_class=group, result_attributes={key: value}))

        points = _points(reader, _RESULT)
        assert {(p.attributes["mloda.feature_group.name"], p.attributes[_RESULT_KEY]): p.value for p in points} == {
            ("GroupA", "person"): 2,
            ("GroupA", "place"): 3,
            ("GroupB", "person"): 4,
        }
        assert set(_collected(reader)) == {_RESULT, _STEP_DURATION, _FAILED_ROWS}

    def test_only_nonnegative_integers_are_counts(
        self, metric_capture: tuple[MeterProvider, InMemoryMetricReader], caplog: pytest.LogCaptureFixture
    ) -> None:
        provider, reader = metric_capture
        context = make_hook_context(
            result_attributes={
                "count": 7,
                "zero": 0,
                "negative": -1,
                "true": True,
                "false": False,
                "fraction": 1.5,
                "integral_float": 2.0,
                "text": "3",
            }
        )

        with caplog.at_level(logging.WARNING):
            _call_once(OtelMetricsExtender(meter_provider=provider, record_result_attributes=True), context)

        assert {p.attributes[_RESULT_KEY]: p.value for p in _points(reader, _RESULT)} == {"count": 7, "zero": 0}
        assert not [r for r in caplog.records if r.levelno >= logging.WARNING]

    @pytest.mark.parametrize(
        "hook",
        [
            ExtenderHook.INPUT_DATA_LOAD,
            ExtenderHook.VALIDATE_INPUT_FEATURE,
            ExtenderHook.VALIDATE_OUTPUT_FEATURE,
            ExtenderHook.JOIN,
        ],
    )
    def test_non_calculate_hooks_do_not_record_result_counts(
        self, metric_capture: tuple[MeterProvider, InMemoryMetricReader], hook: ExtenderHook
    ) -> None:
        provider, reader = metric_capture

        _call_once(
            OtelMetricsExtender(meter_provider=provider, record_result_attributes=True),
            make_hook_context(hook=hook, result_attributes={"documents": 3}),
        )

        assert _points(reader, _RESULT) == []
        assert _single_point(reader, _STEP_DURATION).count == 1

    @pytest.mark.parametrize("error_type", [_StepBoom, _Halt])
    def test_failed_or_cancelled_calculations_do_not_record_published_counts(
        self, metric_capture: tuple[MeterProvider, InMemoryMetricReader], error_type: type[BaseException]
    ) -> None:
        provider, reader = metric_capture
        otel = OtelMetricsExtender(meter_provider=provider, record_result_attributes=True)
        context = make_hook_context()
        error = error_type("failed after publishing")

        def calculate() -> None:
            HookContext.publish_result_attributes({"documents": 3})
            raise error

        with context.activate(), pytest.raises(error_type) as caught:
            otel(instrument(context, calculate))

        assert caught.value is error
        assert _points(reader, _RESULT) == []
        assert _single_point(reader, _STEP_DURATION).count == 1

    def test_no_hook_context_records_no_result_counts(
        self, metric_capture: tuple[MeterProvider, InMemoryMetricReader]
    ) -> None:
        provider, reader = metric_capture

        assert OtelMetricsExtender(meter_provider=provider, record_result_attributes=True)(lambda: 42) == 42

        assert _collected(reader) == {}

    @pytest.mark.parametrize("attributes", [None, {}])
    def test_absent_results_do_not_use_declared_attributes(
        self,
        metric_capture: tuple[MeterProvider, InMemoryMetricReader],
        attributes: dict[str, str | int | float | bool] | None,
    ) -> None:
        provider, reader = metric_capture

        _call_once(
            OtelMetricsExtender(meter_provider=provider, record_result_attributes=True),
            make_hook_context(result_attributes=attributes, declared_attributes={"documents": 3}),
        )

        assert _points(reader, _RESULT) == []

    def test_first_32_portable_scalars_limit_each_calculation_before_count_filtering(
        self, metric_capture: tuple[MeterProvider, InMemoryMetricReader]
    ) -> None:
        provider, reader = metric_capture
        otel = OtelMetricsExtender(meter_provider=provider, record_result_attributes=True)
        values: dict[str, str | int | float | bool] = {
            "out_of_range": 2**63,
            "nonfinite": float("inf"),
            "fraction": 1.5,
            "text": "ignored",
            "boolean": True,
            "negative": -1,
        }
        values.update({f"count_{i}": i for i in range(32)})

        _call_once(otel, make_hook_context(result_attributes=values))

        assert {p.attributes[_RESULT_KEY]: p.value for p in _points(reader, _RESULT)} == {
            f"count_{i}": i for i in range(28)
        }
        _call_once(otel, make_hook_context(result_attributes={"next_calculation": 9}))
        assert {p.attributes[_RESULT_KEY]: p.value for p in _points(reader, _RESULT)} == {
            **{f"count_{i}": i for i in range(28)},
            "next_calculation": 9,
        }

    def test_reused_instrumented_context_does_not_recount_old_results(
        self, metric_capture: tuple[MeterProvider, InMemoryMetricReader]
    ) -> None:
        provider, reader = metric_capture
        otel = OtelMetricsExtender(meter_provider=provider, record_result_attributes=True)
        context = make_hook_context(result_attributes={"stale": 100})

        def calculate() -> None:
            HookContext.publish_result_attributes({"documents": 3})

        with context.activate():
            otel(instrument(context, calculate))
            otel(instrument(context, lambda: None))

        assert {p.attributes[_RESULT_KEY]: p.value for p in _points(reader, _RESULT)} == {"documents": 3}
        assert _single_point(reader, _STEP_DURATION).count == 2


class _SpanProbingMeterProvider(MeterProvider):
    """Real SDK meter provider that records the active span at each get_meter (instrument resolution) call."""

    def __init__(self) -> None:
        self.reader = InMemoryMetricReader()
        super().__init__(metric_readers=[self.reader], shutdown_on_exit=False)
        self.active_spans: list[Any] = []

    def get_meter(self, *args: Any, **kwargs: Any) -> Any:
        span = trace.get_current_span()
        self.active_spans.append((span, span.is_recording()))
        return super().get_meter(*args, **kwargs)


class TestOtelMetricsExtenderRunAll:
    """End-to-end wiring through mloda.user.mloda.run_all, alone and next to OtelExtender."""

    def test_run_all_records_step_and_run_metrics(
        self, metric_capture: tuple[MeterProvider, InMemoryMetricReader]
    ) -> None:
        meter_provider, reader = metric_capture

        values = run_value_int(OtelMetricsExtender(meter_provider=meter_provider))

        assert values == expected_value_int()
        durations = _points(reader, _STEP_DURATION)
        assert any(point.attributes["mloda.operation.name"] == "calculate" for point in durations), durations
        run_points = _points(reader, _RUN_DURATION)
        assert [point.attributes["mloda.run.status"] for point in run_points] == ["succeeded"]

    @pytest.mark.parametrize(("record_option_hashes", "series"), [(True, 2), (False, 1)])
    def test_run_all_twins_split_the_calculate_step_duration_only_when_the_switch_is_on(
        self, metric_capture: tuple[MeterProvider, InMemoryMetricReader], record_option_hashes: bool, series: int
    ) -> None:
        meter_provider, reader = metric_capture

        run_twin_features(OtelMetricsExtender(meter_provider=meter_provider, record_option_hashes=record_option_hashes))

        calculate = [
            point
            for point in _points(reader, _STEP_DURATION)
            if point.attributes["mloda.operation.name"] == "calculate"
            and point.attributes["mloda.feature_group.name"].endswith("MlodaTestingTwinPlusN")
        ]
        assert len(calculate) == series, calculate
        if record_option_hashes:
            assert len({point.attributes["mloda.step.twin_key"] for point in calculate}) == 2

    def test_run_all_with_both_extenders_produces_spans_and_metrics(
        self,
        otel_capture: tuple[TracerProvider, InMemorySpanExporter],
        metric_capture: tuple[MeterProvider, InMemoryMetricReader],
        caplog: pytest.LogCaptureFixture,
    ) -> None:
        tracer_provider, exporter = otel_capture
        meter_provider, reader = metric_capture

        with caplog.at_level(logging.WARNING):
            values = run_value_int(
                OtelExtender(tracer_provider=tracer_provider), OtelMetricsExtender(meter_provider=meter_provider)
            )

        assert values == expected_value_int()
        assert any(span.name.startswith("calculate ") for span in exporter.get_finished_spans())
        assert any(point.attributes["mloda.operation.name"] == "calculate" for point in _points(reader, _STEP_DURATION))
        assert [point.attributes["mloda.run.status"] for point in _points(reader, _RUN_DURATION)] == ["succeeded"]
        assert [r for r in caplog.records if r.levelno >= logging.WARNING] == []

    def test_the_metrics_extender_runs_inside_the_otel_extender_span(
        self, otel_capture: tuple[TracerProvider, InMemorySpanExporter]
    ) -> None:
        tracer_provider, exporter = otel_capture
        meter_provider = _SpanProbingMeterProvider()
        composite = CompositeExtender(
            [OtelMetricsExtender(meter_provider=meter_provider), OtelExtender(tracer_provider=tracer_provider)],
            ExtenderHook.FEATURE_GROUP_CALCULATE_FEATURE,
        )

        with make_hook_context().activate():
            assert composite(lambda: 42) == 42

        [(active, recording)] = meter_provider.active_spans
        assert active.get_span_context().is_valid and recording
        assert single_span(exporter).name == "calculate DummyFeatureGroup"
        assert active.get_span_context().span_id == single_span(exporter).context.span_id
        assert _STEP_DURATION in metric_names(meter_provider.reader.get_metrics_data())


class TestOtelMetricsExtenderClose:
    """Metric-specific close checks; the generic close contract is ProviderCloseTestMixin on the contract host."""

    def test_close_flushes_a_real_meter_provider_and_exports_pending_metrics(self) -> None:
        provider, reader = make_metric_capture()
        otel = OtelMetricsExtender(meter_provider=provider)
        _call_once(otel)

        otel.close()

        assert _STEP_DURATION in metric_names(reader.get_metrics_data())
