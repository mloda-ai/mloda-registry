"""OtelMetricsExtender: emits OpenTelemetry metrics for mloda pipeline hooks (OTel API only)."""

from __future__ import annotations

import logging
import threading
import time
import weakref
from collections.abc import Callable
from datetime import datetime, timezone
from itertools import islice
from typing import Any

from mloda.steward import (
    Extender,
    ExtenderHook,
    HookContext,
    LifecycleOutcome,
    RunContext,
    WarnOncePerInstance,
)
from opentelemetry import metrics
from opentelemetry.metrics import Counter, Histogram, MeterProvider

from mloda.community.extenders.otel._constants import (
    DECLARABLE_HOOKS,
    MAX_DECLARED_KEYS,
    OPERATION_NAMES,
    TRACER_NAME,
    exception_attribute,
    outcome_attribute_key,
)
from mloda.community.extenders.shared.declared import declared_scalars
from mloda.community.extenders.shared.failed_rows import failed_rows_summary
from mloda.community.extenders.shared.provider_sink import configured_provider, drop_unpicklable_provider
from mloda.community.extenders.shared.teardown import CLOSE_TIMEOUT, flush_on_close

logger = logging.getLogger(__name__)

_DURATION_BUCKETS = (0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1, 2.5, 5, 10, 30, 60, 120, 300, 600, 1800, 3600)


def _is_api_default(provider: object) -> bool:
    # The API proxy and no-op providers live in opentelemetry.metrics; the SDK provider does not (no private imports).
    return type(provider).__module__.startswith("opentelemetry.metrics")


_INERT_MESSAGE = (
    "OtelMetricsExtender is inert: no injected meter_provider and use_sdk_defaults is False; no metrics will be "
    "recorded. Inject a meter_provider, or pass use_sdk_defaults=True and configure an OpenTelemetry SDK "
    "meter provider, to enable recording."
)

_NO_SDK_PROVIDER_MESSAGE = (
    "OtelMetricsExtender found no OpenTelemetry SDK meter provider while use_sdk_defaults is True; no metrics "
    "will be exported. Configure an SDK MeterProvider with a reader via opentelemetry.metrics.set_meter_provider "
    "(install opentelemetry-sdk if missing; under MULTIPROCESSING, in each worker via child_bootstrap), "
    "or inject a meter_provider."
)


class Instruments:
    def __init__(self, provider: MeterProvider, meter_name: str) -> None:
        meter = metrics.get_meter(meter_name, meter_provider=provider)
        self.run_duration: Histogram = meter.create_histogram(
            "mloda.run.duration", unit="s", explicit_bucket_boundaries_advisory=_DURATION_BUCKETS
        )
        self.step_duration: Histogram = meter.create_histogram(
            "mloda.step.duration", unit="s", explicit_bucket_boundaries_advisory=_DURATION_BUCKETS
        )
        self.rows_in: Counter = meter.create_counter("mloda.step.rows.in", unit="{row}")
        self.rows_out: Counter = meter.create_counter("mloda.step.rows.out", unit="{row}")
        self.failed_rows: Counter = meter.create_counter("mloda.step.failed_rows", unit="{row}")
        self.result: Counter = meter.create_counter("mloda.step.result", unit="1")


# One meter and instrument set per provider object for the whole process (the API proxy provider
# would otherwise append a meter and proxy instruments on every get_meter call).
_INSTRUMENTS: weakref.WeakKeyDictionary[Any, Instruments] = weakref.WeakKeyDictionary()
_INSTRUMENTS_LOCK = threading.Lock()


def instruments_for(provider: MeterProvider, meter_name: str) -> Instruments:
    with _INSTRUMENTS_LOCK:
        try:
            cached = _INSTRUMENTS.get(provider)
        except TypeError:  # not weak-referenceable or not hashable: build uncached
            return Instruments(provider, meter_name)
        if cached is None:
            cached = _INSTRUMENTS[provider] = Instruments(provider, meter_name)
        return cached


def record_step(
    instruments: Instruments,
    context: HookContext,
    seconds: float,
    exc: BaseException | None,
    record_result_attributes: bool = False,
    record_option_hashes: bool = False,
) -> None:
    """Step duration always; successful rows and optional calculate result counts."""
    attributes: dict[str, str] = {"mloda.operation.name": OPERATION_NAMES.get(context.hook, "unknown")}
    if context.feature_group_class is not None:
        attributes["mloda.feature_group.name"] = context.feature_group_class
    if context.compute_framework_name is not None:
        attributes["mloda.compute_framework.name"] = context.compute_framework_name
    if record_option_hashes and context.twin_key is not None:
        attributes["mloda.step.twin_key"] = context.twin_key
    duration_attributes = attributes
    if exc is not None:
        key, name = exception_attribute(exc)
        duration_attributes = {**attributes, key: name}
    instruments.step_duration.record(seconds, duration_attributes)
    if exc is None and context.hook in DECLARABLE_HOOKS:
        if context.rows_in is not None:
            instruments.rows_in.add(context.rows_in, attributes)
        if context.rows_out is not None:
            instruments.rows_out.add(context.rows_out, attributes)
        if context.hook == ExtenderHook.FEATURE_GROUP_CALCULATE_FEATURE:
            instruments.failed_rows.add(failed_rows_summary(context.failed_rows)["count"], attributes)
        if record_result_attributes and context.hook == ExtenderHook.FEATURE_GROUP_CALCULATE_FEATURE:
            for key, value in islice(declared_scalars(context.result_attributes).items(), MAX_DECLARED_KEYS):
                if isinstance(value, int) and not isinstance(value, bool) and value >= 0:
                    instruments.result.add(value, {**attributes, "mloda.result.key": key})


def record_run(instruments: Instruments, run: RunContext, outcome: LifecycleOutcome) -> None:
    """Run duration since started_at (clamped at 0); skipped when started_at is unknown."""
    started_at = run.started_at
    if started_at is None:
        return
    attributes: dict[str, str] = {"mloda.run.status": outcome.status}
    key = outcome_attribute_key(outcome.status)
    if key is not None and outcome.error_type is not None:
        attributes[key] = outcome.error_type
    seconds = max(0.0, (datetime.now(timezone.utc) - started_at).total_seconds())
    instruments.run_duration.record(seconds, attributes)


class OtelMetricsExtender(Extender):
    """Records run and step durations and step row counts for wrapped hooks.
    Also counts failed rows (mloda.step.failed_rows) on successful calculate calls, 0 included.

    Uses the injected meter_provider, else the global one with use_sdk_defaults, else is inert (warns once).
    record_result_attributes opts into counters for non-negative integer result attributes from calculate hooks.
    record_option_hashes (default False) adds `mloda.step.twin_key` to the step metrics (one series per twin).
    close() flushes the provider and never calls shutdown(). Chains inside OtelExtender by default."""

    close_timeout: float = CLOSE_TIMEOUT

    def __init__(
        self,
        raise_on_error: bool = False,
        meter_provider: MeterProvider | None = None,
        use_sdk_defaults: bool = False,
        record_result_attributes: bool = False,
        record_option_hashes: bool = False,
    ) -> None:
        self.raise_on_error = raise_on_error
        self._meter_provider = meter_provider
        self.use_sdk_defaults = use_sdk_defaults
        self.record_result_attributes = record_result_attributes
        self.record_option_hashes = record_option_hashes
        self._inert_warning = WarnOncePerInstance()  # shared by the inert and no-SDK warnings
        self._pickle_drop_warning = WarnOncePerInstance()
        self._failure_warning = WarnOncePerInstance()

    def wraps(self) -> set[ExtenderHook]:
        return set(OPERATION_NAMES)

    def _configured_provider(self) -> MeterProvider | None:
        """Injected provider wins, else the global meter provider when use_sdk_defaults, else None."""
        return configured_provider(self._meter_provider, self.use_sdk_defaults, metrics.get_meter_provider)

    def _resolve_provider(self) -> MeterProvider | None:
        provider = self._configured_provider()
        if provider is None:
            self._warn_once(_INERT_MESSAGE)
        elif self.use_sdk_defaults and self._meter_provider is None and _is_api_default(provider):
            self._warn_once(_NO_SDK_PROVIDER_MESSAGE)
        return provider

    def _warn_once(self, message: str) -> None:
        self._inert_warning.warn_once(lambda: logger.warning(message))

    def _guarded(self, action: Callable[[], None]) -> None:
        """Best effort: never changes the wrapped call's result or exception."""
        try:
            action()
        except Exception as exc:
            error_name = type(exc).__name__
            self._failure_warning.warn_once(
                lambda: logger.warning("%s metric recording failed: %s", type(self).__name__, error_name)
            )

    def _record(self, instruments: Instruments | None, record: Callable[[Instruments], None]) -> None:
        if instruments is not None:
            self._guarded(lambda: record(instruments))

    def _instruments(self) -> Instruments | None:
        provider = self._resolve_provider()
        return None if provider is None else instruments_for(provider, TRACER_NAME)

    def on_run_complete(self, run: RunContext, outcome: LifecycleOutcome) -> None:
        self._guarded(lambda: self._record(self._instruments(), lambda i: record_run(i, run, outcome)))

    def __call__(self, func: Any, *args: Any, **kwargs: Any) -> Any:
        context = HookContext.current()
        if context is None:
            return func(*args, **kwargs)
        instruments = self._instruments()
        started = time.perf_counter()
        try:
            result = func(*args, **kwargs)
        except BaseException as exc:
            seconds = time.perf_counter() - started
            error = exc
            self._record(
                instruments,
                lambda i: record_step(i, context, seconds, exc=error, record_option_hashes=self.record_option_hashes),
            )
            raise
        seconds = time.perf_counter() - started
        self._record(
            instruments,
            lambda i: record_step(
                i,
                context,
                seconds,
                exc=None,
                record_result_attributes=self.record_result_attributes,
                record_option_hashes=self.record_option_hashes,
            ),
        )
        return result

    # Core calls close() with no args on graceful MULTIPROCESSING worker exit and ignores the result.
    def close(self) -> None:
        """Best-effort flush of the provider within the close budget; never raises."""
        flush_on_close(
            type(self).__name__,
            self._configured_provider,
            self.close_timeout,
            log=logger,
            noun="meter_provider",
            signal="metrics",
        )

    def __getstate__(self) -> dict[str, Any]:
        state = dict(self.__dict__)
        drop_unpicklable_provider(
            state, "meter_provider", owner_name=type(self).__name__, warning=self._pickle_drop_warning, log=logger
        )
        return state
