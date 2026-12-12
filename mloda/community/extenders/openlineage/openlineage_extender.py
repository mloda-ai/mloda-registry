"""OpenLineageExtender: emits OpenLineage RunEvents for mloda pipeline hooks."""

from __future__ import annotations

import atexit
import importlib.metadata
import logging
import os
import threading
import time
import uuid
import weakref
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any

from mloda.provider import divergence_dicts
from mloda.steward import (
    Extender,
    ExtenderHook,
    HookContext,
    LifecycleOutcome,
    OutputSchema,
    PlanContext,
    RunContext,
    WarnOncePerInstance,
    scrub_credentials,
)

from mloda.community.extenders.openlineage.dataset_naming import load_dataset
from mloda.community.extenders.shared.classification import CLASSIFICATION_KEY, RunClassifications
from mloda.community.extenders.shared.declared import declared_scalars, readable_declared, same_scalar
from mloda.community.extenders.shared.failed_rows import failed_rows_summary
from mloda.community.extenders.shared.open_invocations import OpenInvocationStack
from mloda.community.extenders.shared.provider_sink import drop_unpicklable_provider
from mloda.community.extenders.shared.step_run_id import owner_name as owner_name
from mloda.community.extenders.shared.step_run_id import step_run_id
from mloda.community.extenders.shared.teardown import CLOSE_TIMEOUT, capped_close_timeout
from mloda.community.extenders.shared.tenant import tenant_identity
from mloda.community.extenders.shared.trace_context import active_step_span_ids
from openlineage.client.client import OpenLineageClient
from openlineage.client.event_v2 import InputDataset, Job, OutputDataset, Run, RunEvent, RunState
from openlineage.client.facet_v2 import (
    datasource_dataset,
    output_statistics_output_dataset,
    ownership_dataset,
    ownership_job,
    parent_run,
    processing_engine_run,
    schema_dataset,
    tags_dataset,
)

logger = logging.getLogger(__name__)


OWNER_KEY = "mloda.owner"

_PRODUCER = "https://github.com/mloda-ai/mloda-registry/tree/main/mloda/community/extenders/openlineage"


@dataclass
class _OpenCalculateInvocation:
    """Mutable state for one open FEATURE_GROUP_CALCULATE_FEATURE invocation, shared with any
    INPUT_DATA_LOAD nested inside it via the run_id/job identity."""

    run_id: str
    job: Job
    inputs: list[InputDataset] = field(default_factory=list)


_open_invocations: OpenInvocationStack[_OpenCalculateInvocation] = OpenInvocationStack("openlineage_open_invocations")


@dataclass
class _CloseState:
    """Close state for one client: shared by client identity for an injected client, private for a
    self-built one. `client` pins the id while a registry entry lives."""

    lock: threading.Lock = field(default_factory=threading.Lock)
    closed: bool = False
    result: bool | None = None
    client: OpenLineageClient | None = None


# Process-local, keyed by client identity; values are weak so a closed client is released with
# its last extender.
_shared_close_registry_lock = threading.Lock()
_shared_close_registry: weakref.WeakValueDictionary[int, _CloseState] = weakref.WeakValueDictionary()


# Self-built extenders still alive, closed with the longer drain at interpreter exit.
_live_extenders_lock = threading.Lock()
_live_extenders: weakref.WeakValueDictionary[int, OpenLineageExtender] = weakref.WeakValueDictionary()


def _close_live_extenders_at_exit() -> None:
    with _live_extenders_lock:
        extenders = list(_live_extenders.values())
        _live_extenders.clear()
    for extender in extenders:
        try:
            extender.close(extender._ATEXIT_CLOSE_TIMEOUT)
        except Exception as exc:
            logger.warning("%s failed to close its client at exit: %s", type(extender).__name__, type(exc).__name__)


atexit.register(_close_live_extenders_at_exit)


def _is_transport_failure(exc: BaseException) -> bool:
    """True for an OSError in exc or its cause/context chain (context only when not suppressed), unless it carries
    a 4xx response other than 408/429. Only OSError-based failures (requests transports such as http) trip it."""
    seen: set[int] = set()
    current: BaseException | None = exc
    while current is not None and id(current) not in seen:
        seen.add(id(current))
        if isinstance(current, OSError):
            status = getattr(getattr(current, "response", None), "status_code", None)
            if not (isinstance(status, int) and 400 <= status < 500 and status not in (408, 429)):
                return True
        if current.__cause__ is not None:
            current = current.__cause__
        elif not current.__suppress_context__:
            current = current.__context__
        else:
            current = None
    return False


def _close_released_client(client: OpenLineageClient, class_name: str, timeout: float) -> None:
    """Finalizer body for a self-built client; never references the extender so it can be collected."""
    try:
        client.close(timeout)
    except Exception as exc:
        logger.warning("%s failed to close its client on release: %s", class_name, type(exc).__name__)


def _get_or_create_close_state(client: OpenLineageClient) -> _CloseState:
    key = id(client)
    with _shared_close_registry_lock:
        state = _shared_close_registry.get(key)
        if state is None:
            state = _CloseState(client=client)
            _shared_close_registry[key] = state
        return state


def _step_facets(context: HookContext, producer: str) -> dict[str, Any]:
    # Lazy: attr is openlineage-python's dependency, not ours; a top-level import would blame us.
    from mloda.community.extenders.openlineage._facets import MlodaStepRunFacet

    return {
        "mlodaStep": MlodaStepRunFacet(
            featureGroupVersion=context.feature_group_version,
            pluginVersion=context.plugin_version,
            computeFramework=context.compute_framework_name,
            featureNames=sorted(context.feature_names),
            implementation=context.implementation,
            implementationVersion=context.implementation_version,
            contractVersion=context.contract_version,
            divergences=divergence_dicts(context.divergences) or None,
            allowedVariants=sorted(context.allowed_variants) if context.allowed_variants else None,
            producer=producer,
        )
    }


def _tenant_facets(context: Any, producer: str) -> dict[str, Any]:
    """The mlodaTenant run facet from the context's non-blank identity, {} when there is none."""
    # Lazy: attr is openlineage-python's dependency, not ours; a top-level import would blame us.
    from mloda.community.extenders.openlineage._facets import MlodaTenantRunFacet

    identity = tenant_identity(context)
    if not identity:
        return {}
    return {
        "mlodaTenant": MlodaTenantRunFacet(
            tenantId=identity.get("tenant_id"), projectId=identity.get("project_id"), producer=producer
        )
    }


def _twin_facets(context: Any, producer: str) -> dict[str, Any]:
    """The mlodaTwin run facet from the context's twin key, {} when it has none."""
    # Lazy: attr is openlineage-python's dependency, not ours; a top-level import would blame us.
    from mloda.community.extenders.openlineage._facets import MlodaTwinRunFacet

    twin_key = getattr(context, "twin_key", None)
    if twin_key is None:
        return {}
    return {"mlodaTwin": MlodaTwinRunFacet(twinKey=twin_key, producer=producer)}


def _requested_features(steps: Any) -> list[str] | None:
    """Sorted union of the requested feature names of the compute steps, None when there are none or on odd input."""
    try:
        names: set[str] = set()
        for step in steps or ():
            if getattr(step, "step_kind", None) == "compute":
                names.update(str(n) for n in getattr(step, "requested_feature_names", None) or ())
        return sorted(names) or None
    except Exception:
        return None


def _potential_nan_null_loss(steps: Any) -> list[dict[str, Any]] | None:
    """Snapshot the plan steps flagged with potential NaN/null loss, without options or data."""
    try:
        flagged: list[dict[str, Any]] = []
        for index, step in enumerate(steps or ()):
            if getattr(step, "potential_nan_null_loss", False) is not True:
                continue
            record: dict[str, Any] = {"stepIndex": index}
            step_kind = getattr(step, "step_kind", None)
            if isinstance(step_kind, str):
                record["stepKind"] = step_kind
            for field_name, attribute in (
                ("computeFramework", "compute_framework_name"),
                ("sourceComputeFramework", "source_compute_framework_name"),
                ("resultFramework", "result_framework_name"),
            ):
                if (name := getattr(step, attribute, None)) is not None:
                    record[field_name] = str(name)
            flagged.append(record)
        return flagged or None
    except Exception:
        return None


def _processing_engine_facet(producer: str) -> processing_engine_run.ProcessingEngineRunFacet | None:
    """The mloda engine facet, or None when the mloda distribution is not installed."""
    try:
        engine_version = importlib.metadata.version("mloda")
    except importlib.metadata.PackageNotFoundError:
        return None
    if not engine_version:
        return None
    try:
        adapter_version: str | None = importlib.metadata.version("mloda-community-openlineage") or None
    except importlib.metadata.PackageNotFoundError:
        adapter_version = None
    return processing_engine_run.ProcessingEngineRunFacet(
        name="mloda", version=engine_version, openlineageAdapterVersion=adapter_version, producer=producer
    )


def _with_declared(
    facets: dict[str, Any], declared: dict[str, str | int | float | bool], producer: str
) -> dict[str, Any]:
    """facets plus an mlodaDeclared facet; a key declared differently (type-strict) moves to its conflicts."""
    # Lazy: attr is openlineage-python's dependency, not ours; a top-level import would blame us.
    from mloda.community.extenders.openlineage._facets import MlodaDeclaredDatasetFacet

    previous = facets.get("mlodaDeclared")
    if previous is not None and not isinstance(previous, MlodaDeclaredDatasetFacet):
        return facets
    merged = dict(previous.attributes) if previous is not None else {}
    conflicts = set(previous.conflicts) if previous is not None else set()
    for key, value in declared.items():
        if key in conflicts:
            continue
        if key in merged and not same_scalar(merged[key], value):
            del merged[key]
            conflicts.add(key)
        else:
            merged.setdefault(key, value)
    facet = MlodaDeclaredDatasetFacet(attributes=merged, conflicts=sorted(conflicts), producer=producer)
    return {**facets, "mlodaDeclared": facet}


class OpenLineageExtender(Extender):
    """Emits one OpenLineage START/COMPLETE|FAIL|ABORT RunEvent per calculate invocation, correlating nested
    INPUT_DATA_LOAD calls and the calculate context's input features as inputs. Sink resolution: injected client wins,
    else use_sdk_defaults, else inert. Emits happen synchronously on the calculation thread, so a blocking transport
    delays every wrapped calculation. close() flushes the client, capped at close_timeout (default 1s) and the
    worker's remaining close budget, and is terminal. A self-built client is rebuilt per worker; an injected client
    that can't survive pickling is dropped by a trial-pickle probe and falls back to the resolution rule above,
    while a picklable injected client is pickled as-is. Core calls close() with no args on graceful MULTIPROCESSING
    worker exit; raise close_timeout together with graceful_shutdown_timeout for a buffered transport (e.g.
    async_http, kafka) to fully drain, otherwise events past the budget are lost. The parent-death path is best
    effort. Load datasets are named from core's data_access_identity: s3, gs, abfss and file identities (and absolute
    paths) map to an OpenLineage namespace and name, any other keeps dataset_namespace with the identity as its name;
    the dataSource facet always carries the identity. A step run carries an mlodaTrace facet (traceId, spanId) when its
    own OtelExtender span is current; priority is 110 so OtelExtender wraps outside. Any fallback load of a name
    (core's data_access_identity_is_fallback) marks its dataset with an mlodaDataAccess facet (identityIsFallback
    true), so consumers can tell a placeholder from a dataset. A load's declared attributes (core's
    declared_attributes, values that are not portable JSON numbers dropped) ride on its input dataset as an
    mlodaDeclared facet (present, possibly empty, whenever core read the declaration), and the calculate
    context's declaration rides on every COMPLETE output dataset; a key that loads of one dataset declare
    differently moves from attributes to the facet's conflicts. After a transport failure (connection, timeout,
    HTTP 5xx/408/429) in a run, that run's new steps skip emission for a minute; steps already started still emit
    their terminal event, and raise_on_error=True disables the skip. Only OSError-based failures (requests
    transports such as http) trip it; other transports (kafka, composite, cloud SDKs) never do. Stable subclass
    seams: producer, job_namespace, dataset_namespace, _dispatch, _call_input_data_load, _call_calculate_feature,
    _calculate_run_facets, _calculate_output_facets, _run_with_events; pinned by assert_openlineage_extender_seams
    in mloda.testing. parent_id (and root_parent_id) as {namespace}/{job_name}/{run_id}, or parent_from_env for
    OPENLINEAGE_PARENT_ID/OPENLINEAGE_ROOT_PARENT_ID, attach the run to an orchestrator run.
    classification_undeclared (default None, off) tags each COMPLETE output dataset with its effective
    `mloda.data.classification` in a standard `tags` facet. A group's declared `mloda.owner` (comma separated) becomes
    the calculate job's ownership facet; dataset_owners maps a load's (namespace, name) to its dataset owners.
    Each calculate run also carries an mlodaStep facet (added outside the _calculate_run_facets seam, so a subclass
    cannot drop it there), each COMPLETE output an outputStatistics facet when rows_out is known and an
    mlodaFailedRows facet (counts and reason codes, never positions) when failed rows were reported for it, and the
    parent run a processingEngine facet. COMPLETE outputs carry the step's result attributes as an mlodaResult output
    facet, strings scrubbed. record_tenant (default False) adds an mlodaTenant run facet with the non-blank tenant and
    project to parent and step runs, never the principal. record_option_hashes (default False) adds the plan
    contentHash to the mlodaPlan facet and an mlodaTwin run facet with the twin key to step runs."""

    _ATEXIT_CLOSE_TIMEOUT = 10.0
    _BREAKER_RETRY_AFTER = 60.0
    close_timeout: float = CLOSE_TIMEOUT
    producer: str = _PRODUCER

    def __init__(
        self,
        raise_on_error: bool = False,
        client: OpenLineageClient | None = None,
        job_namespace: str = "mloda",
        dataset_namespace: str = "mloda",
        root_job_name: str = "mloda.run_all",
        use_sdk_defaults: bool = False,
        parent_id: str | None = None,
        root_parent_id: str | None = None,
        parent_from_env: bool = False,
        classification_undeclared: str | None = None,
        dataset_owners: Mapping[tuple[str, str], str | Sequence[str]] | None = None,
        record_tenant: bool = False,
        record_option_hashes: bool = False,
    ) -> None:
        self.record_tenant = record_tenant
        self.record_option_hashes = record_option_hashes
        self._dataset_owners = _normalize_dataset_owners(dataset_owners)
        self._classifications = RunClassifications(classification_undeclared, type(self).__name__)
        self.raise_on_error = raise_on_error
        self._client = client
        self.job_namespace = job_namespace
        self.dataset_namespace = dataset_namespace
        self.root_job_name = root_job_name
        self.use_sdk_defaults = use_sdk_defaults
        self._parent, self._root_parent = _resolve_parent(parent_id, root_parent_id, parent_from_env)
        self._client_lock = threading.Lock()
        self._closed = False
        self._finalizer: weakref.finalize[..., Any] | None = None
        self._tripped_runs: dict[str, float] = {}
        self._started_runs: set[str] = set()
        self._plans: dict[str, tuple[PlanContext, list[str] | None, list[dict[str, Any]] | None]] = {}
        self._inert_warning = WarnOncePerInstance()
        self._pickle_drop_warning = WarnOncePerInstance()
        # Determined by whether a client was injected, not by when the lazy build happens to run.
        self._owns_client = client is None
        # Registry entry if injected, else a private state created upfront for the lazy build.
        self._close_state = _get_or_create_close_state(client) if client is not None else _CloseState()

    @property
    def priority(self) -> int:
        """Default 110, above OtelExtender's 100, so its step span is current while this extender emits."""
        return getattr(self, "_priority", 110)

    @priority.setter
    def priority(self, value: int) -> None:
        self._priority = value

    def _get_client(self) -> OpenLineageClient | None:
        if self._closed or self._close_state.closed:
            raise RuntimeError(f"{type(self).__name__} was closed; it can no longer be used to emit OpenLineage events")
        if self._client is not None:
            return self._client
        if not self.use_sdk_defaults:
            return None
        with self._client_lock:
            if self._client is None:
                client = OpenLineageClient()
                self._client = client
                self._finalizer = weakref.finalize(
                    self, _close_released_client, client, type(self).__name__, self.close_timeout
                )
                self._finalizer.atexit = False
                with _live_extenders_lock:
                    _live_extenders[id(self)] = self
        return self._client

    # Core calls close() with no args on graceful MULTIPROCESSING worker exit and ignores the result.
    def close(self, timeout: float | None = None) -> bool:  # type: ignore[override]
        """Flush the underlying client, capped at close_timeout when timeout is None (core's own no-arg
        call); pass timeout=-1 to wait with no limit and drain fully (inside a worker close even -1 is capped by
        the remaining close budget). A no-op if none has been built yet, waiting out any build in flight.
        Otherwise every closer, including a sibling sharing an injected client, waits for one flush. A close with no
        budget left before that flush ran does not close an injected client: it returns False and leaves the flush
        to a later closer with budget."""
        if timeout is None:
            timeout = self.close_timeout
        with self._client_lock:
            if self._client is None:
                return True
            client = self._client
            state = self._close_state
            if not self._closed:
                self._closed = True
                if self._finalizer is not None:
                    self._finalizer.detach()
                with _live_extenders_lock:
                    _live_extenders.pop(id(self), None)
            state.closed = True

        timeout = capped_close_timeout(timeout)
        remaining = timeout
        if timeout < 0:
            acquired = state.lock.acquire(timeout=-1)
        else:
            # Probe first so an uncontended close passes the caller's timeout to the flush unchanged.
            acquired = state.lock.acquire(timeout=0)
            if not acquired:
                started = time.monotonic()
                acquired = state.lock.acquire(timeout=timeout)
                if acquired:
                    remaining = max(0.0, timeout - (time.monotonic() - started))
        if not acquired:
            return False
        try:
            result = state.result
            if result is None:
                if remaining == 0 and not self._owns_client:
                    # A zero-budget close would drop the shared client's pending events for good, so leave
                    # the flush to a later closer with budget; with none, the injected client stays unflushed.
                    logger.warning("%s close skipped: no close budget left", type(self).__name__)
                    return False
                result = client.close(remaining)
                if not result:
                    logger.warning("%s failed to flush all events within timeout", type(self).__name__)
                state.result = result
            return result
        finally:
            state.lock.release()

    def _emit(self, event: RunEvent, run_id: str | None = None) -> bool:
        client = self._get_client()
        if client is None:
            return False
        if run_id is None:
            context = HookContext.current()
            run_id = context.run_id if context is not None else None
        breaker_run = run_id if run_id is not None and not self.raise_on_error else None
        if breaker_run is not None and event.eventType == RunState.START:
            with self._client_lock:
                tripped_at = self._tripped_runs.get(breaker_run)
                if tripped_at is not None and time.monotonic() - tripped_at >= self._BREAKER_RETRY_AFTER:
                    del self._tripped_runs[breaker_run]
                    tripped_at = None
            if tripped_at is not None:
                logger.debug("%s skips a new step for run %s after a transport failure", type(self).__name__, run_id)
                return False
        try:
            client.emit(event)
        except Exception as exc:
            if breaker_run is not None and _is_transport_failure(exc):
                now = time.monotonic()
                with self._client_lock:
                    self._tripped_runs = {
                        key: at for key, at in self._tripped_runs.items() if now - at < self._BREAKER_RETRY_AFTER
                    }
                    self._tripped_runs[breaker_run] = now
                logger.warning(
                    "%s skips new steps of run %s for %gs after a transport failure: %s",
                    type(self).__name__,
                    run_id,
                    self._BREAKER_RETRY_AFTER,
                    type(exc).__name__,
                )
            raise
        return True

    def _parent_event(
        self,
        state: RunState,
        run: RunContext,
        plan: PlanContext | None,
        event_time: str,
        requested: list[str] | None = None,
        nan_null_loss: list[dict[str, Any]] | None = None,
    ) -> RunEvent:
        assert run.run_id is not None
        facets: dict[str, Any] = {}
        if plan is not None and plan.plan_id is not None:
            # Lazy: attr is openlineage-python's dependency, not ours; a top-level import would blame us.
            from mloda.community.extenders.openlineage._facets import MlodaPlanRunFacet

            facets["mlodaPlan"] = MlodaPlanRunFacet(
                planId=plan.plan_id,
                structureHash=plan.structure_hash,
                contentHash=plan.content_hash if self.record_option_hashes else None,
                origin=plan.origin,
                requestedFeatures=requested,
                potentialNanNullLoss=[dict(record) for record in nan_null_loss] if nan_null_loss else None,
                producer=self.producer,
            )
        if self._parent is not None:
            namespace, name, parent_run_id = self._parent
            facets["parent"] = parent_run.ParentRunFacet(
                run=parent_run.Run(runId=parent_run_id),
                job=parent_run.Job(namespace=namespace, name=name),
                root=self._root_object(),
                producer=self.producer,
            )
        engine = _processing_engine_facet(self.producer)
        if engine is not None:
            facets["processingEngine"] = engine
        if self.record_tenant:
            facets.update(_tenant_facets(run, self.producer))
        return RunEvent(
            eventType=state,
            eventTime=event_time,
            run=Run(runId=run.run_id, facets=facets),
            job=Job(namespace=self.job_namespace, name=self.root_job_name),
            producer=self.producer,
            inputs=[],
            outputs=[],
        )

    def on_run_start(self, run: RunContext, plan: PlanContext, steps: Any) -> None:
        self._classifications.start(run.run_id, steps, raise_on_error=self.raise_on_error)
        if run.run_id is None:
            return
        started_at = run.started_at.isoformat() if run.started_at is not None else _now_iso()
        try:
            requested = _requested_features(steps)
            nan_null_loss = _potential_nan_null_loss(steps)
            emitted = self._emit(
                self._parent_event(RunState.START, run, plan, started_at, requested, nan_null_loss), run_id=run.run_id
            )
        except Exception as exc:
            if self.raise_on_error:
                raise
            logger.warning("%s failed to emit the parent START event: %s", type(self).__name__, type(exc).__name__)
            return
        if emitted:
            with self._client_lock:
                self._started_runs.add(run.run_id)
            self._plans[run.run_id] = (plan, requested, nan_null_loss)

    def on_run_complete(self, run: RunContext, outcome: LifecycleOutcome) -> None:
        if run.run_id is None:
            return
        try:
            with self._client_lock:
                started = run.run_id in self._started_runs
            if started:
                state = {"succeeded": RunState.COMPLETE, "failed": RunState.FAIL}.get(outcome.status, RunState.ABORT)
                plan, requested, nan_null_loss = self._plans.get(run.run_id, (None, None, None))
                try:
                    self._emit(
                        self._parent_event(state, run, plan, _now_iso(), requested, nan_null_loss), run_id=run.run_id
                    )
                except Exception as exc:
                    if self.raise_on_error:
                        raise
                    logger.warning(
                        "%s failed to emit the parent %s event: %s", type(self).__name__, state.name, type(exc).__name__
                    )
        finally:
            with self._client_lock:
                self._tripped_runs.pop(run.run_id, None)
                self._started_runs.discard(run.run_id)
            self._plans.pop(run.run_id, None)
            self._classifications.pop(run.run_id)

    def __getstate__(self) -> dict[str, Any]:
        state = dict(self.__dict__)
        if self._owns_client:
            # Not the helper's job: a self-built client is dropped silently and unconditionally, the copy rebuilds it.
            state["_client"] = None
        elif drop_unpicklable_provider(
            state,
            "client",
            owner_name=type(self).__name__,
            warning=self._pickle_drop_warning,
            log=logger,
            recovery="build its own client in its own process, e.g. under MULTIPROCESSING",
        ):
            # The copy no longer holds an injected client; it will self-build (and own) whatever
            # client it needs from here on, so a later pickle of the copy treats that client as owned.
            state["_owns_client"] = True
        state["_tripped_runs"] = {}
        state["_started_runs"] = set()
        state["_plans"] = {}
        del state["_client_lock"]
        state.pop("_finalizer", None)
        del state["_close_state"]
        return state

    def __setstate__(self, state: dict[str, Any]) -> None:
        self.__dict__.update(state)
        self._client_lock = threading.Lock()
        self._finalizer = None
        self._close_state = _get_or_create_close_state(self._client) if self._client is not None else _CloseState()

    def wraps(self) -> set[ExtenderHook]:
        return {
            ExtenderHook.FEATURE_GROUP_CALCULATE_FEATURE,
            ExtenderHook.INPUT_DATA_LOAD,
        }

    def _log_inert_once(self) -> None:
        self._inert_warning.warn_once(
            lambda: logger.warning(
                "%s is inert: no client injected and use_sdk_defaults is False; no "
                "OpenLineage events will be emitted. Pass a client or use_sdk_defaults=True to enable emission.",
                type(self).__name__,
            )
        )

    def __call__(self, func: Any, *args: Any, **kwargs: Any) -> Any:
        if self._client is None and not self.use_sdk_defaults:
            self._log_inert_once()
            return func(*args, **kwargs)

        context = HookContext.current()
        if context is None:
            return func(*args, **kwargs)

        return self._dispatch(context, func, args, kwargs)

    def _dispatch(self, context: HookContext, func: Any, args: tuple[Any, ...], kwargs: dict[str, Any]) -> Any:
        if context.hook == ExtenderHook.INPUT_DATA_LOAD:
            return self._call_input_data_load(context, func, *args, **kwargs)
        return self._call_calculate_feature(context, func, *args, **kwargs)

    def _call_input_data_load(self, context: HookContext, func: Any, *args: Any, **kwargs: Any) -> Any:
        invocation = _open_invocations.find(self)
        identity = context.data_access_identity
        if invocation is not None and identity is not None:
            namespace, name = load_dataset(identity, self.dataset_namespace)
            existing = next((i for i in invocation.inputs if i.namespace == namespace and i.name == name), None)
            facets: dict[str, Any] = (
                {"dataSource": datasource_dataset.DatasourceDatasetFacet(name=identity, producer=self.producer)}
                if existing is None
                else existing.facets or {}
            )
            if context.data_access_identity_is_fallback is True and "mlodaDataAccess" not in facets:
                # Lazy: attr is openlineage-python's dependency, not ours; a top-level import would blame us.
                from mloda.community.extenders.openlineage._facets import MlodaDataAccessFacet

                facets["mlodaDataAccess"] = MlodaDataAccessFacet(identityIsFallback=True, producer=self.producer)
            owners = self._dataset_owners.get((namespace, name))
            if "mlodaDataAccess" in facets:
                facets.pop("ownership", None)
            elif owners and "ownership" not in facets:
                facets["ownership"] = ownership_dataset.OwnershipDatasetFacet(
                    owners=[ownership_dataset.Owner(name=owner) for owner in owners], producer=self.producer
                )
            declared = readable_declared(context.declared_attributes)
            if declared is not None:
                facets = _with_declared(facets, declared, self.producer)
            if existing is not None:
                existing.facets = facets
            else:
                invocation.inputs.append(InputDataset(namespace=namespace, name=name, facets=facets))
        if invocation is None:
            logger.debug(
                "%s: INPUT_DATA_LOAD has no enclosing open calculate invocation to attach to", type(self).__name__
            )
        return func(*args, **kwargs)

    def _calculate_run_facets(self, context: HookContext, func: Any, args: tuple[Any, ...]) -> dict[str, Any]:
        facets: dict[str, Any] = {}
        if context.run_id is not None:
            facets["parent"] = parent_run.ParentRunFacet(
                run=parent_run.Run(runId=context.run_id),
                job=parent_run.Job(namespace=self.job_namespace, name=self.root_job_name),
                root=self._root_object(),
                producer=self.producer,
            )
        return facets

    def _root_object(self) -> parent_run.Root | None:
        root = self._root_parent or self._parent
        if root is None:
            return None
        namespace, name, run_id = root
        return parent_run.Root(
            run=parent_run.RootRun(runId=run_id), job=parent_run.RootJob(namespace=namespace, name=name)
        )

    def _calculate_output_facets(
        self, context: HookContext, func: Any, args: tuple[Any, ...], name: str, inputs: list[InputDataset]
    ) -> dict[str, Any]:
        return {}

    def _call_calculate_feature(self, context: HookContext, func: Any, *args: Any, **kwargs: Any) -> Any:
        def output_facets(name: str, inputs: list[InputDataset]) -> dict[str, Any]:
            # A raising seam costs that output its extra facets, never the COMPLETE event.
            try:
                return self._calculate_output_facets(context, func, args, name, inputs)
            except Exception as exc:
                logger.warning("%s output facets failed for %s: %s", type(self).__name__, name, type(exc).__name__)
                return {}

        levels = self._classifications.levels(context.run_id)
        declared = readable_declared(context.declared_attributes)

        def build_outputs(inputs: list[InputDataset]) -> list[OutputDataset]:
            fields = _schema_dataset_fields(context.output_schema)
            output_statistics = (
                {
                    "outputStatistics": output_statistics_output_dataset.OutputStatisticsOutputDatasetFacet(
                        rowCount=context.rows_out, producer=self.producer
                    )
                }
                if context.rows_out is not None
                else None
            )
            failed_rows = _failed_rows_facets(context, self.producer)
            result = _result_facets(context, self.producer)
            return [
                _build_output_dataset(
                    self.dataset_namespace,
                    name,
                    fields,
                    self.producer,
                    _with_classification_tag(
                        output_facets(name, inputs)
                        if declared is None
                        else _with_declared(output_facets(name, inputs), declared, self.producer),
                        levels.get(name),
                        self.producer,
                    ),
                    {**(output_statistics or {}), **failed_rows.get(name, {}), **result} or None,
                )
                for name in context.feature_names
            ]

        return self._run_with_events(
            func,
            args,
            kwargs,
            job=Job(
                namespace=self.job_namespace,
                name=owner_name(context, func),
                facets=_job_ownership_facets(declared, self.producer),
            ),
            run_facets={
                **self._calculate_run_facets(context, func, args),
                **_step_facets(context, self.producer),
            },
            declared_inputs=[
                InputDataset(namespace=self.dataset_namespace, name=name)
                for name in sorted(context.input_features or ())
            ],
            build_outputs=build_outputs,
        )

    def _run_with_events(
        self,
        func: Any,
        args: tuple[Any, ...],
        kwargs: dict[str, Any],
        *,
        job: Job,
        run_facets: dict[str, Any],
        declared_inputs: list[InputDataset],
        build_inputs: Callable[[list[InputDataset], BaseException | None], list[InputDataset]] | None = None,
        build_outputs: Callable[[list[InputDataset]], list[OutputDataset]] | None = None,
    ) -> Any:
        """One Run: START, func inside an open invocation, then FAIL/ABORT or COMPLETE. build_inputs gets the
        gathered inputs and the raised exception (None on success); build_outputs gets the gathered inputs and
        runs on success only."""
        context = HookContext.current()
        derived = (
            step_run_id(
                context.run_id, job.name, context.feature_names, context.compute_framework_name, context.step_uuid
            )
            if context is not None
            else None
        )
        run_id = derived or str(uuid.uuid4())
        if self.record_tenant and context is not None:
            run_facets = {**run_facets, **_tenant_facets(context, self.producer)}
        if self.record_option_hashes and context is not None:
            run_facets = {**run_facets, **_twin_facets(context, self.producer)}
        run = Run(runId=run_id, facets=self._with_trace_facet(run_id, run_facets))
        invocation = _OpenCalculateInvocation(run_id=run.runId, job=job, inputs=declared_inputs)

        # Unguarded on purpose: this call must propagate naturally so CompositeExtender's
        # raise_on_error fallback machinery sees the real failure and never double-invokes func.
        started = self._emit_event(RunState.START, run, job, [], [])

        try:
            with _open_invocations.open(self, invocation):
                result = func(*args, **kwargs)
        except BaseException as exc:
            event_state = RunState.FAIL if isinstance(exc, Exception) else RunState.ABORT
            # Guarded: a transport error on the FAIL/ABORT path must not mask the wrapped function's exception.
            try:
                if started:
                    inputs = build_inputs(invocation.inputs, exc) if build_inputs else list(invocation.inputs)
                    self._emit_event(event_state, run, job, inputs, [])
            except Exception as emit_exc:
                logger.warning(
                    "%s failed to emit %s event: %s",
                    type(self).__name__,
                    event_state.name,
                    type(emit_exc).__name__,
                )
            outcome = "failure" if event_state == RunState.FAIL else "abort"
            logger.warning("%s observed %s %s: %s", type(self).__name__, job.name, outcome, type(exc).__name__)
            raise

        if not started:
            return result

        # Guarded: a bug in this post-success block must never corrupt func's already-computed result.
        try:
            inputs = build_inputs(invocation.inputs, None) if build_inputs else list(invocation.inputs)
            outputs = build_outputs(inputs) if build_outputs else []
            self._emit_event(RunState.COMPLETE, run, job, inputs, outputs)
        except Exception as exc:
            logger.warning("%s post-call instrumentation failed: %s", type(self).__name__, type(exc).__name__)

        return result

    def _with_trace_facet(self, run_id: str, run_facets: dict[str, Any]) -> dict[str, Any]:
        """A copy of run_facets with an mlodaTrace pointer to the current span if it is this step's own span."""
        try:
            ids = active_step_span_ids(run_id)
            if ids is None:
                return run_facets
            # Lazy: attr is openlineage-python's dependency, not ours; a top-level import would blame us.
            from mloda.community.extenders.openlineage._facets import MlodaTraceRunFacet

            return {
                **run_facets,
                "mlodaTrace": MlodaTraceRunFacet(traceId=ids[0], spanId=ids[1], producer=self.producer),
            }
        except Exception as exc:
            logger.debug("%s trace facet failed: %s", type(self).__name__, type(exc).__name__)
            return run_facets

    def _emit_event(
        self, state: RunState, run: Run, job: Job, inputs: list[InputDataset], outputs: list[OutputDataset]
    ) -> bool:
        return self._emit(
            RunEvent(
                eventType=state,
                eventTime=_now_iso(),
                run=run,
                job=job,
                producer=self.producer,
                inputs=inputs,
                outputs=outputs,
            )
        )


def _parse_parent_id(value: str) -> tuple[str, str, str] | None:
    """Split {namespace}/{job_name}/{run_id}; the namespace may contain slashes. None unless well formed."""
    parts = value.strip().rsplit("/", 2)
    if len(parts) != 3 or not all(parts):
        return None
    try:
        run_id = str(uuid.UUID(parts[2]))
    except ValueError:
        return None
    return parts[0], parts[1], run_id


def _resolve_parent(
    parent_id: str | None, root_parent_id: str | None, from_env: bool
) -> tuple[tuple[str, str, str] | None, tuple[str, str, str] | None]:
    """Parse the orchestrator parent and root once. Explicit values raise ValueError when malformed; env values
    warn (naming the variable, never its value) and are ignored."""
    if parent_id is not None:
        parent = _parse_parent_id(parent_id)
        if parent is None:
            raise ValueError("parent_id must be '{namespace}/{job_name}/{run_id}' with a UUID run_id")
        if root_parent_id is None:
            return parent, None
        root = _parse_parent_id(root_parent_id)
        if root is None:
            raise ValueError("root_parent_id must be '{namespace}/{job_name}/{run_id}' with a UUID run_id")
        return parent, root
    if root_parent_id is not None:
        raise ValueError("root_parent_id requires parent_id")
    if not from_env:
        return None, None
    parent_value = os.environ.get("OPENLINEAGE_PARENT_ID")
    if not parent_value or not parent_value.strip():
        if os.environ.get("OPENLINEAGE_ROOT_PARENT_ID"):
            logger.warning("OPENLINEAGE_ROOT_PARENT_ID is set without OPENLINEAGE_PARENT_ID; no parent is attached")
        return None, None
    parent = _parse_parent_id(parent_value)
    if parent is None:
        logger.warning("OPENLINEAGE_PARENT_ID is malformed; the run is not attached to an orchestrator parent")
        return None, None
    root_value = os.environ.get("OPENLINEAGE_ROOT_PARENT_ID")
    root = _parse_parent_id(root_value) if root_value else None
    if root_value and root is None:
        logger.warning("OPENLINEAGE_ROOT_PARENT_ID is malformed; the root defaults to the parent")
    return parent, root


def _normalize_dataset_owners(
    dataset_owners: Mapping[tuple[str, str], str | Sequence[str]] | None,
) -> dict[tuple[str, str], tuple[str, ...]]:
    normalized: dict[tuple[str, str], tuple[str, ...]] = {}
    for key, value in (dataset_owners or {}).items():
        if not (isinstance(key, tuple) and len(key) == 2 and all(isinstance(k, str) and k for k in key)):
            raise ValueError("dataset_owners keys must be (namespace, name) tuples of non-empty strings")
        names = [value] if isinstance(value, str) else value
        if not isinstance(names, Sequence) or not all(isinstance(n, str) and n for n in names):
            raise ValueError("dataset_owners values must be a non-empty owner name or a sequence of non-empty names")
        stripped = [n.strip() for n in names]
        if not all(stripped) or any("," in n for n in stripped):
            raise ValueError("dataset_owners names must be non-empty after stripping and must not contain commas")
        unique = tuple(dict.fromkeys(stripped))
        if not unique:
            raise ValueError("dataset_owners must not map a dataset to an empty owner list")
        normalized[key] = unique
    return normalized


def _job_ownership_facets(declared: dict[str, str | int | float | bool] | None, producer: str) -> dict[str, Any]:
    value = declared.get(OWNER_KEY) if declared is not None else None
    if not isinstance(value, str):
        return {}
    names = list(dict.fromkeys(n for n in (part.strip() for part in value.split(",")) if n))
    if not names:
        return {}
    return {
        "ownership": ownership_job.OwnershipJobFacet(
            owners=[ownership_job.Owner(name=n) for n in names], producer=producer
        )
    }


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _failed_rows_facets(context: HookContext, producer: str) -> dict[str, dict[str, Any]]:
    """mlodaFailedRows facet per output name; exact column match wins, else the longest `name~` prefix."""
    from mloda.community.extenders.openlineage._facets import MlodaFailedRowsOutputDatasetFacet

    names = set(context.feature_names)
    assigned: dict[str, list[Any]] = {}
    for entry in context.failed_rows:
        if entry.column in names:
            targets = [entry.column]
        else:
            prefixed = [name for name in names if entry.column.startswith(name + "~")]
            targets = [max(prefixed, key=len)] if prefixed else []
        for target in targets:
            assigned.setdefault(target, []).append(entry)
    facets: dict[str, dict[str, Any]] = {}
    for name, entries in assigned.items():
        summary = failed_rows_summary(entries)
        facets[name] = {
            "mlodaFailedRows": MlodaFailedRowsOutputDatasetFacet(
                count=summary["count"],
                columns={c: dict(v) for c, v in summary["columns"].items()},
                producer=producer,
            )
        }
    return facets


def _result_facets(context: HookContext, producer: str) -> dict[str, Any]:
    """mlodaResult facet from the step's result attributes (strings scrubbed), or {} when there are none."""
    from mloda.community.extenders.openlineage._facets import MlodaResultOutputDatasetFacet

    scalars = declared_scalars(context.result_attributes)
    if not scalars:
        return {}
    attributes = {k: scrub_credentials(v) if isinstance(v, str) else v for k, v in scalars.items()}
    return {"mlodaResult": MlodaResultOutputDatasetFacet(attributes=attributes, producer=producer)}


def _build_output_dataset(
    namespace: str,
    name: str,
    fields: list[schema_dataset.SchemaDatasetFacetFields],
    producer: str,
    extra_facets: dict[str, Any],
    output_facets: dict[str, Any] | None = None,
) -> OutputDataset:
    facets: dict[str, Any] = {}
    first_match = next((f for f in fields if f.name == name), None)
    if first_match is not None:
        facets["schema"] = schema_dataset.SchemaDatasetFacet(fields=[first_match], producer=producer)
    facets.update(extra_facets)
    return OutputDataset(namespace=namespace, name=name, facets=facets, outputFacets=output_facets or {})


def _with_classification_tag(facets: dict[str, Any], level: str | None, producer: str) -> dict[str, Any]:
    """`facets` plus the classification tag, appended to the seam's own tags facet if it returned one."""
    if level is None:
        return facets
    existing = facets.get("tags")
    if existing is not None and not isinstance(existing, tags_dataset.TagsDatasetFacet):
        return facets
    tags = [t for t in (existing.tags or []) if t.key != CLASSIFICATION_KEY] if existing is not None else []
    tags.append(tags_dataset.TagsDatasetFacetFields(key=CLASSIFICATION_KEY, value=level, source="mloda"))
    return {**facets, "tags": tags_dataset.TagsDatasetFacet(tags=tags, producer=producer)}


def _schema_dataset_fields(output_schema: OutputSchema | None) -> list[schema_dataset.SchemaDatasetFacetFields]:
    if output_schema is None:
        return []
    return [
        schema_dataset.SchemaDatasetFacetFields(name=name, type=str(type_) if type_ is not None else None)
        for name, type_ in output_schema
    ]
