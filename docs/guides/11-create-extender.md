# Create an Extender Plugin

Add cross-cutting concerns (logging, tracing, metrics) to mloda pipelines.

## Required Methods

| Method | Required | Description |
|--------|----------|-------------|
| `wraps()` | Yes | Return `Set[ExtenderHook]` of hooks to wrap |
| `__call__(func, *args, **kwargs)` | Yes | Wrap and execute the function |
| `priority` | No | Execution order (lower = first, default 100) |
| `raise_on_error` | No | If `True` (default), a failure of this extender breaks the calculation. Set `False` for warning-only extenders |
| `never_fall_back` | No | For gates: `True` makes a failure always propagate, whatever `raise_on_error` says. Default `False` |
| `use_sdk_defaults` | No | For an extender with an external sink: `True` delegates sink resolution to the vendor SDK's own defaults. Default `False` keeps the extender inert until a client/provider is injected |

## Available Hooks

| Hook | When It Runs |
|------|--------------|
| `FEATURE_GROUP_CALCULATE_FEATURE` | Wraps `calculate_feature()` |
| `VALIDATE_INPUT_FEATURE` | Before calculation |
| `VALIDATE_OUTPUT_FEATURE` | After calculation |
| `FEATURE_GROUP_MATCHED` | Wraps feature group resolution |
| `INPUT_DATA_LOAD` | Wraps input data loading inside the active calculation context ([details](#hook-context-for-data-loads)) |
| `INPUT_DATA_MATCH` | At planning, wraps each probe of a candidate source group; a gate's raise refuses that group ([details](#reader-match-hook)) |
| `JOIN` | Wraps merging joined data |

## Example

```python
from typing import Any
from mloda.steward import Extender, ExtenderHook


class MyExtender(Extender):
    def __init__(self, raise_on_error: bool = True) -> None:
        self.raise_on_error = raise_on_error

    def wraps(self) -> set[ExtenderHook]:
        return {ExtenderHook.FEATURE_GROUP_CALCULATE_FEATURE}

    def __call__(self, func: Any, *args: Any, **kwargs: Any) -> Any:
        # Before logic
        result = func(*args, **kwargs)
        # After logic
        return result
```

## Never Change Data

An extender never changes data on any hook: it returns exactly what the wrapped function returned ([core decision](https://github.com/mloda-ai/mloda/issues/1529)). Core discards an extender's return value once it has called the wrapped function, so a returned replacement is ignored; an extender that never calls it still returns its own value. Core does not prevent mutating the loaded data or other shared arguments in place, so the rule stays on the extender. `OtelExtender`'s `mask` receives the calculate result itself (for the `capture_content` preview): return a masked copy, never mask in place. The preview is then passed through core's `scrub_credentials`, a backstop for DSNs, presigned URLs and bearer or Authorization tokens the mask misses (not a replacement for it); values under a secret-named or Authorization mapping key are redacted whole. Previews are opt-in, see [Privacy defaults](12-export-telemetry.md#privacy-defaults); when the env var enables capture without a mask, one WARNING is logged per instance (per copy after pickling). Under `MULTIPROCESSING` the mask must pickle (a module-level function, not a lambda).

## Chaining and Error Handling

Multiple extenders for the same hook chain automatically (sorted by priority, numerically lower first, so outermost). `OpenLineageExtender` defaults to priority 110, so `OtelExtender` and other priority-100 extenders wrap outside it.

Override `on_plan_start(plan)` and `on_plan_complete(plan, outcome)` for planning (exceptions are logged, never propagated), and `on_run_start(run, plan, steps)` (parent, once per run, before setup; an exception refuses the run when `raise_on_error` or `never_fall_back` is set). Override `on_run_complete(self, run: RunContext, outcome: LifecycleOutcome)` (both from `mloda.steward`) to act once a run ends. It fires once per run in the parent, in every mode, with a succeeded, failed or cancelled outcome. An exception is logged, unless the extender sets `raise_on_run_complete = True` and the outcome succeeded, then it is re-raised after every extender was called.

`PlanContext.structure_hash` is a deterministic plan fingerprint (`mloda.steward.plan_structure_hash`), equal across runs, processes and sessions of the same plan, unlike `plan_id`. It is `None` in `on_plan_start` and set in `on_plan_complete` (after a successful plan) and `on_run_start`. `PlanContext.content_hash` is the same fingerprint covering option values, with the same lifecycle, recorded only behind `record_option_hashes` (see the export guide). `PlanContext.origin` names the entry point: `run_all`, `stream_all`, `prepare`, `explain` or `diagnose` (`prepare` also for the runs of a prepared session); it is `None` for a hand-built context.

Extender failures are breaking by default, both for a single extender and in a chain: the exception propagates and the calculation fails. An extender opts into warning-only behavior by setting `raise_on_error = False` (commonly a constructor argument). Its failure is then logged as a warning and the wrapped function still runs. Non-critical or observability extenders should pass `False`.

Only the extender's own failure is caught. An exception raised by the wrapped function always propagates, and the wrapped function is never run twice.

An extender that refuses a call by raising (a gate) sets `never_fall_back = True`, so the refusal propagates whatever `raise_on_error` says; without it, a warning-only extender that raises before delegating is logged and the wrapped function runs anyway. Give a gate a `priority` strictly below every other extender on its hooks, so it runs outermost and no outer extender that catches errors from `func` can swallow the refusal; ties break deterministically: `never_fall_back` extenders first, then `priority`, then class module and qualified name. Core selects each hook's extender once per run, and `never_fall_back` gates hold even against a buggy plugin or extender. See core's [error handling](https://github.com/mloda-ai/mloda/blob/0.23.0/docs/docs/chapter1/extender.md#4-error-handling).

## Pickle Compatibility

Only needed with `ParallelizationMode.MULTIPROCESSING`. Avoid unpicklable instance variables (locks, tracers, connections). Use class-level storage or create resources lazily in `__call__()`.

The OTel and OpenLineage extenders trial-pickle an injected sink (`client` for `OpenLineageExtender`, `tracer_provider` for `OtelExtender`, `meter_provider` for `OtelMetricsExtender`) whenever a copy is made (worker processes under `MULTIPROCESSING`). A picklable sink is pickled as-is and survives into the worker. An unpicklable one is dropped instead: logged once per instance at WARNING, naming the sink and the underlying pickle exception's type, and the resulting copy is inert unless `use_sdk_defaults=True`. With `use_sdk_defaults=True`, `OtelExtender` resolves a provider installed in the worker via `child_bootstrap` passed to `run_all`, and `OpenLineageExtender` builds its own client lazily per worker (`OtelMetricsExtender`: see [Sink Resolution](#sink-resolution)). `LineageFacetsExtender` inherits `OpenLineageExtender`'s behavior. `AuditExtender` pickles its sink as-is, so a custom sink that cannot pickle fails the copy: `NdjsonAuditSink` opens its file per write, and `OtelLogAuditSink` looks up the worker's global logger provider on every write; the copy drops its signer material, so it never seals. For your own extender with an injected sink, create a `WarnOncePerInstance` from `mloda.steward` in `__init__` and warn through it in `__getstate__` when `pickle_failure_reason` reports the sink unpicklable, as the OTel and OpenLineage extenders do.

A self-built `OpenLineageExtender` client is closed by `close()`, when its extender is garbage collected (on the thread that drops the last reference, capped at `close_timeout` as read when the client is built), or at interpreter exit in the parent (up to 10s per extender). `MULTIPROCESSING` workers rely on core's `close()`. A transport's close is one-shot, so a close with no budget left (`close(0)`, or a spent worker deadline) does not close an injected client: it returns `False` and leaves the flush to a later closer with budget.

Core calls each worker copy's `close()` when a `MULTIPROCESSING` worker exits, normally or after an error, best effort within the run's `graceful_shutdown_timeout` (default 2.0s, shared by that worker's extenders); the parent-death watchdog path is best effort too and can skip it (see core's `Extender.close`). Each registry extender flushes its sink in `close()`, capped at its own `close_timeout` (default 1s, on the sink for `OtelLogAuditSink`), so one slow sink cannot starve the others. `close_timeout` is a class attribute, not a constructor argument: set it on the instance (`extender.close_timeout = 5.0`) or a subclass. Inside a worker close, each flush is also capped at what is left of the shared deadline (`capped_close_timeout` in `mloda.community.extenders.shared.teardown`), even for a no-cap `close_timeout` or `OpenLineageExtender.close(-1)`. Close order is not guaranteed, so a late extender can get little or no budget; raise `graceful_shutdown_timeout` (`run_all`, `stream_all`, `Session.run`/`stream_run`) together with `close_timeout` if a sink must drain fully. OpenLineage's `async_http` transport still joins its worker thread without a limit after the capped wait, so an in-flight request can overrun both. That makes a buffered sink fine under `MULTIPROCESSING`: OpenLineage `async_http` or kafka transports, and an OTel `BatchSpanProcessor` (`BatchLogRecordProcessor` for `OtelLogAuditSink`) installed by `child_bootstrap`, as long as the flush fits inside `graceful_shutdown_timeout`. Events past the budget are still lost, though a flush that hits its `close_timeout` keeps running in the background rather than being cancelled, until the worker process exits. `AuditExtender.close()` delegates to the sink's own optional `flush()`, so only `OtelLogAuditSink` is capped this way (its own `close_timeout`); a custom sink's `flush()` has no cap unless it applies one itself, e.g. via `capped_close_timeout`.

## Secrets

`read_credential` is refused inside every hook: the readable window is open only inside `calculate_feature` (a source group's `load_neutral` included) and an artifact saver, never around an extender. `ExtenderContractTestMixin` pins this for every host (see [Testing](#testing)). Exporting needs no credential in the process either (see [No credential in the process](12-export-telemetry.md#no-credential-in-the-process)). An extender that needs a key takes it as a constructor argument, and the caller reads the environment or a secret store, as with `OtelLogAuditSink(user_hash_key=...)`. Such a key is fixed for the session (no per-run rotation; prepare a new session to change it) and travels in the pickled extender under `MULTIPROCESSING`, so treat that pickle as secret material. Feature groups read secrets by handle instead (see [Secrets](feature-group-patterns/11-options.md#secrets)).

## Emitting on the calculation thread

Extender code runs inline with the wrapped call: a blocking sink stalls every call, and with `raise_on_error=True` a sink failure fails the run. For OpenLineage under SYNC and THREADING, prefer the `async_http` transport or a short timeout (via `OPENLINEAGE_CONFIG` or `OPENLINEAGE__TRANSPORT__*`), and keep `raise_on_error=False` for observability. After a transport failure (connection, timeout, HTTP 5xx/408/429) in a run, `OpenLineageExtender` skips emission for that run's new steps for a minute with a WARNING per transport failure (the first failure still costs the transport's full retry budget). Steps already started still emit their terminal event, and other emit errors never trip it. Only OSError-based failures (requests transports such as http) trip it; other transports (kafka, composite, cloud SDKs) never do. The skip is per process (each `MULTIPROCESSING` worker pays the first failure itself) and per run, and resets when core reports the run complete. With `raise_on_error=True` nothing is skipped and a START failure fails that step (terminal-event failures are always logged, never raised). Under `MULTIPROCESSING`, see [Pickle Compatibility](#pickle-compatibility) for how `close()` bounds a buffered sink's flush on worker exit.

## Sink Resolution

Adding an extender opts a pipeline into instrumentation, not into ambient configuration. `use_sdk_defaults` is the explicit opt-in for that. Resolution order, strict:

1. An injected client/provider wins. No other sink is resolved alongside it.
2. Else `use_sdk_defaults=True` delegates fully to the vendor SDK's own resolution (globals, env vars, config files, and a console fallback where the SDK has one).
3. Else the extender is inert: no vendor configuration consulted, no backend constructed, nothing emitted. The wrapped call still runs and its result is returned unchanged. Logged once per instance at WARNING, including after a pickle round trip that drops an injected sink.

`mloda-community-otel` ships `opentelemetry-api` only, whose default tracer provider is a no-op with no console fallback, so `OtelExtender(use_sdk_defaults=True)` exports nothing until an SDK `TracerProvider` with an exporter is configured. Install `opentelemetry-sdk` and call `opentelemetry.trace.set_tracer_provider` (under `MULTIPROCESSING`, in each worker via `child_bootstrap`). With only the API default present it logs one WARNING per instance (per copy after pickling); to run without an SDK on purpose, inject `opentelemetry.trace.NoOpTracerProvider()` as `tracer_provider`. Any extender whose `use_sdk_defaults` can resolve to a vendor no-op should warn once the same way.

`OtelMetricsExtender` resolves and pickles its `meter_provider` the same way (warns once when inert or when only the API default meter provider is found).

For OpenLineage, `use_sdk_defaults=True` honours these ambient sources in precedence order: `OPENLINEAGE_DISABLED`; config from `OPENLINEAGE_CONFIG`, `./openlineage.yml` or `~/.openlineage/openlineage.yml` (merged with `OPENLINEAGE__*` env vars); `OPENLINEAGE_URL` (with `OPENLINEAGE_API_KEY`, `OPENLINEAGE_ENDPOINT`); then the console fallback, which logs full events at INFO and a WARNING per built client.

## Usage

```python
from mloda.user import mloda


class OtherExtender(MyExtender):
    pass


api_data = {"MyKey": {"my_feature": [1, 2]}}
results = mloda.run_all(features=["my_feature"], function_extender={MyExtender(), OtherExtender()}, api_data=api_data)
```

Extenders are session-level: pass them to `run_all` or when preparing the session. `Session.run()` takes none.

## Reading the hook context

`HookContext.current()` inside `__call__` returns the context of the hook being dispatched, or `None` outside a hook call (a direct call, a unit test without an activated context). It is set only on the dispatching thread, so capture it before handing work to another thread, or run that work under `contextvars.copy_context().run`.

- Before `func` runs, on the calculate and validate hooks: `hook`, `feature_group_class` (`module.qualname`), `feature_group_version`, `plugin_version`, `feature_names`, `specialized_from`, `input_features`, `input_feature_edges`, `compute_framework_name`, `rows_in`, `run_id`, `plan_id`, `structure_hash` (the run's plan fingerprint, also on `JOIN` and `INPUT_DATA_LOAD`), `step_uuid` (the step's `PlanStep.step_uuid`, also on `INPUT_DATA_LOAD`; stable across a session's runs), `content_hash` (the plan fingerprint that also covers option values), `twin_key` (tells features of one name apart by their options; `None` on hooks such as `JOIN`), `carrier`, `worker_index`, and the verified `tenant_id`, `project_id` and `principal` (see [Verified run context](#verified-run-context)). `inject_carrier` and `extract_carrier` carry the W3C traceparent only, never baggage.
- After `func`: `duration_seconds` and `status` (`"success"` or `"error"`, for the wrapped call only), also when it raises; on success, `rows_out` (calculate, data loads) and `output_schema` (calculate, validate-output). `result_attributes` holds what a feature group's `calculate_feature` or a source group's load published with `HookContext.publish_result_attributes({...})` (`HookContext` from `mloda.provider`). Extenders may export these values, so never publish credentials or row data. `failed_rows` (calculate, also when it raises) holds the `FailedRows(feature_group, column, rows, reason)` entries the feature group reported with `report_failed_rows` (from `mloda.provider`) during the call, `()` when none.
- Per hook: `INPUT_DATA_LOAD` inherits the calculation's identity fields and adds the data-access fields (see [Hook context for data loads](#hook-context-for-data-loads)). `JOIN` and `FEATURE_GROUP_MATCHED` carry no feature-group identity, only `run_id` (`plan_id` on the match hook), the verified identity and their own fields: `join_type`, `join_keys` and the link's declared `join_left_feature_group` / `join_right_feature_group` (`module.qualname`), or `feature_names` and the running `plan_feature_count`, `plan_node_count` and `plan_depth`; the match hook sets `feature_group_class` only after `func` returns. `feature_group_class`, `feature_group_version` and `compute_framework_name` are `str | None`: `None` on `JOIN` (class and version; it keeps `compute_framework_name`) and on the match hook (class until resolution, version and framework always), so a match-time audit refusal records all three as `null`. `FEATURE_GROUP_MATCHED` runs with `run_id=None` and `plan_id` set. Other fields: `declared_attributes`, `asof_config` (on `JOIN`), and `reader_class` and `data_access_identity_is_fallback` (on `INPUT_DATA_LOAD`; `reader_class` also on `INPUT_DATA_MATCH`, see [Reader match hook](#reader-match-hook)). Unfilled fields keep their defaults (`None`, `""` or `()`).

```python
import logging
from typing import Any

from mloda.steward import Extender, ExtenderHook, HookContext

logger = logging.getLogger(__name__)


class FactsExtender(Extender):
    def __init__(self) -> None:
        self.raise_on_error = False

    def wraps(self) -> set[ExtenderHook]:
        return {ExtenderHook.FEATURE_GROUP_CALCULATE_FEATURE}

    def __call__(self, func: Any, *args: Any, **kwargs: Any) -> Any:
        try:
            return func(*args, **kwargs)
        finally:
            context = HookContext.current()
            if context is not None:
                logger.info(
                    "%s took %ss, status %s", context.feature_group_class, context.duration_seconds, context.status
                )


# Outside a run, activate a hand-built context (tests can use make_hook_context from
# mloda.testing.extenders.hook_context). Core fills duration_seconds and status only
# during a run, so both log as None here.
logging.basicConfig(level=logging.INFO)
context = HookContext(
    hook=ExtenderHook.FEATURE_GROUP_CALCULATE_FEATURE,
    feature_group_class="my_plugin.MyFeatureGroup",
    feature_group_version="1",
    compute_framework_name="PyArrowTable",
)
with context.activate():
    FactsExtender()(lambda: "result")
```

See core's [HookContext facts](https://github.com/mloda-ai/mloda/blob/0.23.0/docs/docs/in_depth/extenders.md#fields) for the full field semantics.

## Hook context for data loads

`INPUT_DATA_LOAD` runs nested inside the active `FEATURE_GROUP_CALCULATE_FEATURE` call, but an extender may wrap it alone: the calculation context is activated whenever either hook has an extender registered, so a data-load wrapper still fires when nothing wraps `FEATURE_GROUP_CALCULATE_FEATURE`.

Its `HookContext` inherits the enclosing calculation's feature-group and feature identity fields (`feature_group_class`, `feature_group_version`, `plugin_version`, `feature_names`, `input_features`, `input_feature_edges`), then adds `data_access_identity` and `data_access_format` for the input being read. The enclosing calculation context does not carry those data-access fields, and `rows_in` is left unset here.

The `data_access_identity` that core supplies on the context comes from the source group's `data_access_identity(match)` classmethod (see `SourceFeatureGroup.data_access_identity`), whose default is the credential-free `match.source`; a group may override it to publish more, and then owns what it publishes.

Record `context.data_access_identity` as given, never the raw data access (`args[0]` of the wrapped load call), which can carry credentials that core's identity leaves out. `AuditExtender`, `OpenLineageExtender`, `LineageFacetsExtender` and `OtelExtender` all do: it is the audit entry, the OpenLineage `dataSource` name, the source of the dataset name (and its dedupe key), and the `mloda.data_access.identity` span attribute. With core's default the identity is the group's `match.source`, which core's own groups keep credential-free (a file path; `SqliteFG` publishes `<absolute path>::<table>`). A group whose sources carry tokens or that needs a finer identity overrides `data_access_identity` (see [Audit Identity](feature-group-patterns/27-input-data-readers.md#audit-identity)). `data_access_identity`, `data_access_format`, `data_access_identity_is_fallback` and `data_access_declared_attributes` (one dict per entry, `{}` when the load declared none, `null` when core could not read the declaration) are index-aligned lists with one entry per distinct (identity, format, flag, declarations) the call attempted, in first-seen order: repeats collapse, a load without an identity is omitted, and `[]` means none. The flag is core's `data_access_identity_is_fallback`, recorded as given; True means the identity is a placeholder, not a dataset id: the data access object's type name (for a `SourceMatch`, the string `"SourceMatch"`) or its mapping key names. A source group's default identity, `match.source`, never trips it. `OtelExtender` sets it on the load span as `mloda.data_access.identity_is_fallback` (`true` or `false`, omitted when unset). `OpenLineageExtender` and `LineageFacetsExtender` mark an input dataset with an `mlodaDataAccess` facet (`identityIsFallback: true`) when any fallback load of that name occurs, instead of dropping it. An absent key means not recorded, since keys may be added within a `record_version`.

Feature names are published as given wherever they become dataset names: declared input features and outputs in `OpenLineageExtender`, and also column-lineage edges and validation datasets in `LineageFacetsExtender`. A consumer's input name then equals its producer's output name, which is what joins the lineage graph. A feature name is an author- or caller-chosen identifier, so never put a secret in one. OpenLineage load datasets follow the OpenLineage naming spec: `s3://bucket/key` and `gs://bucket/key` become namespace `s3://bucket` or `gs://bucket` with name `key`; `abfss://container@account.dfs.core.windows.net/path` becomes that namespace with name `path`; `file:///abs/path` and an absolute local path (mapped without an existence check) become namespace `file`; a Windows drive path (`C:\x`) becomes namespace `file` whose name is `/C:/x` (separators as `/`, with a leading `/`). Only these forms map: a port, an empty bucket, key, container or path, another abfss host, `file://host/...`, a path containing `::`, the root `/`, a drive root (`C:\`) and a UNC path (`\\server\share`) fall back. Every other identity (`jdbc:`, `http(s)`, `hdfs`, `s3a`, `wasbs`, a relative path, a type name, mapping key names, or one with a query, fragment or `@` outside the abfss container) keeps `dataset_namespace` and the identity as its name. The `dataSource` facet name stays the identity, the join key to audit records and the `mloda.data_access.identity` span attribute. A feature named like a load's data access is merged with that load's dataset only for an unmapped identity whose name equals the feature name.

## Reader match hook

`INPUT_DATA_MATCH` fires at planning once per probe of a candidate source group (a pointed group per feature, the global `DataAccessCollection`, a filter column), before the group's `find_sources` and column checks run, which may read a file header or a catalog. Its `HookContext` names the group, not the source: `reader_class` is the source group class, `data_access_format` is the group name (`"CsvFG"`), `declared_attributes` is the group's `declared_attributes(None)` (`None` when that raises), plus the probed `feature_names`, `plan_id` and the planning identity; the run and feature-group fields stay `None`. Full field list: core's [HookContext facts](https://github.com/mloda-ai/mloda/blob/0.23.0/docs/docs/in_depth/extenders.md#input_data_match-gate).

- **Refusal**: an exception from a `never_fall_back` gate or a breaking extender refuses that group only. Its probe never runs and it is skipped like a group that did not match, so a sibling group can still serve the feature; planning fails with `FeatureResolutionError` when no candidate is left, carrying the refused groups' exceptions on `refusals` (see [Verified run context](#verified-run-context) for the catch pattern), and a refused filter column drops the filter. A refusal of a group the user pointed at aborts instead of declining (deferrable, like other pointed aborts). Core logs each refusal (INFO when a `never_fall_back` gate wraps the hook, WARNING otherwise). An exception from the probe itself propagates unchanged.
- **Access control**: only a `never_fall_back` gate is one. An extender with `raise_on_error = False` falls back to running the probe. A gate that raises after calling `func` still refuses the group, but the probe's I/O has happened. Treat `declared_attributes` of `None` as a refusal.
- **Credentials**: never record the raw `data_access` argument; in global scope it is the whole `DataAccessCollection`.
- **Identity**: the hook authorizes the planning identity, see [Verified run context](#verified-run-context).
- **Scope**: core's default matching and `find_sources` go through the hook. A source group that overrides `match_feature_group_criteria` and does I/O there is gated only if it runs that I/O through `cls.gated_probe(...)` (see [Overriding the selection](feature-group-patterns/27-input-data-readers.md#overriding-the-selection)); other I/O in a matcher and discovery calls without an engine are never gated.

`AuditExtender`'s `gate_readers` (see [Verified run context](#verified-run-context)) is a gate on this hook.

## Declared attributes

A `FeatureGroup` declares attributes with a `declared_attributes(features)` classmethod; a source group declares for its own step. Core calls it (on calculate, and the source group's on load) and hands the scalar result to extenders as `HookContext.declared_attributes`; a raise or a non-mapping return degrades to `None` with a core WARNING. `OtelExtender` sets each entry as `mloda.declared.<key>` before the wrapped call runs, on calculate and load spans only. After the wrapped call (also when it raises) it sets each `HookContext.result_attributes` entry, published by the feature group, as `mloda.result.<key>` on those spans, with the same filtering, truncation and key cap; string values are also scrubbed of credentials like the content preview, but are not masked, so never publish row values or credentials. `OpenLineageExtender` (and `LineageFacetsExtender`) put a calculate step's result attributes on its COMPLETE output datasets as an `mlodaResult` facet (strings scrubbed, not capped, absent when nothing was published); nothing is recorded when the call raises, and load result attributes stay OTel only. The declared `mloda.data.classification` level is emitted as `mloda.declared.mloda.data.classification`. Pass `classification_undeclared` to `OtelExtender` or `OpenLineageExtender` to also get the effective level; `None` (default) is off, unlike `ClassificationPolicy.undeclared`, which is required. Use the same `undeclared` as the audit policy so records, spans and datasets agree. Levels are read at run start with `declared_attributes(None)` (see the classification paragraph under [Verified run context](#verified-run-context)), so a declaration that depends on `features` can make the declared and the effective level disagree; an unresolvable plan logs a WARNING and emits no level, and with `raise_on_error=True` refuses the run. Metadata only: do not echo option values back, since `FeatureSet` options can carry credentials.

- Skipped when the span is not recording, or when nothing is declared.
- Only scalar values (`str`, `bool`, `int`, `float`) are kept, minus non-finite floats and integers outside the signed 64-bit range (core drops these when it builds the `HookContext`); `str` is truncated to the content preview cap.
- At most 32 declared keys are set (first 32 in mapping order), so core attributes are never evicted by the SDK's limit.

On calculate spans `OtelExtender` also records failed rows after the wrapped call: `mloda.failed_rows.count` (distinct failed positions; a position that failed in several columns counts once) and, per column in sorted order for at most 15 columns, `mloda.failed_rows.columns.<column>.count` and `mloda.failed_rows.columns.<column>.reasons` (sorted reason codes, at most 15). Counts and reason codes only, never positions; column names and reason codes are exported as given, so keep row data out of them. Skipped when nothing was reported or the span is not recording; the declared-attribute rules above do not apply to these keys. The `mloda.step.failed_rows` counter in `OtelMetricsExtender` carries the total, while the `mlodaFailedRows` facet (per output) in `OpenLineageExtender` and the audit `failed_rows` key carry the same per-column counts and reason codes; audit and lineage are uncapped, spans cap columns and reasons.

A load's declarations also reach the lineage and audit records. `OpenLineageExtender` and `LineageFacetsExtender` put them on the load's input dataset as an `mlodaDeclared` facet (`attributes`); a key that loads of one dataset declare differently (type-strict) is dropped from `attributes` and listed in the facet's `conflicts`. `AuditExtender` records them per load in `data_access_declared_attributes`, and loads with different declarations stay separate entries. Both rely on core having dropped non-finite floats and integers outside the signed 64-bit range. The audit entry is `null` when core could not read the declaration (`HookContext.declared_attributes` is `None`). A source group's raw `mloda.data.classification` appears there as declared, next to the effective `classification`. A feature group's own declaration lands on each output dataset as an `mlodaDeclared` facet (repeated per output, COMPLETE events only) and in the audit key `feature_group_declared_attributes` (`null` on match and `RUN_START` records); a load's declaration stays in `data_access_declared_attributes`. All of these are uncapped and untruncated. The `mlodaDeclared` facet and the two audit keys use a three-state rule: `{}` means core read the declaration and nothing portable survives, while an absent facet or `null` means it was unreadable; `OtelExtender` still skips empty declarations. An `_calculate_output_facets` seam value under `mlodaDeclared` is merged when it is an `MlodaDeclaredDatasetFacet` (equal values are kept, a difference moves the key to `conflicts`) and kept untouched otherwise. The raw `mloda.data.classification` stays in `mlodaDeclared`, while the `tags` facet carries the effective level. A sealed audit log cannot be redacted, so never declare option values or credentials. Marquez shows custom dataset facets, but the DataHub and OpenMetadata importers read only schema, symlinks and column lineage, so the audit record is the guaranteed carrier. Consumers can require these declarations at plan time, see [Required Declarations](feature-group-patterns/27-input-data-readers.md#required-declarations).

### Owners

`OpenLineageExtender` (and `LineageFacetsExtender`) emit the standard OpenLineage `ownership` facets. The job owner is a code fact the feature group declares; a dataset owner is an organisational fact the deployer passes in:

```py
class FraudScore(FeatureGroup):
    @classmethod
    def declared_attributes(cls, features: FeatureSet | None) -> Mapping[str, str | int | float | bool]:
        return {"mloda.owner": "team:fraud, team:risk"}


OpenLineageExtender(
    client=client,
    dataset_owners={("s3://raw", "payments/2026.parquet"): ["team:payments"]},
)
```

The calculate job of `FraudScore` (START and terminal events) then carries `"ownership": {"owners": [{"name": "team:fraud"}, {"name": "team:risk"}]}`, and the input dataset `s3://raw` / `payments/2026.parquet` carries `"ownership": {"owners": [{"name": "team:payments"}]}`.

- `mloda.owner` is a string, several owners comma separated (stripped, empties and duplicates dropped). Any other type, or nothing declared, emits no job facet. It must not depend on `features`: the job is the feature group class. The plugin author controls it; to change the owner of a registry feature group, subclass it.
- `dataset_owners` keys are the `(namespace, name)` of a load dataset as emitted (see [Hook context for data loads](#hook-context-for-data-loads)); a value is one owner name or a sequence of them, stripped, never containing a comma. Malformed entries raise `ValueError` at construction. A dataset with any fallback load (marked `mlodaDataAccess`) never gets an owner, since its identity can stand for several sources.
- Only calculate jobs and load input datasets carry ownership: not the root job, validator jobs, declared input features or outputs. A source group's declared `mloda.owner` is neither a job nor a dataset owner; it stays in `mlodaDeclared`.
- Owner names are identifiers you choose, emitted verbatim; OpenLineage recommends URNs such as `team:fraud`. `Owner.type` is left unset. Do not use personal emails unless they are meant to be published.
- Marquez shows both facets; check whether your catalog's OpenLineage importer reads them. The feature group's `mloda.owner` also reaches the audit key `feature_group_declared_attributes` and the span attribute `mloda.declared.mloda.owner`; `dataset_owners` is OpenLineage only.

## Verified run context

Use `mloda.steward.verified_context()` around the run call when an extender needs server-verified tenant, project, or principal identity. These values populate `tenant_id`, `project_id`, and `principal` on every `HookContext` created for that run and cannot be overridden through feature `Options`.

`FEATURE_GROUP_MATCHED` and `INPUT_DATA_MATCH` read the scope active at plan time (`prepare`, `explain`, `diagnose`, the planning half of `run_all`); every other hook reads the scope active at run-call time. For a session prepared under one scope and run under another, core refuses (`GateBypassError`) a run whose identity (`tenant_id`, `project_id`, `principal`) differs from the plan identity when a `never_fall_back` match-hook gate does not override `on_run_start`; a gate that does override it must check the run identity there (see core's [HookContext facts](https://github.com/mloda-ai/mloda/blob/0.23.0/docs/docs/in_depth/extenders.md#identity-per-phase)).

```python
from mloda.steward import verified_context
from mloda.user import mloda

with verified_context(tenant_id="tenant-42", project_id="project-7", principal="service-account"):
    results = mloda.run_all(features=["my_feature"], function_extender={MyExtender()}, api_data=api_data)
```

`AuditExtender(sink, fail_closed=True)` (`mloda-enterprise-audit`) turns a missing required identity into a refusal: it writes the deny record, then raises `IdentityRequiredError` before the wrapped call runs, so no feature is calculated. It sets `priority = 0` so the gate runs outermost; an extender at priority 0 or lower may still run outside it. It gates two hooks:

- `FEATURE_GROUP_MATCHED` reads `verified_context` at plan time, so `prepare`, `explain` and `diagnose` need the scope too, not only `run`. It writes a record (which `OtelLogAuditSink` also emits) only when it refuses, before any feature is calculated. `AuditExtender` with a classification policy and `gate_readers` (the default) also wraps `INPUT_DATA_MATCH` (see below). Without `fail_closed`, a missing identity denies at calculate and the run proceeds. No allow event is written at match; the calculate record is the allow event.
- `FEATURE_GROUP_CALCULATE_FEATURE` reads it at `run()` or `stream_run()` time. A run outside any `verified_context` inherits the plan-time identity, so a session prepared inside the scope still passes.

The refusal record has `decision="deny"`, `status="error"` and an `error_type` naming `IdentityRequiredError`; a match-time refusal records the feature-group fields as `null`. With `fail_closed=True` it also implements `on_run_start`: a run whose identity lacks a required field is refused with `IdentityRequiredError` and a `"RUN_START"` deny record, while a complete identity that differs from the plan's (prepare once, run per tenant) is allowed and audited under the run's identity. `feature_group_class`, `feature_group_version` and `compute_framework_name` are null on hooks where core leaves them unset (e.g. the match hook). It is only as durable as the sink, so use a synchronous one such as `NdjsonAuditSink` under `MULTIPROCESSING` (see [Pickle Compatibility](#pickle-compatibility)). `fail_closed=True` declares core's `never_fall_back`, so `raise_on_error` has no effect on it, also when set after construction: the refusal and a sink failure on the refusal path or after a successful call always propagate (except on `INPUT_DATA_MATCH`, where core contains both). The constructor rejects `fail_closed=True` with an empty `required_identity`. `fail_closed` is read-only, since `priority`, `never_fall_back` and the default `policy_version` are derived from it at construction. One path still fails open: a call made outside a core run (no hook context). Under registry strict mode `strict` (`PluginCollector.set_strict_mode(...)`, else `MLODA_PLUGIN_REGISTRY_STRICT`), core refuses an unregistered `fail_closed=True` extender with `EnvironmentPreconditionError` when the session is built, before any hook runs (so no audit record is written), instead of dropping it; under `warn` it still runs.

`AuditExtender(..., classification=ClassificationPolicy(clearance=..., undeclared=..., gate_readers=True))` also refuses a run requesting data above the caller's clearance, before any row is loaded. Planning runs first and can already have read a file's schema (column names) to match a source group, so the run-start check holds back rows, not column names (`gate_readers` below refuses a declared source group before that read). It needs `fail_closed=True`, `"principal"` in `required_identity` and an explicit `policy_version` (the callable cannot be fingerprinted). A feature's level is the most restrictive of its group's `mloda.data.classification` declaration (a source group declares for its own step; there is no separate reader declaration) (`public`, `internal`, `confidential`, `restricted`, `pii`) and its inputs' levels. A global filter adds no level: it only applies to a feature group that produces the filter column itself (from the same source group, when both have one), so that column already has the filtered step's own level. A feature group with the class attribute `masking = True` that declares its own level caps its outputs at that level: an output gets the lower of the declared level and the most restrictive of its inputs, so masking never raises a low input. A group that adds data more sensitive than an output's declared inputs (its own data, or another output's inputs) must not set `masking`. The per-feature `masking` option and values other than `True` are ignored, so a caller cannot lower its own requirement. `undeclared` (no default) is the level of a step that declares nothing. `clearance(tenant_id, principal)` returns the highest level the caller may read, and is called once per `run()` (and with `gate_readers` at plan time, per probe of a source group declaring a level), so each rerun of a prepared session is checked for its own caller. It is the integration point for a policy store: look the caller up there, and pass a module-level function (or a `functools.partial` of one over a mapping) rather than a lambda, since a copy that cannot pickle its policy drops it and refuses every run. A requested feature above it writes a `"RUN_START"` deny record with `deny_reason="classification_above_clearance"`, the offending `feature_names` and their most restrictive `classification`, and raises `ClassificationDeniedError`; an unresolvable plan or a clearance that raises or returns an unknown level is refused as `classification_unresolved`. Levels are read at plan time with `declared_attributes(None)`, so a classification declaration must not depend on `features` (a raise denies every run as unresolved). A masking group's level must hold for every option combination it accepts; to cap only for some options, declare `masking` on a subclass that matches only those (for example with a `match_guard`), which core prefers where it matches; this needs a group matched by pattern or options, since a subclass does not match its parent's class name. A name produced by several steps, or a feature whose input shares its name, resolves conservatively (the most restrictive level, or unresolved). A `clearance` returning `None` refuses every requested feature. Every record has a `classification` key: the level of the call's step on allowed calculate and load records, null otherwise (match records, identity denials, unresolved denials, no policy).

`gate_readers` (default `True`) also gates source groups at plan time: a group whose `declared_attributes` declare a level above the planning identity's clearance, or whose declaration core could not read, is refused at `INPUT_DATA_MATCH` before its probe runs (a group declaring no level passes to the run-start check). It writes a deny record with `hook="INPUT_DATA_MATCH"`, `phase="plan"` and `reader_class`, sealed under its `plan_id`, once per plan, group, reason and feature set (every probe is still refused with `ClassificationDeniedError`). Core probes a searched source group at `INPUT_DATA_MATCH` for every resolved feature name, including derived names it never serves, so a refused group writes one deny record per name (a masked derivative over a PII CSV yields records for both `alpha` and the derived name). Core contains that error (and a sink failure there): the group is skipped, and planning fails with `FeatureResolutionError` naming the refusal unless a sibling group serves the feature. A refusal binds only the refused class: on a source searched through a `DataAccessCollection`, another source group whose suffixes also match the file (its parent, a subclass or a sibling) serves it at its own level, `undeclared` when it declares none (with `gate_readers=False` a declared subclass over its undeclared parent wins and the run-start check refuses), so a level declared only on `SecretCsvFG(CsvFG)` protects nothing unless every other group reaching the file resolves at or above it. Declare the level on every source group that can reach the data (a subclass inherits its parent's declaration unless it overrides `declared_attributes`, so merge `super().declared_attributes(features)` there), or disable the others with `PluginCollector.disabled_feature_groups`; `PluginCollector.enabled_feature_groups` also keeps out groups loaded later. A refused filter column drops the filter. Core still probes undeclared groups and groups whose I/O bypasses the hook (see [Reader match hook](#reader-match-hook)). The plan-time check uses the planning identity, so a session prepared under an identity not cleared for a declared group fails at plan time even if a later run's identity would be cleared. A source group that is itself a masking group (`masking = True`) has a single declaration, so the plan-time gate sees the masking level. The plan-time gate cannot see downstream masking, so for a separate masking group over a source group declared above the clearance, list that source group in `exempt_readers` (concrete source group classes, e.g. `CsvFG`, not subclasses; needs `gate_readers`): it skips the plan-time gate, so its probe may read the schema and no plan-time record is written for it, while the run-start check still applies and the gate stays on for every other group. `gate_readers=False` drops the plan-time gate for every group. Change `policy_version` when toggling `gate_readers` or changing `exempt_readers`, since records of both postures look alike.

A classification refusal that fails the call therefore takes two forms: `ClassificationDeniedError` at run start, and at plan time a `FeatureResolutionError` whose `refusals` hold the refused groups' exceptions (the first also as `__cause__`), here `ClassificationDeniedError`, or the sink's error when writing the deny record failed. Check `refusals` so a refusal is not mistaken for a missing plugin; they are empty for an ambiguity error (several candidates) or when no group was refused.

```py
from mloda.enterprise.extenders.audit import ClassificationDeniedError
from mloda.user import FeatureResolutionError, mloda

try:
    results = mloda.run_all(features, function_extender={gate})
except ClassificationDeniedError:
    ...  # refused at run start
except FeatureResolutionError as err:
    if not any(isinstance(refusal, ClassificationDeniedError) for refusal in err.refusals):
        raise  # not a classification refusal
    ...  # refused at plan time
```


Every record carries `policy_version`: the argument of that name (a non-blank string), else a 12 hex character fingerprint of the constructor-supplied gate (sorted `required_identity` plus `fail_closed`), which does not track code changes. The key is additive within a `record_version`.

Audit records are `record_version` 2. Beyond the identity fields they carry:

- `decision` is the policy outcome (`allow` or `deny`); `enforced` is `true` only on a `fail_closed` refusal record (match, `INPUT_DATA_MATCH`, `RUN_START` or calculate), so a deny that merely records a missing identity is told apart from a refusal that stopped the run.
- `compliant` is true only when no required identity is missing and the principal is non-blank. A default config without a `principal` in `required_identity` therefore records `compliant: false` whenever no principal is in scope.
- `status` is `success`, `error` or `cancelled` (not core's `succeeded`/`failed`). An interrupted step (a `BaseException` that is not an `Exception`, e.g. `KeyboardInterrupt`) is `cancelled` with `cancel_type` (`module.qualname`) and a null `error_type`.
- `phase` is `"plan"` for the match hooks (`FEATURE_GROUP_MATCHED`, `INPUT_DATA_MATCH`) and `"run"` otherwise.
- `input_feature_edges` (`{feature: sorted input names}`, or null) next to `input_features`.
- `host` (the process hostname), `worker_index` and `start_time` (UTC ISO, taken before the wrapped call; equal to `event_time` on refusal and `RUN_START` records).
- `step_run_id`, the deterministic id of the step (see [Run correlation](#run-correlation)); null without a `run_id` and on match and `RUN_START` records.
- `structure_hash`, the run's plan fingerprint, read from `HookContext.structure_hash` (`RunContext.structure_hash` on the `RUN_START` deny record); null on match records and when the context has none.
- `twin_key` and `content_hash`, only with `record_option_hashes=True` (opt-in, still `record_version` 2): the hook context's twin key (null on match and `RUN_START` records) and the plan content hash (null on match records). See [Privacy defaults](12-export-telemetry.md#privacy-defaults) for the pseudonym caveat.
- `classification`, the level of the call's step on allowed calculate and load records, or the most restrictive offending level on a `classification_above_clearance` deny (a source group's own level on an `INPUT_DATA_MATCH` deny); null otherwise.
- `reader_class`, the refused source group's `module.qualname` on `INPUT_DATA_MATCH` records; null on every other record.
- `feature_group_declared_attributes`, the feature group's own declaration on calculate records: `{}` when nothing portable survives, null when unreadable and on match and `RUN_START` records (see Declared attributes).
- `failed_rows`, `{count, columns: {column: {count, reasons}}}` (counts and reason codes, never positions) on calculate records whose wrapped call ran, including error and cancelled ones; null on every other record, and on this extender's own fail-closed refusals (a refusal by an inner extender still records the zero summary). Column names and reason codes enter the sealed log as given, so keep row data out of them.
- `credential_handles` (the step's declared handles plus the one its source binds), `bound_credential_handle` (that handle, `"<unnamed>"` for an auto handle, `"<pointer>"`, or null) and `credentials_read` (handles read inside the calculate call, data loads and the step's artifact saver included; only declared handles appear; `[]` when none, also on an inner extender's refusal; null on other hooks and on this extender's own fail-closed refusals). All three are null on match and `RUN_START` records. Names only, never values; added within `record_version` 2, so older records lack them. Handle names enter the sealed log as given, so never encode a secret or customer name in one. Lineage carries none unless a consumer asks: the sealed audit log is the steward's record, while lineage events go to shared catalogs.
- `trace_id` and `span_id` (hex), best effort: the active OTel span when the audit call started, else the carrier's trace id with a null `span_id`, else null. They need `opentelemetry-api` and are null without it.

`TeeAuditSink(*sinks)` writes each record to every sink in order; the first failure propagates and later sinks are skipped, so put the durable `NdjsonAuditSink` first. It raises `ValueError` for no sinks or a sink without a callable `write`. Its `flush()` fans out to each child's own.

`OtelLogAuditSink()` (or `OtelLogAuditSink(user_hash_key=b"...")`, which adds `user.hash`, see below) emits one OpenTelemetry log record per audit record, so allow and deny decisions reach a Collector. It needs the extra `mloda-enterprise[otel]` (`opentelemetry-api>=1.37,<2`); the package loads without it and only constructing the sink raises `ImportError` naming the extra. Allow is INFO, deny is WARN, the body is the decision and the timestamp is `event_time`. Attributes: `mloda.audit.decision`, `mloda.audit.deny_reason`, `mloda.audit.policy_version`, `mloda.audit.hook`, `mloda.audit.reader_class`, `mloda.audit.phase`, `mloda.audit.enforced` (bool), `mloda.step.run_id`, `mloda.audit.classification`, `mloda.run.id`, `mloda.plan.id`, `mloda.plan.structure_hash`, `mloda.plan.content_hash`, `mloda.step.twin_key`, `mloda.tenant.id`, `mloda.project.id`, `user.hash` (only with a key), `mloda.feature_group.name`, `mloda.feature.names`, `error.type`, `mloda.cancel.type`; blank or absent values are omitted. When the record has both `trace_id` and `span_id`, the log record carries that trace context, so it correlates with the `OtelExtender` spans.

`user.hash` is omitted unless `OtelLogAuditSink(user_hash_key=b"...")` (bytes, at least 32) is given, because an unkeyed hash of a low-entropy principal (email, username) can be confirmed offline by dictionary. With a key it is `hmac.new(key, json.dumps([tenant_id, principal], separators=(",", ":"), ensure_ascii=True).encode("utf-8"), hashlib.sha256).hexdigest()` (tenant_id is None when blank; the key must be at least 32 bytes, shorter raises `ValueError`): pseudonymous, not anonymous, and the same principal under two tenants hashes differently. Use one key per deployment and a key of its own, never the manifest signing key. Join by computing the same HMAC over the NDJSON record's `tenant_id` and `principal`; the NDJSON record stays the identifying copy. Rotating the key changes every `user.hash`, so older records no longer join. `mloda.run.id` joins to `OtelExtender` spans. Data-access identities, feature values and exception messages are never included. Emitting is best effort: a failure is logged at WARNING and never fails the run. The sink looks up the global logger provider on every write and logs one WARNING per process while only the API default provider is installed. Under `MULTIPROCESSING` a spawned worker has no SDK logger provider unless `child_bootstrap` installs one (see [Pickle Compatibility](#pickle-compatibility)), and a synchronous exporter blocks the calculation thread. The OTel copy is not sealed or tamper-evident, so keep the NDJSON log and its manifest as the retained record and compose them:

```py
import os

from mloda.enterprise.extenders.audit import AuditExtender, NdjsonAuditSink, OtelLogAuditSink, TeeAuditSink

key = os.environ["MLODA_AUDIT_USER_HASH_KEY"].encode()
sink = TeeAuditSink(NdjsonAuditSink("audit.ndjson"), OtelLogAuditSink(user_hash_key=key))
extender = AuditExtender(sink, fail_closed=True)
```

### Sealing and anchoring

- Each `run()` of a prepared session gets a fresh `run_id` and is sealed as its own run. Do not run one prepared auto-sealing session concurrently (a run sealed while another is still calculating leaves that run's later records outside the seal), and never reuse a `run_id` by hand: those records land outside the seal, count as a seal failure, and `verify_ndjson_log_coverage` keeps reporting them.
- `rotate_manifest_key` records a key change; `quarantine_damaged_lines` repairs a torn log and `quarantine_from_rotation_entry` a wrongly appended rotation entry. `Ed25519Signer` (extra `mloda-enterprise[ed25519]`) makes seals non-repudiable and verifiable with the public key alone; the unchanged `ManifestSigner` protocol lets a KMS-backed signer plug in later (none ships yet).
- `head_anchor` (a `HeadAnchor`, e.g. `NdjsonHeadAnchor`) receives each new manifest log head, and `anchored_heads` makes verification require every anchored head to be a line of the log. This detects truncation, rollback, deletion and substitution.
- The anchor and the logs need append-only or WORM storage that the log writer cannot rewrite. Key custody stays a platform duty.
- Only an anchor detects deletion or a restarted log. `log_id` only tells logs apart: a deleted log restarts with a fresh genesis and verifies.
- `log_id` needs a fresh manifest log: an existing log without a genesis fails every seal.
- A write-only anchor (like the OTel example, `latest()` returns None) cannot stop an auto-seal from chaining onto a rolled-back log. Verify offline with `verify_ndjson_log(..., anchored_heads=<heads exported to the backend>)`.
- After a quarantine repair that cut the log, write the repaired head to the anchor (`anchor.write(expected_head)`) so the latest anchored head is in the log again.
- The quarantine functions take their own `head_anchor` for the trace head (separate from the manifest log's). `verify_quarantine_log(..., anchored_heads=<every trace head anchored>)` detects a truncated trace. Pass every anchored head, not only the latest, here and to the quarantine functions, so a repair refuses to chain onto a cut trace.
- Rotation needs the outgoing key's co-signature, so a lost current key means starting a new log.
- `seal_failure_policy` is `"log"` (default), `"raise"` or a callable `(run_id, exc)`; failures (rotation failures too) are counted in `seal_failures`. Under `"raise"`, `AuditExtender` sets `raise_on_run_complete`, so a seal failure fails a run that otherwise succeeded; with `"log"` or a callable core contains it. Under registry strict mode `strict` (`PluginCollector.set_strict_mode(...)`, else `MLODA_PLUGIN_REGISTRY_STRICT`), core treats an unregistered extender with `raise_on_run_complete` (so `seal_failure_policy="raise"`) like a `never_fall_back` gate and refuses it with `EnvironmentPreconditionError` instead of dropping it.
- `seal_ndjson_runs(..., older_than=timedelta(...))` is a manual sweep for crashed runs, which stay unsealed until an operator sweeps. It seals only runs older than the threshold, marks them `sealed_late`, and skips runs without a parseable `event_time`. A run ended by SIGTERM under `install_sigterm_handler` is flushed but left for this sweep too (see [End a run on SIGTERM](12-export-telemetry.md#end-a-run-on-sigterm)).
- Cost: without `seal_index_path` every auto-seal verifies the whole manifest log and parses the whole audit file. With it, a seal costs the bytes from the run's first record to the end of the audit file plus the lines of runs not yet sealed (crashed runs, and runs refused at plan time, stay in that set until swept).
- The seal index is a rebuildable cache on writable storage, not the WORM storage. A missing, stale or other-key index triggers a full scan; index errors are logged, never fatal.
- Trade-off: a seal no longer re-verifies lines before the checkpoint, so run `verify_ndjson_log(..., anchored_heads=...)` on a schedule. An anchor lagging behind the checkpoint falls back to full verification.
- Negative lookups trust the index's unsigned hint rows: whoever can write the index can make a sealed run look unsealed and cause a duplicate seal. Keep the index under the same write protection as the logs' writer and verify offline on a schedule.
- `seal_index_path` requires the sealing config and must not alias the audit, manifest or anchor paths.
- A line longer than 64 MiB fails verification and is refused on write.
- Re-running a sealed run and manual sweeps stay full scans (retained archives are scanned too).
- Rotate with `rotate_ndjson_segment(audit_path, manifest_path, signer=..., log_id=..., head_anchor=...)` on your own schedule; the `log_id` stays and the log needs a genesis. Pending and crashed runs are carried over, so sweep crashed runs first. Run it as the account that writes the logs (the new live files are created by the rotating process). Rotation and sealing check only the anchors written since the live segment's genesis (plus the predecessor head); pass the full anchor history to `verify_ndjson_segments`.
- `segment_max_bytes=` / `segment_max_age=timedelta(...)` make an auto-sealing `AuditExtender` rotate after a seal once the sealed bytes a rotation would archive reach that size (carried pending runs do not count) or the live segment reaches that age (needs `log_id`). Both are re-checked under the manifest lock, so concurrent sealers rotate once. A completion that finds an interrupted rotation finishes it (logged at WARNING) and retries its seal. The rotating run pays for verifying the whole outgoing segment; carried pending runs alone over the size make each completion re-read the audit file under the lock, so sweep crashed runs. A failure counts in `seal_failures` and follows `seal_failure_policy` (a callable policy then receives the rotation's own exception, the run already sealed).
- Archives are `<path>.<NNNNNN>` pairs. Deleting the oldest pairs is detected only by anchors; runs sealed in deleted or moved archives stay refused by a targeted `seal_ndjson_runs` only until the next rotation rebuilds a seal index.
- `verify_ndjson_segments(...)` verifies the retained history; `verify_ndjson_log` on one pair verifies a single segment. Online verification holds the manifest shared lock, so auto-seals wait for it.
- An interrupted rotation blocks sealing until `rotate_ndjson_segment` runs again, unless auto-rotation is on. Safe only for `NdjsonAuditSink` writers (shared flock, needs fcntl). A hard crash can leave `.<name>.*` temp files beside the logs; delete them once no rotation runs.

```py
import os

from mloda.enterprise.extenders.audit import AuditExtender, HmacSha256Signer, NdjsonAuditSink, NdjsonHeadAnchor


class OtelHeadAnchor:
    """Emits each head as an OTel log record. Write-only: it emits but cannot be read back."""

    def write(self, head: str) -> None:
        # Needs opentelemetry-api 1.46 or later; earlier versions import these names from opentelemetry._logs.
        from opentelemetry.logs import LogRecord, get_logger_provider

        get_logger_provider().get_logger("mloda_enterprise_audit_anchor").emit(LogRecord(body=head))

    def latest(self) -> str | None:
        return None


extender = AuditExtender(
    NdjsonAuditSink("audit.ndjson"),
    audit_path="audit.ndjson",
    manifest_path="manifests.ndjson",
    signer=HmacSha256Signer(os.environ["MLODA_AUDIT_MANIFEST_KEY"].encode(), "key-1"),
    log_id="prod-audit",
    head_anchor=NdjsonHeadAnchor("/mnt/worm/anchor.ndjson"),  # separate, append-only storage
    seal_index_path="seal-index.sqlite3",  # optional SQLite cache on writable storage, not the WORM storage
    segment_max_bytes=256 * 1024 * 1024,  # optional: rotate after a seal once the audit file reaches 256 MiB
)
```

## Tracing and run correlation

To export these spans and events to a backend (Collector, sampling, privacy defaults, multiprocessing), see [Export Telemetry to Any Backend](12-export-telemetry.md).

### OTel root span and trace_scope

`OtelExtender` starts a root span `mloda.run` in `on_run_start` (attributes `mloda.run.id`, `mloda.plan.id`, `mloda.plan.structure_hash`, `mloda.plan.origin`, and `mloda.plan.content_hash` with `record_option_hashes=True`) and ends it in `on_run_complete` with `mloda.run.status` (`succeeded`, `failed` or `cancelled`; `failed` also sets `error.type` and span status `ERROR`; `cancelled` leaves the status unset and sets `mloda.cancel.type` instead of `error.type`, the interrupt's `module.qualname` when core reports one). A step ended by an interrupt (a `BaseException` that is not an `Exception`, such as `SystemExit` from SIGTERM or `KeyboardInterrupt`) is cancelled the same way. Step spans (`calculate <FeatureGroup>`, the short class name; plain `calculate` without one) are children of that root; calculate, validate and load spans carry `mloda.step.uuid` (core's `step_uuid`) when set, and `mloda.step.twin_key` with `record_option_hashes=True`. Join spans (`join <join_type>`, plain `join` without a type) are also children of the root and carry `mloda.join.type`, `mloda.join.left_feature_group` and `mloda.join.right_feature_group` (`module.qualname`), `mloda.join.keys` (`left=right` column pairs, so column names are exported, never values) and, for as-of joins, `mloda.join.asof.*` (time columns, `direction`, `allow_exact_matches`, and `tolerance`, a number in the time column's units, or `tolerance_seconds` for a `timedelta`); unset ones are omitted. With `classification_undeclared` set, calculate spans carry `mloda.data.classification`, the most restrictive level of the step's outputs. The root's parent is the run carrier if there is one, else the caller's active span. `env_carrier()` builds that carrier from `TRACEPARENT`/`TRACESTATE`.

`trace_scope` picks the trace shape; anything else raises `ValueError`. Plan spans carry `mloda.plan.origin` when core sets an origin, in both scopes:

- `"run"` (default): no plan span, one trace per run. A failed plan still gets an `ERROR` `mloda.plan` span with `error.type`, under the caller's active span, else in its own trace. A failing `explain` or `diagnose` gets no plan span (the caller gets the error or the diagnosis). An interrupted plan is cancelled, not failed, so it gets no plan span; in `"plan"` mode its plan span ends without `ERROR`, with `mloda.cancel.type`.
- `"plan"`: `on_plan_start` opens a `mloda.plan` span that parents every run of the plan and gets `mloda.plan.structure_hash` when it ends (and `mloda.plan.content_hash` with `record_option_hashes`); the caller's active span or the carrier becomes a span link instead of the parent. If the plan span is unknown, the run is parented as in `"run"` mode.

Caveats of `"plan"` mode: a span has one parent, hence the link; head sampling keeps or drops all runs of a plan together; a long-lived plan (prepared once, run often) makes one long trace. `explain` and `diagnose` also emit plan spans that no run follows; they carry `mloda.plan.origin`, never end in `ERROR` and carry no `error.type`, so they can be filtered.

A sampled-out root drops its children. Once a root exists, the trace id is the SDK's or the caller's; the `run_id`-derived trace id is only the fallback for hook-only use, without a root. A root is stored only when the started span's context is valid; with a no-op or inert provider that is the carrier's or the caller's span, if any, so worker spans then hang directly under it. Plan mode keeps the span contexts of the most recently used 1024 plans (not `explain` or `diagnose` plans); a run refreshes its plan, and runs of an evicted plan fall back to run-mode parenting.

### Selecting OTel spans

Step span names are display names and can change in any release. Select step spans by attribute: `mloda.operation.name` (`calculate`, `load`, `validate` or `join`) is set on every hook span with a hook context; narrow with `mloda.run.id`, with `mloda.feature_group.name` (`module.qualname`, not the short name in the span name; join spans carry `mloda.join.left_feature_group` and `mloda.join.right_feature_group` instead) or, on calculate spans, `mloda.step.run_id`. Root spans carry no `mloda.operation.name`; select them by their fixed names `mloda.run` and `mloda.plan`. The names `mloda.validate.input` and `mloda.validate.output` are also fixed and are the only way to tell the two validate spans apart. The `mloda.*` attribute keys and the `mloda.operation.name` values are stable; a change to them or to a span name is named in the release notes.

### Run correlation

`OpenLineageExtender` (and `LineageFacetsExtender`) emit a parent run in `on_run_start` and `on_run_complete`: START, then COMPLETE, FAIL (failed) or ABORT (cancelled, as on steps) for the job `root_job_name`, with `runId` equal to the mloda `run_id` and the run facet `mlodaPlan` (`planId`, `structureHash`, the plan fingerprint, `contentHash` with `record_option_hashes=True`, `requestedFeatures`, the sorted feature names the run's compute steps were asked for, and `origin`: `run_all`, `stream_all` or `prepare`; not the per-step `structureHash` of the `mloda` facet below). Step runs reference it through the `parent` facet and carry no `mlodaPlan`. With `parent_id` (or `parent_from_env`) set, the parent run also carries a `parent` facet pointing at the orchestrator run, and each step's `parent` facet gains the orchestrator `root` (see [Run under an orchestrator](12-export-telemetry.md#run-under-an-orchestrator)). A parent START transport failure with `raise_on_error=False` trips the run's breaker, and with `raise_on_error=True` it refuses the run; no parent events are emitted when the extender is inert, and no terminal event when the START was not emitted.

Since mloda 0.22.0, `PlanStep.potential_nan_null_loss` feeds `potentialNanNullLoss` on the `mlodaPlan` facet, listing only the flagged steps in plan order: `stepIndex` (the 0-based position in `resolved_plan()`), `stepKind`, and the `computeFramework`, `sourceComputeFramework` and `resultFramework` names that are available. START captures it and COMPLETE, FAIL or ABORT reuse that snapshot. It holds no options or data values and describes potential loss, not observed loss; a step's framework names do not identify a unique transfer edge. The field is omitted when no step is flagged.

Step run ids derive from the run: `step_run_id(run_id, job_name, feature_names, compute_framework_name, step_uuid)` (`mloda.community.extenders.shared`) is a UUIDv5 over the run id and `[job, sorted feature names, framework, step uuid]`, or `None` when the run id is missing or not a UUID. OpenLineage uses it as the step `runId`, `AuditExtender` as the record's `step_run_id`, and `OtelExtender` as `mloda.step.run_id` on calculate spans, so the three join on it; all pass core's `HookContext.step_uuid`, so two steps of one run never share an id. Without a step uuid (hook-only use) the key omits it, and such steps can collide. Ids only join between extenders of the same registry release.

## Lineage facets

`LineageFacetsExtender` (`mloda-enterprise-lineage`) is used instead of `OpenLineageExtender`, not next to it. It needs the extra `mloda-enterprise[openlineage]`; without it, or with a community OpenLineage of another major.minor, the extender is not registered. Beyond the community events it adds:

- `columnLineage` on each output dataset: DIRECT edges from the step's declared input features, or, for a root step that declares its source column, from the one dataset it loaded.
- `dataQualityAssertions` on validation runs: one assertion named after the validator, `success` true or false.
- a `mloda` run facet: `declaredMasking` and `structureHash`.

With `classification_undeclared` set, each output dataset carries a `tags` facet entry `mloda.data.classification` (source `mloda`) with its own feature's effective level, so a span and a dataset of one multi-output step can differ. `declaredMasking` records a declaration (class attribute or own option), but only a masking group (class attribute) that declares its own level caps the effective level (see the classification paragraph under [Verified run context](#verified-run-context)); `declaredMasking` and `structureHash` are unchanged.

`declaredMasking` is the sorted names of the features that declare masking. Masking is declared, never inferred: set the class attribute `masking = True` on the feature group, or the option `masking=True` in the feature's own `context`. It must be the boolean `True`; a `group` key, the string `"true"` and a context key the step only received from another step do not count. It is unrelated to core's `mask`. The extender emits no standard OpenLineage `masking` transformation, since nothing enforces masking yet; the declaration is only recorded in the `mloda` facet and `structureHash`.

Each output's column-lineage edges come from its own declared inputs, via core's `HookContext.input_feature_edges`. An output with no entry there (such as an injected filter or index feature) falls back to every step input (an over-approximation), with the transformation `description` `step-level declared inputs` on a multi-output step.

A root step has an edge only when it declares the source column (a feature name equalling a column is common but not guaranteed). Declare it with the option `lineage_source_column` in the feature's own `context` (a column name, or `True` for the feature name) or the class attribute `lineage_source_column` (a dict from feature name to column, or `True` for every feature name); a valid option wins. The edge runs from the loaded dataset, named as its input dataset is: the namespace and name derived from the recorded `data_access_identity` (see [Hook context for data loads](#hook-context-for-data-loads)); distinct sources with equal identities, such as two accesses to one table whose `data_access_identity` is the same credential-free `match.source`, count as one dataset (any fallback load of a name marks its dataset with `mlodaDataAccess`). The reader is described synchronously on the calculation thread, only when a single edge is possible, once per load with that load's `Options` and cached per dataset (`describe_columns`, see [Column Discovery](feature-group-patterns/27-input-data-readers.md#column-discovery)). The declared column is matched exactly (case-sensitive) against that result: a match gives an edge, and a result naming other columns gives no edge and logs a WARNING. A result that is not a mapping of column names, or a describer that raises, counts as undescribable and keeps the edge unverified. Loads of one dataset merge their described columns, so one load that cannot describe leaves the dataset unverified. A `group` key, a key the step only received, `False`, an empty string and any other type do not count, and the class attribute then still applies. A root step that loads no dataset (`DataCreatorFeatureGroup`) or several distinct ones has no edge, and a step with declared inputs keeps only its input edges.

Validation is reported only for a feature group that overrides `validate_input_features` or `validate_output_features`. Each overridden validator is its own run per step, a sibling of the calculate run and both under the root run (job `<feature group>.<method>`, START then COMPLETE, FAIL or ABORT), so it adds one extra run and two events per step. The terminal event carries one input dataset per validated feature. Validate-input is skipped when the step has no data yet (root steps); when data exists it runs and the validated datasets fall back to the feature names if no inputs are declared. Core's own `EmptyResultError` and `DataTypeValidator` failures happen outside the hook, so they produce no assertion.

A failing validator is re-raised and marks every validated dataset `success=false`, because the failing one is unknown. Its message reaches neither the WARNING log (only the exception type does) nor an event.

Validation runs carry the parent facet only, not the `mloda` or `mlodaStep` facet. Calculate runs carry both; read the versions, Implementation and framework from `mlodaStep`. Tie a validation run to its calculate run through the job name and the run id.

Validate-output assertions ride on input datasets of the `<feature group>.validate_output_features` job, the only spec-legal home for `dataQualityAssertions`.

`structureHash` is the sha256 of the feature group class, versions, compute framework, feature names, declared inputs, masked features and, for a root step, the declared source column of each feature (option or class attribute). It covers the declaration, not whether an edge was emitted. It holds no run id or time, so it is stable across runs. It also changes with the feature group source and the mloda version, because both are part of `feature_group_version`.

An option (`masking`, `lineage_source_column`) counts only when it is the step's own: declared in the feature's `context` before mloda starts resolving it (core's `Options.own_context_keys`). A key the step only received never counts, whether forwarded (`propagate_context_keys`, `inherit_context_keys`) or written by a feature group while matching. A `PROPERTY_MAPPING` default is filled in by core, so it never counts either; use the class attribute for a class-wide declaration. A key the step declares itself counts even when its consumer holds or forwards the same value. A consumer that hands its `Options` (or a copy) to an input feature declares its own keys on that input too, so build a new `Options` for inputs to keep them apart. When several consumers request the same feature, a key is own if any request declared it, so `declaredMasking` and `structureHash` do not depend on which consumer core kept.

The `_schemaURL` of the `mloda` facet and of the community `mloda*` facets points at the facet's module in this repository at the installed release tag (`.../blob/<version>/...`), so a facet shape change between releases changes the URL; it is not a hosted JSON schema. An uninstalled source checkout names `main`, and an install built from unreleased code names the last release.

## Testing

`mloda-testing` ships five test mixins plus helpers (`make_hook_context`, `run_value_int`, `failing_feature_group`) so every extender's test suite exercises the same shared behavior:

- `ExtenderContractTestMixin` (`mloda.testing.extenders.contract`), for every extender
- `OtelExtenderTestMixin` (`mloda.testing.extenders.otel`, install `mloda-testing[otel]`), for extenders that emit OTel spans
- `OpenLineageExtenderTestMixin` (`mloda.testing.extenders.openlineage`, install `mloda-testing[openlineage]`), for extenders that emit OpenLineage RunEvents
- `ProviderCloseTestMixin` (`mloda.testing.extenders.flush`, no OTel dependency), for extenders whose `close()` flushes one provider: it pins the bounded, never-raising close. `sink_noun()` must be non-None and equal the constructor kwarg name, and the extender needs a `close_timeout` attribute. Compose it with `ExtenderContractTestMixin` and add `ambient_provider_getter` (patch target of the ambient lookup) and `flushed_signal` (`"spans"` or `"metrics"`). A flush that returns `False` or outlasts the close budget must log exactly `<Owner> did not flush all <flushed_signal> within its close budget`, the text `flush_on_close` emits
- `ProviderFlushTestMixin` (same module), the flush cases `ProviderCloseTestMixin` builds on, for anything else that flushes one provider through `flush_on_close`, such as a sink with a `flush()` method and a `close_timeout` attribute. Implement `make_flusher`, `flush`, `flush_noun` and `flushed_signal`; override `provider_in_effect` when the provider is resolved from the ambient lookup rather than injected, and `flush_logger_name` to count only that logger's warnings. Its cases keep their `test_close_*` names on every host

Everything under `mloda.testing.extenders` needs `mloda-testing[pyarrow]` (the `otel` and `openlineage` extras include it); without it, a test module or fixture importing it is skipped. Anywhere else, including a `conftest.py` that pytest loads at startup (the root one, or one on the path passed to pytest), a `-p` plugin or a script, the import raises `ModuleNotFoundError` naming the extra, so import the kit inside fixtures, not at the top of a `conftest.py`.

The OTel and OpenLineage mixins both enforce the same observability mandate: a wrapped failure is logged at WARNING with the extender name and exception type, never the message, and the message never reaches a span or an event. Both mixins supply `make_extender`, `own_failure`, and the sink-resolution hooks (`has_backend_sink`, `ambient_sink_environment`, `sink_resolution_spy`, `ambient_sink_captured`), so a host needs no extra code for the sink-resolution tests. They also set `supports_pickled_sink_capture()` to `True` and supply `injected_sink_capture`, exercising the picklable injected sink preservation.

### ExtenderContractTestMixin

Required host hook: `plugin` (the extender class), or override `extender_class`. The mixin is a core `ConformanceSuite`: a misspelled hook name fails at class creation with `HookError`, and redefining or skip-marking a contract test needs a `switched_off = {"<test>": Cause.<X>}` entry (`from mloda.provider import Cause`), else `SwitchedOffError`.

Defaults: `make_extender` builds `extender_class()()` and, when `raise_on_error` is given, sets it on the instance (override `make_extender` when `raise_on_error` is a constructor concern, since state derived from it in `__init__` is not recomputed); `own_failure` patches the extender's `__call__` in-process only, so it does not reach a spawned worker (refused with `NotImplementedError` when `has_backend_sink()` is `True`); `has_backend_sink` is `False`. Override `has_backend_sink` to `True` for an extender type that supports an external backend, whether or not the current instance has a sink configured. `OtelExtenderTestMixin` and `OpenLineageExtenderTestMixin` already provide `True`. Any other hook a host needs and does not provide raises `NotImplementedError` naming the host and the hook.

Optional: `raise_on_error_default`, `expected_hooks`, `pickled_copy_environment`, `supports_warning_only` (return `False` for a host with no warning-only mode, such as a gate declaring `never_fall_back`; the `run_all` wrapped-failure test then uses the default `raise_on_error`), `context_identity` (a dict of `tenant_id` / `project_id` / `principal` for an identity-gated extender; carried by every contract context and `run_all`; defaults to empty), `supports_pickled_sink_capture` plus `injected_sink_capture` (`True` when a picklable injected sink survives pickling; defaults to `False`), `supports_unpicklable_sink_degrade` plus `make_unpicklable_sink_extender` (`True` when the host trial-pickles its sink and drops+warns instead of hard-failing pickling; defaults to `False`), `sink_noun` (the word the drop-warning uses for the sink, e.g. `"tracer_provider"`; `None` skips noun-specific assertions), `unpicklable_sink_failure_type` (the pickle-failure exception type name the drop-warning names; defaults to `"TypeError"`, correct for a sink holding a `threading.Lock`).

For an extender with an external sink, override `ambient_sink_environment` plus `sink_resolution_spy`, and optionally `ambient_sink_captured(spy)`, which returns what the ambient sink(s) the spy handed out captured once the call is done; its base default `None` opts out of the emission check, for a host that cannot expose a probe. `make_unconfigured_extender`/`make_sdk_defaults_extender` default to `extender_class()()` and `extender_class()(use_sdk_defaults=True)`.

A host with `has_backend_sink() == True` must also implement `make_injected_and_sdk_defaults_extender` (an extender with an injected sink and `use_sdk_defaults=True`) and `make_extender_with_sink_probe` (an extender wired to a fresh, per-instance in-memory sink, plus a zero-arg callable returning what that exact sink captured; must be per-instance state, never shared/class-level, or the identity test below is vacuous). Real-worker `MULTIPROCESSING` coverage is opt-in, separate from `has_backend_sink`: override `supports_real_worker_sink` to `True` and implement `make_real_worker_extender_and_marker(tmp_path)` (an extender wired to a file-backed sink under `tmp_path`, plus the marker file a spawned worker's emission writes to) only on a host that actually wants this coverage; it spawns a real subprocess, so it is deliberately not inherited automatically the way `has_backend_sink` is, and a lightweight self-test host should leave it at the default `False`.

A host outside this repo that opts into `supports_real_worker_sink()` must supply its own `flight_server` fixture; the published `mloda-testing` does not ship one.

```python
from mloda.testing.extenders.contract import ExtenderContractTestMixin


class TestMyExtenderContract(ExtenderContractTestMixin):
    plugin = MyExtender
```

Observability extenders that default to warning-only override `raise_on_error_default()` to return False.

`plugin` names the class under test. Override `make_extender` when the extender needs constructor arguments; it must return an instance wired to an in-memory backend, never a real network sink. Override `own_failure` when the default does not fault the extender's own code (not the wrapped function), as for any extender with a sink; it must fault both a direct call and a path `run_all` reaches.

The `run_all` tests pick their runner from `wraps()`: `run_value_int` when the extender wraps `FEATURE_GROUP_CALCULATE_FEATURE`, `FEATURE_GROUP_MATCHED` or `VALIDATE_OUTPUT_FEATURE`, else `run_two_features` for `VALIDATE_INPUT_FEATURE`, `run_joined_features` for `JOIN`, and `run_credentialed_uri_feature` for `INPUT_DATA_LOAD` or `INPUT_DATA_MATCH`, all in `mloda.testing.extenders.runners`. The branches are tried in that order, so an extender wrapping several hooks gets the first match. One exception: `test_contract_run_all_extender_hooks_cannot_read_credentials` always uses `run_credentialed_source_feature` and asserts, in-process, that `read_credential` is refused in every wrapped hook and every overridden run or plan lifecycle method; it skips an extender wrapping none of the hooks that run fires. A host needs no override for them. A host that adds its own `run_all` tests with its own runner needs module-level feature groups (core refuses to send a function-local one to a worker) with a distinctive class-name prefix (as the `MlodaTesting*` fixtures do), since the default matcher also matches the class name.

Migrating a host written against the previous kit: delete by-name overrides of the `run_all` tests. A shared intermediate host base must be declared `suite_base=True`. A class or module skip mark (for example `skipif` on a missing optional dependency) needs every contract test declared `Cause.ENVIRONMENT` in `switched_off`. Helper names close to a hook name raise `HookError`, so rename them.

An autouse fixture enters `verified_context` with `context_identity` around every test (a no-op when empty); host tests that build their own hook context use `contract_context()`, which carries the same identity. The OTel and OpenLineage mixin tests still build some hook contexts without it, so an identity-gated extender cannot host those mixins yet.

The mixin pins:

- `wraps()` returns only known hooks, and the exact set when `expected_hooks()` is declared
- the `raise_on_error` default, and that it is configurable through the constructor
- a call returns the wrapped result unchanged, with or without an ambient `HookContext`
- a wrapped failure propagates and runs the wrapped function exactly once
- the extender's own failure falls back with a warning when `raise_on_error` is `False`, and propagates when `True`
- own failure is contained: a chained extender still runs, and a `run_all` round trip still completes with the warning-only fallback
- with `raise_on_error=True` (breaking-only hosts included), the extender's own failure propagates out of a `run_all` round trip
- the extender survives a pickle round trip, and a pickled copy still wraps a call
- when `supports_pickled_sink_capture()` is `True`: a picklable injected sink survives pickling and the pickled copy still emits into it
- when `supports_unpicklable_sink_degrade()` is `True`: an unpicklable injected sink is dropped and warned about exactly once across repeated pickling, and the resulting copy still wraps a call
- `run_all` round trips (one success, one wrapped failure)
- a `run_all` round trip through a CSV load (`run_csv_feature`, fires `INPUT_DATA_LOAD`) returns the loaded column unchanged, so an extender that changes the loaded CSV data fails it
- when `has_backend_sink()` is `True`: an unconfigured extender emits nothing against ambient sink configuration, both on a direct call and in `run_all`; `use_sdk_defaults=True` resolves the sink from that same ambient configuration and emits into it, not merely looks it up (skipped when `ambient_sink_captured` returns `None`); an injected sink ignores ambient configuration entirely; a `run_all` under `SYNC` or `THREADING` (no real subprocess, so core never pickles the extender) reaches the exact injected sink object, with no drop-warning logged; a pickled `use_sdk_defaults=True` copy still resolves the sink from ambient configuration. Hosts for extenders with no external sink leave `has_backend_sink()` at its default `False`, which skips these tests
- when `supports_real_worker_sink()` is `True`: a real spawned `MULTIPROCESSING` worker reaches the exact injected sink (a marker file exists), with no drop-warning logged; if `supports_unpicklable_sink_degrade()` is also `True`, an unpicklable injected sink degrades gracefully there too (the run still completes, and a drop-warning is logged from the parent process, where core's own preflight pickle check runs before the worker is ever spawned)

### OtelExtenderTestMixin

Install `mloda-testing[otel]`. Host provides `plugin` (or `extender_class`) and `make_otel_extender(tracer_provider, *, raise_on_error=None)`, and optionally `expected_span_names`, `expected_span_name(context)` (per-context name, defaults to the `expected_span_names()` entry for the hook; override it when a name depends on the context, such as `calculate <FeatureGroup>`) and `trace_id_from_run_id` (the run_id-to-trace-id mapping; return `None` to skip the derivation test).

`own_failure` and `pickled_copy_environment` are overridable on both backend mixins. The OTel default faults `TracerProvider.get_tracer`; an extender that caches its tracer at construction must override `own_failure`. The OpenLineage default faults `OpenLineageClient.emit`. A host whose pickled copy would resolve a real sink overrides `pickled_copy_environment`.

```py
from opentelemetry.sdk.trace import TracerProvider

from mloda.testing.extenders.otel import OtelExtenderTestMixin


class TestMyOtelExtenderContract(OtelExtenderTestMixin):
    plugin = MyOtelExtender

    def make_otel_extender(
        self, tracer_provider: TracerProvider, *, raise_on_error: bool | None = None
    ) -> MyOtelExtender:
        if raise_on_error is None:
            return MyOtelExtender(tracer_provider=tracer_provider)
        return MyOtelExtender(tracer_provider=tracer_provider, raise_on_error=raise_on_error)
```

The mixin pins:

- one span per call
- per-hook span names, when `expected_span_names()` is declared
- a wrapped failure marks the span `ERROR` and logs a WARNING with the extender name and exception type, without leaking the exception message
- the carrier parents the span; without a carrier and without a run root, the trace id derives from `run_id`
- `run_all` spans form one well-formed trace: one trace id, exactly one span without a parent (the root) and every other span's parent among the spans; the calculate span is found by `mloda.operation.name == "calculate"`
- an interrupt (a `BaseException` that is not an `Exception`) leaves the span status unset, sets `mloda.cancel.type` instead of `error.type`, and never leaks the exception message
- when the host wraps `INPUT_DATA_LOAD` (else skipped): the query string, user information and path parameters (literal or percent-encoded) of a nested load's raw data access (`args[0]`) never reach any span attribute; a load nested inside a calculate call is a child of that calculate span
- when the extender takes `record_tenant` (else skipped; override `supports_record_tenant` or `make_tenant_extender` for a different constructor): with it, run, plan and step spans carry non-blank `mloda.tenant.id` and `mloda.project.id`, never the principal; without it, none; the flag survives pickling

A host that must record the raw URI redefines `test_otel_input_data_load_query_string_never_reaches_span_attributes` and declares it in `switched_off` with a `Cause`.

Helpers: `make_span_capture`, `make_picklable_span_capture`, `single_span`, `single_span_attributes`, `inject_parent_carrier`, `RebuildingSpanCaptureProvider`, `FileSpanExporter` (writes finished span names to a marker file, for `make_real_worker_extender_and_marker`; `records=True` on either writes one JSON record per span, with ids and attributes, instead of a bare name), `read_span_records` (parses those records back).

### Metrics extenders

There is no metrics counterpart of `OtelExtenderTestMixin`. A metrics extender hosts `ExtenderContractTestMixin` with `ProviderCloseTestMixin` (mind its `close_timeout` and `sink_noun` requirements above) and implements the sink hooks itself; `ambient_sink_environment` can keep its default, since `meter_provider_resolution_spy` patches the ambient getter. Metric helpers in `mloda.testing.extenders.otel`:

- `make_metric_capture`: an SDK `MeterProvider` with an `InMemoryMetricReader`, for `make_extender` and the sink probe
- `metric_names`: the metric names in collected `MetricsData` (empty for `None`)
- `meter_provider_resolution_spy`: records the reader behind each ambient `get_meter_provider` resolution; return it from `sink_resolution_spy`
- `RebuildingMetricCaptureProvider`: picklable provider for `make_real_worker_extender_and_marker`, writes metric names to the marker file only on `force_flush()`, so `close()` must flush
- `FileMetricExporter`: the marker-file exporter behind it

Implement `plugin` (or `extender_class`), `make_extender`, `own_failure`, `raise_on_error_default` (`False`), `has_backend_sink` (`True`), `sink_resolution_spy` (return `meter_provider_resolution_spy()`), `ambient_sink_captured`, `make_extender_with_sink_probe`, `make_injected_and_sdk_defaults_extender`, `sink_noun` (`"meter_provider"`), `ambient_provider_getter` (`"opentelemetry.metrics.get_meter_provider"`) and `flushed_signal` (`"metrics"`).

Optional on top: `expected_hooks`, `sink_probe_expected_content` (metric names the probe and a real worker's marker must contain, such as `{"mloda.step.duration"}`), `supports_unpicklable_sink_degrade` with `make_unpicklable_sink_extender`, and `supports_real_worker_sink` with `make_real_worker_extender_and_marker` (needs a `flight_server` fixture, see above). [`TestOtelMetricsExtenderContract`](https://github.com/mloda-ai/mloda-registry/blob/main/mloda/community/extenders/otel/tests/test_otel_metrics_extender.py) is the full host; its `ProviderWarningTestMixin` base is internal to this repo and not part of `mloda-testing`.

### OpenLineageExtenderTestMixin

Install `mloda-testing[openlineage]`. Host provides `plugin` (or `extender_class`) and `make_openlineage_extender(client, *, raise_on_error=None)`. Optional: `calculate_run_events(events)` returns only the events of the calculate runs (the default drops the root-job parent run events); override it in a host that also emits other runs, such as nested validation runs, so the `run_all` tests that count COMPLETE events or inputs ignore them. A subclass of `OpenLineageExtender` can call `assert_openlineage_extender_seams(MyExtender, OpenLineageExtender)` to check that the subclass body keeps the declared seams and touches no other private base member (`MyExtender` must be constructible with no arguments).

```py
from openlineage.client.client import OpenLineageClient

from mloda.testing.extenders.openlineage import OpenLineageExtenderTestMixin


class TestMyOpenLineageExtenderContract(OpenLineageExtenderTestMixin):
    plugin = MyOpenLineageExtender

    def make_openlineage_extender(
        self, client: OpenLineageClient, *, raise_on_error: bool | None = None
    ) -> MyOpenLineageExtender:
        if raise_on_error is None:
            return MyOpenLineageExtender(client=client)
        return MyOpenLineageExtender(client=client, raise_on_error=raise_on_error)
```

The mixin pins:

- a run emits START then COMPLETE, or START then FAIL
- the START event precedes the wrapped call
- the COMPLETE event carries one output per feature name
- an `Exception` from the wrapped call ends in a FAIL event, any other `BaseException` (an interrupt) in an ABORT event
- an emit failure never masks the wrapped exception or corrupts the result
- no event ever leaks the exception message, and the WARNING for a wrapped failure names the exception type, never the message
- the parent facet ties the run to the ambient `run_id`
- a nested `INPUT_DATA_LOAD` call becomes an input, on both COMPLETE and FAIL, when the extender wraps that hook; the input is attributed before the load runs, so a failing load still appears on the FAIL event, and inputs mean attempted reads
- a nested `INPUT_DATA_LOAD` becomes an input named from the context's `data_access_identity` (an `s3://bucket/key` identity is namespace `s3://bucket`, name `key`), and the URI query string, user information and path parameters (literal or percent-encoded) of its raw data access (`args[0]`) reach no event, when the extender wraps that hook
- the calculate context's declared `input_features` become inputs too, on both COMPLETE and FAIL, so a host must report them
- a START emit failure under warning-only mode never prevents the wrapped call from running
- `run_all` emits exactly one parent START and one COMPLETE for the root job, and every step's parent runId equals that run id; the parent run carries the `mlodaPlan` facet with the plan id and structure hash and a `processingEngine` facet with the mloda version; a failing run gives FAIL; preparing once and running twice gives two parent runs with the same plan id and structure hash
- a `run_all` whose result is converted onto Pandas (`output_framework`) lists that step in `mlodaPlan.potentialNanNullLoss` on the parent START and COMPLETE (skipped without pandas), and an all-PyArrow run omits the field; a host that does not subclass `OpenLineageExtender` must emit it too, or switch that test off with a `Cause`
- a calculate step's runId equals `step_run_id(...)` (see [Run correlation](#run-correlation)); its events carry an `mlodaStep` run facet with the context's feature group version, plugin version, compute framework, and each COMPLETE output an `outputStatistics` facet with the context's `rows_out` (a host that does not subclass `OpenLineageExtender` must emit these, the `processingEngine` facet and `mlodaPlan` too)
- with a recording OpenTelemetry span current, the step's START and terminal events carry an `mlodaTrace` run facet with that span's ids, and none otherwise (see [Traces and lineage](12-export-telemetry.md#traces-and-lineage))
- when the extender takes `record_tenant` (else skipped, as for the OTel mixin): with it, parent and step runs carry an `mlodaTenant` facet with the non-blank tenant and project, never the principal, also when a subclass overrides `_calculate_run_facets`; without it, none; the flag survives pickling and stays out of the structure hash

Record the context's `data_access_identity`, not `args[0]`: a host that records the raw data access fails, and so does one that drops the identity, since inputs mean attempted reads. The rule is enforced on every host wrapping `INPUT_DATA_LOAD` because a presigned URL, a SAS token, `user:password@` or a URI path parameter (`;token=...`, also percent-encoded as `%3B`) in a published dataset name is a credential leak; a host that must publish the raw URI redefines `test_openlineage_input_data_load_query_string_never_reaches_events` and declares it in `switched_off` with a `Cause`.

`RecordingTransport`, `LockHoldingTransport`, `FileTransport` (writes emitted event types to a marker file, for `make_real_worker_extender_and_marker`) and `make_recording_client` live in `mloda.testing.extenders.openlineage`.

### Optional dependency packages

An extender package whose runtime dependency is optional (as `mloda-community-otel` on `opentelemetry`) hosts `OptionalDependencyPackageTestMixin` from `mloda.testing.optional_dependency`. It expects this package shape: `<package>.manifest` lists the extenders in `EXTENDERS` and imports them without a `try`; the package `__init__` re-exports them lazily through `__getattr__` and lists them in `__all__` only when the dependency imports; the package has an `mloda.extenders` entry point. It pins that shape with and without the dependency: the manifest lists the extenders when installed and raises when the dependency is missing, the package imports and hides the extenders without it (also when only `api_module` is blocked, a partial install of the dependency's namespace), importing the package does not import the extender module until the first attribute access, and `PluginLoader` re-raises unrelated import errors.

The host runs against your installed package and its `mloda.extenders` entry point:

```py
from mloda.testing.optional_dependency import OptionalDependencyPackageTestMixin


class TestMyExtenderManifest(OptionalDependencyPackageTestMixin):
    package = "acme.extenders.my_extender"
    root = "my_lib"  # import root of the optional dependency
    extender_name = "MyExtender"
    extender_module = "my_extender"  # module under package that defines it
    api_module = "my_lib.api"  # the submodule the extender imports
```

`additional_extenders` maps further extender names to their modules. It is a plain mixin, not a `ConformanceSuite`. The real host is [test_manifest.py](https://github.com/mloda-ai/mloda-registry/blob/main/mloda/community/extenders/otel/tests/test_manifest.py). Any other package simulates a missing dependency with `block_root` and `evict_package` directly (see [Testing What an Import Loads](feature-group-patterns/10-testing-guide.md#testing-what-an-import-loads)).

### Asserting on warnings

Count only the WARNING records of the logger that emits the warning under test, never every record in `caplog.records`. Core logs some warnings once per process (for example "not registered in the plugin registry" under `MLODA_PLUGIN_REGISTRY_STRICT=warn`), so under pytest-xdist such a record appears only if no earlier test in the worker triggered it. For your extender's own warnings, filter by its module's logger:

```py
import logging

import pytest

import my_package.my_extender as my_extender_module


def _module_warnings(caplog: pytest.LogCaptureFixture) -> list[str]:
    return [
        r.getMessage() for r in caplog.records if r.name == my_extender_module.__name__ and r.levelno == logging.WARNING
    ]
```

The warning-only fallback warning is logged by core's extender logger, not your module's, and names the extender: check that the name appears in a message, as `ExtenderContractTestMixin` does.

## Real Implementations

| File | Description |
|------|-------------|
| [otel_extender.py](https://github.com/mloda-ai/mloda-registry/blob/main/mloda/community/extenders/otel/otel_extender.py) | OpenTelemetry spans for calculate, validate, load and join hooks, metadata-only by default (`mloda-community-otel`) |
| [otel_metrics_extender.py](https://github.com/mloda-ai/mloda-registry/blob/main/mloda/community/extenders/otel/otel_metrics_extender.py) | OpenTelemetry metrics (step and run durations, step row counts) for the same hooks as `OtelExtender`, as a separate extender; inert until a `meter_provider` is injected or `use_sdk_defaults=True` with an SDK meter provider configured (`mloda-community-otel`) |
| [openlineage_extender.py](https://github.com/mloda-ai/mloda-registry/blob/main/mloda/community/extenders/openlineage/openlineage_extender.py) | OpenLineage RunEvents with schema, row-count, data-source, declared-attribute, step, ownership and parent-run facets (`mloda-community-openlineage`) |
| [audit_extender.py](https://github.com/mloda-ai/mloda-registry/blob/main/mloda/enterprise/extenders/audit/audit_extender.py) | Tenant-scoped audit records with identity and classification gates, sealing, anchoring and rotation (`mloda-enterprise-audit`, license agreement for production use) |
| [lineage_extender.py](https://github.com/mloda-ai/mloda-registry/blob/main/mloda/enterprise/extenders/lineage/lineage_extender.py) | Used instead of `OpenLineageExtender`: adds column lineage, declared masking, validator-outcome assertions and a `mloda` run facet with a structure hash (`mloda-enterprise-lineage`, extra `mloda-enterprise[openlineage]`, license agreement for production use) |
| [contract.py](https://github.com/mloda-ai/mloda-registry/blob/main/mloda/testing/extenders/contract.py) | Extender contract test mixin (mloda-testing) |
| [test_composite_extender.py](https://github.com/mloda-ai/mloda/blob/main/tests/test_plugins/extender/test_composite_extender.py) | Chaining tests |
