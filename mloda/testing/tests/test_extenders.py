"""Tests for mloda.testing.extenders (hook_context, runners, contract)."""

from __future__ import annotations

import dataclasses
import logging
import pickle  # nosec
import threading
import time
import uuid
from contextlib import AbstractContextManager
from pathlib import Path
from typing import Any
from unittest.mock import Mock, patch

import pyarrow as pa
import pytest
from mloda.provider import FailedRows
from mloda.steward import CloseContext, Extender, ExtenderHook, HookContext
from mloda.user import ParallelizationMode, mloda

from mloda.community.extenders.shared.teardown import flush_on_close
from mloda.testing.extenders import runners
from mloda.testing.extenders.contract import ExtenderContractTestMixin
from mloda.testing.extenders.flush import (
    ProviderCloseTestMixin,
    ProviderFlushTestMixin,
    active_close_context,
    blocking_flush_provider,
    call_with_join_timeout,
)
from mloda.testing.extenders.hook_context import make_hook_context
from mloda.testing.extenders.runners import (
    CountingExtender,
    MlodaTestingFailingFeatureGroup,
    expected_value_int,
    failing_feature_group,
    run_csv_feature,
    run_failing_feature,
    run_twin_features,
    run_two_features,
    run_value_int,
)


class _ProbeExtender(Extender):
    """Pass-through observability probe; own_failure() patches `explode` to fault its instrumentation."""

    explode = False

    def __init__(self, raise_on_error: bool = False, sink: list[str] | None = None) -> None:
        self.raise_on_error = raise_on_error
        self.sink = sink if sink is not None else []

    def wraps(self) -> set[ExtenderHook]:
        return {ExtenderHook.FEATURE_GROUP_CALCULATE_FEATURE}

    def __call__(self, func: Any, *args: Any, **kwargs: Any) -> Any:
        if self.explode:
            raise RuntimeError("probe instrumentation boom")
        self.sink.append("before")
        result = func(*args, **kwargs)
        self.sink.append("after")
        return result


class _BreakingProbeExtender(Extender):
    """Breaking-by-default probe with no zero-arg constructor: `sink` is required."""

    explode = False

    def __init__(self, sink: list[str], raise_on_error: bool = True) -> None:
        self.sink = sink
        self.raise_on_error = raise_on_error

    def wraps(self) -> set[ExtenderHook]:
        return {ExtenderHook.FEATURE_GROUP_CALCULATE_FEATURE}

    def __call__(self, func: Any, *args: Any, **kwargs: Any) -> Any:
        if self.explode:
            raise RuntimeError("breaking probe instrumentation boom")
        self.sink.append("before")
        result = func(*args, **kwargs)
        self.sink.append("after")
        return result


class _GatedProbeExtender(_BreakingProbeExtender):
    """Breaking-only probe that refuses an active HookContext with a blank tenant_id."""

    def __init__(self, sink: list[str], raise_on_error: bool = True) -> None:
        if not raise_on_error:
            raise ValueError("gated probe has no raise_on_error=False mode")
        super().__init__(sink, raise_on_error)

    def __call__(self, func: Any, *args: Any, **kwargs: Any) -> Any:
        context = HookContext.current()
        if context is not None and not (context.tenant_id or "").strip():
            raise RuntimeError("gated probe requires a tenant_id")
        return super().__call__(func, *args, **kwargs)


class _ValidateOnlyProbeExtender(Extender):
    """Wraps VALIDATE_OUTPUT_FEATURE only; records the active HookContext.hook on every call."""

    explode = False

    def __init__(self, sink: list[Any] | None = None, raise_on_error: bool = False) -> None:
        self.raise_on_error = raise_on_error
        self.sink = sink if sink is not None else []

    def wraps(self) -> set[ExtenderHook]:
        return {ExtenderHook.VALIDATE_OUTPUT_FEATURE}

    def __call__(self, func: Any, *args: Any, **kwargs: Any) -> Any:
        if self.explode:
            raise RuntimeError("validate-only probe instrumentation boom")
        context = HookContext.current()
        self.sink.append(context.hook if context is not None else None)
        result = func(*args, **kwargs)
        return result


class _ValidateInputCountingExtender(CountingExtender):
    """CountingExtender that counts VALIDATE_INPUT_FEATURE instead of calculate."""

    def wraps(self) -> set[ExtenderHook]:
        return {ExtenderHook.VALIDATE_INPUT_FEATURE}


class TestMakeHookContextDefaults:
    def test_defaults(self) -> None:
        context = make_hook_context()

        assert context.hook == ExtenderHook.FEATURE_GROUP_CALCULATE_FEATURE
        assert context.feature_names == ("value_int",)
        assert context.compute_framework_name == "PyArrowTable"
        assert context.run_id is None

    def test_new_field_defaults_equal_the_hook_context_defaults(self) -> None:
        context = make_hook_context()
        kit_defaults = {
            "hook",
            "feature_group_class",
            "feature_group_version",
            "feature_names",
            "compute_framework_name",
        }
        for field in dataclasses.fields(HookContext):
            if field.name in kit_defaults:
                continue
            default = field.default_factory() if field.default_factory is not dataclasses.MISSING else field.default
            assert getattr(context, field.name) == default, field.name

    def test_unknown_keyword_raises_type_error(self) -> None:
        unknown: dict[str, Any] = {"not_a_hook_context_field": 1}
        with pytest.raises(TypeError):
            make_hook_context(**unknown)


class TestMakeHookContextOverrides:
    """Every keyword override must land unchanged on the built HookContext."""

    def test_hook_override(self) -> None:
        context = make_hook_context(hook=ExtenderHook.INPUT_DATA_LOAD)
        assert context.hook == ExtenderHook.INPUT_DATA_LOAD

    def test_feature_names_override(self) -> None:
        context = make_hook_context(feature_names=("other_feature",))
        assert context.feature_names == ("other_feature",)

    def test_divergences_override(self) -> None:
        from mloda.provider import Cause, Divergence, DivergenceKind

        records = (Divergence(kind=DivergenceKind.VALUE, cause=Cause.BACKEND, reason="r"),)
        context = make_hook_context(divergences=records)
        assert context.divergences == records

    def test_contract_version_override(self) -> None:
        context = make_hook_context(contract_version=2)
        assert context.contract_version == 2

    def test_run_id_override(self) -> None:
        context = make_hook_context(run_id="run-123")
        assert context.run_id == "run-123"

    def test_step_uuid_override(self) -> None:
        step_uuid = uuid.UUID("12345678-1234-5678-1234-567812345678")
        context = make_hook_context(step_uuid=step_uuid)
        assert context.step_uuid == step_uuid

    def test_structure_hash_override(self) -> None:
        context = make_hook_context(structure_hash="abc123")
        assert context.structure_hash == "abc123"

    def test_data_access_identity_override(self) -> None:
        context = make_hook_context(data_access_identity="s3://bucket/key")
        assert context.data_access_identity == "s3://bucket/key"

    def test_data_access_loader_override(self) -> None:
        context = make_hook_context(data_access_loader="CsvFG")
        assert context.data_access_loader == "CsvFG"

    def test_implementation_override(self) -> None:
        context = make_hook_context(implementation="PyArrowTable", implementation_version="1")
        assert (context.implementation, context.implementation_version) == ("PyArrowTable", "1")

    def test_carrier_override(self) -> None:
        context = make_hook_context(carrier={"traceparent": "00-abc"})
        assert context.carrier == {"traceparent": "00-abc"}

    def test_worker_index_override(self) -> None:
        context = make_hook_context(worker_index=3)
        assert context.worker_index == 3

    def test_tenant_id_override(self) -> None:
        context = make_hook_context(tenant_id="tenant-1")
        assert context.tenant_id == "tenant-1"

    def test_project_id_override(self) -> None:
        context = make_hook_context(project_id="project-1")
        assert context.project_id == "project-1"

    def test_principal_override(self) -> None:
        context = make_hook_context(principal="user-1")
        assert context.principal == "user-1"

    def test_join_type_override(self) -> None:
        context = make_hook_context(join_type="inner")
        assert context.join_type == "inner"

    def test_result_attributes_override(self) -> None:
        context = make_hook_context(result_attributes={"rows": 3, "ok": True})
        assert context.result_attributes == {"rows": 3, "ok": True}

    def test_failed_rows_override(self) -> None:
        entry = FailedRows("mloda.testing.DummyFeatureGroup", "value_int", (101, 202), "no_match")
        context = make_hook_context(failed_rows=(entry,))
        assert context.failed_rows == (entry,)

    def test_join_keys_override(self) -> None:
        context = make_hook_context(join_keys=("id",))
        assert context.join_keys == ("id",)

    def test_join_left_feature_group_override(self) -> None:
        context = make_hook_context(join_left_feature_group="pkg.mod.Left")
        assert context.join_left_feature_group == "pkg.mod.Left"

    def test_join_right_feature_group_override(self) -> None:
        context = make_hook_context(join_right_feature_group="pkg.mod.Right")
        assert context.join_right_feature_group == "pkg.mod.Right"

    def test_plan_depth_override(self) -> None:
        context = make_hook_context(plan_depth=2)
        assert context.plan_depth == 2

    def test_duration_seconds_override(self) -> None:
        context = make_hook_context(duration_seconds=1.5)
        assert context.duration_seconds == 1.5

    def test_input_feature_edges_override(self) -> None:
        context = make_hook_context(input_feature_edges={"value_int": ("raw_value",)})
        assert context.input_feature_edges == {"value_int": ("raw_value",)}

    def test_status_override(self) -> None:
        context = make_hook_context(status="ok")
        assert context.status == "ok"


class TestRunValueInt:
    def test_no_extenders_returns_expected(self) -> None:
        assert run_value_int() == expected_value_int()

    def test_pass_through_extender_returns_expected(self) -> None:
        probe = _ProbeExtender(sink=[])
        assert run_value_int(probe) == expected_value_int()


class TestRunTwinFeatures:
    def test_returns_both_twin_columns_with_the_expected_values(self) -> None:
        tables = run_twin_features()

        columns = sorted((table.to_pydict()["MlodaTestingTwinPlusN"] for table in tables), key=str)
        expected = [[None if v is None else v + n for v in expected_value_int()] for n in (1, 2)]
        assert columns == sorted(expected, key=str)


class TestRunTwoFeatures:
    def test_returns_the_plus_one_column(self) -> None:
        result = run_two_features()

        assert result == [None if v is None else v + 1 for v in expected_value_int()]

    def test_two_calculate_invocations_share_one_run_id(self) -> None:
        class _RunIdRecorder(Extender):
            def __init__(self) -> None:
                self.raise_on_error = True
                self.run_ids: list[str | None] = []

            def wraps(self) -> set[ExtenderHook]:
                return {ExtenderHook.FEATURE_GROUP_CALCULATE_FEATURE}

            def __call__(self, func: Any, *args: Any, **kwargs: Any) -> Any:
                context = HookContext.current()
                if context is not None:
                    self.run_ids.append(context.run_id)
                return func(*args, **kwargs)

        recorder = _RunIdRecorder()
        run_two_features(recorder)

        assert len(recorder.run_ids) == 2
        assert len(set(recorder.run_ids)) == 1

    def test_consecutive_runs_do_not_interfere(self) -> None:
        first = run_two_features()
        second = run_two_features()

        assert first == second

    @pytest.mark.parametrize(
        ("keyword", "value"),
        [
            ("parallelization_modes", {ParallelizationMode.THREADING}),
            ("flight_server", object()),
        ],
        ids=["parallelization_modes", "flight_server"],
    )
    def test_forwards_the_run_keywords_to_run_all(self, keyword: str, value: Any) -> None:
        table = pa.table({"MlodaTestingValueIntPlusOne": [2, 3]})

        with patch.object(mloda, "run_all", return_value=[table]) as run_all:
            assert run_two_features(**{keyword: value}) == [2, 3]

        assert run_all.call_args.kwargs[keyword] == value

    @pytest.mark.parametrize("mode", [ParallelizationMode.SYNC, ParallelizationMode.MULTIPROCESSING])
    def test_validate_input_feature_fires_once_per_run(
        self, tmp_path: Path, mode: ParallelizationMode, request: pytest.FixtureRequest
    ) -> None:
        marker_path = tmp_path / "calls"
        extender = _ValidateInputCountingExtender(marker_path=marker_path)
        flight_server = (
            request.getfixturevalue("flight_server") if mode == ParallelizationMode.MULTIPROCESSING else None
        )

        result = run_two_features(extender, parallelization_modes={mode}, flight_server=flight_server)

        assert result == [None if v is None else v + 1 for v in expected_value_int()]
        # Core fires the hook only for the consumer; it skips it when there is no input data.
        assert len(marker_path.read_text(encoding="utf-8").splitlines()) == 1
        # Under MULTIPROCESSING the worker's own copy counts; only the marker file is visible to the parent.
        assert extender.calls == (1 if mode == ParallelizationMode.SYNC else 0)


class TestRunCsvFeature:
    def test_returns_the_alpha_column(self, tmp_path: Path) -> None:
        assert run_csv_feature(tmp_path) == [1, 3]

    def test_input_data_load_reports_the_csv_path(self, tmp_path: Path) -> None:
        class _IdentityRecorder(Extender):
            def __init__(self) -> None:
                self.raise_on_error = True
                self.identities: list[str | None] = []

            def wraps(self) -> set[ExtenderHook]:
                return {ExtenderHook.INPUT_DATA_LOAD}

            def __call__(self, func: Any, *args: Any, **kwargs: Any) -> Any:
                context = HookContext.current()
                if context is not None:
                    self.identities.append(context.data_access_identity)
                return func(*args, **kwargs)

        recorder = _IdentityRecorder()
        run_csv_feature(tmp_path, recorder)

        csv_paths = list(tmp_path.glob("*.csv"))
        assert len(csv_paths) == 1
        assert recorder.identities == [str(csv_paths[0])]

    @pytest.mark.parametrize(
        ("keyword", "value"),
        [
            ("parallelization_modes", {ParallelizationMode.THREADING}),
            ("flight_server", object()),
            ("carrier", {"traceparent": "00-" + "1" * 32 + "-" + "2" * 16 + "-01"}),
        ],
        ids=["parallelization_modes", "flight_server", "carrier"],
    )
    def test_forwards_the_run_keywords_to_run_all(self, tmp_path: Path, keyword: str, value: Any) -> None:
        table = pa.table({"alpha": [1, 3]})

        with patch.object(mloda, "run_all", return_value=[table]) as run_all:
            assert run_csv_feature(tmp_path, **{keyword: value}) == [1, 3]

        assert run_all.call_args.kwargs[keyword] == value


class _JoinRecorder(Extender):
    """Breaking pass-through probe wrapping JOIN; records the active HookContext's join_type and join_keys."""

    def __init__(self) -> None:
        self.raise_on_error = True
        self.joins: list[tuple[str | None, tuple[str, ...] | None]] = []

    def wraps(self) -> set[ExtenderHook]:
        return {ExtenderHook.JOIN}

    def __call__(self, func: Any, *args: Any, **kwargs: Any) -> Any:
        context = HookContext.current()
        assert context is not None
        self.joins.append((context.join_type, context.join_keys))
        return func(*args, **kwargs)


class TestRunJoinedFeatures:
    """Fixture: left (1, 2, 3) x (10, 20, 30), right (1, 2, 4) x (100, 200, 400); the consumer returns
    mloda_testing_left_value + mloda_testing_right_value, so the inner join keeps ids 1 and 2 and yields {110, 220} (row order unspecified)."""

    def test_join_hook_fires_once_with_inner_type_and_distinct_keys(self) -> None:
        recorder = _JoinRecorder()

        runners.run_joined_features(recorder)

        assert recorder.joins == [("inner", ("mloda_testing_left_id=mloda_testing_right_id",))]

    def test_consecutive_runs_do_not_interfere(self) -> None:
        first_recorder = _JoinRecorder()
        second_recorder = _JoinRecorder()

        first = runners.run_joined_features(first_recorder)
        second = runners.run_joined_features(second_recorder)

        assert sorted(first) == sorted(second) == [110, 220]
        assert len(first_recorder.joins) == 1
        assert len(second_recorder.joins) == 1

    @pytest.mark.parametrize(
        ("keyword", "value"),
        [
            ("parallelization_modes", {ParallelizationMode.THREADING}),
            ("flight_server", object()),
        ],
        ids=["parallelization_modes", "flight_server"],
    )
    def test_forwards_the_run_keywords_to_run_all(self, keyword: str, value: Any) -> None:
        table = pa.table({"MlodaTestingJoinedSum": [110, 220]})

        with patch.object(mloda, "run_all", return_value=[table]) as run_all:
            assert runners.run_joined_features(**{keyword: value}) == [110, 220]

        assert run_all.call_args.kwargs[keyword] == value

    def test_source_feature_groups_have_distinct_mloda_testing_class_names(self) -> None:
        class _CalculateRecorder(Extender):
            def __init__(self) -> None:
                self.raise_on_error = True
                self.class_names: list[str] = []

            def wraps(self) -> set[ExtenderHook]:
                return {ExtenderHook.FEATURE_GROUP_CALCULATE_FEATURE}

            def __call__(self, func: Any, *args: Any, **kwargs: Any) -> Any:
                context = HookContext.current()
                assert context is not None
                assert context.feature_group_class is not None
                self.class_names.append(context.feature_group_class.rsplit(".", 1)[-1])
                return func(*args, **kwargs)

        recorder = _CalculateRecorder()

        runners.run_joined_features(recorder)

        assert len(recorder.class_names) == 3
        assert len(set(recorder.class_names)) == 3
        assert all(name.startswith("MlodaTesting") for name in recorder.class_names)


class TestFailingFeatureGroup:
    def test_distinct_names_produce_distinct_classes(self) -> None:
        first = failing_feature_group("boom_one")
        second = failing_feature_group("boom_two")

        assert first is not second
        assert first.__name__.startswith("MlodaTesting")
        assert second.__name__.startswith("MlodaTesting")
        assert first.feature_name == "boom_one"
        assert second.feature_name == "boom_two"
        assert first.calls == 0
        assert second.calls == 0

    def test_run_failing_feature_raises_and_runs_once(self) -> None:
        fg = failing_feature_group("boom_three")

        with pytest.raises(Exception, match="inner boom"):
            run_failing_feature(fg)

        assert fg.calls == 1

    def test_base_feature_name_is_never_requested_sentinel(self) -> None:
        assert MlodaTestingFailingFeatureGroup.feature_name == "mloda_testing_never_requested"

    def test_minted_class_reports_a_real_version(self) -> None:
        fg = failing_feature_group("boom_version")

        version = fg.version()

        assert version != "unavailable"
        assert isinstance(version, str)
        assert version
        assert fg.feature_name == "boom_version"
        assert fg.calls == 0

    def test_failure_path_hook_context_carries_real_version(self) -> None:
        class _VersionRecorder(Extender):
            def __init__(self) -> None:
                self.raise_on_error = True
                self.versions: list[str] = []

            def wraps(self) -> set[ExtenderHook]:
                return {ExtenderHook.FEATURE_GROUP_CALCULATE_FEATURE}

            def __call__(self, func: Any, *args: Any, **kwargs: Any) -> Any:
                context = HookContext.current()
                assert context is not None
                assert context.feature_group_version is not None
                self.versions.append(context.feature_group_version)
                return func(*args, **kwargs)

        recorder = _VersionRecorder()
        fg = failing_feature_group("boom_ctx")

        with pytest.raises(Exception, match="inner boom"):
            run_failing_feature(fg, recorder)

        assert recorder.versions
        assert "unavailable" not in recorder.versions


class _BareExtender(Extender):
    """Pass-through Extender wrapping CALCULATE only, with no __init__."""

    def wraps(self) -> set[ExtenderHook]:
        return {ExtenderHook.FEATURE_GROUP_CALCULATE_FEATURE}

    def __call__(self, func: Any, *args: Any, **kwargs: Any) -> Any:
        return func(*args, **kwargs)


class TestPassThroughExtenderContract(ExtenderContractTestMixin):
    """Done-when: a bare pass-through Extender is covered by declaring `plugin` alone."""

    plugin = _BareExtender

    def test_raise_on_error_is_set_on_the_instance(self) -> None:
        for value in (True, False):
            assert self.make_extender(raise_on_error=value).raise_on_error is value


def _make_single_hook_host(hook: ExtenderHook) -> None:
    """Register a module-level bare Extender wrapping only `hook` (counting calls on its class) and a
    contract host with `plugin` alone; both pickle by class reference."""
    stem = "".join(part.capitalize() for part in hook.name.split("_"))
    extender_name = f"_Bare{stem}Extender"
    host_name = f"Test{stem}ExtenderContract"

    def wraps(self: Extender) -> set[ExtenderHook]:
        return {hook}

    def call(self: Extender, func: Any, *args: Any, **kwargs: Any) -> Any:
        type(self).fired += 1  # type: ignore[attr-defined]
        return func(*args, **kwargs)

    extender = type(
        extender_name,
        (Extender,),
        {"fired": 0, "wraps": wraps, "__call__": call, "__module__": __name__, "__qualname__": extender_name},
    )

    def test_run_all_contract_tests_fire_the_wrapped_hook(self: ExtenderContractTestMixin) -> None:
        extender.fired = 0  # type: ignore[attr-defined]
        self.test_contract_run_all_leaves_result_unchanged()
        assert extender.fired >= 1  # type: ignore[attr-defined]

    host = type(
        host_name,
        (ExtenderContractTestMixin,),
        {
            "plugin": extender,
            "test_run_all_contract_tests_fire_the_wrapped_hook": test_run_all_contract_tests_fire_the_wrapped_hook,
            "__module__": __name__,
            "__qualname__": host_name,
        },
    )
    globals()[extender_name] = extender
    globals()[host_name] = host


# One pass-through host per hook; CALCULATE is covered by TestPassThroughExtenderContract.
for _hook in ExtenderHook:
    if _hook is not ExtenderHook.FEATURE_GROUP_CALCULATE_FEATURE:
        _make_single_hook_host(_hook)


class TestProbeExtenderContract(ExtenderContractTestMixin):
    """Self-test: _ProbeExtender must satisfy every contract test the mixin defines."""

    @classmethod
    def extender_class(cls) -> type[Extender]:
        return _ProbeExtender

    @classmethod
    def raise_on_error_default(cls) -> bool:
        return False

    @classmethod
    def has_backend_sink(cls) -> bool:
        return False

    def make_extender(self, *, raise_on_error: bool | None = None) -> _ProbeExtender:
        if raise_on_error is None:
            return _ProbeExtender(sink=[])
        return _ProbeExtender(raise_on_error=raise_on_error, sink=[])

    def own_failure(self) -> AbstractContextManager[Any]:
        return patch.object(_ProbeExtender, "explode", True, create=True)


class TestBreakingProbeExtenderContract(ExtenderContractTestMixin):
    """Proves the mixin only ever builds instances via make_extender(), never extender_class()()."""

    @classmethod
    def extender_class(cls) -> type[Extender]:
        return _BreakingProbeExtender

    @classmethod
    def has_backend_sink(cls) -> bool:
        return False

    def make_extender(self, *, raise_on_error: bool | None = None) -> _BreakingProbeExtender:
        if raise_on_error is None:
            return _BreakingProbeExtender(sink=[])
        return _BreakingProbeExtender(sink=[], raise_on_error=raise_on_error)

    def own_failure(self) -> AbstractContextManager[Any]:
        return patch.object(_BreakingProbeExtender, "explode", True, create=True)


class TestGatedProbeExtenderContract(ExtenderContractTestMixin):
    """Self-test: a breaking-only, identity-gated probe pinning context_identity() and supports_warning_only()."""

    @classmethod
    def extender_class(cls) -> type[Extender]:
        return _GatedProbeExtender

    @classmethod
    def supports_warning_only(cls) -> bool:
        return False

    @classmethod
    def context_identity(cls) -> dict[str, str]:
        return {"tenant_id": "tenant-1"}

    @classmethod
    def has_backend_sink(cls) -> bool:
        return False

    def make_extender(self, *, raise_on_error: bool | None = None) -> _GatedProbeExtender:
        if raise_on_error is None:
            return _GatedProbeExtender(sink=[])
        return _GatedProbeExtender(sink=[], raise_on_error=raise_on_error)

    def own_failure(self) -> AbstractContextManager[Any]:
        return patch.object(_GatedProbeExtender, "explode", True, create=True)


class TestValidateOnlyProbeContract(ExtenderContractTestMixin):
    """Self-test: a probe wrapping only VALIDATE_OUTPUT_FEATURE, pinning context_hook()."""

    @classmethod
    def extender_class(cls) -> type[Extender]:
        return _ValidateOnlyProbeExtender

    @classmethod
    def raise_on_error_default(cls) -> bool:
        return False

    @classmethod
    def has_backend_sink(cls) -> bool:
        return False

    def make_extender(self, *, raise_on_error: bool | None = None) -> _ValidateOnlyProbeExtender:
        if raise_on_error is None:
            return _ValidateOnlyProbeExtender(sink=[])
        return _ValidateOnlyProbeExtender(sink=[], raise_on_error=raise_on_error)

    def own_failure(self) -> AbstractContextManager[Any]:
        return patch.object(_ValidateOnlyProbeExtender, "explode", True, create=True)

    def test_contract_context_uses_wrapped_hook(self) -> None:
        extender = self.make_extender()
        with self.contract_context().activate():
            extender(lambda: None)
        assert extender.sink[-1] == ExtenderHook.VALIDATE_OUTPUT_FEATURE


class _SinkHost(ExtenderContractTestMixin):
    plugin = _BareExtender

    @classmethod
    def has_backend_sink(cls) -> bool:
        return True


class TestHasBackendSinkDefault:
    def test_default_is_false(self) -> None:
        assert ExtenderContractTestMixin.has_backend_sink() is False

    def test_undeclared_host_errors_naming_host_and_the_missing_hook(self) -> None:
        class _UndeclaredHost(ExtenderContractTestMixin):
            pass

        with pytest.raises(NotImplementedError, match="_UndeclaredHost") as excinfo:
            _UndeclaredHost.extender_class()
        assert "plugin" in str(excinfo.value)

        with pytest.raises(NotImplementedError, match="extender_class"):
            _UndeclaredHost().test_contract_run_all_leaves_result_unchanged()

    def test_undeclared_sink_hook_errors_naming_host_and_hook(self) -> None:
        with pytest.raises(NotImplementedError, match="_SinkHost") as excinfo:
            _SinkHost().test_contract_unconfigured_extender_emits_nothing_in_run_all()
        assert "sink_resolution_spy" in str(excinfo.value)

    def test_sink_host_without_own_failure_is_refused(self) -> None:
        with pytest.raises(NotImplementedError, match="own_failure"):
            _SinkHost().own_failure()


class TestDataChangingExtenderFailsContract:
    """Self-test: a probe swapping the loaded table must fail the never-changes-data contract test."""

    def test_data_changing_load_probe_fails_the_mixin_test(self, tmp_path: Path) -> None:
        class _DataChangingLoadProbeExtender(Extender):
            """Wraps INPUT_DATA_LOAD; skips the wrapped load and returns a different table (a returned value
            would lose to the wrapped result)."""

            def __init__(self) -> None:
                self.raise_on_error = True

            def wraps(self) -> set[ExtenderHook]:
                return {ExtenderHook.INPUT_DATA_LOAD}

            def __call__(self, func: Any, *args: Any, **kwargs: Any) -> Any:
                return pa.table({"alpha": [9, 9], "beta": [2, 4]})

        class _Host(ExtenderContractTestMixin):
            def make_extender(self, *, raise_on_error: bool | None = None) -> _DataChangingLoadProbeExtender:
                return _DataChangingLoadProbeExtender()

        with pytest.raises(AssertionError, match=r"\[9, 9\]"):
            _Host().test_contract_run_all_input_data_load_leaves_result_unchanged(tmp_path)


class TestMakeExtenderWithSinkProbeMustBeDeclared:
    def test_default_raises_not_implemented_error(self) -> None:
        with pytest.raises(NotImplementedError):
            ExtenderContractTestMixin().make_extender_with_sink_probe()

    def test_undeclared_host_errors_instead_of_skipping_sink_gated_test(self, caplog: pytest.LogCaptureFixture) -> None:
        class _UndeclaredHost(ExtenderContractTestMixin):
            @classmethod
            def extender_class(cls) -> type[Extender]:
                return _ProbeExtender

            def make_extender(self, *, raise_on_error: bool | None = None) -> _ProbeExtender:
                return _ProbeExtender(sink=[])

            @classmethod
            def has_backend_sink(cls) -> bool:
                return True

        with pytest.raises(NotImplementedError):
            _UndeclaredHost().test_contract_run_all_emits_into_the_exact_injected_sink(ParallelizationMode.SYNC, caplog)


class TestMakeRealWorkerExtenderAndMarkerMustBeDeclared:
    def test_default_raises_not_implemented_error(self, tmp_path: Path) -> None:
        with pytest.raises(NotImplementedError):
            ExtenderContractTestMixin().make_real_worker_extender_and_marker(tmp_path)

    def test_undeclared_host_errors_instead_of_skipping_sink_gated_test(
        self, tmp_path: Path, request: pytest.FixtureRequest, caplog: pytest.LogCaptureFixture
    ) -> None:
        class _UndeclaredHost(ExtenderContractTestMixin):
            @classmethod
            def extender_class(cls) -> type[Extender]:
                return _ProbeExtender

            def make_extender(self, *, raise_on_error: bool | None = None) -> _ProbeExtender:
                return _ProbeExtender(sink=[])

            @classmethod
            def has_backend_sink(cls) -> bool:
                return False

            @classmethod
            def supports_real_worker_sink(cls) -> bool:
                return True

        with pytest.raises(NotImplementedError):
            _UndeclaredHost().test_contract_real_worker_multiprocessing_emits_into_the_exact_injected_sink(
                tmp_path, request, caplog
            )


class TestMakeRealWorkerBufferedExtenderAndMarkerMustBeDeclared:
    def test_default_raises_not_implemented_error(self, tmp_path: Path) -> None:
        with pytest.raises(NotImplementedError):
            ExtenderContractTestMixin().make_real_worker_buffered_extender_and_marker(tmp_path)

    def test_undeclared_host_errors_instead_of_skipping_sink_gated_test(
        self, tmp_path: Path, request: pytest.FixtureRequest, caplog: pytest.LogCaptureFixture
    ) -> None:
        class _UndeclaredHost(ExtenderContractTestMixin):
            @classmethod
            def extender_class(cls) -> type[Extender]:
                return _ProbeExtender

            def make_extender(self, *, raise_on_error: bool | None = None) -> _ProbeExtender:
                return _ProbeExtender(sink=[])

            @classmethod
            def has_backend_sink(cls) -> bool:
                return False

            @classmethod
            def supports_real_worker_buffered_sink(cls) -> bool:
                return True

        with pytest.raises(NotImplementedError):
            _UndeclaredHost().test_contract_real_worker_multiprocessing_flushes_buffered_sink_on_close(
                tmp_path, request, caplog
            )


class TestCountingExtender:
    """CountingExtender: breaking pass-through probe that counts its own invocations."""

    def test_fresh_instance_defaults(self) -> None:
        extender = CountingExtender()
        assert extender.calls == 0
        assert extender.raise_on_error is True
        assert extender.marker_path is None

    def test_wraps_calculate_feature_hook(self) -> None:
        assert CountingExtender().wraps() == {ExtenderHook.FEATURE_GROUP_CALCULATE_FEATURE}

    def test_call_passes_through_and_counts(self) -> None:
        extender = CountingExtender()
        assert extender(lambda a, b: a + b, 3, 4) == 7
        assert extender.calls == 1

    def test_marker_path_appends_one_line_per_call(self, tmp_path: Path) -> None:
        marker_path = tmp_path / "calls"
        extender = CountingExtender(marker_path=marker_path)

        extender(lambda: None)
        extender(lambda: None)

        assert extender.calls == 2
        assert len(marker_path.read_text(encoding="utf-8").splitlines()) == 2

    @pytest.mark.parametrize(
        "with_marker_path",
        [False, True],
        ids=["no_marker_path", "with_marker_path"],
    )
    def test_survives_pickle_roundtrip(self, tmp_path: Path, with_marker_path: bool) -> None:
        marker_path = tmp_path / "calls" if with_marker_path else None

        copy = pickle.loads(pickle.dumps(CountingExtender(marker_path=marker_path)))  # nosec

        assert copy.calls == 0
        assert copy.marker_path == marker_path
        assert copy.wraps() == {ExtenderHook.FEATURE_GROUP_CALCULATE_FEATURE}

    def test_multiprocessing_worker_calls_are_visible_via_marker_file(self, tmp_path: Path, flight_server: Any) -> None:
        marker_path = tmp_path / "calls"
        extender = CountingExtender(marker_path=marker_path)

        result = run_value_int(
            extender,
            parallelization_modes={ParallelizationMode.MULTIPROCESSING},
            flight_server=flight_server,
        )

        assert result == expected_value_int()
        assert marker_path.exists(), "no marker written; the spawned worker never ran the probe"
        # Worker's own copy increments its calls; only the marker file is visible to the parent.
        assert len(marker_path.read_text(encoding="utf-8").splitlines()) >= 1
        assert extender.calls == 0


class TestExtenderContractTestMixinShape:
    """The mixin's own raise_on_error default, and the pickle-vs-subclass test swap."""

    def test_raise_on_error_default_is_true(self) -> None:
        assert ExtenderContractTestMixin.raise_on_error_default() is True

    def test_pickle_contract_test_replaces_subclass_check(self) -> None:
        assert not hasattr(ExtenderContractTestMixin, "test_contract_is_extender_subclass")
        assert hasattr(ExtenderContractTestMixin, "test_contract_extender_pickles")

    def test_expected_hooks_defaults_to_none(self) -> None:
        assert ExtenderContractTestMixin.expected_hooks() is None

    def test_context_identity_defaults_to_empty(self) -> None:
        assert ExtenderContractTestMixin.context_identity() == {}

    def test_contract_context_carries_host_identity_and_hook(self) -> None:
        gated = TestGatedProbeExtenderContract().contract_context()
        assert (gated.tenant_id, gated.project_id, gated.principal) == ("tenant-1", None, None)

        bare = TestValidateOnlyProbeContract().contract_context()
        assert (bare.tenant_id, bare.project_id, bare.principal) == (None, None, None)
        assert bare.hook == ExtenderHook.VALIDATE_OUTPUT_FEATURE

    def test_pickled_copy_environment_is_a_context_manager(self) -> None:
        with ExtenderContractTestMixin().pickled_copy_environment():
            pass

    def test_ambient_sink_captured_defaults_to_none_opt_out(self) -> None:
        assert ExtenderContractTestMixin().ambient_sink_captured([]) is None

    def test_make_extender_with_identity_probe_defaults_to_none_opt_out(self) -> None:
        assert ExtenderContractTestMixin().make_extender_with_identity_probe() is None

    def test_undeclared_identity_probe_skips_the_credentialed_uri_test(self) -> None:
        class _UndeclaredHost(ExtenderContractTestMixin):
            pass

        with pytest.raises(pytest.skip.Exception):
            _UndeclaredHost().test_contract_run_all_credentialed_uri_is_recorded_without_the_credentials()

    @pytest.mark.parametrize(
        "name",
        [
            "test_contract_run_all_credentialed_uri_is_recorded_without_the_credentials",
            "test_contract_run_all_extender_hooks_cannot_read_credentials",
            "test_contract_wraps_expected_hooks",
            "test_contract_raise_on_error_is_configurable",
            "test_contract_call_without_hook_context_passes_through",
            "test_contract_pickled_copy_still_wraps",
            "test_contract_own_failure_does_not_stop_chained_extender",
            "test_contract_run_all_own_failure_falls_back_when_raise_on_error_false",
            "test_contract_run_all_own_failure_propagates_when_raise_on_error_true",
            "test_contract_run_all_emits_into_the_exact_injected_sink",
            "test_contract_real_worker_multiprocessing_emits_into_the_exact_injected_sink",
            "test_contract_real_worker_multiprocessing_unpicklable_sink_degrades_gracefully",
            "test_contract_pickled_copy_with_sdk_defaults_resolves_ambient_sink",
            "test_contract_run_all_input_data_load_leaves_result_unchanged",
            "test_contract_real_worker_multiprocessing_flushes_buffered_sink_on_close",
        ],
    )
    def test_new_contract_tests_exist(self, name: str) -> None:
        assert hasattr(ExtenderContractTestMixin, name)

    def test_supports_real_worker_buffered_sink_defaults_to_false(self) -> None:
        assert ExtenderContractTestMixin.supports_real_worker_buffered_sink() is False


class TestProbeExtenderDeclaredHooks(ExtenderContractTestMixin):
    """Mirrors TestProbeExtenderContract but declares expected_hooks so that test also runs."""

    @classmethod
    def extender_class(cls) -> type[Extender]:
        return _ProbeExtender

    @classmethod
    def raise_on_error_default(cls) -> bool:
        return False

    @classmethod
    def expected_hooks(cls) -> set[ExtenderHook] | None:
        return {ExtenderHook.FEATURE_GROUP_CALCULATE_FEATURE}

    @classmethod
    def has_backend_sink(cls) -> bool:
        return False

    def make_extender(self, *, raise_on_error: bool | None = None) -> _ProbeExtender:
        if raise_on_error is None:
            return _ProbeExtender(sink=[])
        return _ProbeExtender(raise_on_error=raise_on_error, sink=[])

    def own_failure(self) -> AbstractContextManager[Any]:
        return patch.object(_ProbeExtender, "explode", True, create=True)


class TestCallWithJoinTimeout:
    """call_with_join_timeout(func, join_timeout=...) never blocks past join_timeout, however long func
    itself actually takes."""

    def test_a_fast_func_returns_finished_with_its_result(self) -> None:
        still_running, outcome = call_with_join_timeout(lambda: 42, join_timeout=1.0)

        assert still_running is False
        assert outcome == {"result": 42}

    def test_a_raising_func_captures_the_exception_instead_of_propagating_it(self) -> None:
        def raise_boom() -> None:
            raise RuntimeError("boom")

        still_running, outcome = call_with_join_timeout(raise_boom, join_timeout=1.0)

        assert still_running is False
        assert isinstance(outcome.get("error"), RuntimeError)
        assert str(outcome["error"]) == "boom"

    def test_a_slow_func_is_reported_as_still_running_without_blocking(self) -> None:
        release = threading.Event()

        def blocked() -> str:
            release.wait()
            return "late"

        try:
            start = time.monotonic()
            still_running, outcome = call_with_join_timeout(blocked, join_timeout=0.1)
            elapsed = time.monotonic() - start
        finally:
            release.set()

        assert still_running is True
        assert outcome == {}
        assert elapsed < 1.0, elapsed


class TestBlockingFlushProvider:
    """blocking_flush_provider() yields a Mock whose force_flush(timeout_millis=...) ignores the
    timeout and blocks until the context exits, releasing its Event on exit either way."""

    def test_force_flush_blocks_until_the_context_exits(self) -> None:
        with blocking_flush_provider() as provider:
            still_running, outcome = call_with_join_timeout(
                lambda: provider.force_flush(timeout_millis=1), join_timeout=0.1
            )
            assert still_running is True
            assert outcome == {}

        # The context's __exit__ released the Event, so a fresh call now returns immediately.
        still_running, outcome = call_with_join_timeout(
            lambda: provider.force_flush(timeout_millis=1), join_timeout=1.0
        )
        assert still_running is False
        assert outcome == {"result": True}

    def test_the_event_is_released_even_when_the_body_raises(self) -> None:
        with pytest.raises(RuntimeError, match="body boom"):
            with blocking_flush_provider() as provider:
                raise RuntimeError("body boom")

        still_running, outcome = call_with_join_timeout(
            lambda: provider.force_flush(timeout_millis=1), join_timeout=1.0
        )
        assert still_running is False
        assert outcome == {"result": True}

    def test_yields_a_mock_whose_force_flush_is_a_mock(self) -> None:
        with blocking_flush_provider() as provider:
            assert isinstance(provider, Mock)
            assert isinstance(provider.force_flush, Mock)


class TestActiveCloseContext:
    """active_close_context(budget) installs a CloseContext for the block and clears it afterwards."""

    def test_block_sees_the_yielded_context_with_a_positive_remaining_budget(self) -> None:
        with active_close_context(60) as ctx:
            assert CloseContext.current() is ctx
            assert ctx.remaining() > 0

    def test_no_context_is_current_after_the_block(self) -> None:
        with active_close_context(60):
            pass

        assert CloseContext.current() is None

    def test_negative_budget_has_zero_remaining(self) -> None:
        with active_close_context(-1) as ctx:
            assert ctx.remaining() == 0.0


_FLUSH_PROBE_LOG = logging.getLogger("mloda.testing.tests.flush_probe")


def _ambient_probe_provider() -> Any:
    """Stand-in for an SDK's global provider lookup; ProviderCloseTestMixin patches it by name."""
    raise AssertionError("the ambient provider lookup must be patched")


class _FlushingProbeExtender(Extender):
    """Flushes its probe_provider on close() with the shared teardown primitives; never raises."""

    def __init__(
        self, probe_provider: Any = None, use_sdk_defaults: bool = False, raise_on_error: bool = False
    ) -> None:
        self.raise_on_error = raise_on_error
        self.probe_provider = probe_provider
        self.use_sdk_defaults = use_sdk_defaults
        self.close_timeout = 1.0

    def wraps(self) -> set[ExtenderHook]:
        return {ExtenderHook.FEATURE_GROUP_CALCULATE_FEATURE}

    def __call__(self, func: Any, *args: Any, **kwargs: Any) -> Any:
        return func(*args, **kwargs)

    def close(self) -> None:
        def configured() -> Any:
            if self.probe_provider is None and self.use_sdk_defaults:
                return _ambient_probe_provider()
            return self.probe_provider

        flush_on_close(
            type(self).__name__,
            configured,
            self.close_timeout,
            log=_FLUSH_PROBE_LOG,
            noun="probe_provider",
            signal="probes",
        )


class _RaisingCloseProbeExtender(_FlushingProbeExtender):
    def close(self) -> None:
        raise RuntimeError("close boom")


class TestFlushingProbeProviderClose(ProviderCloseTestMixin):
    """Self-test: _FlushingProbeExtender must satisfy every close test ProviderCloseTestMixin defines."""

    @classmethod
    def extender_class(cls) -> type[Extender]:
        return _FlushingProbeExtender

    @classmethod
    def sink_noun(cls) -> str | None:
        return "probe_provider"

    def make_unconfigured_extender(self) -> Extender:
        return self.extender_class()()

    def make_sdk_defaults_extender(self) -> Extender:
        return self.extender_class()(use_sdk_defaults=True)  # type: ignore[call-arg]

    @classmethod
    def ambient_provider_getter(cls) -> str:
        return f"{__name__}._ambient_probe_provider"

    @classmethod
    def flushed_signal(cls) -> str:
        return "probes"


class _RaisingCloseProbeHost(TestFlushingProbeProviderClose):
    @classmethod
    def extender_class(cls) -> type[Extender]:
        return _RaisingCloseProbeExtender


class _MiswordedWarningProbeHost(TestFlushingProbeProviderClose):
    @classmethod
    def flushed_signal(cls) -> str:
        return "spans"


class TestProviderCloseTestMixinFailsABrokenExtender:
    """An extender whose close() raises or whose warning wording differs must fail the mixin, so it is not vacuous."""

    def test_a_misworded_warning_fails_the_blocking_flush_test(self, caplog: pytest.LogCaptureFixture) -> None:
        with pytest.raises(AssertionError, match=r"probes.*spans"):
            _MiswordedWarningProbeHost().test_close_bounds_a_blocking_force_flush_and_logs_a_warning(caplog)

    def test_a_raising_close_fails_the_flush_test(self) -> None:
        with pytest.raises(RuntimeError, match="close boom"):
            _RaisingCloseProbeHost().test_close_flushes_the_injected_provider_with_timeout_millis()

    def test_a_raising_close_fails_the_swallow_test(self, caplog: pytest.LogCaptureFixture) -> None:
        with pytest.raises(RuntimeError, match="close boom"):
            _RaisingCloseProbeHost().test_close_swallows_a_raising_force_flush_and_logs_a_warning(caplog)


class _FlushingProbe:
    """Not an Extender: flushes the ambient probe provider on flush(), the shape the log sink has."""

    log = _FLUSH_PROBE_LOG

    def __init__(self) -> None:
        self.close_timeout = 1.0

    def flush(self) -> None:
        flush_on_close(
            type(self).__name__,
            _ambient_probe_provider,
            self.close_timeout,
            log=self.log,
            noun="the probe provider",
            signal="probes",
        )


class TestFlushingProbeProviderFlush(ProviderFlushTestMixin):
    """Self-test: a non-Extender flusher with an ambient provider satisfies every case ProviderFlushTestMixin defines."""

    def make_flusher(self, provider: Any) -> Any:
        return _FlushingProbe()

    def provider_in_effect(self, provider: Any) -> AbstractContextManager[Any]:
        return patch(f"{__name__}._ambient_probe_provider", return_value=provider)

    def flush(self, flusher: Any) -> None:
        flusher.flush()

    @classmethod
    def flush_noun(cls) -> str:
        return "the probe provider"

    @classmethod
    def flushed_signal(cls) -> str:
        return "probes"

    @classmethod
    def flush_logger_name(cls) -> str | None:
        return _FLUSH_PROBE_LOG.name


class _OtherLoggerFlushingProbe(_FlushingProbe):
    log = logging.getLogger("mloda.testing.tests.other_flush_probe")


class _OtherLoggerProbeHost(TestFlushingProbeProviderFlush):
    def make_flusher(self, provider: Any) -> Any:
        return _OtherLoggerFlushingProbe()


class TestProviderFlushTestMixinLoggerFilterIsNotVacuous:
    """A flusher warning on a logger other than flush_logger_name() must fail the mixin."""

    def test_warnings_on_another_logger_fail_the_returns_false_test(self, caplog: pytest.LogCaptureFixture) -> None:
        with pytest.raises(AssertionError):
            _OtherLoggerProbeHost().test_close_logs_a_warning_when_force_flush_returns_false(caplog)


def _kit_classes() -> list[Any]:
    from mloda.testing.binary_model.conformance import (
        BinaryModelConformanceBase,
        HashOperationConformanceMixin,
        HmacSha256OperationConformanceMixin,
    )

    kits: list[tuple[Any, str]] = [
        (ExtenderContractTestMixin, "has_backend_sinks"),
        (ProviderFlushTestMixin, "make_flushr"),
        (ProviderCloseTestMixin, "make_flushr"),
        (BinaryModelConformanceBase, "valid_license_txt"),
        (HashOperationConformanceMixin, "valid_license_txt"),
        (HmacSha256OperationConformanceMixin, "valid_license_txt"),
    ]
    try:
        from mloda.testing.extenders.otel import OtelExtenderTestMixin

        kits.append((OtelExtenderTestMixin, "make_otel_extendr"))
    except ImportError:
        pass
    try:
        from mloda.testing.extenders.openlineage import OpenLineageExtenderTestMixin

        kits.append((OpenLineageExtenderTestMixin, "make_openlineage_extendr"))
    except ImportError:
        pass
    return [pytest.param(kit, name, id=kit.__name__) for kit, name in kits]


class TestKitsAreSuites:
    @pytest.mark.parametrize(("kit", "near_miss"), _kit_classes())
    def test_misspelled_hook_on_a_host_raises_hook_error(self, kit: type, near_miss: str) -> None:
        from mloda._testing.suite import HookError

        with pytest.raises(HookError):
            type("TestMisspelledHost", (kit,), {near_miss: lambda self: None})

    @pytest.mark.parametrize("kit", ["extender_contract", "binary_model"])
    def test_redefining_a_contract_test_without_a_cause_raises_switched_off_error(self, kit: str) -> None:
        from mloda._testing.suite import SwitchedOffError

        from mloda.testing.binary_model.conformance import BinaryModelConformanceBase

        base: type
        attrs: dict[str, Any]
        if kit == "extender_contract":
            base, attrs = ExtenderContractTestMixin, {"plugin": _BareExtender}
            name = "test_contract_extender_pickles"
        else:
            base, attrs = BinaryModelConformanceBase, {}
            names = [n for n in dir(BinaryModelConformanceBase) if n.startswith("test_")]
            assert names
            name = names[0]
        with pytest.raises(SwitchedOffError):
            type("TestRedefinedHost", (base,), {**attrs, name: lambda self: None})
