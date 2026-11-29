"""Contract every Extender implementation keeps, exercised through its own test suite."""

from __future__ import annotations

import logging
import pickle  # nosec
from collections.abc import Callable, Iterator
from contextlib import AbstractContextManager, ExitStack, nullcontext
from pathlib import Path
from typing import Any
from unittest.mock import patch

import pytest
from mloda._testing.suite import ConformanceSuite
from mloda.provider import read_credential
from mloda.steward import (
    CompositeExtender,
    CredentialReadRefused,
    Extender,
    ExtenderHook,
    HookContext,
    verified_context,
)
from mloda.user import ParallelizationMode

from mloda.testing.extenders.hook_context import make_hook_context
from mloda.testing.extenders.runners import (
    CountingExtender,
    expected_plus_one,
    expected_value_int,
    failing_feature_group,
    run_credentialed_source_feature,
    run_credentialed_uri_feature,
    run_csv_feature,
    run_failing_feature,
    run_joined_features,
    run_two_features,
    run_value_int,
)

_VALUE_INT_HOOKS = {
    ExtenderHook.FEATURE_GROUP_CALCULATE_FEATURE,
    ExtenderHook.FEATURE_GROUP_MATCHED,
    ExtenderHook.VALIDATE_OUTPUT_FEATURE,
}
_LOAD_HOOKS = {ExtenderHook.INPUT_DATA_LOAD, ExtenderHook.INPUT_DATA_MATCH}
_LIFECYCLE_HOOKS = ["on_run_start", "on_run_complete", "on_plan_start", "on_plan_complete"]


def _unset(host: Any, hook: str) -> NotImplementedError:
    return NotImplementedError(f"{host.__name__} must provide {hook}")


class ExtenderContractTestMixin(ConformanceSuite, suite_base=True):
    """Contract every Extender keeps. A host sets `plugin` (or overrides extender_class)."""

    @classmethod
    def extender_class(cls) -> type[Extender]:
        plugin: type[Extender] | None = getattr(cls, "plugin", None)
        if plugin is None:
            raise _unset(cls, "plugin or extender_class")
        return plugin

    def make_extender(self, *, raise_on_error: bool | None = None) -> Extender:
        """Return an instance wired to an in-memory backend (no network); None means the extender's own default."""
        extender = self.extender_class()()
        if raise_on_error is not None:
            extender.raise_on_error = raise_on_error
        return extender

    def own_failure(self) -> AbstractContextManager[Any]:
        """A context manager making the extender's OWN instrumentation raise RuntimeError, direct and via run_all."""
        if self.has_backend_sink():
            raise _unset(type(self), "own_failure")
        return patch.object(self.extender_class(), "__call__", side_effect=RuntimeError("own failure"))

    def _run_all(self, *extenders: Extender, **kwargs: Any) -> tuple[list[Any], list[Any]]:
        """Run the runner whose hooks match wraps(); return (values, expected)."""
        wraps = extenders[0].wraps()
        if wraps & _VALUE_INT_HOOKS:
            return run_value_int(*extenders, **kwargs), expected_value_int()
        if ExtenderHook.VALIDATE_INPUT_FEATURE in wraps:
            return run_two_features(*extenders, **kwargs), expected_plus_one()
        if ExtenderHook.JOIN in wraps:
            return sorted(run_joined_features(*extenders, **kwargs)), [110, 220]
        if wraps & _LOAD_HOOKS:
            return run_credentialed_uri_feature(*extenders, **kwargs), [1, 3]
        raise AssertionError(f"no run_all runner fires any of {sorted(h.name for h in wraps)}")

    @classmethod
    def raise_on_error_default(cls) -> bool:
        """Core's Extender default; observability extenders override this to False."""
        return True

    @classmethod
    def supports_warning_only(cls) -> bool:
        """Hosts of extenders that have no raise_on_error=False mode return False."""
        return True

    @classmethod
    def expected_hooks(cls) -> set[ExtenderHook] | None:
        """None skips the exact-set check; override to pin the exact hooks wraps() returns."""
        return None

    @classmethod
    def context_identity(cls) -> dict[str, str]:
        """Identity (tenant_id, project_id, principal) carried by every contract context; empty by default."""
        return {}

    def pickled_copy_environment(self) -> AbstractContextManager[Any]:
        """Context active around a call made through a pickled copy; default is a no-op."""
        return nullcontext()

    @classmethod
    def has_backend_sink(cls) -> bool:
        return False

    @classmethod
    def sink_noun(cls) -> str | None:
        """The word this host's drop-warning uses for its sink ('tracer_provider', 'client'). None
        skips the noun-specific assertions below; only a host with supports_unpicklable_sink_degrade()
        or supports_pickled_sink_capture() True need override this."""
        return None

    @classmethod
    def unpicklable_sink_failure_type(cls) -> str | None:
        """The pickle-failure exception type name this host's drop-warning names. Both current hosts
        produce TypeError (pickling a threading.Lock always raises TypeError). None skips the
        assertion, e.g. for a host whose drop-warning doesn't name a type."""
        return "TypeError"

    def make_unconfigured_extender(self) -> Extender:
        return self.extender_class()()

    def make_sdk_defaults_extender(self) -> Extender:
        return self.extender_class()(use_sdk_defaults=True)  # type: ignore[call-arg]

    def make_injected_and_sdk_defaults_extender(self) -> Extender:
        raise _unset(type(self), "make_injected_and_sdk_defaults_extender")

    @classmethod
    def injected_and_sdk_defaults_sink_survives_pickling(cls) -> bool:
        """Whether make_injected_and_sdk_defaults_extender()'s sink is expected to survive a pickle
        round trip and stay in direct use, rather than being dropped and re-resolved from ambient
        sdk_defaults configuration. Default False (a drop is expected); a host whose injected sink
        there is picklable overrides this to True."""
        return False

    def make_unpicklable_sink_extender(self) -> Extender:
        """Return an instance wired to a sink that cannot survive plain pickling."""
        raise _unset(type(self), "make_unpicklable_sink_extender")

    @classmethod
    def supports_unpicklable_sink_degrade(cls) -> bool:
        """False unless the host trial-pickles its sink and drops+warns instead of hard-failing pickling."""
        return False

    def ambient_sink_environment(self) -> AbstractContextManager[Any]:
        return nullcontext()

    def sink_resolution_spy(self) -> AbstractContextManager[list[Any]]:
        raise _unset(type(self), "sink_resolution_spy")

    def ambient_sink_captured(self, spy: list[Any]) -> list[Any] | None:
        """What the ambient sink(s) that sink_resolution_spy() handed out captured, read after the
        extender call. The base default returns None, the documented opt-out for a host that cannot
        expose a probe (the emission assertion is then skipped)."""
        return None

    def make_extender_with_sink_probe(self) -> tuple[Extender, Callable[[], Any]]:
        """Return an extender wired to a fresh, per-instance in-memory sink, plus a zero-arg
        callable returning whatever that exact sink instance captured. Must be per-instance state
        (built alongside the extender), never shared/class-level state, or the identity test below
        is vacuous."""
        raise _unset(type(self), "make_extender_with_sink_probe")

    def sink_probe_expected_content(self) -> set[str] | None:
        """Content make_extender_with_sink_probe()'s captured sink, or a real worker's marker file,
        must contain. None skips the check (default; override once probe()'s return type is a
        comparable string collection)."""
        return None

    def make_extender_with_identity_probe(self) -> tuple[Extender, Callable[[], tuple[list[str], str]]] | None:
        """Return an extender plus a zero-arg callable returning what it recorded for the credentialed-URI
        source read: its data-access identities, and all emitted output as one text. None (default) opts out."""
        return None

    @classmethod
    def supports_pickled_sink_capture(cls) -> bool:
        """False unless the host's injected sink survives pickling."""
        return False

    def injected_sink_capture(self) -> AbstractContextManager[list[Any]]:
        """Context yielding a list of what a picklable, injected sink actually received after the pickle round trip."""
        raise _unset(type(self), "injected_sink_capture")

    @classmethod
    def supports_real_worker_sink(cls) -> bool:
        """True when the host provides a file-backed sink observable from a real spawned
        MULTIPROCESSING worker. Default False: opt-in per concrete host, not inherited automatically
        by a backend mixin (unlike has_backend_sink), since it requires a real flight_server and a
        spawned subprocess, real overhead a lightweight probe host should not pay."""
        return False

    def make_real_worker_extender_and_marker(self, tmp_path: Path) -> tuple[Extender, Path]:
        """Return an extender wired to a file-backed sink under tmp_path, plus the marker file path a
        real spawned worker's emission writes to. Only called when supports_real_worker_sink() is True."""
        raise _unset(type(self), "make_real_worker_extender_and_marker")

    @classmethod
    def supports_real_worker_buffered_sink(cls) -> bool:
        """True when the host provides a buffered, file-backed sink whose marker is written only on
        flush/close, observable from a real spawned MULTIPROCESSING worker's graceful exit. Default
        False: opt-in per concrete host, since it requires a real flight_server and a spawned subprocess."""
        return False

    def make_real_worker_buffered_extender_and_marker(self, tmp_path: Path) -> tuple[Extender, Path]:
        """Return an extender wired to a buffered sink under tmp_path (the sink writes its marker only
        on flush/close, never on emit), plus the marker file path. Only called when
        supports_real_worker_buffered_sink() is True."""
        raise _unset(type(self), "make_real_worker_buffered_extender_and_marker")

    def context_hook(self) -> ExtenderHook:
        """FEATURE_GROUP_CALCULATE_FEATURE when wrapped, else the wrapped hook with the smallest value."""
        wraps = self.make_extender().wraps()
        if ExtenderHook.FEATURE_GROUP_CALCULATE_FEATURE in wraps:
            return ExtenderHook.FEATURE_GROUP_CALCULATE_FEATURE
        return min(wraps, key=lambda hook: hook.value)

    def contract_context(self) -> HookContext:
        """HookContext for context_hook() carrying context_identity()."""
        identity = self.context_identity()
        return make_hook_context(
            hook=self.context_hook(),
            tenant_id=identity.get("tenant_id"),
            project_id=identity.get("project_id"),
            principal=identity.get("principal"),
        )

    @pytest.fixture(autouse=True)
    def _contract_identity_scope(self) -> Iterator[None]:
        identity = self.context_identity()
        scope: AbstractContextManager[Any] = verified_context(**identity) if identity else nullcontext()
        with scope:
            yield

    def test_contract_extender_pickles(self) -> None:
        extender = self.make_extender()
        copy = pickle.loads(pickle.dumps(extender))  # nosec
        assert isinstance(copy, self.extender_class())
        assert copy.wraps() == extender.wraps()
        assert copy.raise_on_error == extender.raise_on_error
        assert copy.never_fall_back == extender.never_fall_back

    def test_contract_wraps_only_known_hooks(self) -> None:
        extender = self.make_extender()
        wraps = extender.wraps()
        assert wraps
        assert wraps <= set(ExtenderHook)
        assert extender.wraps() == wraps

    def test_contract_raise_on_error_default(self) -> None:
        assert self.make_extender().raise_on_error is self.raise_on_error_default()

    def test_contract_call_returns_wrapped_result_unchanged(self) -> None:
        calls = 0

        def func(a: int, b: int) -> int:
            nonlocal calls
            calls += 1
            return a + b

        with self.contract_context().activate():
            assert self.make_extender()(func, 3, 4) == 7
        assert calls == 1

    def test_contract_wrapped_failure_propagates_and_runs_once(self) -> None:
        calls = 0

        def func(*args: Any) -> Any:
            nonlocal calls
            calls += 1
            raise RuntimeError("inner boom")

        with self.contract_context().activate():
            with pytest.raises(RuntimeError, match="inner boom"):
                self.make_extender()(func, 3, 4)
        assert calls == 1

    def test_contract_own_failure_falls_back_when_raise_on_error_false(self, caplog: pytest.LogCaptureFixture) -> None:
        if not self.supports_warning_only():
            pytest.skip("extender is breaking-only")
        extender = self.make_extender(raise_on_error=False)
        assert extender.raise_on_error is False
        composite = CompositeExtender([extender])
        with self.contract_context().activate():
            with self.own_failure():
                with caplog.at_level(logging.WARNING):
                    result = composite(lambda a, b: a + b, 3, 4)
        assert result == 7
        name = self.extender_class().__name__
        warnings = [r.message for r in caplog.records if r.levelno >= logging.WARNING]
        assert any(name in message for message in warnings), (
            f"{name}: own_failure() did not fault the extender's own code (see docs/guides/11-create-extender.md)"
        )

    def test_contract_own_failure_propagates_when_raise_on_error_true(self) -> None:
        composite = CompositeExtender([self.make_extender(raise_on_error=True)])
        with self.contract_context().activate():
            with self.own_failure():
                with pytest.raises(RuntimeError):
                    composite(lambda a, b: a + b, 3, 4)

    def test_contract_run_all_leaves_result_unchanged(self) -> None:
        values, expected = self._run_all(self.make_extender())
        assert values == expected

    def test_contract_run_all_input_data_load_leaves_result_unchanged(self, tmp_path: Path) -> None:
        values = run_csv_feature(tmp_path, self.make_extender())
        assert values == [1, 3], f"extender changed data loaded at INPUT_DATA_LOAD: {values}"

    def test_contract_run_all_credentialed_uri_is_recorded_without_the_credentials(self) -> None:
        declared = self.make_extender_with_identity_probe()
        if declared is None:
            pytest.skip("no identity probe declared")
        extender, probe = declared
        from mloda.testing.extenders.uri_source import CREDENTIALED_URI_IDENTITY, URI_SECRET

        run_credentialed_uri_feature(extender)
        identities, emitted = probe()
        assert identities == [CREDENTIALED_URI_IDENTITY]
        assert URI_SECRET not in emitted

    def test_contract_run_all_extender_hooks_cannot_read_credentials(self) -> None:
        from mloda.testing.extenders.uri_source import CREDENTIAL_HANDLE, CREDENTIALED_VALUES

        attempts: list[bool] = []

        def attempt() -> None:
            try:
                read_credential(CREDENTIAL_HANDLE)
            except CredentialReadRefused:
                attempts.append(True)
            else:
                attempts.append(False)

        def wrap(original: Callable[..., Any]) -> Callable[..., Any]:
            def wrapper(*args: Any, **kwargs: Any) -> Any:
                attempt()
                try:
                    return original(*args, **kwargs)
                finally:
                    attempt()

            return wrapper

        extender = self.make_extender()
        if not extender.wraps() & (_VALUE_INT_HOOKS | _LOAD_HOOKS):
            pytest.skip("extender wraps no hook the credentialed source run fires")
        cls = type(extender)
        names = ["__call__", *_LIFECYCLE_HOOKS]
        with ExitStack() as stack:
            for name in names:
                if name == "__call__" or getattr(cls, name) is not getattr(Extender, name):
                    stack.enter_context(patch.object(cls, name, wrap(getattr(cls, name))))
            values = run_credentialed_source_feature(extender)
        assert values == CREDENTIALED_VALUES, "the source's own credential read did not succeed"
        assert attempts, "no extender hook ran"
        assert all(attempts), "an extender hook read a credential"

    def test_contract_run_all_wrapped_failure_propagates_and_runs_once(self) -> None:
        fg = failing_feature_group(f"{self.extender_class().__name__.lower()}_boom_feature")
        extender = self.make_extender(raise_on_error=False) if self.supports_warning_only() else self.make_extender()
        with pytest.raises(Exception, match="inner boom"):
            run_failing_feature(fg, extender)
        assert fg.calls == 1

    def test_contract_wraps_expected_hooks(self) -> None:
        expected = self.expected_hooks()
        if expected is None:
            pytest.skip("no expected_hooks declared")
        assert self.make_extender().wraps() == expected

    def test_contract_raise_on_error_is_configurable(self) -> None:
        assert self.make_extender(raise_on_error=True).raise_on_error is True
        if not self.supports_warning_only():
            pytest.skip("extender is breaking-only")
        extender = self.make_extender(raise_on_error=False)
        assert extender.raise_on_error is False

    def test_contract_call_without_hook_context_passes_through(self) -> None:
        assert HookContext.current() is None
        calls = 0

        def func(a: int, b: int) -> int:
            nonlocal calls
            calls += 1
            return a + b

        assert self.make_extender()(func, 3, 4) == 7
        assert calls == 1

    def test_contract_pickled_copy_still_wraps(self) -> None:
        copy = pickle.loads(pickle.dumps(self.make_extender()))  # nosec
        with self.pickled_copy_environment():
            with self.contract_context().activate():
                assert copy(lambda a, b: a + b, 3, 4) == 7

    def test_contract_pickled_copy_with_picklable_sink_still_emits(self, caplog: pytest.LogCaptureFixture) -> None:
        if not self.supports_pickled_sink_capture():
            pytest.skip("host does not support pickled-sink capture")
        with caplog.at_level(logging.WARNING):
            with self.injected_sink_capture() as captured:
                copy = pickle.loads(pickle.dumps(self.make_extender()))  # nosec
                with self.pickled_copy_environment():
                    with self.contract_context().activate():
                        assert copy(lambda a, b: a + b, 3, 4) == 7
                assert captured  # the pickled copy actually emitted into the shared/captured sink

        noun = self.sink_noun()
        if noun is not None:
            name = self.extender_class().__name__
            drop_warnings = [
                r.message
                for r in caplog.records
                if r.levelno >= logging.WARNING and name in r.message and noun in r.message
            ]
            assert drop_warnings == [], drop_warnings

    def test_contract_unpicklable_sink_drops_and_warns_once_per_instance(
        self, caplog: pytest.LogCaptureFixture
    ) -> None:
        if not self.supports_unpicklable_sink_degrade():
            pytest.skip("host does not support unpicklable-sink degrade")
        extender = self.make_unpicklable_sink_extender()

        with caplog.at_level(logging.WARNING):
            pickle.loads(pickle.dumps(extender))  # nosec
            copy = pickle.loads(pickle.dumps(extender))  # nosec

        name = self.extender_class().__name__
        warnings = [r.message for r in caplog.records if r.levelno >= logging.WARNING and name in r.message]
        assert len(warnings) == 1, warnings

        failure_type = self.unpicklable_sink_failure_type()
        if failure_type is not None:
            assert any(failure_type in message for message in warnings), warnings
        noun = self.sink_noun()
        if noun is not None:
            assert any(noun in message for message in warnings), warnings

        with self.pickled_copy_environment():
            with self.contract_context().activate():
                assert copy(lambda a, b: a + b, 3, 4) == 7

    def test_contract_own_failure_does_not_stop_chained_extender(self, caplog: pytest.LogCaptureFixture) -> None:
        if not self.supports_warning_only():
            pytest.skip("extender is breaking-only")
        extender = self.make_extender(raise_on_error=False)
        assert extender.raise_on_error is False
        counting = CountingExtender()
        composite = CompositeExtender([extender, counting])
        with self.contract_context().activate():
            with self.own_failure():
                with caplog.at_level(logging.WARNING):
                    assert composite(lambda a, b: a + b, 3, 4) == 7
        assert counting.calls == 1
        name = self.extender_class().__name__
        warnings = [r.message for r in caplog.records if r.levelno >= logging.WARNING]
        assert any(name in message for message in warnings), (
            f"{name}: own_failure() did not fault the extender's own code (see docs/guides/11-create-extender.md)"
        )

    def test_contract_run_all_own_failure_falls_back_when_raise_on_error_false(
        self, caplog: pytest.LogCaptureFixture
    ) -> None:
        if not self.supports_warning_only():
            pytest.skip("extender is breaking-only")
        extender = self.make_extender(raise_on_error=False)
        assert extender.raise_on_error is False
        counting = CountingExtender()
        with self.own_failure():
            with caplog.at_level(logging.WARNING):
                values, expected = self._run_all(extender, counting)
                assert values == expected
        assert counting.calls >= 1
        name = self.extender_class().__name__
        warnings = [r.message for r in caplog.records if r.levelno >= logging.WARNING]
        assert any(name in message for message in warnings), (
            f"{name}: own_failure() did not fault the extender's own code (see docs/guides/11-create-extender.md)"
        )

    def test_contract_run_all_own_failure_propagates_when_raise_on_error_true(self) -> None:
        extender = self.make_extender(raise_on_error=True)
        with self.own_failure():
            with pytest.raises(Exception) as excinfo:
                self._run_all(extender)
        chain: list[BaseException] = []
        error: BaseException | None = excinfo.value
        while error is not None and error not in chain:
            chain.append(error)
            error = error.__cause__ or error.__context__
        assert any(isinstance(e, RuntimeError) for e in chain), f"no RuntimeError in {chain!r}"

    def test_contract_unconfigured_extender_emits_nothing(self) -> None:
        if not self.has_backend_sink():
            pytest.skip("extender has no external sink")
        extender = self.make_unconfigured_extender()
        calls = 0

        def func(a: int, b: int) -> int:
            nonlocal calls
            calls += 1
            return a + b

        with self.ambient_sink_environment(), self.sink_resolution_spy() as spy:
            with self.contract_context().activate():
                assert extender(func, 3, 4) == 7
            assert spy == []
        assert calls == 1

    def test_contract_unconfigured_extender_emits_nothing_in_run_all(self) -> None:
        if not self.has_backend_sink():
            pytest.skip("extender has no external sink")
        extender = self.make_unconfigured_extender()

        with self.ambient_sink_environment(), self.sink_resolution_spy() as spy:
            values, expected = self._run_all(extender)
            assert values == expected
            assert spy == []

    def test_contract_sdk_defaults_resolves_sink(self) -> None:
        if not self.has_backend_sink():
            pytest.skip("extender has no external sink")
        extender = self.make_sdk_defaults_extender()

        with self.ambient_sink_environment(), self.sink_resolution_spy() as spy:
            with self.contract_context().activate():
                extender(lambda: None)
            assert spy != []
            captured = self.ambient_sink_captured(spy)
            if captured is not None:
                assert captured != [], "ambient sink was resolved but the extender never emitted into it"

    def test_contract_pickled_copy_with_sdk_defaults_resolves_ambient_sink(self) -> None:
        if not self.has_backend_sink():
            pytest.skip("extender has no external sink")
        copy = pickle.loads(pickle.dumps(self.make_injected_and_sdk_defaults_extender()))  # nosec
        with self.ambient_sink_environment(), self.sink_resolution_spy() as spy:
            with self.pickled_copy_environment():
                with self.contract_context().activate():
                    copy(lambda: None)
            if self.injected_and_sdk_defaults_sink_survives_pickling():
                # The injected sink survived pickling and the copy kept using it directly (never
                # touching ambient config), which is itself a legitimate resolves-through-pickling outcome.
                assert spy == []
            else:
                # The injected sink didn't survive pickling; the copy must have re-resolved from
                # ambient sdk_defaults configuration instead of silently staying inert.
                assert spy != [], "sink was dropped on pickling but never re-resolved from ambient sdk defaults"

    def test_contract_injected_sink_ignores_ambient(self) -> None:
        if not self.has_backend_sink():
            pytest.skip("extender has no external sink")
        extender = self.make_extender()

        with self.ambient_sink_environment(), self.sink_resolution_spy() as spy:
            with self.contract_context().activate():
                extender(lambda: None)
            assert spy == []

    def test_contract_injected_sink_wins_even_with_sdk_defaults_true(self) -> None:
        if not self.has_backend_sink():
            pytest.skip("extender has no external sink")
        extender = self.make_injected_and_sdk_defaults_extender()

        with self.ambient_sink_environment(), self.sink_resolution_spy() as spy:
            with self.contract_context().activate():
                with self.own_failure():
                    with pytest.raises(RuntimeError):
                        extender(lambda: None)
            assert spy == []

    @pytest.mark.parametrize("mode", [ParallelizationMode.SYNC, ParallelizationMode.THREADING])
    def test_contract_run_all_emits_into_the_exact_injected_sink(
        self, mode: ParallelizationMode, caplog: pytest.LogCaptureFixture
    ) -> None:
        if not self.has_backend_sink():
            pytest.skip("extender has no external sink")
        extender, probe = self.make_extender_with_sink_probe()
        name = self.extender_class().__name__
        with caplog.at_level(logging.WARNING):
            values, expected_values = self._run_all(extender, parallelization_modes={mode})
        assert values == expected_values
        warnings = [r.message for r in caplog.records if r.levelno >= logging.WARNING and name in r.message]
        assert warnings == [], warnings
        assert probe(), "no observation reached the injected sink; identity was not preserved"
        expected = self.sink_probe_expected_content()
        if expected is not None:
            assert expected <= set(probe()), probe()

    def test_contract_real_worker_multiprocessing_emits_into_the_exact_injected_sink(
        self, tmp_path: Path, request: pytest.FixtureRequest, caplog: pytest.LogCaptureFixture
    ) -> None:
        if not self.supports_real_worker_sink():
            pytest.skip("host does not support a real-worker MULTIPROCESSING sink")
        flight_server = request.getfixturevalue("flight_server")
        extender, marker_path = self.make_real_worker_extender_and_marker(tmp_path)
        name = self.extender_class().__name__
        with caplog.at_level(logging.WARNING):
            values, expected_values = self._run_all(
                extender, parallelization_modes={ParallelizationMode.MULTIPROCESSING}, flight_server=flight_server
            )
        assert values == expected_values
        assert marker_path.exists(), "no marker written; the spawned worker never emitted through the injected sink"
        warnings = [r.message for r in caplog.records if r.levelno >= logging.WARNING and name in r.message]
        assert warnings == [], warnings
        expected = self.sink_probe_expected_content()
        if expected is not None:
            assert expected <= set(marker_path.read_text(encoding="utf-8").splitlines()), marker_path.read_text(
                encoding="utf-8"
            )

    def test_contract_real_worker_multiprocessing_unpicklable_sink_degrades_gracefully(
        self, request: pytest.FixtureRequest, caplog: pytest.LogCaptureFixture
    ) -> None:
        if not self.supports_real_worker_sink():
            pytest.skip("host does not support a real-worker MULTIPROCESSING sink")
        if not self.supports_unpicklable_sink_degrade():
            pytest.skip("host does not support unpicklable-sink degrade")
        flight_server = request.getfixturevalue("flight_server")
        extender = self.make_unpicklable_sink_extender()
        name = self.extender_class().__name__
        with caplog.at_level(logging.WARNING):
            values, expected_values = self._run_all(
                extender, parallelization_modes={ParallelizationMode.MULTIPROCESSING}, flight_server=flight_server
            )
        assert values == expected_values
        warnings = [r.message for r in caplog.records if r.levelno >= logging.WARNING and name in r.message]
        assert warnings, "expected a drop-and-warn message when the injected sink could not survive pickling"

    def test_contract_real_worker_multiprocessing_flushes_buffered_sink_on_close(
        self, tmp_path: Path, request: pytest.FixtureRequest, caplog: pytest.LogCaptureFixture
    ) -> None:
        """The sink writes its marker only on flush/close, so the marker exists only if the worker-side
        close() (core calls it on graceful MULTIPROCESSING worker exit) actually reached it."""
        if not self.supports_real_worker_buffered_sink():
            pytest.skip("host does not support a real-worker buffered MULTIPROCESSING sink")
        flight_server = request.getfixturevalue("flight_server")
        extender, marker_path = self.make_real_worker_buffered_extender_and_marker(tmp_path)
        name = self.extender_class().__name__
        with caplog.at_level(logging.WARNING):
            values, expected_values = self._run_all(
                extender, parallelization_modes={ParallelizationMode.MULTIPROCESSING}, flight_server=flight_server
            )
        assert values == expected_values
        assert marker_path.exists(), (
            "no marker written; the spawned worker's graceful exit never flushed the buffered sink via close()"
        )
        marker_lines = marker_path.read_text(encoding="utf-8").splitlines()
        assert marker_lines, "close() ran but the buffered sink's marker file is empty"
        warnings = [r.message for r in caplog.records if r.levelno >= logging.WARNING and name in r.message]
        assert warnings == [], warnings
        expected = self.sink_probe_expected_content()
        if expected is not None:
            assert expected <= set(marker_lines), marker_lines
