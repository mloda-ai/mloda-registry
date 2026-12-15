"""Tests for ``mixins/pinned_rows.py``: rejection, divergence, ordering, strict comparison and column sets."""

from __future__ import annotations

from collections.abc import Mapping
from datetime import datetime, timedelta, timezone
from decimal import Decimal
from typing import Any, ClassVar
from zoneinfo import ZoneInfo

import pytest
from mloda.provider import Cause, Divergence, DivergenceKind, Implementation
from mloda.user import DataType

from mloda.testing.feature_groups.data_operations.base import DataOpsTestBase
from mloda.testing.feature_groups.data_operations.mixins.pinned_rows import PinnedRowTestMixin
from mloda.testing.feature_groups.data_operations.pinning import PinningRow, PinningTable
from mloda.testing.typed_data import TypedTestData

_ROW = PinningRow(
    case="c",
    feature="f",
    inputs={"a": (DataType.INT64, (1, 2))},
    expected={"f": (DataType.INT64, (10, 20))},
)
_TS = datetime(2024, 1, 1, tzinfo=timezone.utc)
_TS_ROW = PinningRow(
    case="c",
    feature="f",
    inputs={"a": (DataType.INT64, (1,))},
    expected={"f": (DataType.INT64, (10,)), "t": (DataType.TIMESTAMP_MICROS_TZ, (_TS,))},
)
_TS_TABLE = PinningTable(operation="op", rules={}, rows=(_TS_ROW,))
_PATTERN = "not supported"


class _StubBase(DataOpsTestBase):
    """Minimal concrete base: the run result is a column dict."""

    @classmethod
    def implementation_class(cls) -> Any:
        return object

    def create_test_data(self, data: TypedTestData, arrow_types: Mapping[str, Any] | None = None) -> Any:
        return data

    def extract_column(self, result: Any, column_name: str) -> list[Any]:
        return list(result[column_name])

    def get_row_count(self, result: Any) -> int:
        return 0

    def get_expected_type(self) -> Any:
        return dict


class _Raises:
    @staticmethod
    def calculate_feature(data: Any, fs: Any) -> Any:
        raise ValueError("operation is not supported here")


class _RaisesOther:
    @staticmethod
    def calculate_feature(data: Any, fs: Any) -> Any:
        raise ValueError("boom")


class _Computes:
    @staticmethod
    def calculate_feature(data: Any, fs: Any) -> Any:
        return {"f": [10, 20]}


class _ComputesWrong:
    @staticmethod
    def calculate_feature(data: Any, fs: Any) -> Any:
        return {"f": [10, 21]}


def _make_host(
    impl: type,
    pattern: str | None,
    expected_values_raises: bool = False,
    *,
    table: PinningTable | None = None,
    divergences: Mapping[str, Mapping[str, list[Any]]] | None = None,
    rejection_exc: type[Exception] | None = None,
    as_integers: bool = False,
    adapter: Any = None,
    seen_types: list[Any] | None = None,
    lazy_exc: type[Exception] | None = None,
    override_f: list[Any] | None = None,
    implementation: Any = None,
    checks_types: bool = False,
    checks_timestamp_types: bool = False,
) -> Any:
    pinned = table or PinningTable(operation="op", rules={}, rows=(_ROW,))

    class Host(PinnedRowTestMixin, _StubBase):
        @classmethod
        def implementation_class(cls) -> Any:
            return implementation if implementation is not None else impl

        @classmethod
        def pinning_table(cls) -> PinningTable:
            return pinned

        @classmethod
        def pinned_divergences(cls) -> Mapping[str, Mapping[str, list[Any]]]:
            return divergences if divergences is not None else super().pinned_divergences()

        @classmethod
        def booleans_as_integers(cls) -> bool:
            return as_integers

        @classmethod
        def checks_pinned_types(cls) -> bool:
            return checks_types

        @classmethod
        def checks_pinned_timestamp_types(cls) -> bool:
            return checks_timestamp_types

        def create_test_data(self, data: TypedTestData, arrow_types: Mapping[str, Any] | None = None) -> Any:
            if seen_types is not None:
                seen_types.append(arrow_types)
            return super().create_test_data(data, arrow_types)

        def extract_column(self, result: Any, column_name: str) -> list[Any]:
            if lazy_exc is not None:
                raise lazy_exc("operation is not supported lazily")
            return super().extract_column(result, column_name)

        def expected_values(self, row: PinningRow) -> Any:
            if expected_values_raises:
                raise AssertionError("expected_values must not run")
            expected = super().expected_values(row)
            if override_f is not None:
                expected["f"] = override_f
            return expected

        def rejection_match(self, row: PinningRow) -> str | None:
            return pattern

        def rejection_type(self, row: PinningRow) -> type[Exception]:
            return rejection_exc or super().rejection_type(row)

    host = Host()
    if adapter is not None:
        host.adapter = adapter
    return host


def _returns(result: dict[str, list[Any]]) -> type:
    class Returns:
        @staticmethod
        def calculate_feature(data: Any, fs: Any) -> Any:
            return result

    return Returns


def _one_row(
    in_type: DataType,
    in_values: tuple[Any, ...],
    out_type: DataType,
    out_values: tuple[Any, ...],
    row_preserving: bool = True,
) -> PinningTable:
    row = PinningRow(case="c", feature="f", inputs={"a": (in_type, in_values)}, expected={"f": (out_type, out_values)})
    return PinningTable(operation="op", rules={}, rows=(row,), row_preserving=row_preserving)


class _FakeAdapter:
    @staticmethod
    def column_names(result: Any) -> list[str]:
        return list(result)


class _TypedAdapter(_FakeAdapter):
    def __init__(self, has_type_result: bool | None) -> None:
        self._has_type_result = has_type_result

    def has_type(self, result: Any, column: str, data_type: DataType) -> bool | None:
        if not isinstance(result, dict):
            return True  # the fixture keeps its declared types
        return self._has_type_result

    @staticmethod
    def exact_type(result: Any, column: str) -> str:
        return "native_type_x"


class _OtherError(Exception):
    pass


class _RaisesOtherError:
    @staticmethod
    def calculate_feature(data: Any, fs: Any) -> Any:
        raise _OtherError("native failure")


_CASE_ID = f"0-{_ROW.case}-{_ROW.feature}"


class TestRejectionHook:
    def test_declared_rejection_that_raises_matching_value_error_passes(self) -> None:
        _make_host(_Raises, _PATTERN).test_mixin_pinned_row(_CASE_ID)

    def test_declared_rejection_that_computes_a_result_fails(self) -> None:
        with pytest.raises(pytest.fail.Exception):
            _make_host(_Computes, _PATTERN).test_mixin_pinned_row(_CASE_ID)

    def test_declared_rejection_with_non_matching_message_fails(self) -> None:
        with pytest.raises(AssertionError, match="did not match"):
            _make_host(_RaisesOther, _PATTERN).test_mixin_pinned_row(_CASE_ID)

    def test_no_declared_rejection_still_compares_values(self) -> None:
        _make_host(_Computes, None).test_mixin_pinned_row(_CASE_ID)
        with pytest.raises(AssertionError):
            _make_host(_ComputesWrong, None).test_mixin_pinned_row(_CASE_ID)

    def test_rejection_match_takes_precedence_over_expected_values(self) -> None:
        _make_host(_Raises, _PATTERN, expected_values_raises=True).test_mixin_pinned_row(_CASE_ID)


class TestPinnedDivergences:
    def test_pin_replaces_the_hand_computed_column(self) -> None:
        pins = {_CASE_ID: {"f": [10, 21]}}
        _make_host(_ComputesWrong, None, divergences=pins).test_mixin_pinned_row(_CASE_ID)
        with pytest.raises(AssertionError):
            _make_host(_Computes, None, divergences=pins).test_mixin_pinned_row(_CASE_ID)

    def test_pin_wins_over_a_host_override_of_the_column(self) -> None:
        pins = {_CASE_ID: {"f": [10, 21]}}
        host = _make_host(_ComputesWrong, None, divergences=pins, override_f=[10, 20])
        host.test_mixin_pinned_row(_CASE_ID)

    def test_valid_pin_passes_the_guard(self) -> None:
        _make_host(_Computes, None, divergences={_CASE_ID: {"f": [1, 2]}}).test_mixin_pinned_divergences_name_rows()

    def test_unknown_row_id_fails_the_guard(self) -> None:
        host = _make_host(_Computes, None, divergences={"9-nope-f": {"f": [1, 2]}})
        with pytest.raises(AssertionError):
            host.test_mixin_pinned_divergences_name_rows()

    def test_unknown_column_fails_the_guard(self) -> None:
        host = _make_host(_Computes, None, divergences={_CASE_ID: {"g": [1, 2]}})
        with pytest.raises(AssertionError):
            host.test_mixin_pinned_divergences_name_rows()


class TestOrderingAndRejectionType:
    def test_skip_in_expected_values_happens_before_create_test_data(self) -> None:
        class Skipping(PinnedRowTestMixin, _StubBase):
            @classmethod
            def pinning_table(cls) -> PinningTable:
                return PinningTable(operation="op", rules={}, rows=(_ROW,))

            def create_test_data(self, data: TypedTestData, arrow_types: Mapping[str, Any] | None = None) -> Any:
                raise AssertionError("create_test_data must not run")

            def expected_values(self, row: PinningRow) -> Any:
                pytest.skip("unsupported")

        with pytest.raises(pytest.skip.Exception):
            Skipping().test_mixin_pinned_row(_CASE_ID)

    def test_rejection_type_accepts_a_native_error(self) -> None:
        _make_host(_RaisesOtherError, "native", rejection_exc=_OtherError).test_mixin_pinned_row(_CASE_ID)

    def test_lazy_rejection_raised_on_column_read_passes(self) -> None:
        _make_host(_Computes, _PATTERN, rejection_exc=_OtherError, lazy_exc=_OtherError).test_mixin_pinned_row(_CASE_ID)

    def test_default_rejection_type_is_value_error(self) -> None:
        with pytest.raises(_OtherError):
            _make_host(_RaisesOtherError, "native").test_mixin_pinned_row(_CASE_ID)


class TestStrictComparison:
    def test_int64_rejects_bool_and_fraction_accepts_lossless_values(self) -> None:
        table = _one_row(DataType.INT64, (1,), DataType.INT64, (1,))
        for ok in (1, 1.0, Decimal(1)):
            _make_host(_returns({"f": [ok]}), None, table=table).test_mixin_pinned_row(_CASE_ID)
        for bad in (True, 1.5):
            with pytest.raises(AssertionError):
                _make_host(_returns({"f": [bad]}), None, table=table).test_mixin_pinned_row(_CASE_ID)

    def test_timestamp_tz_fails_when_the_offset_differs(self) -> None:
        expected = datetime(2024, 1, 1, 12, tzinfo=timezone.utc)
        same_instant = datetime(2024, 1, 1, 13, tzinfo=timezone(timedelta(hours=1)))
        table = _one_row(DataType.INT64, (1,), DataType.TIMESTAMP_MICROS_TZ, (expected,))
        _make_host(_returns({"f": [expected]}), None, table=table).test_mixin_pinned_row(_CASE_ID)
        with pytest.raises(AssertionError):
            _make_host(_returns({"f": [same_instant]}), None, table=table).test_mixin_pinned_row(_CASE_ID)

    def test_timestamp_in_the_repeated_hour_compares_by_instant_and_offset_across_tzinfo_types(self) -> None:
        ny = ZoneInfo("America/New_York")
        # 01:20 EDT is 05:20Z, 01:20 EST is 06:20Z: one wall clock, two instants
        edt = datetime(2024, 11, 3, 5, 20, tzinfo=timezone.utc).astimezone(ny)
        est = datetime(2024, 11, 3, 6, 20, tzinfo=timezone.utc).astimezone(ny)
        est_fixed = est.astimezone(timezone(timedelta(hours=-5)))
        edt_fixed = edt.astimezone(timezone(timedelta(hours=-4)))
        table = _one_row(DataType.INT64, (1,), DataType.TIMESTAMP_MICROS_TZ, (est,))
        for same in (est, est_fixed):
            _make_host(_returns({"f": [same]}), None, table=table).test_mixin_pinned_row(_CASE_ID)
        for other in (edt, edt_fixed):
            with pytest.raises(AssertionError):
                _make_host(_returns({"f": [other]}), None, table=table).test_mixin_pinned_row(_CASE_ID)

    def test_boolean_accepts_integers_only_when_declared(self) -> None:
        table = _one_row(DataType.INT64, (1,), DataType.BOOLEAN, (True,))
        _make_host(_returns({"f": [1]}), None, table=table, as_integers=True).test_mixin_pinned_row(_CASE_ID)
        with pytest.raises(AssertionError):
            _make_host(_returns({"f": [2]}), None, table=table, as_integers=True).test_mixin_pinned_row(_CASE_ID)
        with pytest.raises(AssertionError):
            _make_host(_returns({"f": [1]}), None, table=table, as_integers=False).test_mixin_pinned_row(_CASE_ID)


@pytest.mark.parametrize(
    ("values", "lossy"), [((1.5,), False), ((0.5, 1.5), False), ((0.1,), True), ((0.5, 0.1), True)]
)
def test_float_inputs_get_float32_arrow_type_only_when_lossy(values: tuple[float, ...], lossy: bool) -> None:
    pa = pytest.importorskip("pyarrow")
    seen: list[Any] = []
    table = _one_row(DataType.FLOAT, values, DataType.INT64, (1,))
    _make_host(_returns({"f": [1]}), None, table=table, seen_types=seen).test_mixin_pinned_row(_CASE_ID)
    if lossy:
        assert seen[0] is not None
        assert seen[0]["a"] == pa.float32()
    else:
        assert seen[0] is None


class TestColumnSet:
    def test_extra_result_column_fails(self) -> None:
        host = _make_host(_returns({"f": [10, 20], "a": [1, 2], "x": [0, 0]}), None, adapter=_FakeAdapter())
        with pytest.raises(AssertionError):
            host.test_mixin_pinned_row(_CASE_ID)

    def test_row_preserving_requires_the_input_columns(self) -> None:
        _make_host(_returns({"f": [10, 20], "a": [1, 2]}), None, adapter=_FakeAdapter()).test_mixin_pinned_row(_CASE_ID)
        with pytest.raises(AssertionError):
            _make_host(_returns({"f": [10, 20]}), None, adapter=_FakeAdapter()).test_mixin_pinned_row(_CASE_ID)

    def test_not_row_preserving_excludes_the_input_columns(self) -> None:
        table = _one_row(DataType.INT64, (1, 2), DataType.INT64, (10, 20), row_preserving=False)
        _make_host(_returns({"f": [10, 20]}), None, table=table, adapter=_FakeAdapter()).test_mixin_pinned_row(_CASE_ID)
        with pytest.raises(AssertionError):
            _make_host(
                _returns({"f": [10, 20], "a": [1, 2]}), None, table=table, adapter=_FakeAdapter()
            ).test_mixin_pinned_row(_CASE_ID)

    def test_without_an_adapter_no_column_check_runs(self) -> None:
        _make_host(_returns({"f": [10, 20], "x": [0, 0]}), None).test_mixin_pinned_row(_CASE_ID)


class TestOutputType:
    def test_both_hooks_default_on(self) -> None:
        assert PinnedRowTestMixin.checks_pinned_types() is True
        assert PinnedRowTestMixin.checks_pinned_timestamp_types() is True

    @pytest.mark.parametrize(
        ("checks_types", "checks_timestamp_types", "with_timestamp", "adapter", "failing_column"),
        [
            pytest.param(True, False, False, _TypedAdapter(False), "f", id="types_on_mismatch_fails"),
            pytest.param(True, False, False, _TypedAdapter(None), None, id="types_on_unknown_passes"),
            pytest.param(True, False, False, _TypedAdapter(True), None, id="types_on_match_passes"),
            pytest.param(False, False, False, _TypedAdapter(False), None, id="types_off_mismatch_passes"),
            pytest.param(False, True, True, _TypedAdapter(False), "t", id="timestamp_hook_on_mismatch_fails"),
            pytest.param(False, True, False, _TypedAdapter(False), None, id="timestamp_hook_on_int64_only_passes"),
            pytest.param(False, False, True, _TypedAdapter(False), None, id="both_hooks_off_timestamp_mismatch_passes"),
        ],
    )
    def test_declared_type_is_checked_only_when_the_hook_is_on(
        self,
        checks_types: bool,
        checks_timestamp_types: bool,
        with_timestamp: bool,
        adapter: _FakeAdapter,
        failing_column: str | None,
    ) -> None:
        table = _TS_TABLE if with_timestamp else None
        result: dict[str, list[Any]] = (
            {"f": [10], "t": [_TS], "a": [1]} if with_timestamp else {"f": [10, 20], "a": [1, 2]}
        )
        host = _make_host(
            _returns(result),
            None,
            table=table,
            adapter=adapter,
            checks_types=checks_types,
            checks_timestamp_types=checks_timestamp_types,
        )
        if failing_column is None:
            host.test_mixin_pinned_row(_CASE_ID)
        else:
            with pytest.raises(
                AssertionError, match=rf"{failing_column}.*(INT64|TIMESTAMP_MICROS_TZ).*native_type_x"
            ) as e:
                host.test_mixin_pinned_row(_CASE_ID)
            other = "t:" if failing_column == "f" else "f:"
            assert other not in str(e.value)


class _FilterImpl(Implementation[Any]):
    """Abstract (no calculate), so it needs no real group or framework; the subtype is the feature name."""

    feature_group: ClassVar[Any] = object
    supported: ClassVar[frozenset[str] | None] = frozenset({"keep", "refuse"})

    @classmethod
    def canonical_subtype(cls, group: Any, feature_name: str, options: Any) -> str | None:
        return feature_name

    @classmethod
    def accepts(cls, feature_name: str, options: Any, *, part: str | None = None) -> bool:
        return feature_name != "refuse"


def _filter_row(case: str, feature: str) -> PinningRow:
    return PinningRow(
        case=case,
        feature=feature,
        inputs={"a": (DataType.INT64, (1,))},
        expected={feature: (DataType.INT64, (1,))},
    )


class TestCollectionFilter:
    def test_unsupported_and_refused_rows_are_dropped_keeping_the_original_index(self) -> None:
        rows = (
            _filter_row("c", "drop"),
            _filter_row("c", "keep"),
            _filter_row("c", "refuse"),
            _filter_row("d", "keep"),
        )
        table = PinningTable(operation="op", rules={}, rows=rows)
        host = _make_host(_Computes, None, table=table, implementation=_FilterImpl)
        assert list(host.pinned_row_cases()) == ["1-c-keep", "3-d-keep"]

    def test_served_pins_drops_a_pin_on_an_unsupported_row_and_keeps_a_served_one(self) -> None:
        rows = (_filter_row("c", "drop"), _filter_row("c", "keep"))
        table = PinningTable(operation="op", rules={}, rows=rows)
        host = _make_host(_Computes, None, table=table, implementation=_FilterImpl)
        pins = {"0-c-drop": {"drop": [2]}, "1-c-keep": {"keep": [2]}}
        assert host.served_pins(pins) == {"1-c-keep": {"keep": [2]}}


class _PerColumnAdapter(_FakeAdapter):
    """Answers per (frame kind, column); the fixture is a TypedTestData, the result a dict."""

    def __init__(self, fixture: Mapping[str, tuple[Any, ...]], result: Mapping[str, tuple[Any, ...]]):
        self._fixture, self._result = fixture, result

    def _lookup(self, frame: Any, column: str) -> tuple[Any, ...]:
        return (self._result if isinstance(frame, dict) else self._fixture)[column]

    def has_type(self, frame: Any, column: str, data_type: DataType) -> bool | None:
        return self._lookup(frame, column)[0]  # type: ignore[no-any-return]

    def exact_type(self, frame: Any, column: str) -> str | None:
        return self._lookup(frame, column)[1]  # type: ignore[no-any-return]

    def column_type(self, frame: Any, column: str) -> str | None:
        entry = self._lookup(frame, column)
        return entry[2] if len(entry) > 2 else entry[1]  # type: ignore[no-any-return]


def _lost_input_table() -> PinningTable:
    row = PinningRow(
        case="c",
        feature="f",
        inputs={"a": (DataType.INT64, (1, None)), "s": (DataType.STRING, ("x", "y"))},
        expected={"a__f": (DataType.INT64, (1, None)), "s__g": (DataType.STRING, ("x", "y"))},
    )
    return PinningTable(operation="op", rules={}, rows=(row,))


_LOST_RESULT: dict[str, list[Any]] = {"a__f": [1, None], "s__g": ["x", "y"], "a": [1, None], "s": ["x", "y"]}


class TestLostFixtureType:
    @staticmethod
    def _host(
        fixture_a: str,
        result_f: tuple[Any, ...],
        result_g: bool | None = True,
        fixture_native: str | None = None,
    ) -> Any:
        adapter = _PerColumnAdapter(
            fixture={
                "a": (False, None if fixture_native else fixture_a, fixture_native or fixture_a),
                "s": (True, "str"),
            },
            result={"a__f": result_f, "s__g": (result_g, "str"), "a": (True, "x"), "s": (True, "str")},
        )
        return _make_host(_returns(_LOST_RESULT), None, table=_lost_input_table(), adapter=adapter, checks_types=True)

    def test_output_with_the_lost_input_fixture_type_passes(self) -> None:
        self._host("float64", (False, "float64")).test_mixin_pinned_row(_CASE_ID)

    def test_output_keeping_the_declared_type_passes(self) -> None:
        self._host("float64", (True, "int64")).test_mixin_pinned_row(_CASE_ID)

    def test_output_with_neither_the_declared_nor_the_fixture_type_fails(self) -> None:
        with pytest.raises(AssertionError, match=r"a__f.*INT64.*float64.*int64"):
            self._host("float64", (False, "int64")).test_mixin_pinned_row(_CASE_ID)

    @pytest.mark.parametrize(("result_native", "fails"), [("float64", False), ("int64", True)])
    def test_unknown_declared_type_compares_the_native_column_type(self, result_native: str, fails: bool) -> None:
        host = self._host("float64", (None, result_native))
        if fails:
            with pytest.raises(AssertionError, match=rf"a__f.*INT64.*float64.*{result_native}"):
                host.test_mixin_pinned_row(_CASE_ID)
        else:
            host.test_mixin_pinned_row(_CASE_ID)

    @pytest.mark.parametrize(("result_native", "fails"), [("object", False), ("other", True)])
    def test_unmapped_fixture_type_compares_the_native_column_type(self, result_native: str, fails: bool) -> None:
        host = self._host("", (False, None, result_native), fixture_native="object")
        if fails:
            with pytest.raises(AssertionError, match=rf"a__f.*INT64.*object.*{result_native}"):
                host.test_mixin_pinned_row(_CASE_ID)
        else:
            host.test_mixin_pinned_row(_CASE_ID)

    @pytest.mark.parametrize(
        ("result_f", "fails"),
        [((True, "uint64"), False), ((False, "float64"), False), ((False, "int64"), True)],
    )
    def test_lost_source_type_lets_a_widened_output_keep_the_declared_or_the_fixture_type(
        self, result_f: tuple[Any, ...], fails: bool
    ) -> None:
        row = PinningRow(
            case="c",
            feature="f",
            inputs={"a": (DataType.UINT8, (1, None))},
            expected={"a__f": (DataType.UINT64, (1, 1))},
        )
        table = PinningTable(operation="op", rules={}, rows=(row,))
        adapter = _PerColumnAdapter(
            fixture={"a": (False, "float64")},
            result={"a__f": result_f, "a": (True, "float64")},
        )
        result: dict[str, list[Any]] = {"a__f": [1, 1], "a": [1, None]}
        host = _make_host(_returns(result), None, table=table, adapter=adapter, checks_types=True)
        if fails:
            with pytest.raises(AssertionError, match=r"a__f.*UINT64.*float64.*int64"):
                host.test_mixin_pinned_row(_CASE_ID)
        else:
            host.test_mixin_pinned_row(_CASE_ID)

    @pytest.mark.parametrize(
        ("source", "declared"),
        [(DataType.INT8, DataType.DOUBLE), (DataType.BOOLEAN, DataType.INT64), (DataType.UINT8, DataType.INT64)],
    )
    def test_declared_type_unrelated_to_the_lost_source_is_not_excused(
        self, source: DataType, declared: DataType
    ) -> None:
        """A count or mean column is not the source type nor its sum widening, so the fixture type is no excuse."""
        row = PinningRow(
            case="c",
            feature="f",
            inputs={"a": (source, (True, None) if source is DataType.BOOLEAN else (1, None))},
            expected={"a__f": (declared, (1, 1))},
        )
        table = PinningTable(operation="op", rules={}, rows=(row,))
        adapter = _PerColumnAdapter(
            fixture={"a": (False, "object")},
            result={"a__f": (False, "object"), "a": (True, "object")},
        )
        result: dict[str, list[Any]] = {"a__f": [1, 1], "a": [1, None]}
        host = _make_host(_returns(result), None, table=table, adapter=adapter, checks_types=True)
        with pytest.raises(AssertionError, match=rf"a__f.*{declared.name}"):
            host.test_mixin_pinned_row(_CASE_ID)

    def test_column_matching_no_lost_input_keeps_the_declared_check(self) -> None:
        with pytest.raises(AssertionError, match=r"s__g.*STRING"):
            self._host("float64", (False, "float64"), result_g=False).test_mixin_pinned_row(_CASE_ID)

    def test_lost_type_of_a_non_source_input_keeps_the_declared_check(self) -> None:
        row = PinningRow(
            case="c",
            feature="f",
            inputs={"a": (DataType.INT64, (1, 2)), "b": (DataType.INT64, (1, None))},
            expected={"a__f": (DataType.INT64, (1, 2))},
        )
        table = PinningTable(operation="op", rules={}, rows=(row,))
        adapter = _PerColumnAdapter(
            fixture={"a": (True, "int64"), "b": (False, "float64")},
            result={"a__f": (False, "float64"), "a": (True, "int64"), "b": (True, "float64")},
        )
        result: dict[str, list[Any]] = {"a__f": [1, 2], "a": [1, 2], "b": [1, None]}
        host = _make_host(_returns(result), None, table=table, adapter=adapter, checks_types=True)
        with pytest.raises(AssertionError, match=r"a__f.*INT64"):
            host.test_mixin_pinned_row(_CASE_ID)

    @pytest.mark.parametrize(("result_native", "fails"), [("float64", False), ("int64", True)])
    def test_lost_type_of_the_second_input_of_a_multi_input_column(self, result_native: str, fails: bool) -> None:
        row = PinningRow(
            case="c",
            feature="f",
            inputs={"a": (DataType.INT64, (1, 2)), "b": (DataType.INT64, (1, None))},
            expected={"a&b__f": (DataType.INT64, (2, None))},
        )
        table = PinningTable(operation="op", rules={}, rows=(row,))
        adapter = _PerColumnAdapter(
            fixture={"a": (True, "int64"), "b": (False, "float64")},
            result={"a&b__f": (False, result_native), "a": (True, "int64"), "b": (True, "float64")},
        )
        result: dict[str, list[Any]] = {"a&b__f": [2, None], "a": [1, 2], "b": [1, None]}
        host = _make_host(_returns(result), None, table=table, adapter=adapter, checks_types=True)
        if fails:
            with pytest.raises(AssertionError, match=r"a&b__f.*INT64"):
                host.test_mixin_pinned_row(_CASE_ID)
        else:
            host.test_mixin_pinned_row(_CASE_ID)


_TYPE_RESULT: dict[str, list[Any]] = {"f": [10, 20], "a": [1, 2]}


def _record(kind: DivergenceKind = DivergenceKind.TYPE, **kwargs: Any) -> Divergence:
    if kind is DivergenceKind.VARIANT:
        kwargs["variant"] = "v"
    kwargs.setdefault("reason", "stub")
    return Divergence(kind=kind, cause=Cause.BACKEND, **kwargs)


def _impl_with(*records: Divergence, result: dict[str, list[Any]] = _TYPE_RESULT) -> type:
    """An abstract Implementation (no calculate) holding ``records`` that ``calculate_with`` can run; subtype is the feature."""

    class Framework:
        @classmethod
        def get_class_name(cls) -> str:
            return "Stub"

    class Impl(Implementation[Any]):
        feature_group: ClassVar[Any] = _returns(result)
        compute_framework: ClassVar[Any] = Framework
        divergences = tuple(records)

        @classmethod
        def canonical_subtype(cls, group: Any, feature_name: str, options: Any) -> str | None:
            return feature_name

    return Impl


def _type_host(
    *records: Divergence,
    adapter: Any = None,
    checks_types: bool = True,
    table: PinningTable | None = None,
    result: dict[str, list[Any]] = _TYPE_RESULT,
) -> Any:
    impl = _impl_with(*records, result=result)
    adapter = _TypedAdapter(False) if adapter is None else adapter
    return _make_host(impl, None, table=table, adapter=adapter, checks_types=checks_types, implementation=impl)


_COVERS: dict[str, Any] = {"subtypes": frozenset({"f"})}


class TestTypeDivergences:
    @pytest.mark.parametrize(
        ("record", "excused"),
        [
            pytest.param(_record(**_COVERS), True, id="subtype_scoped_covering"),
            pytest.param(_record(), True, id="scopeless"),
            pytest.param(_record(subtypes=frozenset({"other"})), False, id="other_subtype"),
            pytest.param(_record(DivergenceKind.GAP, **_COVERS), False, id="gap"),
            pytest.param(_record(DivergenceKind.VALUE, **_COVERS), False, id="value"),
            pytest.param(_record(DivergenceKind.VARIANT, **_COVERS), False, id="variant"),
            pytest.param(_record(outputs=frozenset({"x"})), False, id="outputs_scoped"),
        ],
    )
    def test_only_a_covering_type_record_excuses_a_mismatched_output_column(
        self, record: Divergence, excused: bool
    ) -> None:
        host = _type_host(record)
        if excused:
            host.test_mixin_pinned_row(_CASE_ID)
        else:
            with pytest.raises(AssertionError, match=r"f.*INT64.*native_type_x"):
                host.test_mixin_pinned_row(_CASE_ID)

    def test_a_type_record_never_excuses_an_input_column(self) -> None:
        row = PinningRow(
            case="c",
            feature="f",
            inputs={"a": (DataType.INT64, (1, 2))},
            expected={"a": (DataType.INT64, (1, 2)), "f": (DataType.INT64, (10, 20))},
        )
        table = PinningTable(operation="op", rules={}, rows=(row,))
        adapter = _PerColumnAdapter(fixture={"a": (True, "int64")}, result={"a": (False, "x"), "f": (True, "int64")})
        host = _type_host(_record(**_COVERS), adapter=adapter, table=table)
        with pytest.raises(AssertionError, match=r"a.*INT64"):
            host.test_mixin_pinned_row(_CASE_ID)

    @pytest.mark.parametrize(("records", "excused"), [((_record(**_COVERS),), True), ((), False)])
    def test_a_covering_record_also_excuses_on_the_lost_input_type_branch(
        self, records: tuple[Divergence, ...], excused: bool
    ) -> None:
        adapter = _PerColumnAdapter(
            fixture={"a": (False, None, "float64"), "s": (True, "str")},
            result={"a__f": (False, "int64"), "s__g": (True, "str"), "a": (True, "x"), "s": (True, "str")},
        )
        host = _type_host(*records, adapter=adapter, table=_lost_input_table(), result=_LOST_RESULT)
        if excused:
            host.test_mixin_pinned_row(_CASE_ID)
        else:
            with pytest.raises(AssertionError, match=r"a__f.*INT64"):
                host.test_mixin_pinned_row(_CASE_ID)


class TestStaleTypeDivergence:
    _TEST = "test_mixin_pinned_type_divergences_excuse_a_column"

    def _run(self, host: Any) -> None:
        getattr(host, self._TEST)()

    def test_a_covering_record_that_excuses_nothing_fails(self) -> None:
        host = _type_host(_record(**_COVERS), adapter=_TypedAdapter(True))
        with pytest.raises((AssertionError, pytest.fail.Exception), match="TYPE"):
            self._run(host)

    def test_a_record_that_excuses_a_column_passes(self) -> None:
        self._run(_type_host(_record(**_COVERS)))

    def test_a_record_covering_no_served_row_passes(self) -> None:
        self._run(_type_host(_record(subtypes=frozenset({"other"})), adapter=_TypedAdapter(True)))

    def test_only_the_first_covering_record_is_credited_with_a_column(self) -> None:
        host = _type_host(_record(reason="first_reason", **_COVERS), _record(reason="second_reason", **_COVERS))
        with pytest.raises(pytest.fail.Exception, match="second_reason") as raised:
            self._run(host)
        assert "first_reason" not in str(raised.value)

    def test_with_types_off_skips(self) -> None:
        host = _type_host(_record(**_COVERS), adapter=_TypedAdapter(True), checks_types=False)
        with pytest.raises(pytest.skip.Exception):
            self._run(host)

    def test_without_an_adapter_skips(self) -> None:
        impl = _impl_with(_record(**_COVERS))
        host = _make_host(impl, None, checks_types=True, implementation=impl)
        with pytest.raises(pytest.skip.Exception):
            self._run(host)

    def test_a_non_implementation_backend_passes(self) -> None:
        self._run(_make_host(_returns(_TYPE_RESULT), None, adapter=_TypedAdapter(True), checks_types=True))
