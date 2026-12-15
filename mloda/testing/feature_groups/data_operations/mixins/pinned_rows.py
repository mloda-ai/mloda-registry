"""Run a group's hand-computed pinning rows through its backend under test."""

from __future__ import annotations

import struct
from collections.abc import Mapping
from typing import Any, ClassVar

import pytest
from mloda.provider import CHAIN_SEPARATOR, INPUT_SEPARATOR, Divergence, DivergenceKind, Implementation, instant_micros
from mloda.user import DataType, Options

from mloda.testing.feature_groups.data_operations.aggregation_helpers import declared_data_type
from mloda.testing.feature_groups.data_operations.base import DataOpsTestBase
from mloda.testing.feature_groups.data_operations.helpers import (
    assert_values_with_nulls,
    calculate_with,
    make_feature_set,
)
from mloda.testing.feature_groups.data_operations.mixins.case_parametrization import CaseParametrizationTestMixin
from mloda.testing.feature_groups.data_operations.pinning import PinningRow, PinningTable
from mloda.testing.typed_data import TypedTestData


def _instant_and_offset(value: Any) -> Any:
    """Normalize a datetime-like value to (instant, utcoffset) so instant and zone are both compared.

    Aware values compare by instant, so the tzinfo type does not matter in a repeated hour.
    """
    if value is None:
        return None
    as_datetime = value.to_pydatetime() if hasattr(value, "to_pydatetime") else value
    if as_datetime.utcoffset() is not None:
        return (instant_micros(as_datetime), value.utcoffset())
    return (as_datetime, value.utcoffset())


def _lossless_int(value: Any) -> int:
    """Pandas nullable results and DuckDB HUGEINT/Decimal may represent an integer differently."""
    assert not isinstance(value, bool), "a boolean is not an integer result"
    converted = int(value)
    assert converted == value, f"integer conversion would change {value!r}"
    return converted


def _integer_boolean(value: Any) -> bool:
    """Backends storing booleans as 0/1; reject every other integer instead of truthiness-casting it."""
    assert isinstance(value, (bool, int)) and value in (0, 1), f"invalid integer boolean {value!r}"
    return bool(value)


def _is_float32_exact(value: float) -> bool:
    """Whether a float survives a float32 round trip unchanged (NaN and infinities do)."""
    try:
        packed = struct.unpack("f", struct.pack("f", value))[0]
    except OverflowError:
        return False
    return bool(packed == value or (value != value and packed != packed))


_INTEGER_TYPES = (DataType.INT8, DataType.INT32, DataType.INT64, DataType.UINT8, DataType.UINT64)


def serves_feature(impl: Any, feature: str, context: Mapping[str, Any]) -> bool:
    """Whether ``impl`` serves ``feature`` with these context options; a non-Implementation backend always does."""
    if not (isinstance(impl, type) and issubclass(impl, Implementation)):
        return True
    options = Options(context=dict(context))
    subtype = impl.canonical_subtype(impl.feature_group, feature, options)
    if impl.supported is not None and subtype not in impl.supported:
        return False
    return bool(impl.accepts(feature, options))


class PinnedRowTestMixin(DataOpsTestBase, CaseParametrizationTestMixin):
    """Share collection and execution; hosts supply the table and any declared divergent expectations."""

    _case_fixtures: ClassVar[dict[str, str]] = {"pinned_row_case": "pinned_row_cases"}

    @classmethod
    def pinning_table(cls) -> PinningTable:
        """Hand-computed rows of the group under test. Required."""
        raise NotImplementedError("Subclass must override pinning_table")

    @classmethod
    def pinned_divergences(cls) -> Mapping[str, Mapping[str, list[Any]]]:
        """Row id -> column -> the backend's own reproduced values, replacing the hand-computed column."""
        return {}

    @classmethod
    def booleans_as_integers(cls) -> bool:
        """True when the backend returns booleans as 0/1 integers."""
        return False

    @classmethod
    def checks_pinned_types(cls) -> bool:
        """True when each expected column keeps its declared type, unless a TYPE record excuses it."""
        return True

    @classmethod
    def checks_pinned_timestamp_types(cls) -> bool:
        """True when TIMESTAMP* columns stay type-checked while `checks_pinned_types` is off."""
        return True

    @classmethod
    def pinned_row_cases(cls) -> dict[str, PinningRow]:
        """Rows keyed ``{index}-{case}-{feature}``; an Implementation's unsupported or refused rows are dropped."""
        impl = cls.implementation_class()
        cases: dict[str, PinningRow] = {}
        for i, row in enumerate(cls.pinning_table().rows):
            if not serves_feature(impl, row.feature, row.context):
                continue
            cases[f"{i}-{row.case}-{row.feature}"] = row
        return cases

    @classmethod
    def served_pins(cls, pins: Mapping[str, Mapping[str, list[Any]]]) -> dict[str, Mapping[str, list[Any]]]:
        """Keep only the pins whose row id is in ``pinned_row_cases()`` (an unsupported row is dropped there)."""
        served = cls.pinned_row_cases()
        return {row_id: columns for row_id, columns in pins.items() if row_id in served}

    def _row_id(self, row: PinningRow) -> str:
        return next(row_id for row_id, candidate in self.pinned_row_cases().items() if candidate is row)

    def expected_values(self, row: PinningRow) -> dict[str, list[Any]]:
        """The hand-computed expected columns; override to adjust them (pinned divergences are applied after)."""
        return {column: list(values) for column, (_, values) in row.expected.items()}

    def rejection_match(self, row: PinningRow) -> str | None:
        """Regex of the up-front error a declared rejection raises for this row; None computes it."""
        return None

    def rejection_type(self, row: PinningRow) -> type[Exception]:
        """Exception class a declared rejection raises."""
        return ValueError

    def assert_pinned_values(self, row: PinningRow, column: str, actual: list[Any], expected: list[Any]) -> None:
        """Compare one column strictly; timestamps by instant and offset, integers losslessly."""
        data_type = row.expected[column][0]
        if data_type.name.startswith("TIMESTAMP"):
            assert_values_with_nulls(
                actual,
                [_instant_and_offset(v) for v in expected],
                strict=True,
                parse_iso=True,
                cast=_instant_and_offset,
            )
        elif data_type in _INTEGER_TYPES:
            assert_values_with_nulls(actual, expected, strict=True, cast=_lossless_int)
        elif data_type is DataType.BOOLEAN and self.booleans_as_integers():
            assert_values_with_nulls(actual, expected, strict=True, cast=_integer_boolean)
        else:
            assert_values_with_nulls(actual, expected, strict=True)

    def test_mixin_pinned_divergences_name_rows(self) -> None:
        """Every pinned divergence names an existing row and one of its expected columns."""
        rows = self.pinned_row_cases()
        for row_id, columns in self.pinned_divergences().items():
            assert row_id in rows, f"stale pinned divergence row {row_id!r}"
            for column in columns:
                assert column in rows[row_id].expected, f"stale pinned divergence column {row_id!r}/{column!r}"

    def _create_pinned_data(self, row: PinningRow) -> Any:
        float_inputs = [
            name
            for name, (data_type, values) in row.inputs.items()
            if data_type == DataType.FLOAT and any(v is not None and not _is_float32_exact(v) for v in values)
        ]
        if not float_inputs:
            return self.create_test_data(TypedTestData(row.inputs))
        pytest.importorskip("pyarrow")
        # A Python dict cannot hold float32, so Arrow gives it the float32-rounded values a float32 column holds.
        arrow_types = {name: DataType.to_arrow_type(DataType.FLOAT) for name in float_inputs}
        return self.create_test_data(TypedTestData(row.inputs), arrow_types)

    @staticmethod
    def _lost_input_type(
        adapter: Any, row: PinningRow, created: Any, column: str, data_type: DataType
    ) -> tuple[Any] | None:
        """A 1-tuple with the fixture type of the first source that lost its type, if ``data_type`` is that source's
        type or its sum widening (a count or mean column over a lost source is no excuse), else None."""
        for source in column.split(CHAIN_SEPARATOR, 1)[0].split(INPUT_SEPARATOR):
            if source in row.inputs:
                input_type = row.inputs[source][0]
                if adapter.has_type(created, source, input_type) is False:
                    try:
                        widened: DataType | None = declared_data_type("sum", input_type)
                    except ValueError:
                        widened = None
                    if data_type in (input_type, widened):
                        return (adapter.column_type(created, source),)
        return None

    def test_mixin_pinned_row(self, pinned_row_case: str) -> None:
        """A row matches the backend result (pins win over expected_values); rejection_match takes precedence."""
        row = self.pinned_row_cases()[pinned_row_case]
        fs = make_feature_set(row.feature, **row.context)
        pattern = self.rejection_match(row)
        if pattern is not None:
            data = self._create_pinned_data(row)
            with pytest.raises(self.rejection_type(row), match=pattern):
                result = calculate_with(self.implementation_class(), data, fs)
                for column in row.expected:
                    self.extract_column(result, column)
            return
        expected = self.expected_values(row)
        for column, values in self.pinned_divergences().get(pinned_row_case, {}).items():
            expected[column] = list(values)
        created = self._create_pinned_data(row)
        result = calculate_with(self.implementation_class(), created, fs)
        for column, values in expected.items():
            self.assert_pinned_values(row, column, self.extract_column(result, column), values)
        adapter = getattr(self, "adapter", None)
        if adapter is not None:
            expected_columns = set(row.expected)
            if self.pinning_table().row_preserving:
                expected_columns |= set(row.inputs)
            assert set(adapter.column_names(result)) == expected_columns
            failures = self._type_failures(adapter, row, created, result)
            covering = bool(self._covering_type_records(row))
            for column, message in failures.items():
                assert covering and column not in row.inputs, message

    def _covering_type_records(self, row: PinningRow) -> list[int]:
        """Indexes of the Implementation's TYPE records, subtype-scoped or scopeless, that cover this row."""
        impl = self.implementation_class()
        if not (isinstance(impl, type) and issubclass(impl, Implementation)):
            return []
        subtype = impl.canonical_subtype(impl.feature_group, row.feature, Options(context=dict(row.context)))
        records: tuple[Divergence, ...] = impl.divergences
        return [
            i
            for i, record in enumerate(records)
            if record.kind is DivergenceKind.TYPE and not record.outputs and record.applies_to(subtype, None)
        ]

    def _type_failures(self, adapter: Any, row: PinningRow, created: Any, result: Any) -> dict[str, str]:
        """Column -> message for each expected column whose declared type, or lost fixture type, is not kept."""
        failures: dict[str, str] = {}
        check_all = self.checks_pinned_types()
        check_timestamps = self.checks_pinned_timestamp_types()
        for column, (data_type, _) in row.expected.items():
            if not (check_all or (check_timestamps and data_type.name.startswith("TIMESTAMP"))):
                continue
            lost = self._lost_input_type(adapter, row, created, column, data_type)
            if lost is not None:
                kept = adapter.has_type(result, column, data_type) is True
                if not (kept or adapter.column_type(result, column) == lost[0]):
                    failures[column] = (
                        f"{column}: expected {data_type.name} or the fixture type {lost[0]}, "
                        f"got {adapter.column_type(result, column)}"
                    )
            elif adapter.has_type(result, column, data_type) is False:
                failures[column] = f"{column}: expected {data_type.name}, got {adapter.exact_type(result, column)}"
        return failures

    def test_mixin_pinned_type_divergences_excuse_a_column(self) -> None:
        """Every TYPE record covering a served pinned row must excuse an output column of some covered row."""
        adapter = getattr(self, "adapter", None)
        if adapter is None:
            pytest.skip("no type adapter")
        if not self.checks_pinned_types():
            pytest.skip("pinned types are not checked")
        covered: set[int] = set()
        excusing: set[int] = set()
        for row in self.pinned_row_cases().values():
            records = self._covering_type_records(row)
            if not records or self.rejection_match(row) is not None:
                continue
            created = self._create_pinned_data(row)
            result = calculate_with(self.implementation_class(), created, make_feature_set(row.feature, **row.context))
            covered.update(records)
            if any(column not in row.inputs for column in self._type_failures(adapter, row, created, result)):
                excusing.add(records[0])  # like core's _excused, only the first covering record is credited
        stale = sorted(covered - excusing)
        if stale:
            impl = self.implementation_class()
            reasons = [impl.divergences[i].reason for i in stale]
            pytest.fail(f"stale TYPE divergence covering served pinned rows but excusing no column: {reasons}")
