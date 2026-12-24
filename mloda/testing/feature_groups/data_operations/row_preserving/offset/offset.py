"""Shared test base class for offset tests.

Expected values are computed from the canonical 12-row dataset,
partitioned by 'region' and ordered by 'value_int'.

Group compositions (ordered by value_int, nulls last):
  A: [-5, 0, 10, 20]  (rows 1, 2, 0, 3)
  B: [30, 50, 60, None] (rows 6, 5, 7, 4)
  C: [15, 15, 40]      (rows 8, 9, 10)
  None: [-10]           (row 11)
"""

from __future__ import annotations

from collections.abc import Mapping
from datetime import datetime, timedelta, timezone
from typing import TYPE_CHECKING, Any
from zoneinfo import ZoneInfo

import pytest
from mloda.provider import FeatureSet
from mloda.user import DataType, Options

from mloda.testing.data_creator.base import DataOperationsTestDataCreator
from mloda.testing.feature_groups.data_operations.base import DataOpsTestBase
from mloda.testing.feature_groups.data_operations.helpers import (
    arrow_table_of,
    calculate_with,
    extract_column,
    make_feature_set,
    typed_data_without,
)
from mloda.testing.feature_groups.data_operations.mixins.input_validation import (
    InputValidationCase,
    InputValidationTestMixin,
)
from mloda.testing.feature_groups.data_operations.mixins.integer_overflow import IntegerOverflowTestMixin
from mloda.testing.feature_groups.data_operations.mixins.output_contract import OutputContractTestMixin
from mloda.testing.feature_groups.data_operations.mixins.pinned_rows import PinnedRowTestMixin
from mloda.testing.feature_groups.data_operations.mixins.reserved_columns import ReservedColumnsTestMixin
from mloda.testing.feature_groups.data_operations.mixins.result_type import ResultTypeTestMixin, name_bound_case_ids
from mloda.testing.feature_groups.data_operations.pinning import PinningRow, PinningTable
from mloda.testing.feature_groups.data_operations.row_preserving.arithmetic.pinning_rows import OverflowRow
from mloda.testing.feature_groups.data_operations.row_preserving.offset.pinning_rows import (
    OFFSET_OVERFLOW,
    OFFSET_PINNING,
)
from mloda.testing.feature_groups.data_operations.tie_layouts import TIE_LONG, TIE_SMALL
from mloda.testing.import_isolation import require_pyarrow
from mloda.testing.typed_data import TypedTestData

if TYPE_CHECKING:
    import pyarrow as pa

__all__ = [
    "EXPECTED_FIRST_VALUE",
    "EXPECTED_LAG_1",
    "EXPECTED_LAST_VALUE",
    "EXPECTED_LEAD_1",
    "OffsetTestBase",
    "extract_column",
    "make_feature_set",
]


# ---------------------------------------------------------------------------
# Expected values
# ---------------------------------------------------------------------------
# Lag 1 (previous value within partition, ordered by value_int):
#   A: [None, -5, 0, 10]  mapped to rows [0,1,2,3] => [0, None, -5, 10]
#   row 0 (val 10, pos 2): lag=0,  row 1 (val -5, pos 0): lag=None
#   row 2 (val 0, pos 1): lag=-5,  row 3 (val 20, pos 3): lag=10
EXPECTED_LAG_1 = [0, None, -5, 10, 60, 30, None, 50, None, 15, 15, None]

# Lead 1 (next value within partition):
#   A: [0, 10, 20, None]  mapped: row 0=20, row 1=0, row 2=10, row 3=None
EXPECTED_LEAD_1 = [20, 0, 10, None, None, 60, 50, None, 15, 40, None, None]

# First value (first non-null in partition, ordered by value_int):
EXPECTED_FIRST_VALUE = [-5, -5, -5, -5, 30, 30, 30, 30, 15, 15, 15, -10]

# Last value (last non-null in partition, ordered by value_int):
#   B: values=[30,50,60,None] => last non-null=60
EXPECTED_LAST_VALUE = [20, 20, 20, 20, 60, 60, 60, 60, 40, 40, 40, -10]


# Tie layouts. nulls: partition a ties at the max order value with a null inside it, b ties at the min with a
# leading null. small: a 3-row case where Polars' small-input sort is unstable.
# null_order: tied null order keys, which sort last.
_TIE_NULLS = (
    ["a"] * 4 + ["b"] * 4,
    [2, 2, 1, 2, 1, 3, 1, 1],
    [1.0, 2.0, 3.0, None, None, 7.0, 5.0, 6.0],
)
_TIE_NULL_ORDER = (["a"] * 4, [None, None, 1, 1], [1.0, 2.0, 3.0, 4.0])


def _as_timedelta(value: Any) -> timedelta | None:
    """One backend duration as datetime.timedelta: pandas Timedelta, DuckDB's MonthDayNano or timedelta."""
    if value is None:
        return None
    if hasattr(value, "to_pytimedelta"):
        value = value.to_pytimedelta()
    elif hasattr(value, "months"):
        assert value.months == 0
        return timedelta(days=value.days, microseconds=value.nanoseconds // 1000)
    assert isinstance(value, timedelta), f"not a duration: {value!r}"
    return value


def _as_nanoseconds(values: list[Any]) -> list[int | None]:
    """Durations as integer nanoseconds; needs pandas."""
    import pandas as pd

    return [None if pd.isna(v) else pd.Timedelta(v).value for v in values]


class OffsetTestBase(
    PinnedRowTestMixin,
    IntegerOverflowTestMixin,
    InputValidationTestMixin,
    OutputContractTestMixin,
    ReservedColumnsTestMixin,
    ResultTypeTestMixin,
    DataOpsTestBase,
):
    """Abstract base class for offset framework tests."""

    @classmethod
    def pinning_table(cls) -> PinningTable:
        return OFFSET_PINNING

    @classmethod
    def holds_uint64_above_int64(cls) -> bool:
        """False when the framework cannot store a uint64 value of 2**63 or more at ingest."""
        return True

    @classmethod
    def rejects_uint64_above_int64(cls) -> bool:
        """True when diff and pct_change reject a uint64 source value of 2**63 or more with a ValueError."""
        return False

    @classmethod
    def rejects_timestamp_diff(cls) -> bool:
        """True when diff rejects a timestamp source with a ValueError."""
        return False

    @classmethod
    def rejects_sub_microsecond_diff(cls) -> bool:
        """True when diff rejects a timestamp source with sub-microsecond digits with a ValueError."""
        return False

    def duration_ns(self, result: Any, column_name: str) -> list[int | None]:
        """A duration column in integer nanoseconds; override where extraction truncates."""
        return _as_nanoseconds(self.extract_column(result, column_name))

    @classmethod
    def integer_overflow_rows(cls) -> tuple[OverflowRow, ...]:
        return OFFSET_OVERFLOW

    def _uint64_pattern(self, inputs: Mapping[str, Any], feature: str) -> str | None:
        """Skip a uint64 input of 2**63 or more where unholdable; the declared diff and pct_change rejection pattern."""
        big = any(
            data_type == DataType.UINT64 and any(v is not None and v >= 2**63 for v in values)
            for data_type, values in inputs.values()
        )
        if big and not self.holds_uint64_above_int64():
            pytest.skip("framework cannot store a uint64 value of 2**63 or more")
        if big and self.rejects_uint64_above_int64() and feature.split("__", 1)[1].startswith(("diff_", "pct_change_")):
            return "uint64.*int64"
        return None

    def rejection_match(self, row: PinningRow) -> str | None:
        """A uint64 input of 2**63 or more skips where unholdable, then the declared diff and pct_change rejection."""
        return self._uint64_pattern(row.inputs, row.feature) or super().rejection_match(row)

    def overflow_match(self, row: OverflowRow) -> str | None:
        """The same uint64 skip and rejection as a pinned row, then the declared overflow behaviour."""
        return self._uint64_pattern(row.inputs, row.feature) or super().overflow_match(row)

    @classmethod
    def pinned_divergences(cls) -> Mapping[str, Mapping[str, list[Any]]]:
        if not cls.framework_nan_is_null():
            return {}
        # The framework holds NaN as null: NaN and None tie in order_by, a NaN source value reads as null,
        # and NaN and None partition keys merge so lag crosses the reference partition boundary.
        return cls.served_pins(
            {
                "17-partition_keys-v__lag_1_offset": {"v__lag_1_offset": [None, 1, 2, 3]},
                "3-order_tiers-v__lag_1_offset": {"v__lag_1_offset": [30, 10, None]},
                "4-order_tiers-v__lead_1_offset": {"v__lead_1_offset": [20, None, 10]},
                "7-nan-v__lag_1_offset": {"v__lag_1_offset": [None, None, 1.5]},
                "8-nan-v__diff_1_offset": {"v__diff_1_offset": [None, 2.5, None]},
                "14-nan-v__first_value_offset": {"v__first_value_offset": [1.0, 1.0, 1.0]},
                "15-nan-v__last_value_offset": {"v__last_value_offset": [1.0, 1.0, 1.0]},
            }
        )

    # -- OutputContractTestMixin configuration ----------------------------------

    def output_contract_feature_set(self) -> FeatureSet:
        return make_feature_set("value_int__lag_1_offset", ["region"], "value_int")

    # -- ResultTypeTestMixin configuration --------------------------------------

    @classmethod
    def result_type_twin_free_ids(cls) -> frozenset[str]:
        """Name-bound cases: the ``options`` case twin-checks their compute path."""
        return name_bound_case_ids(cls.result_type_cases())

    @classmethod
    def result_type_cases(cls) -> dict[str, FeatureSet]:
        cases = {"pct_change": make_feature_set("value_float__pct_change_1_offset", ["region"], "value_int")}
        cases.update(
            {
                op: make_feature_set(f"value_float__{name}_offset", ["region"], "value_int")
                for op, name in cls._UNTYPED_OFFSET_NAMES.items()
            }
        )
        cases["options"] = make_feature_set(
            "shifted", ["region"], "value_int", offset_type="pct_change_1", in_features="value_float"
        )
        return cases

    _UNTYPED_OFFSET_NAMES = {
        "diff": "diff_1",
        "first_value": "first_value",
        "lag": "lag_1",
        "last_value": "last_value",
        "lead": "lead_1",
    }

    @classmethod
    def untyped_result_type_ids(cls) -> frozenset[str]:
        return frozenset(cls._UNTYPED_OFFSET_NAMES)

    # -- InputValidationTestMixin configuration ---------------------------------

    @classmethod
    def input_validation_cases(cls) -> dict[str, Any]:
        return {
            "multi_column_in_features": InputValidationCase(
                "bad_multi",
                {
                    "offset_type": "lag_1",
                    "partition_by": ["region"],
                    "order_by": "value_int",
                    "in_features": ["value_int", "value_float"],
                },
                "at most 1",
            ),
            "missing_source_column": InputValidationCase(
                "value_int__lag_1_offset",
                # order_by is "amount" so it stays present once the source column is dropped.
                {"partition_by": ["region"], "order_by": "amount"},
                "Source column 'value_int' is not present",
                data=typed_data_without(DataOperationsTestDataCreator.typed_data(), "value_int"),
            ),
            "empty_partition_by": InputValidationCase(
                "value_int__lag_1_offset",
                {"partition_by": [], "order_by": "value_int"},
                "non-empty partition_by",
            ),
            "missing_partition_by_column": InputValidationCase(
                "value_int__lag_1_offset",
                {"partition_by": ["no_such_col"], "order_by": "value_int"},
                "partition_by 'no_such_col' is not present",
            ),
            "missing_order_by_column": InputValidationCase(
                "value_int__lag_1_offset",
                {"partition_by": ["region"], "order_by": "no_such_col"},
                "order_by 'no_such_col' is not present",
            ),
        }

    # -- ReservedColumnsTestMixin configuration --------------------------------

    @classmethod
    def reserved_columns_feature_name(cls) -> str:
        return "value_int__lag_1_offset"

    @classmethod
    def reserved_columns_order_by(cls) -> str | None:
        return "value_int"

    @classmethod
    def reserved_columns_helper_names(cls) -> set[str]:
        # The backends pick different row helpers via unique_helper_name:
        # pandas uses "__mloda_null_sort" and "__mloda_shift_src", polars uses "__mloda_orig_idx".
        # The DuckDB/SQLite backends pick "__mloda_rn0__" via pick_helper_column_name;
        # pct_change makes them pick a second helper, "__mloda_rn1__".
        # A user column of any of these names must survive.
        return {
            "__mloda_null_sort",
            "__mloda_shift_src",
            "__mloda_orig_idx",
            "__mloda_rn",
            "__mloda_rn0__",
            "__mloda_rn1__",
        }

    @classmethod
    def reserved_columns_extra_feature_names(cls) -> tuple[str, ...]:
        return ("value_int__pct_change_1_offset",) if "pct_change" in cls.supported_offset_types() else ()

    ALL_OFFSET_TYPES = {"lag", "lead", "diff", "pct_change", "first_value", "last_value"}

    @classmethod
    def supported_offset_types(cls) -> set[str]:
        """Subtypes the Implementation declares; the full set for a stub."""
        return cls.declared_supported(cls.ALL_OFFSET_TYPES)

    @classmethod
    def reference_calculate(cls, table: pa.Table, features: Any) -> Any:
        """Run the PyArrow-backed reference function on the canonical table."""
        from mloda.testing.feature_groups.data_operations.row_preserving.offset.reference import reference_offset

        return reference_offset(cls.feature_group_class(), table, features)

    # -- Concrete tests ------------------------------------------------------

    def test_lag_1(self) -> None:
        """Lag 1 of value_int partitioned by region, ordered by value_int."""
        fs = make_feature_set("value_int__lag_1_offset", ["region"], "value_int")
        result = calculate_with(self.implementation_class(), self.test_data, fs)

        assert isinstance(result, self.get_expected_type())
        assert self.get_row_count(result) == 12
        result_col = self.extract_column(result, "value_int__lag_1_offset")
        assert result_col == EXPECTED_LAG_1

    def test_lead_1(self) -> None:
        """Lead 1 of value_int partitioned by region, ordered by value_int."""
        fs = make_feature_set("value_int__lead_1_offset", ["region"], "value_int")
        result = calculate_with(self.implementation_class(), self.test_data, fs)

        assert isinstance(result, self.get_expected_type())
        assert self.get_row_count(result) == 12
        result_col = self.extract_column(result, "value_int__lead_1_offset")
        assert result_col == EXPECTED_LEAD_1

    def test_first_value(self) -> None:
        """First value of value_int partitioned by region, ordered by value_int."""
        fs = make_feature_set("value_int__first_value_offset", ["region"], "value_int")
        result = calculate_with(self.implementation_class(), self.test_data, fs)

        assert isinstance(result, self.get_expected_type())
        assert self.get_row_count(result) == 12
        result_col = self.extract_column(result, "value_int__first_value_offset")
        assert result_col == EXPECTED_FIRST_VALUE

    def test_last_value(self) -> None:
        """Last value of value_int partitioned by region, ordered by value_int."""
        fs = make_feature_set("value_int__last_value_offset", ["region"], "value_int")
        result = calculate_with(self.implementation_class(), self.test_data, fs)

        assert isinstance(result, self.get_expected_type())
        assert self.get_row_count(result) == 12
        result_col = self.extract_column(result, "value_int__last_value_offset")
        assert result_col == EXPECTED_LAST_VALUE

    def test_diff_1(self) -> None:
        """Diff 1 of value_int partitioned by region, ordered by value_int."""
        self._skip_if_unsupported("diff")
        fs = make_feature_set("value_int__diff_1_offset", ["region"], "value_int")
        result = calculate_with(self.implementation_class(), self.test_data, fs)

        assert isinstance(result, self.get_expected_type())
        assert self.get_row_count(result) == 12
        result_col = self.extract_column(result, "value_int__diff_1_offset")
        # A: [-5, 0, 10, 20] => diffs: [None, 5, 10, 10]
        # row 0 (val 10, pos 2): diff = 10-0 = 10
        # row 1 (val -5, pos 0): diff = None (no prev)
        # row 2 (val 0, pos 1): diff = 0-(-5) = 5
        # row 3 (val 20, pos 3): diff = 20-10 = 10
        assert result_col[0] == 10  # 10 - 0
        assert result_col[1] is None
        assert result_col[2] == 5  # 0 - (-5)
        assert result_col[3] == 10  # 20 - 10

    def test_pct_change_1(self) -> None:
        """Pct change 1 of value_int partitioned by region, ordered by value_int."""
        self._skip_if_unsupported("pct_change")
        fs = make_feature_set("value_int__pct_change_1_offset", ["region"], "value_int")
        result = calculate_with(self.implementation_class(), self.test_data, fs)

        assert isinstance(result, self.get_expected_type())
        assert self.get_row_count(result) == 12
        result_col = self.extract_column(result, "value_int__pct_change_1_offset")
        # A: [-5, 0, 10, 20] => pct_change: [None, -1.0, None(zero denom), 1.0]
        # row 0 (val 10, pos 2): prev=0 => None (zero denominator)
        # row 1 (val -5, pos 0): None (no prev)
        # row 2 (val 0, pos 1): (0 - (-5)) / (-5) = -1.0
        # row 3 (val 20, pos 3): (20 - 10) / 10 = 1.0
        assert result_col[0] is None  # zero denominator
        assert result_col[1] is None  # first in partition
        assert result_col[2] == pytest.approx(-1.0)
        assert result_col[3] == pytest.approx(1.0)
        # B: [30, 50, 60, None]
        # row 4 (None, pos 3): None (null current)
        # row 5 (50, pos 1): (50-30)/30 = 2/3
        # row 6 (30, pos 0): None (first in partition)
        # row 7 (60, pos 2): (60-50)/50 = 0.2
        assert result_col[4] is None
        assert result_col[5] == pytest.approx(2.0 / 3.0)
        assert result_col[6] is None
        assert result_col[7] == pytest.approx(0.2)
        # C: [15, 15, 40]
        # row 8 (15, pos 0): None (first)
        # row 9 (15, pos 1): (15-15)/15 = 0.0
        # row 10 (40, pos 2): (40-15)/15 = 5/3
        assert result_col[8] is None
        assert result_col[9] == pytest.approx(0.0)
        assert result_col[10] == pytest.approx(25.0 / 15.0)
        # None group: single row
        assert result_col[11] is None

    def test_diff_over_timestamp_source_is_elapsed_time(self) -> None:
        """Not an OFFSET_PINNING row because no DataType expresses a duration."""
        self._skip_if_unsupported("diff")
        ny = ZoneInfo("America/New_York")
        # Both gaps cross the New York DST fall-back, so wall-clock differences would be wrong
        stamps = [
            None if utc is None else utc.astimezone(ny)
            for utc in (
                datetime(2024, 11, 3, 5, 50, tzinfo=timezone.utc),
                datetime(2024, 11, 3, 6, 10, tzinfo=timezone.utc),
                None,
                datetime(2024, 11, 2, 16, 0, tzinfo=timezone.utc),
                datetime(2024, 11, 3, 17, 0, tzinfo=timezone.utc),
            )
        ]
        table = TypedTestData(
            {
                "p": (DataType.STRING, ["a"] * 5),
                "o": (DataType.INT64, [1, 2, 3, 4, 5]),
                "v": (DataType.TIMESTAMP_MICROS_TZ, stamps),
            }
        )
        data = self.create_test_data(table)
        fs = make_feature_set("v__diff_1_offset", ["p"], "o")
        if self.rejects_timestamp_diff():
            with pytest.raises(ValueError, match="'v' must be numeric"):
                calculate_with(self.implementation_class(), data, fs)
            return

        result = calculate_with(self.implementation_class(), data, fs)
        expected = [None, timedelta(minutes=20), None, None, timedelta(hours=25)]
        assert [_as_timedelta(v) for v in self.extract_column(result, "v__diff_1_offset")] == expected
        ref = self.reference_calculate(arrow_table_of(table), fs)
        assert [_as_timedelta(v) for v in extract_column(ref, "v__diff_1_offset")] == expected

    @pytest.mark.parametrize("tz", [None, "UTC"], ids=["naive", "utc"])
    def test_diff_over_nanosecond_source_matches_reference(self, tz: str | None) -> None:
        """diff over a ns source with sub-microsecond gaps is exact to the nanosecond, or is rejected."""
        self._skip_if_unsupported("diff")
        require_pyarrow()
        import pyarrow as pa

        # Arrow needs pandas to read sub-microsecond values into Python; a rejecting framework never reads them.
        if not self.rejects_sub_microsecond_diff():
            pytest.importorskip("pandas")
        if not self.holds_sub_microsecond_timestamps(tz):
            pytest.skip("framework cannot hold a sub-microsecond timestamp")
        base = 1_672_567_200_000_000_000  # 2023-01-01 10:00:00 UTC
        table = TypedTestData(
            {
                "p": (DataType.STRING, ["a"] * 5),
                "o": (DataType.INT64, [1, 2, 3, 4, 5]),
                "v": (DataType.INT64, [base, base + 1_001, None, base + 2_003, base + 1_000]),
            }
        )
        arrow_types = {"v": pa.timestamp("ns", tz=tz)}
        data = self.create_test_data(table, arrow_types=arrow_types)
        fs = make_feature_set("v__diff_1_offset", ["p"], "o")
        if self.rejects_sub_microsecond_diff():
            with pytest.raises(ValueError, match=r"(?is)'v'.*(sub-microsecond|TIMESTAMPTZ_NS)"):
                calculate_with(self.implementation_class(), data, fs)
            return

        result = calculate_with(self.implementation_class(), data, fs)
        expected = [None, 1_001, None, None, -1_003]
        assert self.duration_ns(result, "v__diff_1_offset") == expected
        ref = self.reference_calculate(arrow_table_of(table, arrow_types), fs)
        assert _as_nanoseconds(extract_column(ref, "v__diff_1_offset")) == expected

    @pytest.mark.parametrize(
        "values",
        [pytest.param([True, False], id="without_null"), pytest.param([True, None, False], id="with_null")],
    )
    @pytest.mark.parametrize("op", ["diff_1", "pct_change_1"])
    def test_bool_source_rejected_for_diff_and_pct_change(self, op: str, values: list[bool | None]) -> None:
        """A bool source raises ValueError naming the column, on the backend and on the reference."""
        self._skip_if_unsupported(op.rsplit("_", 1)[0])
        table = TypedTestData(
            {
                "region": (DataType.STRING, ["A"] * len(values)),
                "k": (DataType.INT64, list(range(len(values)))),
                "v": (DataType.BOOLEAN, values),
            }
        )
        data = self.create_test_data(table)
        fs = make_feature_set(f"v__{op}_offset", ["region"], "k")
        with pytest.raises(ValueError, match="'v' must be numeric"):
            calculate_with(self.implementation_class(), data, fs)
        with pytest.raises(ValueError, match="'v' must be numeric"):
            self.reference_calculate(arrow_table_of(table), fs)

    def test_null_policy_edge_null(self) -> None:
        """NullPolicy.EDGE_NULL: lag at start of partition produces null."""
        fs = make_feature_set("value_int__lag_1_offset", ["region"], "value_int")
        result = calculate_with(self.implementation_class(), self.test_data, fs)

        result_col = self.extract_column(result, "value_int__lag_1_offset")
        # Row 1 (val -5, first in A) should have lag=None
        assert result_col[1] is None
        # Row 6 (val 30, first non-null in B) should have lag=None
        assert result_col[6] is None
        # Row 11 (only row in None group) should have lag=None
        assert result_col[11] is None

    # -- Cross-framework comparison ------------------------------------------

    @pytest.mark.parametrize(
        ("feature_name", "skip_offset_type", "use_approx"),
        [
            pytest.param("value_int__lag_1_offset", None, False, id="lag"),
            pytest.param("value_int__lead_1_offset", None, False, id="lead"),
            pytest.param("value_int__first_value_offset", None, False, id="first_value"),
            pytest.param("value_int__last_value_offset", None, False, id="last_value"),
            pytest.param("value_int__diff_1_offset", "diff", False, id="diff"),
            # pct_change is fractional, so it is compared approximately and only
            # on frameworks that support it.
            pytest.param("value_int__pct_change_1_offset", "pct_change", True, id="pct_change"),
        ],
    )
    def test_cross_framework(self, feature_name: str, skip_offset_type: str | None, use_approx: bool) -> None:
        if skip_offset_type is not None:
            self._skip_if_unsupported(skip_offset_type)
        self._compare_with_reference(feature_name, partition_by=["region"], order_by="value_int", use_approx=use_approx)

    @pytest.mark.parametrize(
        "g,t,v,op,expected",
        [
            pytest.param(*_TIE_NULLS, "first_value", [3.0] * 4 + [5.0] * 4, id="nulls-first_value"),
            pytest.param(*_TIE_NULLS, "last_value", [2.0] * 4 + [7.0] * 4, id="nulls-last_value"),
            pytest.param(*_TIE_NULL_ORDER, "first_value", [3.0] * 4, id="null_order-first_value"),
            pytest.param(*_TIE_NULL_ORDER, "last_value", [2.0] * 4, id="null_order-last_value"),
            pytest.param(*TIE_SMALL, "first_value", [3.0] * 3, id="small-first_value"),
            pytest.param(*TIE_SMALL, "last_value", [2.0] * 3, id="small-last_value"),
            pytest.param(*_TIE_NULLS, "lag_1", [3.0, 1.0, None, 2.0, None, 6.0, None, 5.0], id="nulls-lag_1"),
            pytest.param(*_TIE_NULLS, "lead_1", [2.0, None, 1.0, None, 5.0, None, 6.0, 7.0], id="nulls-lead_1"),
            pytest.param(*_TIE_NULL_ORDER, "lag_1", [4.0, 1.0, None, 3.0], id="null_order-lag_1"),
            pytest.param(*_TIE_NULL_ORDER, "lead_1", [2.0, None, 4.0, 1.0], id="null_order-lead_1"),
            pytest.param(*TIE_SMALL, "lag_1", [3.0, 1.0, None], id="small-lag_1"),
            pytest.param(*TIE_SMALL, "lead_1", [2.0, None, 1.0], id="small-lead_1"),
            pytest.param(*TIE_LONG, "lag_1", [None] + [float(i) for i in range(24)], id="long-lag_1"),
            pytest.param(*TIE_LONG, "lead_1", [float(i) for i in range(1, 25)] + [None], id="long-lead_1"),
            pytest.param(*TIE_LONG, "diff_1", [None] + [1.0] * 24, id="long-diff_1"),
            pytest.param(
                *TIE_LONG, "pct_change_1", [None, None] + [1.0 / (i - 1) for i in range(2, 25)], id="long-pct_change_1"
            ),
        ],
    )
    def test_tied_order_matches_reference(
        self, g: list[str], t: list[int | None], v: list[float | None], op: str, expected: list[float | None]
    ) -> None:
        """Tied order values keep input order for every offset type."""
        if op.startswith(("diff", "pct_change")):
            self._skip_if_unsupported(op.rsplit("_", 1)[0])
        table = TypedTestData({"g": (DataType.STRING, g), "t": (DataType.INT64, t), "v": (DataType.DOUBLE, v)})
        data = self.create_test_data(table)
        fs = make_feature_set(f"v__{op}_offset", ["g"], "t")
        result = calculate_with(self.implementation_class(), data, fs)

        result_col = self.extract_column(result, f"v__{op}_offset")
        if op.startswith("pct_change"):
            assert result_col == pytest.approx(expected)
        else:
            assert result_col == expected
        ref = self.reference_calculate(arrow_table_of(table), fs)
        ref_col = extract_column(ref, f"v__{op}_offset")
        if op.startswith("pct_change"):
            assert result_col == pytest.approx(ref_col)
        else:
            assert result_col == ref_col

    # -- NaN in order_by and in the source -----------------------------------

    def test_nan_orders_before_none(self) -> None:
        """order_by [None, NaN, 1.0]: the reference puts NaN before None; a framework holding NaN as null ties them."""
        self._skip_if_unsupported("lag")
        table = TypedTestData(
            {
                "g": (DataType.STRING, ["g"] * 3),
                "o": (DataType.DOUBLE, [None, float("nan"), 1.0]),
                "v": (DataType.INT64, [10, 20, 30]),
            }
        )
        fs = make_feature_set("v__lag_1_offset", ["g"], "o")
        self._assert_nan_case(table, fs, "v__lag_1_offset", [20, 30, None], [30, 10, None])

    @pytest.mark.parametrize(
        "op,values,reference,as_null",
        [
            pytest.param("first_value", [float("nan"), 1.0, 2.0], [float("nan")] * 3, [1.0] * 3, id="first_value"),
            pytest.param("last_value", [1.0, 2.0, float("nan")], [float("nan")] * 3, [2.0] * 3, id="last_value"),
        ],
    )
    def test_nan_source_value(self, op: str, values: list[float], reference: list[float], as_null: list[float]) -> None:
        """The reference keeps a NaN first/last value; a framework holding NaN as null skips it like a null."""
        self._skip_if_unsupported(op)
        table = TypedTestData(
            {
                "g": (DataType.STRING, ["g"] * 3),
                "o": (DataType.INT64, [1, 2, 3]),
                "v": (DataType.DOUBLE, values),
            }
        )
        feature_name = f"v__{op}_offset"
        fs = make_feature_set(feature_name, ["g"], "o")

        self._assert_nan_case(table, fs, feature_name, reference, as_null, approx=True)

    # -- All-null column tests -----------------------------------------------

    def test_all_null_column_lag(self) -> None:
        """Lag on an all-null column should produce all None."""
        table = TypedTestData(
            {"region": (DataType.STRING, ["A", "A", "A"]), "score": (DataType.INT64, [None, None, None])}
        )
        data = self.create_test_data(table)
        fs = make_feature_set("score__lag_1_offset", ["region"], "score")
        result = calculate_with(self.implementation_class(), data, fs)

        result_col = self.extract_column(result, "score__lag_1_offset")
        assert all(v is None for v in result_col), f"expected all None, got {result_col}"

    def test_all_null_column_first_value(self) -> None:
        """First value on an all-null column should produce all None."""
        table = TypedTestData(
            {"region": (DataType.STRING, ["A", "A", "A"]), "score": (DataType.INT64, [None, None, None])}
        )
        data = self.create_test_data(table)
        fs = make_feature_set("score__first_value_offset", ["region"], "score")
        result = calculate_with(self.implementation_class(), data, fs)

        result_col = self.extract_column(result, "score__first_value_offset")
        assert all(v is None for v in result_col), f"expected all None, got {result_col}"

    # -- Option-based config tests -------------------------------------------

    def test_option_based_lag(self) -> None:
        """Option-based configuration (not string pattern) produces the same result as pattern."""
        from mloda.provider import FeatureSet
        from mloda.user import Feature

        feature = Feature(
            "my_lag_result",
            options=Options(
                context={
                    "offset_type": "lag_1",
                    "in_features": "value_int",
                    "partition_by": ["region"],
                    "order_by": "value_int",
                }
            ),
        )
        fs = FeatureSet()
        fs.add(feature)
        result = calculate_with(self.implementation_class(), self.test_data, fs)

        result_col = self.extract_column(result, "my_lag_result")
        assert result_col == EXPECTED_LAG_1

    def test_unsupported_offset_type_raises(self) -> None:
        """Calling calculate_feature with an unknown offset type should raise ValueError."""
        from mloda.provider import FeatureSet
        from mloda.user import Feature

        feature = Feature(
            "value_int__evil_type_offset",
            options=Options(
                context={
                    "partition_by": ["region"],
                    "order_by": "value_int",
                }
            ),
        )
        fs = FeatureSet()
        fs.add(feature)
        with pytest.raises((ValueError, KeyError)):
            calculate_with(self.implementation_class(), self.test_data, fs)

    # -- Matching tests -------------------------------------------------------

    def test_match_rejects_empty_partition_by(self) -> None:
        """Empty partition_by must be rejected at match time, not reach backend-specific compute."""
        options = Options(context={"partition_by": [], "order_by": "value_int"})
        assert not self.feature_group_class().match_feature_group_criteria("value_int__lag_1_offset", options, None)

        valid_options = Options(context={"partition_by": ["region"], "order_by": "value_int"})
        assert self.feature_group_class().match_feature_group_criteria("value_int__lag_1_offset", valid_options, None)

    # -- Tier 3: Partition / order_by null tests ------------------------------

    def test_null_partition_key(self) -> None:
        """Null in partition_by forms its own group. Row 11 has region=None."""
        fs = make_feature_set("value_int__first_value_offset", ["region"], "value_int")
        result = calculate_with(self.implementation_class(), self.test_data, fs)

        result_col = self.extract_column(result, "value_int__first_value_offset")
        # Row 11 has region=None, value_int=-10. Only member of its group.
        # first_value of a single-row group = that value.
        assert result_col[11] == -10

    def test_multi_key_partition_lag(self) -> None:
        """Lag partitioned by [region, category] produces correct grouping."""
        fs = make_feature_set("value_int__lag_1_offset", ["region", "category"], "value_int")
        result = calculate_with(self.implementation_class(), self.test_data, fs)

        result_col = self.extract_column(result, "value_int__lag_1_offset")
        # Group A/X: values [10, 0] sorted by value_int -> [0, 10]
        #   row 2 (val 0, pos 0): lag=None
        #   row 0 (val 10, pos 1): lag=0
        assert result_col[2] is None
        assert result_col[0] == 0

    def test_null_order_by_key(self) -> None:
        """Null in order_by column should rank last (nulls last)."""
        table = TypedTestData(
            {
                "region": (DataType.STRING, ["A", "A", "A"]),
                "ts": (DataType.INT64, [None, 1, 2]),
                "value": (DataType.INT64, [100, 10, 20]),
            }
        )
        data = self.create_test_data(table)
        fs = make_feature_set("value__lag_1_offset", ["region"], "ts")
        result = calculate_with(self.implementation_class(), data, fs)

        result_col = self.extract_column(result, "value__lag_1_offset")
        # Sorted by ts: 1->10, 2->20, None->100
        # Lag: [None, 10, 20]
        # Map back: row 0 (ts=None) -> lag=20, row 1 (ts=1) -> lag=None, row 2 (ts=2) -> lag=10
        assert result_col[1] is None  # first in sorted order has no predecessor

    # -- Row-order preservation ------------------------------------------------

    def test_row_order_preserved(self) -> None:
        """Original columns must remain in input row order after offset.

        PyArrow parity: without the ROW_NUMBER + restore pattern, SQL
        backends return rows sorted by the window ORDER BY clause.

        Compares (value_int, category) tuples to detect tied-row swaps
        (rows 8 and 9 both have value_int=15).
        """
        fs = make_feature_set("value_int__lag_1_offset", ["region"], "value_int")
        result = calculate_with(self.implementation_class(), self.test_data, fs)

        input_id = list(
            zip(
                self.extract_column(self.test_data, "value_int"),
                self.extract_column(self.test_data, "category"),
            )
        )
        output_id = list(
            zip(
                self.extract_column(result, "value_int"),
                self.extract_column(result, "category"),
            )
        )
        assert output_id == input_id
