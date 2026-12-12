"""Shared test base, dedicated fixture, and expected values for ffill-by-time tests.

``ffill`` forward-fills a value column across time gaps. Within each partition,
rows are sorted by an ``order_by`` (time) column ascending, then the last
non-null value of the source column is carried FORWARD to fill nulls. The
operation is ROW-PRESERVING: the result has the same rows in the same original
order as the input, with one new ``{col}__ffill`` column appended.

Null rules:

- Leading nulls (before the first non-null in time order) stay NULL.
- A null that follows a non-null gets the carried value.
- Non-null source values pass through unchanged.

The canonical 12-row dataset in ``DataOperationsTestDataCreator`` is unusable
here because it has no partition column, no time gaps, and no nulls in a value
column. Instead this module ships its own dedicated 10-row UTC-timestamp
fixture that interleaves two partitions (``region`` A / B) in ROW order, so a
partition-aware fill differs from a naive whole-table fill, and orders the rows
so that TIME order differs from ROW order (so sorting actually matters).

Expected-value literals were computed offline with a pandas ``groupby`` /
``ffill`` snippet (per-partition spec) and pasted in. The kit reference (``reference_ffill``) is
checked against them; this paste-in approach pins the spec independent of the production
implementation. Note that ``pyarrow.compute.fill_null_forward`` does NOT
respect partition boundaries, so a PyArrow implementation must
fill per partition; the reference comparison threads ``partition_by`` /
``order_by`` through both calls so the reference fills per partition too.

Fixture row layout (``id`` is the passthrough row-order witness)::

    id | region | ts (UTC)              | value | Purpose
    ---+--------+----------------------+-------+--------------------------------
    0  | A      | 2023-01-01 10:00:00  | 1.0   | A: first non-null (by time: 2nd)
    1  | B      | 2023-01-01 10:30:00  | None  | B: leading null (still leading)
    2  | A      | 2023-01-01 11:00:00  | None  | A: interior null after 1.0 -> 1.0
    3  | B      | 2023-01-01 11:30:00  | 5.0   | B: first non-null
    4  | A      | 2023-01-01 09:00:00  | 0.5   | A: earliest by time (row order != time)
    5  | B      | 2023-01-01 13:00:00  | None  | B: trailing null -> 5.0
    6  | A      | 2023-01-01 13:30:00  | None  | A: trailing null -> 9.0
    7  | B      | 2023-01-01 12:00:00  | None  | B: interior null after 5.0 -> 5.0
    8  | A      | 2023-01-01 12:30:00  | 9.0   | A: non-null
    9  | B      | 2023-01-01 09:30:00  | None  | B: earliest by time -> leading null stays

    All 10 timestamps are GLOBALLY UNIQUE (no ties) so SQL backends that
    ``ORDER BY ts`` get a deterministic whole-table sort; per-partition relative
    time order is preserved (A: id4<id0<id2<id8<id6, B: id9<id1<id3<id7<id5).
"""

from __future__ import annotations

from collections.abc import Mapping
from datetime import datetime, timezone
from typing import TYPE_CHECKING, Any

import pytest
from mloda.provider import FeatureSet
from mloda.user import DataType, Feature, Options

from mloda.testing.feature_groups.data_operations.base import DataOpsTestBase
from mloda.testing.feature_groups.data_operations.helpers import (
    arrow_table_of,
    assert_values_with_nulls,
    calculate_with,
    make_feature_set,
)
from mloda.testing.feature_groups.data_operations.mixins.input_validation import (
    InputValidationCase,
    InputValidationTestMixin,
)
from mloda.testing.feature_groups.data_operations.mixins.output_contract import OutputContractTestMixin
from mloda.testing.feature_groups.data_operations.mixins.pinned_rows import PinnedRowTestMixin
from mloda.testing.feature_groups.data_operations.mixins.reserved_columns import ReservedColumnsTestMixin
from mloda.testing.feature_groups.data_operations.mixins.result_type import ResultTypeTestMixin
from mloda.testing.feature_groups.data_operations.pinning import PinningTable
from mloda.testing.feature_groups.data_operations.row_preserving.ffill.pinning_rows import FFILL_PINNING
from mloda.testing.typed_data import TypedTestData

if TYPE_CHECKING:
    import pyarrow as pa

_U = timezone.utc


# ---------------------------------------------------------------------------
# Dedicated 10-row fixture (UTC timestamps, two interleaved partitions)
# ---------------------------------------------------------------------------

_FFILL_IDS: list[int] = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9]

_FFILL_REGIONS: list[str] = ["A", "B", "A", "B", "A", "B", "A", "B", "A", "B"]

_FFILL_TIMESTAMPS: list[datetime] = [
    datetime(2023, 1, 1, 10, 0, 0, tzinfo=_U),  # 0 A
    datetime(2023, 1, 1, 10, 30, 0, tzinfo=_U),  # 1 B
    datetime(2023, 1, 1, 11, 0, 0, tzinfo=_U),  # 2 A
    datetime(2023, 1, 1, 11, 30, 0, tzinfo=_U),  # 3 B
    datetime(2023, 1, 1, 9, 0, 0, tzinfo=_U),  # 4 A (earliest A by time)
    datetime(2023, 1, 1, 13, 0, 0, tzinfo=_U),  # 5 B
    datetime(2023, 1, 1, 13, 30, 0, tzinfo=_U),  # 6 A
    datetime(2023, 1, 1, 12, 0, 0, tzinfo=_U),  # 7 B
    datetime(2023, 1, 1, 12, 30, 0, tzinfo=_U),  # 8 A
    datetime(2023, 1, 1, 9, 30, 0, tzinfo=_U),  # 9 B (earliest B by time)
]

_FFILL_VALUES: list[float | None] = [
    1.0,  # 0 A
    None,  # 1 B leading null
    None,  # 2 A interior null after 1.0
    5.0,  # 3 B first non-null
    0.5,  # 4 A earliest by time
    None,  # 5 B trailing null
    None,  # 6 A trailing null
    None,  # 7 B interior null after 5.0
    9.0,  # 8 A
    None,  # 9 B earliest by time -> leading null
]


def _create_ffill_data() -> TypedTestData:
    """Create the typed data used by every ffill test."""
    return TypedTestData(
        {
            "id": (DataType.INT64, _FFILL_IDS),
            "region": (DataType.STRING, _FFILL_REGIONS),
            "ts": (DataType.TIMESTAMP_MICROS_TZ, _FFILL_TIMESTAMPS),
            "value": (DataType.DOUBLE, _FFILL_VALUES),
        }
    )


# ---------------------------------------------------------------------------
# Expected values (offline-computed per the per-partition spec)
# ---------------------------------------------------------------------------

# Per-partition ffill (partition_by=["region"], order_by="ts"), in original row order.
# Differs from the naive whole-table fill at rows 1, 5, and 9 (partition bleed guard).
EXPECTED_FFILL: list[Any] = [
    1.0,  # 0 A passthrough
    None,  # 1 B leading null stays null
    1.0,  # 2 A interior null filled from 1.0 (NOT 5.0 -> no bleed from B)
    5.0,  # 3 B passthrough
    0.5,  # 4 A passthrough
    5.0,  # 5 B trailing null filled from 5.0
    9.0,  # 6 A trailing null filled from 9.0
    5.0,  # 7 B interior null filled from 5.0
    9.0,  # 8 A passthrough
    None,  # 9 B earliest by time -> leading null stays null
]

# Naive whole-table ffill (order_by="ts" only, no partition), in original row order.
# This is the EXPECTED output for the no-partition test, AND the wrong answer that
# the partition-aware result must NOT equal.
#
# Global ascending order by ts (now globally unique, deterministic for SQL):
#   id4(0.5) id9(None) id0(1.0) id1(None) id2(None) id3(5.0) id7(None) id8(9.0) id5(None) id6(None)
# Forward-filling that single sequence and mapping back to row order [0..9]:
NAIVE_WHOLE_TABLE_FFILL: list[Any] = [
    1.0,  # 0 (A, 10:00) own value
    1.0,  # 1 (B, 10:30) bleeds A's 1.0 across into B
    1.0,  # 2 (A, 11:00) carries A's 1.0 (same as partitioned)
    5.0,  # 3 (B, 11:30) own value
    0.5,  # 4 (A, 09:00) earliest overall, own value
    9.0,  # 5 (B, 13:00) bleeds A's 9.0 (12:30) across into B
    9.0,  # 6 (A, 13:30) latest overall, carries 9.0
    5.0,  # 7 (B, 12:00) carries B's 5.0 (same as partitioned)
    9.0,  # 8 (A, 12:30) own value
    0.5,  # 9 (B, 09:30) carries A's 0.5 (09:00) across into B
]


# ---------------------------------------------------------------------------
# Reusable test base class
# ---------------------------------------------------------------------------


class FfillTestBase(
    PinnedRowTestMixin,
    InputValidationTestMixin,
    OutputContractTestMixin,
    ReservedColumnsTestMixin,
    ResultTypeTestMixin,
    DataOpsTestBase,
):
    """Abstract base class for ffill-by-time framework tests.

    Subclasses combine this with a framework mixin (``PyArrowTestMixin``,
    ``PandasTestMixin``, etc.) and a one-liner ``implementation_class``
    classmethod returning the framework-specific feature group.

    ffill is a single-op operation (no op/unit matrix), so there is no
    ``supported_ops`` machinery here. All five backends support ffill
    natively; there are no rejections of supported inputs.
    """

    @classmethod
    def pinning_table(cls) -> PinningTable:
        return FFILL_PINNING

    @classmethod
    def pinned_divergences(cls) -> Mapping[str, Mapping[str, list[Any]]]:
        if not cls.framework_nan_is_null():
            return {}
        # The framework holds NaN as null: partition keys merge, carrying a value across the reference
        # partition boundary; NaN and None tie in order_by; a NaN source value is filled instead of carried.
        return cls.served_pins(
            {
                "10-partition_keys-v__ffill": {"v__ffill": [1, 1, 1, 1]},
                "3-order_tiers-v__ffill": {"v__ffill": [None, 20, None]},
                "7-nan-v__ffill": {"v__ffill": [1.0, 1.0, 1.0]},
                "8-nan-v__ffill": {"v__ffill": [None, None, None]},
            }
        )

    # -- OutputContractTestMixin configuration ----------------------------------

    def output_contract_feature_set(self) -> FeatureSet:
        return self._ffill_feature_set()

    # -- ResultTypeTestMixin configuration --------------------------------------

    @classmethod
    def result_type_cases(cls) -> dict[str, FeatureSet]:
        return {"ffill": make_feature_set("value__ffill", partition_by=["region"], order_by="ts")}

    @classmethod
    def result_type_twin_options(cls) -> dict[str, Options]:
        """The case reruns under a second ``partition_by``: the name binds the op, so no other option set exists."""
        return {"ffill": Options(context={"partition_by": ["id"]})}

    # -- ReservedColumnsTestMixin configuration --------------------------------

    @classmethod
    def reserved_columns_feature_name(cls) -> str:
        return "value__ffill"

    @classmethod
    def reserved_columns_order_by(cls) -> str | None:
        return "ts"

    @classmethod
    def reserved_columns_helper_names(cls) -> set[str]:
        # pandas / polars use "__mloda_rn__" via unique_helper_name; the SQL backends pick
        # "__mloda_rn0__" (SQLite also "__mloda_rn1__") via pick_helper_column_name.
        return {"__mloda_rn__", "__mloda_rn", "__mloda_rn0__", "__mloda_rn1__"}

    @classmethod
    def reference_calculate(cls, table: pa.Table, features: Any) -> Any:
        """Run the kit reference function on the canonical table."""
        from mloda.testing.feature_groups.data_operations.row_preserving.ffill.reference import reference_ffill

        return reference_ffill(cls.feature_group_class(), table, features)

    # -- Setup: use the dedicated 10-row ffill fixture ----------------------

    @classmethod
    def source_data(cls) -> TypedTestData:
        return _create_ffill_data()

    # -- Helpers ------------------------------------------------------------

    def _ffill_feature_set(self) -> FeatureSet:
        return make_feature_set("value__ffill", partition_by=["region"], order_by="ts")

    # -- Core per-partition value test --------------------------------------

    def test_basic_ffill_with_partition_and_order(self) -> None:
        """Per-partition ffill with partition_by=['region'] + order_by='ts'."""
        fs = self._ffill_feature_set()
        result = calculate_with(self.implementation_class(), self.test_data, fs)
        assert isinstance(result, self.get_expected_type())
        col = self.extract_column(result, "value__ffill")
        assert_values_with_nulls(col, EXPECTED_FFILL, cast=float, approx=True)

    def test_leading_null_stays_null(self) -> None:
        """Leading nulls (before the first non-null in time order) stay NULL.

        Row 9 is B's earliest timestamp (09:30) and is null -> stays null.
        Row 1 (B, 10:30) follows only that leading null -> stays null too.
        """
        fs = self._ffill_feature_set()
        result = calculate_with(self.implementation_class(), self.test_data, fs)
        col = self.extract_column(result, "value__ffill")
        assert col[9] is None, f"row 9 (B leading null) must stay None, got {col[9]!r}"
        assert col[1] is None, f"row 1 (B still leading) must stay None, got {col[1]!r}"

    def test_interior_and_trailing_null_filled(self) -> None:
        """Interior nulls after a non-null and trailing nulls are carried forward."""
        fs = self._ffill_feature_set()
        result = calculate_with(self.implementation_class(), self.test_data, fs)
        col = self.extract_column(result, "value__ffill")
        # Interior: row 2 (A, 11:00) after A's 1.0 at 10:00 -> 1.0.
        assert float(col[2]) == pytest.approx(1.0), f"row 2 interior null -> 1.0, got {col[2]!r}"
        # Interior: row 7 (B, 12:00) after B's 5.0 at 11:30 -> 5.0.
        assert float(col[7]) == pytest.approx(5.0), f"row 7 interior null -> 5.0, got {col[7]!r}"
        # Trailing: row 6 (A, 13:30, last in A time order) -> 9.0.
        assert float(col[6]) == pytest.approx(9.0), f"row 6 trailing null -> 9.0, got {col[6]!r}"
        # Trailing: row 5 (B, 13:00, last in B time order) -> 5.0.
        assert float(col[5]) == pytest.approx(5.0), f"row 5 trailing null -> 5.0, got {col[5]!r}"

    def test_no_partition_whole_table_ffill(self) -> None:
        """With order_by only (no partition), ffill treats the whole table as one group."""
        fs = make_feature_set("value__ffill", order_by="ts")
        result = calculate_with(self.implementation_class(), self.test_data, fs)
        col = self.extract_column(result, "value__ffill")
        assert_values_with_nulls(col, NAIVE_WHOLE_TABLE_FFILL, cast=float, approx=True)

    def test_partition_aware_differs_from_naive(self) -> None:
        """Partition-aware fill must NOT equal the naive whole-table fill.

        This is the key test that catches partition bleed: a backend that
        ignores ``partition_by`` would produce ``NAIVE_WHOLE_TABLE_FFILL``.
        """
        fs = self._ffill_feature_set()
        result = calculate_with(self.implementation_class(), self.test_data, fs)
        col = self.extract_column(result, "value__ffill")
        normalized = [None if v is None else float(v) for v in col]
        assert normalized == EXPECTED_FFILL, f"per-partition result mismatch: {normalized!r}"
        assert normalized != NAIVE_WHOLE_TABLE_FFILL, "ffill bled across partitions (partition_by ignored)"

    # -- Tied order values ---------------------------------------------------

    @pytest.mark.parametrize(
        "t_days,v,expected",
        [
            pytest.param([2, 2, 1], [None, 2.0, 1.0], [1.0, 2.0, 1.0], id="small"),
            # long: all rows tied; DuckDB reorders ties at this size. Input order alternates null / non-null.
            pytest.param(
                [1] * 25,
                [float(i) if i % 2 == 0 else None for i in range(25)],
                [float(i - i % 2) for i in range(25)],
                id="long",
            ),
        ],
    )
    def test_tied_order_matches_reference(
        self, t_days: list[int], v: list[float | None], expected: list[float]
    ) -> None:
        """Rows tied on order_by keep input order (the tie is deliberate, unlike the unique-ts fixture)."""
        data = TypedTestData(
            {
                "g": (DataType.STRING, ["a"] * len(v)),
                "t": (DataType.TIMESTAMP_MICROS_TZ, [datetime(2023, 1, d, tzinfo=_U) for d in t_days]),
                "v": (DataType.DOUBLE, v),
            }
        )
        fs = make_feature_set("v__ffill", partition_by=["g"], order_by="t")
        result = calculate_with(self.implementation_class(), self.create_test_data(data), fs)

        col = self.extract_column(result, "v__ffill")
        assert [float(x) for x in col] == expected
        ref = self.reference_calculate(arrow_table_of(data), fs)
        assert [float(x) for x in col] == [float(x) for x in ref.column("v__ffill").to_pylist()]

    # -- NaN in order_by and in the source -----------------------------------

    def test_nan_orders_before_none(self) -> None:
        """order_by [None, NaN, 1.0]: the reference puts NaN before None; a framework holding NaN as null ties them."""
        table = TypedTestData(
            {
                "g": (DataType.STRING, ["g"] * 3),
                "o": (DataType.DOUBLE, [None, float("nan"), 1.0]),
                "v": (DataType.INT64, [10, None, 30]),
            }
        )
        fs = make_feature_set("v__ffill", ["g"], "o")
        self._assert_nan_case(table, fs, "v__ffill", [10, 30, 30], [10, 10, 30])

    def test_nan_source_value_is_carried(self) -> None:
        """The reference carries a NaN value into the following null; a framework holding NaN as null treats it as null."""
        nan = float("nan")
        table = TypedTestData(
            {
                "g": (DataType.STRING, ["g"] * 3),
                "o": (DataType.INT64, [1, 2, 3]),
                "v": (DataType.DOUBLE, [1.0, nan, None]),
            }
        )
        fs = make_feature_set("v__ffill", ["g"], "o")

        self._assert_nan_case(table, fs, "v__ffill", [1.0, nan, nan], [1.0, 1.0, 1.0], approx=True)

    # -- Row-preserving semantics -------------------------------------------

    def test_original_row_order_preserved(self) -> None:
        """The passthrough ``id`` column must be unchanged in original row order."""
        fs = self._ffill_feature_set()
        result = calculate_with(self.implementation_class(), self.test_data, fs)
        ids = self.extract_column(result, "id")
        assert [int(v) for v in ids] == _FFILL_IDS, f"row order changed: {ids!r}"

    def test_source_column_unchanged(self) -> None:
        """The source ``value`` column must pass through unchanged (only nulls get a NEW column)."""
        fs = self._ffill_feature_set()
        result = calculate_with(self.implementation_class(), self.test_data, fs)
        src = self.extract_column(result, "value")
        assert_values_with_nulls(src, _FFILL_VALUES, cast=float, approx=True)

    # -- Option-based configuration -----------------------------------------

    def test_option_based_ffill(self) -> None:
        """Option-based configuration (no string pattern) produces the same result."""
        feature = Feature(
            "value__ffill",
            options=Options(
                context={
                    "in_features": "value",
                    "partition_by": ["region"],
                    "order_by": "ts",
                }
            ),
        )
        fs = FeatureSet()
        fs.add(feature)
        result = calculate_with(self.implementation_class(), self.test_data, fs)
        col = self.extract_column(result, "value__ffill")
        assert_values_with_nulls(col, EXPECTED_FFILL, cast=float, approx=True)

    # -- Cross-framework comparison -----------------------------------------

    def test_cross_framework_partitioned(self) -> None:
        """Compare partition-aware ffill against the kit reference.

        Threads ``partition_by`` / ``order_by`` through BOTH the framework call
        and the reference call so the reference also fills per partition.
        """
        self._compare_with_reference(
            "value__ffill",
            partition_by=["region"],
            order_by="ts",
        )

    def test_cross_framework_whole_table(self) -> None:
        """Compare whole-table ffill (no partition) against the kit reference."""
        self._compare_with_reference(
            "value__ffill",
            partition_by=[],
            order_by="ts",
        )

    # -- InputValidationTestMixin configuration ---------------------------------

    @classmethod
    def input_validation_cases(cls) -> dict[str, Any]:
        missing_value_data = TypedTestData(
            {
                "id": (DataType.INT64, _FFILL_IDS),
                "region": (DataType.STRING, _FFILL_REGIONS),
                "ts": (DataType.TIMESTAMP_MICROS_TZ, _FFILL_TIMESTAMPS),
            }
        )
        return {
            "multi_column_in_features": InputValidationCase(
                "bad_multi_col",
                {"in_features": ["value", "other_value"], "partition_by": ["region"], "order_by": "ts"},
                "at most 1",
            ),
            "missing_source_column": InputValidationCase(
                "value__ffill",
                {"partition_by": ["region"], "order_by": "ts"},
                "Source column 'value' is not present",
                data=missing_value_data,
            ),
            "empty_partition_by": None,
            "missing_partition_by_column": InputValidationCase(
                "value__ffill",
                {"partition_by": ["no_such_col"], "order_by": "ts"},
                "partition_by 'no_such_col' is not present",
            ),
            "missing_order_by_column": InputValidationCase(
                "value__ffill",
                {"partition_by": ["region"], "order_by": "no_such_col"},
                "order_by 'no_such_col' is not present",
            ),
        }
