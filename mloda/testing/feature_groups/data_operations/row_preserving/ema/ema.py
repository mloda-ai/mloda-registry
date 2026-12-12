"""Shared test bases, dedicated fixture, and pinned expected values for EMA tests.

``ema`` computes an exponential moving average (exponential decay) of a value
column over time. Within each partition, rows are sorted by an ``order_by``
(time) column ascending, then an exponentially weighted mean is accumulated:

    ema[i] = alpha * x[i] + (1 - alpha) * ema[i-1]

with ``alpha = 2 / (span + 1)``, ``adjust=False``, and nulls SKIPPED in the
recurrence (a null input leaves the running ema unchanged and produces a NULL
output for that row). The first non-null seeds the recurrence. The operation is
ROW-PRESERVING: the result has the same rows in the same original order as the
input, with one new ``{col}__ema_{span}`` column appended.

Feature naming: ``{col}__ema_{span}`` where ``span`` is a positive integer
(e.g. ``value__ema_2``, ``value__ema_3``). The span is passed DIRECTLY to the
underlying library (pandas ``ewm(span=...)`` / polars ``ewm_mean(span=...)``);
backends must NOT pre-convert to alpha -- each library performs the identical
``span -> alpha`` mapping internally.

Null rules (pinned and empirically verified):

- A null input row produces a NULL output row.
- Leading nulls (before the first non-null in time order) produce NULL.
- An interior null is SKIPPED in the recurrence: the next non-null uses the
  prior ema, not a reset.
- Trailing nulls produce NULL.

A kit reference (``reference_ema``) exists, but the backend value tests assert the BACKEND against
the PINNED literals (single home: ``ema/pinning_rows.py``), computed offline from the canonical pandas
formula, so the backend assertion runs before the reference half, which is checked against the same
literals and skips without pyarrow. The pandas <-> polars span-form agreement was verified empirically
(elementwise, null-aware, within 1e-9) before pinning.

Backends:

- pandas + polars-lazy compute EMA natively (value tests via ``EmaTestBase``).
- pyarrow, duckdb, sqlite have no native exponentially weighted compute and a
  recursive Python emulation is forbidden by the CFW-backend rule, so they ship
  NO backend at all (the absence convention). There are no per-backend reject
  test bases here.

Fixture row layout (12 rows, two interleaved partitions A / B in ROW order;
``id`` is the passthrough row-order witness). Per-partition TIME order differs
from ROW order so sorting actually matters, and all 12 timestamps are GLOBALLY
UNIQUE so SQL backends get a deterministic whole-table sort::

    id | region | ts hour | value | role (in partition TIME order)
    ---+--------+---------+-------+-----------------------------------------
    0  | A      | 02:00   | 2.0   | A time-rank 2 (recur: after 1.0)
    1  | B      | 07:00   | 10.0  | B time-rank 1 (first non-null / seed)
    2  | A      | 00:00   | None  | A time-rank 0 (leading null)
    3  | B      | 09:00   | None  | B time-rank 3 (interior null, skipped)
    4  | A      | 04:00   | 4.0   | A time-rank 4 (recur: after 2.0)
    5  | B      | 06:00   | None  | B time-rank 0 (leading null)
    6  | A      | 01:00   | 1.0   | A time-rank 1 (first non-null / seed)
    7  | B      | 11:00   | None  | B time-rank 5 (trailing null)
    8  | A      | 05:00   | None  | A time-rank 5 (trailing null)
    9  | B      | 08:00   | 20.0  | B time-rank 2 (recur: after 10.0)
    10 | A      | 03:00   | None  | A time-rank 3 (interior null, skipped)
    11 | B      | 10:00   | 40.0  | B time-rank 4 (recur: after 20.0)

    Per-partition TIME order (by ts ascending), values in that order:
      A: id2(None) id6(1.0) id0(2.0) id10(None) id4(4.0) id8(None)
      B: id5(None) id1(10.0) id9(20.0) id3(None) id11(40.0) id7(None)
    Each partition: leading null, seed, recur, interior-null-skipped, recur,
    trailing null -- so the recurrence accumulates visible depth in BOTH.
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
from mloda.testing.feature_groups.data_operations.row_preserving.ema.pinning_rows import (
    EMA_IDS,
    EMA_PINNING,
    EMA_REGIONS,
    EMA_TIMESTAMPS,
    EMA_VALUES,
    EXPECTED_EMA_SPAN2,
    EXPECTED_EMA_SPAN3,
    EXPECTED_EMA_WHOLE_SPAN2,
    EXPECTED_EMA_WHOLE_SPAN3,
)
from mloda.testing.typed_data import TypedTestData

_U = timezone.utc

if TYPE_CHECKING:
    import pyarrow as pa


# ---------------------------------------------------------------------------
# Dedicated 12-row fixture (UTC timestamps, two interleaved partitions)
# ---------------------------------------------------------------------------


def _create_ema_data() -> TypedTestData:
    """Create the typed data used by every EMA test."""
    return TypedTestData(
        {
            "id": (DataType.INT64, EMA_IDS),
            "region": (DataType.STRING, EMA_REGIONS),
            "ts": (DataType.TIMESTAMP_MICROS_TZ, EMA_TIMESTAMPS),
            "value": (DataType.DOUBLE, EMA_VALUES),
        }
    )


# ---------------------------------------------------------------------------
# Value / semantics test base (COMPUTE backends only: pandas, polars-lazy)
# ---------------------------------------------------------------------------


class EmaTestBase(
    PinnedRowTestMixin,
    InputValidationTestMixin,
    OutputContractTestMixin,
    ReservedColumnsTestMixin,
    ResultTypeTestMixin,
    DataOpsTestBase,
):
    """Reusable test base for EMA on backends that compute it NATIVELY.

    Subclasses combine this with a framework mixin (``PandasTestMixin``,
    ``PolarsLazyTestMixin``) and a one-liner ``implementation_class``
    classmethod returning the framework-specific feature group.

    Every value test asserts the backend against PINNED literals and then checks the kit reference
    reproduces them, so this base is used ONLY by backends that actually support EMA. Unsupported
    backends (pyarrow, duckdb, sqlite) ship no backend at all (absence), so there is no value-test base
    for them here.
    """

    @classmethod
    def pinning_table(cls) -> PinningTable:
        return EMA_PINNING

    @classmethod
    def pinned_divergences(cls) -> Mapping[str, Mapping[str, list[Any]]]:
        if not cls.framework_nan_is_null():
            return {}
        # The framework holds NaN as null: partition keys merge (EMA state shared across reference partitions),
        # NaN and None tie in order_by, and a NaN source value is null instead of propagating through the recurrence.
        return cls.served_pins(
            {
                "14-partition_keys-v__ema_3": {"v__ema_3": [2.0, 3.0, 4.5, 6.25]},
                "8-order_tiers-v__ema_3": {"v__ema_3": [3.0, 4.5, 4.0]},
                "12-nan-v__ema_2": {"v__ema_2": [10.0, None, 23.333333333333336, None, 41.11111111111111]},
            }
        )

    # -- OutputContractTestMixin configuration ----------------------------------

    def output_contract_feature_set(self) -> FeatureSet:
        return self._ema_feature_set(2)

    # -- ResultTypeTestMixin configuration --------------------------------------

    @classmethod
    def result_type_cases(cls) -> dict[str, FeatureSet]:
        return {"ema": make_feature_set("value__ema_2", partition_by=["region"], order_by="ts")}

    @classmethod
    def result_type_twin_options(cls) -> dict[str, Options]:
        """The case reruns under a second ``partition_by``: the name binds the op, so no other option set exists."""
        return {"ema": Options(context={"partition_by": ["id"]})}

    # -- ReservedColumnsTestMixin configuration --------------------------------

    @classmethod
    def reserved_columns_feature_name(cls) -> str:
        return "value__ema_2"

    @classmethod
    def reserved_columns_order_by(cls) -> str | None:
        return "ts"

    @classmethod
    def reserved_columns_helper_names(cls) -> set[str]:
        return {"__mloda_rn__"}

    @classmethod
    def reference_calculate(cls, table: pa.Table, features: Any) -> Any:
        """Run the kit reference function on the canonical table."""
        from mloda.testing.feature_groups.data_operations.row_preserving.ema.reference import reference_ema

        return reference_ema(cls.feature_group_class(), table, features)

    def _assert_reference_reproduces(self, fs: FeatureSet, name: str, expected: list[Any]) -> None:
        ref = self.reference_calculate(arrow_table_of(self.source_data()), fs)
        assert_values_with_nulls(ref.column(name).to_pylist(), expected, cast=float, approx=True)

    # -- Setup: use the dedicated 12-row EMA fixture ------------------------

    @classmethod
    def source_data(cls) -> TypedTestData:
        return _create_ema_data()

    # -- Helpers ------------------------------------------------------------

    def _ema_feature_set(self, span: int) -> FeatureSet:
        return make_feature_set(f"value__ema_{span}", partition_by=["region"], order_by="ts")

    # -- Core per-partition value tests -------------------------------------

    def test_ema_span2_per_partition(self) -> None:
        """Per-partition EMA span=2 matches pinned EXPECTED_EMA_SPAN2."""
        fs = self._ema_feature_set(2)
        result = calculate_with(self.implementation_class(), self.test_data, fs)
        assert isinstance(result, self.get_expected_type())
        col = self.extract_column(result, "value__ema_2")
        assert_values_with_nulls(col, EXPECTED_EMA_SPAN2, cast=float, approx=True)
        self._assert_reference_reproduces(fs, "value__ema_2", EXPECTED_EMA_SPAN2)

    def test_ema_span3_per_partition(self) -> None:
        """Per-partition EMA span=3 matches pinned EXPECTED_EMA_SPAN3."""
        fs = self._ema_feature_set(3)
        result = calculate_with(self.implementation_class(), self.test_data, fs)
        col = self.extract_column(result, "value__ema_3")
        assert_values_with_nulls(col, EXPECTED_EMA_SPAN3, cast=float, approx=True)
        self._assert_reference_reproduces(fs, "value__ema_3", EXPECTED_EMA_SPAN3)

    def test_ema_whole_table_span2(self) -> None:
        """With order_by only (no partition), EMA treats the whole table as one group."""
        fs = make_feature_set("value__ema_2", order_by="ts")
        result = calculate_with(self.implementation_class(), self.test_data, fs)
        col = self.extract_column(result, "value__ema_2")
        assert_values_with_nulls(col, EXPECTED_EMA_WHOLE_SPAN2, cast=float, approx=True)
        self._assert_reference_reproduces(fs, "value__ema_2", EXPECTED_EMA_WHOLE_SPAN2)

    def test_ema_whole_table_span3(self) -> None:
        """Whole-table EMA span=3 matches pinned EXPECTED_EMA_WHOLE_SPAN3."""
        fs = make_feature_set("value__ema_3", order_by="ts")
        result = calculate_with(self.implementation_class(), self.test_data, fs)
        col = self.extract_column(result, "value__ema_3")
        assert_values_with_nulls(col, EXPECTED_EMA_WHOLE_SPAN3, cast=float, approx=True)
        self._assert_reference_reproduces(fs, "value__ema_3", EXPECTED_EMA_WHOLE_SPAN3)

    def test_partition_aware_differs_from_whole_table(self) -> None:
        """Partition-aware EMA must NOT equal the whole-table EMA.

        Catches partition bleed: a backend that ignores ``partition_by`` would
        produce ``EXPECTED_EMA_WHOLE_SPAN2`` instead.
        """
        fs = self._ema_feature_set(2)
        result = calculate_with(self.implementation_class(), self.test_data, fs)
        col = self.extract_column(result, "value__ema_2")
        normalized = [None if v is None else float(v) for v in col]
        # Per-partition pinned values match.
        for i, (a, e) in enumerate(zip(normalized, EXPECTED_EMA_SPAN2)):
            if e is None:
                assert a is None, f"row {i}: expected None, got {a!r}"
            else:
                assert a == pytest.approx(e), f"row {i}: {a!r} != {e!r}"
        # And the result is NOT the whole-table answer (differs at rows 1, 9, 11).
        assert normalized != EXPECTED_EMA_WHOLE_SPAN2, "EMA bled across partitions (partition_by ignored)"

    # -- Null semantics -----------------------------------------------------

    def test_leading_null_produces_null(self) -> None:
        """Leading nulls (before the first non-null in time order) stay NULL.

        Row 2 is A's earliest timestamp (00:00) and is null -> NULL.
        Row 5 is B's earliest timestamp (06:00) and is null -> NULL.
        """
        fs = self._ema_feature_set(2)
        result = calculate_with(self.implementation_class(), self.test_data, fs)
        col = self.extract_column(result, "value__ema_2")
        assert col[2] is None, f"row 2 (A leading null) must be None, got {col[2]!r}"
        assert col[5] is None, f"row 5 (B leading null) must be None, got {col[5]!r}"

    def test_interior_null_skipped_in_recurrence(self) -> None:
        """An interior null is NULL in output AND skipped in the recurrence.

        For A (time order 1.0, 2.0, [null at 03:00], 4.0): the null row 10 is
        NULL, and the next non-null (row 4, value 4.0) uses the ema accumulated
        through 2.0 -- NOT a reset. EXPECTED_EMA_SPAN2[4] == 3.2222... encodes
        exactly that "next value uses prior ema across the skipped null".
        """
        fs = self._ema_feature_set(2)
        result = calculate_with(self.implementation_class(), self.test_data, fs)
        col = self.extract_column(result, "value__ema_2")
        # Interior null rows are NULL.
        assert col[10] is None, f"row 10 (A interior null) must be None, got {col[10]!r}"
        assert col[3] is None, f"row 3 (B interior null) must be None, got {col[3]!r}"
        # The value AFTER the skipped null uses the prior ema, not a reset.
        assert float(col[4]) == pytest.approx(3.2222222222222223), f"row 4 should use prior ema, got {col[4]!r}"
        assert float(col[11]) == pytest.approx(32.22222222222222), f"row 11 should use prior ema, got {col[11]!r}"

    def test_trailing_null_produces_null(self) -> None:
        """Trailing nulls (after the last non-null in time order) stay NULL."""
        fs = self._ema_feature_set(2)
        result = calculate_with(self.implementation_class(), self.test_data, fs)
        col = self.extract_column(result, "value__ema_2")
        assert col[8] is None, f"row 8 (A trailing null) must be None, got {col[8]!r}"
        assert col[7] is None, f"row 7 (B trailing null) must be None, got {col[7]!r}"

    def test_seed_is_first_non_null(self) -> None:
        """The first non-null in time order seeds the recurrence (ema == value)."""
        fs = self._ema_feature_set(2)
        result = calculate_with(self.implementation_class(), self.test_data, fs)
        col = self.extract_column(result, "value__ema_2")
        # A seed: row 6 (01:00) value 1.0 -> ema 1.0.
        assert float(col[6]) == pytest.approx(1.0), f"A seed row 6 should be 1.0, got {col[6]!r}"
        # B seed: row 1 (07:00) value 10.0 -> ema 10.0.
        assert float(col[1]) == pytest.approx(10.0), f"B seed row 1 should be 10.0, got {col[1]!r}"

    def test_tied_order_keeps_input_order(self) -> None:
        """Rows tied on order_by keep input order (the tie is deliberate; the kit reference ties the same way)."""
        data = TypedTestData(
            {
                "g": (DataType.STRING, ["a"] * 3),
                "t": (
                    DataType.TIMESTAMP_MICROS_TZ,
                    [datetime(2023, 1, 2, tzinfo=_U), datetime(2023, 1, 2, tzinfo=_U), datetime(2023, 1, 1, tzinfo=_U)],
                ),
                "v": (DataType.DOUBLE, [1.0, 2.0, 3.0]),
            }
        )
        fs = make_feature_set("v__ema_2", partition_by=["g"], order_by="t")
        result = calculate_with(self.implementation_class(), self.create_test_data(data), fs)
        col = self.extract_column(result, "v__ema_2")
        assert [float(x) for x in col] == pytest.approx([5 / 3, 17 / 9, 3.0])

    # -- NaN in order_by and in the source -----------------------------------

    def test_nan_orders_before_none(self) -> None:
        """order_by [None, NaN, 1.0]: the reference puts NaN before None; a framework holding NaN as null ties them."""
        table = TypedTestData(
            {
                "g": (DataType.STRING, ["g"] * 3),
                "o": (DataType.DOUBLE, [None, float("nan"), 1.0]),
                "v": (DataType.DOUBLE, [10.0, 20.0, 30.0]),
            }
        )
        fs = make_feature_set("v__ema_2", ["g"], "o")
        reference = [130 / 9, 70 / 3, 30.0]
        tied = [50 / 3, 170 / 9, 30.0]

        self._assert_nan_case(table, fs, "v__ema_2", reference, tied, approx=True)

    def test_nan_source_value_propagates(self) -> None:
        """The reference lets a NaN input poison the state; a framework holding NaN as null treats it as null."""
        nan = float("nan")
        table = TypedTestData(
            {
                "g": (DataType.STRING, ["g"] * 5),
                "o": (DataType.INT64, [1, 2, 3, 4, 5]),
                "v": (DataType.DOUBLE, [10.0, nan, 30.0, None, 50.0]),
            }
        )
        fs = make_feature_set("v__ema_2", ["g"], "o")
        reference = [10.0, nan, nan, None, nan]
        as_null = [10.0, None, 70 / 3, None, 370 / 9]

        self._assert_nan_case(table, fs, "v__ema_2", reference, as_null, approx=True)

    # -- Row-preserving semantics -------------------------------------------

    def test_original_row_order_preserved(self) -> None:
        """The passthrough ``id`` column must be unchanged in original row order."""
        fs = self._ema_feature_set(2)
        result = calculate_with(self.implementation_class(), self.test_data, fs)
        ids = self.extract_column(result, "id")
        assert [int(v) for v in ids] == EMA_IDS, f"row order changed: {ids!r}"

    def test_source_column_unchanged(self) -> None:
        """The source ``value`` column must pass through unchanged."""
        fs = self._ema_feature_set(2)
        result = calculate_with(self.implementation_class(), self.test_data, fs)
        src = self.extract_column(result, "value")
        assert_values_with_nulls(src, EMA_VALUES, cast=float, approx=True)

    # -- Option-based configuration -----------------------------------------

    def test_option_based_ema(self) -> None:
        """Option-based configuration (no string pattern) produces the same result."""
        feature = Feature(
            "value__ema_2",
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
        col = self.extract_column(result, "value__ema_2")
        assert_values_with_nulls(col, EXPECTED_EMA_SPAN2, cast=float, approx=True)
        self._assert_reference_reproduces(fs, "value__ema_2", EXPECTED_EMA_SPAN2)

    # -- InputValidationTestMixin configuration ---------------------------------

    @classmethod
    def input_validation_cases(cls) -> dict[str, Any]:
        missing_value_data = TypedTestData(
            {
                "id": (DataType.INT64, EMA_IDS),
                "region": (DataType.STRING, EMA_REGIONS),
                "ts": (DataType.TIMESTAMP_MICROS_TZ, EMA_TIMESTAMPS),
            }
        )
        return {
            "multi_column_in_features": InputValidationCase(
                "bad_multi_col",
                {"in_features": ["value", "other_value"], "partition_by": ["region"], "order_by": "ts"},
                "at most 1",
            ),
            "missing_source_column": InputValidationCase(
                "value__ema_2",
                {"partition_by": ["region"], "order_by": "ts"},
                "Source column 'value' is not present",
                data=missing_value_data,
            ),
            "empty_partition_by": None,
            "missing_partition_by_column": InputValidationCase(
                "value__ema_2",
                {"partition_by": ["no_such_col"], "order_by": "ts"},
                "partition_by 'no_such_col' is not present",
            ),
            "missing_order_by_column": InputValidationCase(
                "value__ema_2",
                {"partition_by": ["region"], "order_by": "no_such_col"},
                "order_by 'no_such_col' is not present",
            ),
        }
