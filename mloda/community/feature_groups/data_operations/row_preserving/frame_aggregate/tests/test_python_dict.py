"""Tests for PythonDict frame aggregate implementation.

Uses the unified FrameAggregateTestBase.
"""

from __future__ import annotations

from typing import Any

import pytest
from mloda.user import DataType, Options

from mloda.community.feature_groups.data_operations.row_preserving.frame_aggregate.base import (
    FrameAggregateFeatureGroup,
)
from mloda.community.feature_groups.data_operations.row_preserving.frame_aggregate.python_dict_frame_aggregate import (
    PythonDictFrameAggregate,
)
from mloda.testing.feature_groups.data_operations.helpers import calculate_with, make_feature_set
from mloda.testing.feature_groups.data_operations.mixins.capability import CapabilityHookTestMixin
from mloda.testing.feature_groups.data_operations.mixins.frameworks import PythonDictTestMixin
from mloda.testing.feature_groups.data_operations.row_preserving.frame_aggregate.frame_aggregate import (
    FrameAggregateTestBase,
    time_frame_options,
)
from mloda.testing.feature_groups.data_operations.row_preserving.frame_aggregate.reference import (
    reference_frame_aggregate,
)
from mloda.testing.typed_data import TypedTestData


class TestPythonDictFrameAggregate(CapabilityHookTestMixin, PythonDictTestMixin, FrameAggregateTestBase):
    """Unified tests inherited from the base class."""

    @classmethod
    def implementation_class(cls) -> Any:
        return PythonDictFrameAggregate

    @classmethod
    def capability_supported(cls) -> tuple[tuple[str, Options], ...]:
        return (
            ("value_time_frame", time_frame_options("month")),
            ("value__median_rolling_3", Options()),
        )


class TestFrameTimeWindowNanoseconds:
    """pandas nanosecond Timestamps keep their nanoseconds at the window bound, in PythonDict and the reference."""

    @pytest.mark.parametrize("compute", ["python_dict", "reference"])
    @pytest.mark.parametrize(
        "unit, tz, current",
        [
            pytest.param("day", None, "2023-01-02 12:00:00.000000500", id="naive_day"),
            pytest.param("hour", "UTC", "2023-01-02 12:00:00.000000500", id="aware_hour"),
        ],
    )
    def test_rows_one_nanosecond_either_side_of_the_bound(
        self, compute: str, unit: str, tz: str | None, current: str
    ) -> None:
        pytest.importorskip("pandas")
        pa = pytest.importorskip("pyarrow")

        end = pa.scalar(current).cast(pa.timestamp("ns")).value
        bound = end - {"day": 86_400, "hour": 3_600}[unit] * 10**9
        table = pa.table(
            {
                "region": ["A"] * 4,
                "ts": pa.array([bound - 1, bound, bound + 1, end], type=pa.timestamp("ns", tz)),
                "value": [1, 10, 100, 1000],
            }
        )
        name = f"value__sum_1_{unit}_window"
        fs = make_feature_set(name, ["region"], "ts")

        if compute == "reference":
            result = reference_frame_aggregate(FrameAggregateFeatureGroup, table, fs).column(name).to_pylist()
        else:
            result = calculate_with(PythonDictFrameAggregate, table.to_pydict(), fs)[name]

        # The last window starts at `bound`, left-open: only bound + 1 ns and the row itself are inside.
        assert result == [1, 11, 111, 1100]


class TestPythonDictAllNoneOrderByTimeWindow:
    """An all-None order_by column has no kind to judge in a time window."""

    def test_each_row_computes_its_own_value(self) -> None:
        """A 1-day window over an all-None order_by gives each row its own value."""
        data: dict[str, list[Any]] = {"region": ["A", "A"], "ts": [None, None], "value": [1, 10]}
        fs = make_feature_set("value__sum_1_day_window", ["region"], "ts")

        result = calculate_with(PythonDictFrameAggregate, data, fs)

        assert result["value__sum_1_day_window"] == [1, 10]


class TestPythonDictNanPartitionKeyGrouping:
    """A NaN partition-key value must group with itself, not split into singletons.

    ``PythonDictFrameAggregate._compute_frame`` builds the group key as
    ``tuple(col[i] for col in partition_cols)`` (python_dict_frame_aggregate.py
    line 126). Two rows that both carry ``float('nan')`` in a partition
    column compare unequal (``nan != nan``), so the dict splits them into
    separate one-row groups/windows instead of one shared partition.

    Note: this operation's cross-framework test reference,
    ``reference_frame_aggregate`` (row_preserving/frame_aggregate/reference.py),
    is pure Python and groups NaN keys together. This test additionally asks
    PyArrow's own ``Table.group_by()`` directly which rows it considers one
    partition (the live, ground-truth grouping fact), and derives the expected
    windowed sum from that.
    """

    def test_nan_partition_rows_share_one_group_matches_pyarrow_group_by(self) -> None:
        from mloda.testing.feature_groups.data_operations.helpers import (
            assert_pyarrow_groups_rows_together,
            extract_column,
            make_feature_set,
        )

        typed = TypedTestData(
            {
                "grp": (DataType.DOUBLE, [float("nan"), float("nan"), 1.0, 2.0]),
                "ts": (DataType.INT64, [1, 2, 3, 4]),
                "val": (DataType.DOUBLE, [10.0, 20.0, 100.0, 200.0]),
            }
        )
        data = typed.to_python_dict()
        fs = make_feature_set("val__expanding_sum", ["grp"], order_by="ts")
        result = calculate_with(PythonDictFrameAggregate, data, fs)
        result_col = extract_column(result, "val__expanding_sum")

        # Row 1 (ts=2, val=20.0) is second (by ts) in the shared NaN partition PyArrow
        # reports above, so its expanding sum must include row 0's value too: 10.0 + 20.0 = 30.0.
        assert result_col[1] == 30.0, (
            f"expected row 1's expanding sum to include both NaN-partition rows (10.0 + 20.0 = "
            f"30.0, matching PyArrow's own group_by()), got {result_col[1]!r} (PythonDict split "
            "the NaN rows into separate one-row groups)"
        )

        assert_pyarrow_groups_rows_together(data["grp"])


class TestPythonDictMinMaxSkipsNan:
    """min/max must skip NaN values within a window, matching the PyArrow oracle."""

    @staticmethod
    def _expanding_via(agg_type: str) -> tuple[list[Any], Any]:
        pa = pytest.importorskip("pyarrow")
        pc = pytest.importorskip("pyarrow.compute")

        from mloda.testing.feature_groups.data_operations.helpers import extract_column, make_feature_set

        typed = TypedTestData(
            {
                "grp": (DataType.STRING, ["A", "A", "A"]),
                "ts": (DataType.INT64, [1, 2, 3]),
                "val": (DataType.DOUBLE, [float("nan"), 1.0, 3.0]),
            }
        )
        data = typed.to_python_dict()
        fs = make_feature_set(f"val__expanding_{agg_type}", ["grp"], order_by="ts")
        result = calculate_with(PythonDictFrameAggregate, data, fs)
        result_col = extract_column(result, f"val__expanding_{agg_type}")

        pa_func = pc.min if agg_type == "min" else pc.max
        oracle_last = pa_func(pa.array([1.0, 3.0], type=pa.float64())).as_py()
        return result_col, oracle_last

    def test_expanding_min_skips_nan_matches_pyarrow_oracle(self) -> None:
        result_col, oracle_last = self._expanding_via("min")
        assert oracle_last == 1.0, f"expected PyArrow's pc.min to skip NaN and be 1.0, got {oracle_last!r}"
        assert result_col[-1] == oracle_last, (
            f"PythonDict expanding min at the last row = {result_col[-1]!r}, expected {oracle_last!r}"
        )

    def test_expanding_max_skips_nan_matches_pyarrow_oracle(self) -> None:
        result_col, oracle_last = self._expanding_via("max")
        assert oracle_last == 3.0, f"expected PyArrow's pc.max to skip NaN and be 3.0, got {oracle_last!r}"
        assert result_col[-1] == oracle_last, (
            f"PythonDict expanding max at the last row = {result_col[-1]!r}, expected {oracle_last!r}"
        )


class TestPythonDictFrameAggregateNanOrderBySortsLast:
    """DEFECT D: a NaN ``order_by`` value must sort nulls-last within its partition.

    ``_compute_frame``'s inline sort (``rows.sort(key=lambda t: (t[1] is None, t[1] if
    t[1] is not None else 0))``) still compares a NaN order value against real values with
    ``<`` inside the ``else`` branch: for a datetime ``order_by`` that raises ``TypeError``
    outright, and for a numeric ``order_by`` it silently sorts the group wrong (NaN sorts as
    if it were 0) so the rolling window is computed over the wrong rows. Every sibling
    PythonDict backend in this operation family already routes through the shared
    ``partition_sort_key`` instead; this file's extraction left the old inline sort behind.
    """

    def test_numeric_order_by_with_nan_produces_nulls_last_windows(self) -> None:
        data: dict[str, list[Any]] = {"grp": [1, 1, 1], "ord": [1.0, float("nan"), 3.0], "v": [10, 20, 30]}
        result = PythonDictFrameAggregate._compute_frame(data, "f", "v", [], "ord", "sum", "rolling", frame_size=2)
        assert result["f"] == [10.0, 50.0, 40.0], (
            f"expected nulls-last order (1.0, 3.0, nan) to give rolling-2 sums [10.0, 50.0, 40.0], got {result['f']!r}"
        )

    def test_datetime_order_by_with_nan_does_not_raise(self) -> None:
        from datetime import datetime, timezone

        u = timezone.utc
        data: dict[str, list[Any]] = {
            "grp": [1, 1, 1],
            "ord": [datetime(2023, 1, 1, tzinfo=u), float("nan"), datetime(2023, 1, 3, tzinfo=u)],
            "v": [10, 20, 30],
        }
        result = PythonDictFrameAggregate._compute_frame(data, "f", "v", [], "ord", "sum", "rolling", frame_size=2)
        assert result["f"] == [10, 50, 40], (
            f"expected nulls-last order (Jan 1, Jan 3, nan) to give rolling-2 sums [10, 50, "
            f"40] without raising, got {result['f']!r}"
        )
