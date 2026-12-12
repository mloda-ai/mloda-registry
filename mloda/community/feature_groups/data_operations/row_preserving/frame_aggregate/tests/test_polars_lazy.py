"""Tests for Polars lazy frame aggregate implementation.

Uses the unified FrameAggregateTestBase.
"""

from __future__ import annotations

from datetime import date, datetime, timedelta, timezone
from typing import Any
from zoneinfo import ZoneInfo

import pytest

pytest.importorskip("polars")

from mloda.user import DataType, Options

from mloda.community.feature_groups.data_operations.row_preserving.frame_aggregate.polars_lazy_frame_aggregate import (
    PolarsLazyFrameAggregate,
)
from mloda.testing.feature_groups.data_operations.helpers import (
    arrow_table_of,
    calculate_with,
    feature_set_for,
    make_feature_set,
)
from mloda.testing.feature_groups.data_operations.helpers import extract_column as _extract_column
from mloda.testing.feature_groups.data_operations.mixins.capability import CapabilityHookTestMixin
from mloda.testing.feature_groups.data_operations.mixins.frameworks import PolarsLazyTestMixin
from mloda.testing.feature_groups.data_operations.row_preserving.frame_aggregate.frame_aggregate import (
    FrameAggregateTestBase,
    config_frame_options,
    time_frame_options,
)
from mloda.testing.typed_data import TypedTestData


class TestPolarsLazyFrameAggregate(CapabilityHookTestMixin, PolarsLazyTestMixin, FrameAggregateTestBase):
    """Unified tests inherited from the base class."""

    @classmethod
    def implementation_class(cls) -> Any:
        return PolarsLazyFrameAggregate

    @classmethod
    def supports_null_order_in_time_window(cls) -> bool:
        # polars rolling_*_by(ts) panics on null timestamps in the order_by column.
        return False

    @classmethod
    def time_rule_rejected_cases(cls) -> frozenset[str]:
        # rolling_*_by never moves a window start back, and polars cannot hold a +05:30 offset.
        # A repeated earlier/later knob whose bound lands in a repeated hour is refused too.
        return frozenset(
            {
                "starts_back_bound_in_gap",
                "starts_back_source_in_repeated_hour",
                "fixed_offset_day",
                "fixed_offset_month",
                "fixed_offset_month_start",
                "repeated_earlier_bound_in_repeated_hour",
                "months_back_into_repeated_hour_later",
                "repeated_later_bound_in_repeated_hour",
                "repeated_later_on_a_thirty_minute_dst_shift",
            }
        )

    @classmethod
    def capability_supported(cls) -> tuple[tuple[str, Options], ...]:
        return (
            ("value__median_rolling_3", Options()),
            ("value__std_rolling_3", Options()),
            ("value__var_rolling_3", Options()),
            ("value__median_7_day_window", Options()),
            ("value_time_frame", time_frame_options("month")),
            ("value_time_frame", time_frame_options("month", {"month_end": "raise"})),
            *(("value_frame", config_frame_options(t, "rolling")) for t in ("std", "var", "median")),
        )

    @classmethod
    def capability_unsupported(cls) -> tuple[tuple[str, Options], ...]:
        return (
            ("value__cumstd", Options()),
            ("value__cumvar", Options()),
            ("value__cummedian", Options()),
            ("value__expanding_std", Options()),
            ("value__expanding_var", Options()),
            ("value__expanding_median", Options()),
            *(
                ("value_frame", config_frame_options(t, ft))
                for t in ("std", "var", "median")
                for ft in ("cumulative", "expanding")
            ),
        )

    def test_stepping_back_window_without_partition_is_rejected(self) -> None:
        """With partition_by=[] the global window start steps back, so polars rejects it naming 'ts' and the zone."""
        ny = ZoneInfo("America/New_York")
        stamps = ["2023-03-12 07:10", "2023-03-12 07:40", "2023-03-13 06:30", "2023-03-13 07:00"]
        table = TypedTestData(
            {
                "region": (DataType.STRING, ["A"] * 4),
                "ts": (
                    DataType.TIMESTAMP_MICROS_TZ,
                    [datetime.fromisoformat(t).replace(tzinfo=timezone.utc).astimezone(ny) for t in stamps],
                ),
                "value": (DataType.INT64, [1, 10, 100, 1000]),
            }
        )
        fs = make_feature_set("value__sum_1_day_window", [], "ts")

        with pytest.raises(ValueError) as exc:
            calculate_with(self.implementation_class(), self.create_test_data(table), fs)
        assert "'ts'" in str(exc.value)
        assert "America/New_York" in str(exc.value)

    def test_large_partition_on_a_fine_stamp_grid_is_rejected(self) -> None:
        """A partition over 1000 rows with microsecond stamps could lose a window row to the tie offset: rejected."""
        base = datetime(2023, 1, 1, 12, 0, 0, tzinfo=timezone.utc)
        rows = 1500
        stamps = [base + timedelta(microseconds=1)] + [base + timedelta(seconds=1)] * rows
        table = TypedTestData(
            {
                "region": (DataType.STRING, ["A"] * (rows + 1)),
                "ts": (DataType.TIMESTAMP_MICROS_TZ, stamps),
                "value": (DataType.INT64, [1] * (rows + 1)),
            }
        )
        fs = make_feature_set("value__sum_1_second_window", ["region"], "ts")

        with pytest.raises(ValueError) as exc:
            calculate_with(self.implementation_class(), self.create_test_data(table), fs)
        assert "'ts'" in str(exc.value)

    def test_large_partition_on_whole_second_stamps_matches_reference(self) -> None:
        """The same row count on whole-second stamps is on a coarse grid, so polars computes it exactly."""
        base = datetime(2023, 1, 1, 12, 0, 0, tzinfo=timezone.utc)
        rows = 1100
        table = TypedTestData(
            {
                "region": (DataType.STRING, ["A"] * rows),
                "ts": (DataType.TIMESTAMP_MICROS_TZ, [base + timedelta(seconds=i // 2) for i in range(rows)]),
                "value": (DataType.INT64, list(range(rows))),
            }
        )
        feature_name = "value__sum_3_second_window"
        fs = make_feature_set(feature_name, ["region"], "ts")

        result = calculate_with(self.implementation_class(), self.create_test_data(table), fs)
        ref = self.reference_calculate(arrow_table_of(table), fs)

        assert self.extract_column(result, feature_name) == _extract_column(ref, feature_name)

    def test_interleaved_partitions_whose_global_window_start_steps_back(self) -> None:
        """Per partition the 1-day window start never steps back, so polars computes it and matches the reference."""
        ny = ZoneInfo("America/New_York")
        # Globally sorted, the third row's start (03-12 07:30Z) is later than the fourth's (07:00Z); within A and B it rises.
        stamps = ["2023-03-12 07:10", "2023-03-12 07:40", "2023-03-13 06:30", "2023-03-13 07:00"]
        table = TypedTestData(
            {
                "region": (DataType.STRING, ["A", "B", "A", "B"]),
                "ts": (
                    DataType.TIMESTAMP_MICROS_TZ,
                    [datetime.fromisoformat(t).replace(tzinfo=timezone.utc).astimezone(ny) for t in stamps],
                ),
                "value": (DataType.INT64, [1, 10, 100, 1000]),
            }
        )
        feature_name = "value__sum_1_day_window"
        fs = make_feature_set(feature_name, ["region"], "ts")

        result = calculate_with(self.implementation_class(), self.create_test_data(table), fs)
        ref = self.reference_calculate(arrow_table_of(table), fs)

        assert self.extract_column(result, feature_name) == [1, 10, 100, 1010]
        assert self.extract_column(result, feature_name) == _extract_column(ref, feature_name)

    def _date_month_end_raise(self, days: list[date]) -> tuple[Any, str, Any]:
        table = TypedTestData(
            {
                "region": (DataType.STRING, ["A"] * len(days)),
                "ts": (DataType.DATE, days),
                "value": (DataType.INT64, [10**i for i in range(len(days))]),
            }
        )
        feature_name = "value__sum_1_month_window"
        options = Options(
            group={"time_rule": {"month_end": "raise"}}, context={"partition_by": ["region"], "order_by": "ts"}
        )
        return table, feature_name, feature_set_for(feature_name, options)

    def test_date_month_window_with_month_end_raise_matches_reference(self) -> None:
        """A month window over a Date column with month_end="raise" matches the reference when no day is missing."""
        table, feature_name, fs = self._date_month_end_raise([date(2023, 1, 28), date(2023, 2, 28), date(2023, 3, 28)])

        result = calculate_with(self.implementation_class(), self.create_test_data(table), fs)
        ref = self.reference_calculate(arrow_table_of(table), fs)

        assert self.extract_column(result, feature_name) == _extract_column(ref, feature_name)

    def test_date_month_window_with_month_end_raise_rejects_a_missing_day(self) -> None:
        """A Date row whose day does not exist a month earlier raises a ValueError, not a polars error."""
        table, _, fs = self._date_month_end_raise([date(2023, 1, 31), date(2023, 3, 31)])

        with pytest.raises(ValueError):
            calculate_with(self.implementation_class(), self.create_test_data(table), fs)
