"""Tests for SQLite frame aggregate implementation.

Uses the unified FrameAggregateTestBase.
"""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any

import pyarrow as pa
import pytest
from mloda.provider import FeatureSet
from mloda.user import DataType, Feature, Options

from mloda.community.feature_groups.data_operations.row_preserving.frame_aggregate.sqlite_frame_aggregate import (
    SqliteFrameAggregate,
)
from mloda.testing.feature_groups.data_operations.helpers import arrow_table_of, calculate_with
from mloda.testing.feature_groups.data_operations.helpers import extract_column as _extract_column
from mloda.testing.feature_groups.data_operations.mixins.capability import CapabilityHookTestMixin
from mloda.testing.feature_groups.data_operations.mixins.frameworks import SqliteTestMixin, SqliteViewTestMixin
from mloda.testing.feature_groups.data_operations.row_preserving.frame_aggregate.frame_aggregate import (
    FrameAggregateTestBase,
    calendar_zone_case_ids,
    config_frame_options,
    time_frame_options,
)
from mloda.testing.typed_data import TypedTestData


class TestSqliteFrameAggregate(CapabilityHookTestMixin, SqliteTestMixin, FrameAggregateTestBase):
    """Unified tests inherited from the base class."""

    @classmethod
    def implementation_class(cls) -> Any:
        return SqliteFrameAggregate

    @classmethod
    def capability_supported(cls) -> tuple[tuple[str, Options], ...]:
        return (
            ("value_time_frame", time_frame_options("month", {"calendar_units": "fixed_length"})),
            ("value_time_frame", time_frame_options("year", {"calendar_units": "fixed_length"})),
            ("value__sum_rolling_3", Options()),
            ("value__avg_rolling_3", Options()),
            ("value__count_rolling_3", Options()),
            ("value__min_rolling_3", Options()),
            ("value__max_rolling_3", Options()),
            *(("value_frame", config_frame_options(t, "rolling")) for t in ("sum", "avg", "count", "min", "max")),
        )

    @classmethod
    def capability_unsupported(cls) -> tuple[tuple[str, Options], ...]:
        return (
            ("value_time_frame", time_frame_options("month")),
            ("value__median_rolling_3", Options()),
            ("value__std_rolling_3", Options()),
            ("value__var_rolling_3", Options()),
            ("value__cumstd", Options()),
            ("value__expanding_median", Options()),
            *(("value_frame", config_frame_options(t, "rolling")) for t in ("median", "std", "var")),
            # No frame_type axis: the resolved agg type alone decides.
            ("totally_unrelated", Options(context={"aggregation_type": "median"})),
        )

    @classmethod
    def time_rule_rejected_cases(cls) -> frozenset[str]:
        # SQLite has no zone database: a day or week on a named zone other than UTC is refused.
        return calendar_zone_case_ids()

    # -- Regression tests for PR #202 review bugs -----------------------------

    def test_sqlite_rejects_month_time_window_at_match_time(self) -> None:
        """SQLite rejects calendar month/year time windows (its calendar arithmetic diverges); fixed_length runs them."""
        options = Options(context={"partition_by": ["region"], "order_by": "ts"})
        group = self.feature_group_class()
        framework = self.compute_framework_class()
        assert not group.supports_compute_framework("value__sum_1_month_window", options, framework)
        assert not group.supports_compute_framework("value__sum_1_year_window", options, framework)
        fixed = Options(
            group={"time_rule": {"calendar_units": "fixed_length"}},
            context={"partition_by": ["region"], "order_by": "ts"},
        )
        assert group.supports_compute_framework("value__sum_1_month_window", fixed, framework)
        # day/week still match
        assert group.supports_compute_framework("value__sum_3_day_window", options, framework)
        assert group.supports_compute_framework("value__sum_1_week_window", options, framework)

    def test_month_window_is_rejected_when_accepts_is_bypassed(self) -> None:
        """A month window on a naive column, past the zone guard, raises instead of using SQLite's month rollover."""
        table = TypedTestData(
            {
                "region": (DataType.STRING, ["A"]),
                "ts": (DataType.TIMESTAMP_MICROS, [datetime(2023, 3, 31)]),
                "value": (DataType.INT64, [1]),
            }
        )
        fs = FeatureSet()
        fs.add(
            Feature(
                "value__sum_1_month_window", options=Options(context={"partition_by": ["region"], "order_by": "ts"})
            )
        )
        with pytest.raises(ValueError, match="time:month"):
            calculate_with(self.implementation_class(), self.create_test_data(table), fs)

    def test_sqlite_second_window_preserves_subsecond_precision(self) -> None:
        """3-second window should respect sub-second precision.

        Row 0 at 12:00:00.000 is 3.5s before row 1 at 12:00:03.500 and must be excluded.
        """
        table = TypedTestData(
            {
                "region": (DataType.STRING, ["A", "A"]),
                "ts": (
                    DataType.TIMESTAMP_MICROS_TZ,
                    [
                        datetime(2023, 1, 1, 12, 0, 0, 0, tzinfo=timezone.utc),
                        datetime(2023, 1, 1, 12, 0, 3, 500_000, tzinfo=timezone.utc),
                    ],
                ),
                "value": (DataType.INT64, [1, 2]),
            }
        )
        data = self.create_test_data(table)
        feature_name = "value__sum_3_second_window"
        feature = Feature(
            feature_name,
            options=Options(context={"partition_by": ["region"], "order_by": "ts"}),
        )
        fs = FeatureSet()
        fs.add(feature)
        result = calculate_with(self.implementation_class(), data, fs)
        ref = self.reference_calculate(arrow_table_of(table), fs)
        result_col = self.extract_column(result, feature_name)
        ref_col = _extract_column(ref, feature_name)
        assert result_col == ref_col, f"got {result_col}, expected {ref_col}"

    def test_time_frame_avg_keeps_double_on_zero_rows(self) -> None:
        """A time-frame avg over an integer source keeps the double type on zero rows."""
        table = TypedTestData(
            {
                "region": (DataType.STRING, []),
                "ts": (DataType.TIMESTAMP_MICROS_TZ, []),
                "value": (DataType.INT64, []),
            }
        )
        data = self.create_test_data(table)
        fs = FeatureSet()
        fs.add(
            Feature("value__avg_3_day_window", options=Options(context={"partition_by": ["region"], "order_by": "ts"}))
        )
        result = calculate_with(self.implementation_class(), data, fs)
        assert result.types[result.columns.index("value__avg_3_day_window")] == pa.float64()


class TestSqliteFrameAggregateViewInput(SqliteViewTestMixin, TestSqliteFrameAggregate):
    """Runs the FrameAggregate suite on a view input."""
