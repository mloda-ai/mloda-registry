"""Tests for SQLite frame aggregate implementation.

Uses the unified FrameAggregateTestBase.
"""

from __future__ import annotations

import re
import sqlite3
from datetime import datetime
from typing import Any

import pyarrow as pa
import pytest
from mloda.provider import FeatureSet
from mloda.user import DataType, Feature, Options

from mloda.community.feature_groups.data_operations.row_preserving.frame_aggregate.sqlite_frame_aggregate import (
    SqliteFrameAggregate,
)
from mloda.testing.feature_groups.data_operations.helpers import (
    SAME_INSTANT_TWO_OFFSETS,
    calculate_with,
    make_feature_set,
    sqlite_raw_text_relation,
)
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

    @classmethod
    def supports_duration_and_time_columns(cls) -> bool:
        # SQLite has no duration or time-of-day type: building the column raises.
        return False

    @classmethod
    def computes_iso_text_time_window(cls) -> bool:
        # SQLite has no timestamp type: timestamps are ISO 8601 text.
        return True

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

    def test_time_frame_partition_on_timestamp_key_merges_same_instant_with_two_offsets(self) -> None:
        """The same instant written as -04:00 and +00:00 is one partition of a time frame."""
        ts = pa.timestamp("us", tz="UTC")
        data = sqlite_raw_text_relation(
            {
                "k": (ts, SAME_INSTANT_TWO_OFFSETS),
                "ts": (ts, ["2024-11-03T10:00:00+00:00", "2024-11-03T10:00:00+00:00", "2024-11-03T10:10:00+00:00"]),
                "value": (pa.int64(), [1, 10, 100]),
            }
        )
        fs = make_feature_set("value__sum_1_hour_window", ["k"], "ts")
        result = calculate_with(self.implementation_class(), data, fs)
        assert result.to_arrow_table().column("value__sum_1_hour_window").to_pylist() == [1, 10, 101]

    @pytest.mark.parametrize(
        "order_values, bad",
        [
            pytest.param(["a"], "a", id="text"),
            pytest.param([None, "2023-01-01T00:00:00+00:00", "a"], "a", id="after_null_and_good"),
            pytest.param(["10:00:00"], "10:00:00", id="time_of_day"),
            pytest.param([b"zz"], b"zz", id="blob"),
        ],
    )
    def test_time_frame_unreadable_order_by_names_column_and_value(
        self, order_values: list[str | bytes | None], bad: str | bytes
    ) -> None:
        """An order_by value that is no ISO 8601 text raises a ValueError naming the column and the value."""
        rows = len(order_values)
        data = sqlite_raw_text_relation(
            {
                "region": (pa.string(), ["A"] * rows),
                "ts": (pa.string(), order_values),
                "value": (pa.int64(), [1] * rows),
            }
        )
        fs = make_feature_set("value__sum_1_day_window", ["region"], "ts")
        with pytest.raises(ValueError, match=rf"order_by column 'ts' .*{re.escape(repr(bad))}"):
            calculate_with(self.implementation_class(), data, fs)

    def test_time_frame_unreadable_source_text_is_not_blamed_on_order_by(self) -> None:
        """A min over unreadable timestamp text keeps the engine error when order_by is readable."""
        data = sqlite_raw_text_relation(
            {
                "region": (pa.string(), ["A"]),
                "ts": (pa.string(), ["2023-01-01T00:00:00+00:00"]),
                "value": (pa.timestamp("us"), ["a"]),
            }
        )
        fs = make_feature_set("value__min_1_day_window", ["region"], "ts")
        with pytest.raises(sqlite3.OperationalError) as exc:
            calculate_with(self.implementation_class(), data, fs)
        assert "order_by column 'ts'" not in str(exc.value)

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
