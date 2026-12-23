"""Tests for the reference frame aggregate implementation.

Covers time window and null handling edge cases using
reference_frame_aggregate from the testing library.
"""

from __future__ import annotations

import pyarrow as pa
import pytest
from mloda.provider import DEFAULT_TIME_RULE, FeatureSet, TimeRule
from mloda.user import Feature, Options

from mloda.community.feature_groups.data_operations.row_preserving.frame_aggregate.base import (
    FrameAggregateFeatureGroup,
)
from mloda.testing.feature_groups.data_operations.helpers import arrow_table_of
from mloda.testing.feature_groups.data_operations.row_preserving.frame_aggregate.frame_aggregate import (
    TIME_RULE_WINDOW_CASES,
    time_rule_case_table,
)
from mloda.testing.feature_groups.data_operations.row_preserving.frame_aggregate.reference import (
    reference_frame_aggregate,
)
from mloda.testing.time_rule import WindowCase


class TestReferenceTimeWindow:
    """Reference-specific time window tests (only reference supports time frames)."""

    def test_time_frame_match_accepted(self) -> None:
        """Reference supports time frames, so matching should succeed."""
        options = Options(context={"partition_by": ["region"], "order_by": "timestamp"})
        assert FrameAggregateFeatureGroup.match_feature_group_criteria("value_int__avg_7_day_window", options)

    @staticmethod
    def _time_sum(table: pa.Table, size: int, unit: str, rule: TimeRule = DEFAULT_TIME_RULE) -> list[int]:
        """Sum of `value` over a time frame of `size` units, ordered by `ts` within `region`."""
        feature = Feature(
            "my_time_sum",
            options=Options(
                group={TimeRule.OPTION_KEY: rule.as_option()} if rule != DEFAULT_TIME_RULE else {},
                context={
                    "aggregation_type": "sum",
                    "frame_type": "time",
                    "frame_size": size,
                    "frame_unit": unit,
                    "in_features": "value",
                    "partition_by": ["region"],
                    "order_by": "ts",
                },
            ),
        )
        fs = FeatureSet()
        fs.add(feature)
        values: list[int] = (
            reference_frame_aggregate(FrameAggregateFeatureGroup, table, fs).column("my_time_sum").to_pylist()
        )
        return values

    @pytest.mark.parametrize("case", TIME_RULE_WINDOW_CASES, ids=lambda c: c.id)
    def test_time_window_members_follow_core_time_rule(self, case: WindowCase) -> None:
        """The reference sums exactly the rows core's time rule puts inside each window."""
        table = arrow_table_of(time_rule_case_table(case))
        if case.members is None:
            with pytest.raises(ValueError):
                self._time_sum(table, case.size, case.unit, case.rule)
            return
        assert self._time_sum(table, case.size, case.unit, case.rule) == [sum(m) for m in case.members]

    def test_int64_order_by_is_rejected(self) -> None:
        """The reference raises a ValueError naming the column and kind for an int64 order_by."""
        table = pa.table({"region": ["A", "A"], "ts": [1, 2], "value": [1, 10]})
        with pytest.raises(ValueError, match="order_by column 'ts' must be a timestamp or a date; got number"):
            self._time_sum(table, 1, "day")


class TestReferenceNullHandling:
    """Reference-specific null handling edge case tests."""

    def test_all_null_values_returns_none(self) -> None:
        """When all values in the window are null, the result should be None."""
        table = pa.table(
            {
                "region": ["A", "A"],
                "ts": [1, 2],
                "value": [None, None],
            }
        )
        feature = Feature(
            "value__cumsum",
            options=Options(context={"partition_by": ["region"], "order_by": "ts"}),
        )
        fs = FeatureSet()
        fs.add(feature)

        result = reference_frame_aggregate(FrameAggregateFeatureGroup, table, fs)
        col = result.column("value__cumsum").to_pylist()

        assert col == [None, None]
