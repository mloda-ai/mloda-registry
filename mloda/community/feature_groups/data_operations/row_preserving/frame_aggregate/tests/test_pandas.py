"""Tests for Pandas frame aggregate implementation.

Uses the unified FrameAggregateTestBase.
"""

from __future__ import annotations

import re
from collections.abc import Mapping
from datetime import date, datetime, timezone
from typing import Any
from zoneinfo import ZoneInfo

import pyarrow as pa
import pytest

pytest.importorskip("pandas")

from mloda.provider import TimeRule
from mloda.user import DataType, Options

from mloda.community.feature_groups.data_operations.row_preserving.frame_aggregate.base import (
    raised_time_rule_error,
    unsupported_time_rule_error,
)
from mloda.community.feature_groups.data_operations.row_preserving.frame_aggregate.pandas_frame_aggregate import (
    PandasFrameAggregate,
)
from mloda.testing.feature_groups.data_operations.helpers import calculate_with, feature_set_for, make_feature_set
from mloda.testing.feature_groups.data_operations.mixins.capability import CapabilityHookTestMixin
from mloda.testing.feature_groups.data_operations.mixins.frameworks import (
    PandasNullableIntTestMixin,
    PandasTestMixin,
)
from mloda.testing.feature_groups.data_operations.pinning import PinningRow
from mloda.testing.feature_groups.data_operations.row_preserving.frame_aggregate.frame_aggregate import (
    FrameAggregateTestBase,
    offset_change_case_ids,
    time_frame_options,
)
from mloda.testing.typed_data import TypedTestData


class TestPandasFrameAggregate(CapabilityHookTestMixin, PandasTestMixin, FrameAggregateTestBase):
    """Unified tests inherited from the base class."""

    @classmethod
    def implementation_class(cls) -> Any:
        return PandasFrameAggregate

    @classmethod
    def pinned_divergences(cls) -> Mapping[str, Mapping[str, list[Any]]]:
        # pandas computes an integer frame sum in float64, so 2**53 + 1 rounds to 2**53.
        return {**super().pinned_divergences(), "25-precision-v__cumsum": {"v__cumsum": [2**53, 2**53]}}

    @classmethod
    def capability_supported(cls) -> tuple[tuple[str, Options], ...]:
        return (
            ("value_time_frame", time_frame_options("day")),
            ("value_time_frame", time_frame_options("month", {"calendar_units": "fixed_length"})),
            ("value_time_frame", time_frame_options("year", {"calendar_units": "fixed_length"})),
            ("value__sum_rolling_3", Options()),
            ("value__median_rolling_3", Options()),
        )

    @classmethod
    def capability_unsupported(cls) -> tuple[tuple[str, Options], ...]:
        return (("value_time_frame", time_frame_options("month")),)

    @classmethod
    def supports_null_order_in_time_window(cls) -> bool:
        # pandas groupby().rolling(on=ts) raises "ts values must not have NaT"
        # when the order_by column contains null timestamps. The implementation
        # surfaces this as an explicit ValueError before calling rolling().
        return False

    @classmethod
    def time_rule_rejected_cases(cls) -> frozenset[str]:
        # Pandas rejects a wall-clock day or week across a UTC offset change; the repeated knob is checked on the data.
        return offset_change_case_ids()

    @classmethod
    def supports_datetime_min_max_source(cls) -> bool:
        # pandas window ops only aggregate numeric columns, so a datetime min/max source is rejected.
        return False

    def rejection_match(self, row: PinningRow) -> str | None:
        # pandas window ops reject a date source; a bool with a None is object, its windowed min or max a float.
        if row.case == "date":
            return r"cannot compute '(min|max)' over date column 'v'"
        if row.case == "sweep" and re.match(
            r"bool_null__(expanding_(min|max)|(min|max)_rolling_2|(min|max)_2_day_window)$", row.feature
        ):
            return r"cannot compute .* over bool column"
        if row.case == "instant" and re.match(r"value__(min|max)_rolling_2$", row.feature):
            return r"cannot compute .* over datetime column"
        return None

    @pytest.mark.parametrize("repeated", ["earlier", "later", "raise"])
    def test_pandas_repeated_knob_is_checked_on_the_data(self, repeated: str) -> None:
        """A bound in the repeated hour with no offset change raises the knob error (unsupported or raised)."""
        zone = ZoneInfo("America/New_York")
        instants = [datetime(2023, 11, 6, 6, 0, tzinfo=timezone.utc), datetime(2023, 11, 6, 6, 30, tzinfo=timezone.utc)]
        table = TypedTestData(
            {
                "region": (DataType.STRING, ["A", "A"]),
                "ts": (DataType.TIMESTAMP_MICROS_TZ, [i.astimezone(zone) for i in instants]),
                "value": (DataType.INT64, [1, 10]),
            }
        )
        options = Options(
            group={TimeRule.OPTION_KEY: {"repeated": repeated}}, context={"partition_by": ["region"], "order_by": "ts"}
        )
        fs = feature_set_for("value__sum_1_day_window", options)
        build = raised_time_rule_error if repeated == "raise" else unsupported_time_rule_error
        expected = str(build("Pandas", "ts", zone, "day", "repeated", repeated))
        with pytest.raises(ValueError) as exc:
            calculate_with(self.implementation_class(), self.create_test_data(table), fs)
        assert str(exc.value) == expected

    @staticmethod
    def _date_table(days: list[date | None]) -> TypedTestData:
        return TypedTestData(
            {
                "region": (DataType.STRING, ["A"] * len(days)),
                "ts": (DataType.DATE, days),
                "value": (DataType.INT64, [10**i for i in range(len(days))]),
            }
        )

    def test_pandas_date_order_by_adds_only_the_feature_column(self) -> None:
        """The helper column a date order_by rolls on never reaches the result."""
        data = self.create_test_data(self._date_table([date(2023, 1, 1), date(2023, 1, 2)]))
        columns = list(data.columns)
        fs = make_feature_set("value__sum_1_day_window", ["region"], "ts")
        result = calculate_with(self.implementation_class(), data, fs)
        assert list(result.columns) == [*columns, "value__sum_1_day_window"]

    def test_pandas_rejects_a_null_in_a_date_order_by(self) -> None:
        data = self.create_test_data(self._date_table([date(2023, 1, 1), None]))
        fs = make_feature_set("value__sum_1_day_window", ["region"], "ts")
        with pytest.raises(ValueError, match=r"order_by column 'ts' contains null"):
            calculate_with(self.implementation_class(), data, fs)

    def test_pandas_day_window_over_an_empty_named_zone_column(self) -> None:
        """No rows means no bound to range-check."""
        table = TypedTestData(
            {
                "region": (DataType.STRING, []),
                "ts": (DataType.TIMESTAMP_MICROS_TZ, []),
                "value": (DataType.INT64, []),
            }
        )
        data = self.create_test_data(table, {"ts": pa.timestamp("us", "America/New_York")})
        assert str(data["ts"].dt.tz) == "America/New_York"
        fs = make_feature_set("value__sum_1_day_window", ["region"], "ts")
        result = calculate_with(self.implementation_class(), data, fs)
        assert len(result) == 0
        assert "value__sum_1_day_window" in result.columns

    # -- Regression tests for PR #202 review bugs -----------------------------

    def test_pandas_rejects_month_time_window_at_match_time(self) -> None:
        """Pandas rejects calendar month/year time windows (a Python loop); fixed_length runs them."""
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

    @pytest.mark.parametrize(
        "agg_type, source_kind",
        [
            pytest.param("min", "datetime", id="min"),
            pytest.param("max", "datetime", id="max"),
            pytest.param("min", "timedelta", id="timedelta_min"),
            pytest.param("max", "timedelta", id="timedelta_max"),
            pytest.param("sum", "timedelta", id="timedelta_sum"),
        ],
    )
    def test_pandas_rejects_datetime_min_max_in_rolling_frame(self, agg_type: str, source_kind: str) -> None:
        """A non-time rolling frame over a datetime or timedelta source is rejected with a ValueError too."""
        timestamps = [datetime(2023, 1, d, tzinfo=timezone.utc) for d in (1, 3, 5)]
        column = "ts" if source_kind == "datetime" else "dur"
        columns: dict[str, Any] = {
            "region": (DataType.STRING, ["A", "A", "A"]),
            "ts": (DataType.TIMESTAMP_MICROS_TZ, timestamps),
        }
        arrow_types: dict[str, pa.DataType] = {}
        if source_kind == "timedelta":
            columns["dur"] = (DataType.INT64, [d * 86_400_000_000 for d in (1, 3, 5)])
            arrow_types["dur"] = pa.duration("us")  # duration has no DataType; values are microseconds
        table = TypedTestData(columns)
        fs = make_feature_set(f"{column}__{agg_type}_rolling_3", partition_by=["region"], order_by="ts")
        with pytest.raises(ValueError, match=rf"{source_kind}.*{column}|{column}.*{source_kind}"):
            calculate_with(self.implementation_class(), self.create_test_data(table, arrow_types), fs)

    @pytest.mark.parametrize("agg_type", ["min", "max"])
    @pytest.mark.parametrize("big", [2**63 - 1, 2**53 + 1])
    def test_pandas_int64_min_max_beyond_2_53_stays_float64(self, agg_type: str, big: int) -> None:
        """A float64 min or max cannot hold an int64 beyond 2**53, so it is never cast back into an int64."""
        table = TypedTestData(
            {
                "region": (DataType.STRING, ["A", "A"]),
                "ts": (DataType.INT64, [1, 2]),
                "value": (DataType.INT64, [big, big - 1]),
            }
        )
        fs = make_feature_set(f"value__expanding_{agg_type}", partition_by=["region"], order_by="ts")
        result = calculate_with(self.implementation_class(), self.create_test_data(table), fs)
        column = result[f"value__expanding_{agg_type}"]
        assert str(column.dtype) == "float64"

    @pytest.mark.parametrize("agg_type", ["min", "max"])
    def test_pandas_rejects_min_max_over_a_bool_source_made_object_by_a_mask(self, agg_type: str) -> None:
        """A mask that fails a row turns the bool source into object, rejected like a bool with a null."""
        table = TypedTestData(
            {
                "region": (DataType.STRING, ["A", "A", "A"]),
                "ts": (DataType.INT64, [1, 2, 3]),
                "c": (DataType.STRING, ["X", "Y", "X"]),
                "v": (DataType.BOOLEAN, [True, False, True]),
            }
        )
        fs = make_feature_set(
            f"v__expanding_{agg_type}", partition_by=["region"], order_by="ts", mask=("c", "equal", "X")
        )
        with pytest.raises(ValueError, match=r"cannot compute .* over bool column"):
            calculate_with(self.implementation_class(), self.create_test_data(table), fs)


class TestPandasFrameAggregateNullableInt(PandasNullableIntTestMixin, TestPandasFrameAggregate):
    """Runs the frame_aggregate suite on nullable pandas int columns."""
