"""Tests for DuckDB frame aggregate implementation.

Uses the unified FrameAggregateTestBase.
"""

from __future__ import annotations

from typing import Any

import pytest

duckdb = pytest.importorskip("duckdb")

from mloda.user import Options
from mloda.user.duckdb import DuckdbRelation

from mloda.community.feature_groups.data_operations.row_preserving.frame_aggregate.duckdb_frame_aggregate import (
    DuckdbFrameAggregate,
)
from mloda.testing.feature_groups.data_operations.helpers import calculate_with, make_feature_set
from mloda.testing.feature_groups.data_operations.mixins.capability import CapabilityHookTestMixin
from mloda.testing.feature_groups.data_operations.mixins.frameworks import DuckdbTestMixin
from mloda.testing.feature_groups.data_operations.row_preserving.frame_aggregate.frame_aggregate import (
    FrameAggregateTestBase,
    time_frame_options,
)


class TestDuckdbFrameAggregate(CapabilityHookTestMixin, DuckdbTestMixin, FrameAggregateTestBase):
    """Unified tests inherited from the base class."""

    @classmethod
    def implementation_class(cls) -> Any:
        return DuckdbFrameAggregate

    @classmethod
    def capability_supported(cls) -> tuple[tuple[str, Options], ...]:
        return (
            ("value_time_frame", time_frame_options("month")),
            ("value__median_rolling_3", Options()),
            ("value_time_frame", time_frame_options("month", {"month_end": "raise"})),
        )

    def test_day_window_on_an_all_null_named_zone_column_computes(self) -> None:
        """With no order value there is no bound to range-check, so each row sees only itself."""
        pa = pytest.importorskip("pyarrow")
        table = pa.table(
            {
                "region": ["A", "A"],
                "ts": pa.array([None, None], type=pa.timestamp("us", "America/New_York")),
                "value": [1, 10],
            }
        )
        fs = make_feature_set("value__sum_1_day_window", ["region"], "ts")

        con = duckdb.connect()
        try:
            con.execute("SET TimeZone='America/New_York'")
            data = DuckdbRelation.from_arrow(con, table)
            assert data.time_zone("ts") == "America/New_York"

            result = calculate_with(self.implementation_class(), data, fs).to_arrow_table()

            assert result.column("value__sum_1_day_window").to_pylist() == [1, 10]
        finally:
            con.close()
