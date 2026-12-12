"""Tests for SqliteAggregation compute implementation."""

from __future__ import annotations

from collections.abc import Mapping
from datetime import datetime, timezone
from typing import Any

import pyarrow as pa
from mloda.user import DataType, Options

from mloda.community.feature_groups.data_operations.aggregation.sqlite_aggregation import (
    SqliteAggregation,
)
from mloda.testing.feature_groups.data_operations.aggregation.aggregation import (
    AggregationTestBase,
)
from mloda.testing.feature_groups.data_operations.helpers import (
    calculate_with,
    make_feature_set,
    sqlite_raw_text_relation,
)
from mloda.testing.feature_groups.data_operations.mixins.capability import CapabilityHookTestMixin
from mloda.testing.feature_groups.data_operations.mixins.frameworks import SqliteTestMixin
from mloda.testing.typed_data import TypedTestData


class TestSqliteAggregation(CapabilityHookTestMixin, SqliteTestMixin, AggregationTestBase):
    """All tests inherited from the base class."""

    @classmethod
    def implementation_class(cls) -> Any:
        return SqliteAggregation

    @classmethod
    def pinned_divergences(cls) -> Mapping[str, Mapping[str, list[Any]]]:
        return {
            **super().pinned_divergences(),
            # SQLite loses the negative sign of the first-seen zero partition key.
            "6-signed_zero-v__count_agg": {"k": [0.0], "v__count_agg": [3]},
            # Stays a twin pin: the NaN-key-as-null result combines with this backend's own group order.
            # sqlite3 stores the NaN key as NULL and GROUP BY returns it first, then the other keys ascending.
            "8-partition_keys-val__sum_agg": {"grp": [None, 1.0, 2.0], "val__sum_agg": [30.0, 100.0, 200.0]},
        }

    @classmethod
    def capability_supported(cls) -> tuple[tuple[str, Options], ...]:
        return (
            ("value__sum_agg", Options()),
            ("value__mean_agg", Options()),
        )

    @classmethod
    def capability_unsupported(cls) -> tuple[tuple[str, Options], ...]:
        return (
            ("value__median_agg", Options()),
            (
                "median_result",
                Options(
                    context={
                        "aggregation_type": "median",
                        "in_features": "value",
                        "partition_by": ["region"],
                    }
                ),
            ),
        )

    def test_float_source_keeps_double_on_zero_rows(self) -> None:
        """Aggregating a float64 source over zero rows keeps the REAL type."""
        table = TypedTestData({"region": (DataType.STRING, []), "value": (DataType.DOUBLE, [])})
        data = self.create_test_data(table)
        fs = make_feature_set("value__sum_agg", ["region"])
        result = calculate_with(self.implementation_class(), data, fs)
        assert result.types[result.columns.index("value__sum_agg")] == pa.float64()

    def test_group_by_timestamp_key_merges_same_instant_with_two_offsets(self) -> None:
        """The same instant written as -04:00 and +00:00 is one group."""
        ts = pa.timestamp("us", tz="UTC")
        data = sqlite_raw_text_relation(
            {
                "k": (ts, ["2024-11-03T01:30:00-04:00", "2024-11-03T01:10:00-05:00", "2024-11-03T05:30:00+00:00"]),
                "v": (pa.int64(), [1, 10, 100]),
            }
        )
        result = calculate_with(self.implementation_class(), data, make_feature_set("v__sum_agg", ["k"]))
        table = result.to_arrow_table()
        keys = table.column("k").cast(ts).to_pylist()
        sums = dict(zip(keys, table.column("v__sum_agg").to_pylist()))
        assert sums == {
            datetime(2024, 11, 3, 5, 30, tzinfo=timezone.utc): 101,
            datetime(2024, 11, 3, 6, 10, tzinfo=timezone.utc): 10,
        }
