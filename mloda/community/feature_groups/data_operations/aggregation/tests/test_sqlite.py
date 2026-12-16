"""Tests for SqliteAggregation compute implementation."""

from __future__ import annotations

from collections.abc import Mapping
from datetime import date, datetime, timezone
from typing import Any

import pyarrow as pa
import pytest
from mloda.user import DataType, Options
from mloda.user.sqlite import SqliteRelation

from mloda.community.feature_groups.data_operations.aggregation.sqlite_aggregation import (
    SqliteAggregation,
)
from mloda.testing.feature_groups.data_operations.aggregation.aggregation import (
    AggregationTestBase,
)
from mloda.testing.feature_groups.data_operations.helpers import (
    SAME_INSTANT_TWO_OFFSETS,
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
                "k": (ts, SAME_INSTANT_TWO_OFFSETS),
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

    def test_group_by_date_key_keeps_the_date_type(self) -> None:
        """A date32 key comes back typed date32; a repeated day is one group and a NULL key is its own group."""
        data = sqlite_raw_text_relation(
            {
                "k": (pa.date32(), ["2024-11-03", "2024-11-04", "2024-11-03", None]),
                "v": (pa.int64(), [1, 10, 100, 1000]),
            }
        )
        result = calculate_with(self.implementation_class(), data, make_feature_set("v__sum_agg", ["k"]))
        assert result.types[result.columns.index("k")] == pa.date32()
        table = result.to_arrow_table()
        sums = dict(zip(table.column("k").to_pylist(), table.column("v__sum_agg").to_pylist()))
        assert sums == {date(2024, 11, 3): 101, date(2024, 11, 4): 10, None: 1000}

    @pytest.mark.parametrize(
        ("shape", "feature", "keys", "expected"),
        [
            ("bool_max_by_date_key", "b__max_agg", ["d"], {"b__max_agg": [1]}),
            ("row_number_key_with_date_key", "b__max_agg", ["rk", "d"], {"rk": [1, 2], "b__max_agg": [1, 0]}),
            ("raw_select_key_with_timestamp_max", "v__max_agg", ["k"], {"k": [0, 1]}),
        ],
    )
    def test_temporal_pinning_keeps_other_columns_untyped_by_hint(
        self, shape: str, feature: str, keys: list[str], expected: dict[str, list[int]]
    ) -> None:
        """A date key or timestamp min/max pins only its own columns; the others keep their numeric values."""
        ts = pa.timestamp("us", tz="UTC")
        base = sqlite_raw_text_relation(
            {
                "d": (ts, ["2024-01-01T00:00:00+00:00"] * 2),
                "b": (pa.int64(), [1, 0]),
                "v": (ts, ["2024-01-01T00:00:00+00:00", "2024-01-02T00:00:00+00:00"]),
            }
        )
        # Computed columns carry no declared type, so only the hints say what they are.
        base.connection.execute('CREATE VIEW w AS SELECT "d", +"b" AS "b", +"b" AS "k", "v" FROM t')
        data = SqliteRelation(base.connection, "w", _is_view=True, _types=[ts, pa.bool_(), pa.int64(), ts])
        if shape == "row_number_key_with_date_key":
            data = data.with_row_number("rk")
        result = calculate_with(self.implementation_class(), data, make_feature_set(feature, keys))
        table = result.to_arrow_table()
        for column, values in expected.items():
            assert sorted(table.column(column).to_pylist()) == sorted(values), (shape, column)
            assert result.types[result.columns.index(column)] != pa.string(), (shape, column)
