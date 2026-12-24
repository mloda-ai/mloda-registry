"""Tests for SqliteSessionization compute implementation."""

from __future__ import annotations

import re
import sqlite3
from typing import Any

import pyarrow as pa
import pytest

from mloda.community.feature_groups.data_operations.row_preserving.sessionization.sqlite_sessionization import (
    SqliteSessionization,
)
from mloda.testing.feature_groups.data_operations.helpers import (
    SAME_INSTANT_TWO_OFFSETS,
    calculate_with,
    make_feature_set,
    sqlite_raw_text_relation,
)
from mloda.testing.feature_groups.data_operations.mixins.frameworks import SqliteTestMixin, SqliteViewTestMixin
from mloda.testing.feature_groups.data_operations.row_preserving.sessionization.sessionization import (
    SessionizationTestBase,
)

_M30 = "ts__sessionize_30_minute"


class TestSqliteSessionization(SqliteTestMixin, SessionizationTestBase):
    """All tests inherited from the base class."""

    @classmethod
    def implementation_class(cls) -> Any:
        return SqliteSessionization

    def test_partition_on_timestamp_key_merges_same_instant_with_two_offsets(self) -> None:
        """The same instant written as -04:00 and +00:00 is one partition, ordered by key instant."""
        ts = pa.timestamp("us", tz="UTC")
        data = sqlite_raw_text_relation(
            {
                "p": (ts, SAME_INSTANT_TWO_OFFSETS),
                "ts": (ts, ["2024-11-03T10:00:00+00:00", "2024-11-03T10:00:00+00:00", "2024-11-03T10:10:00+00:00"]),
            }
        )
        fs = make_feature_set(_M30, ["p"], "ts")
        result = calculate_with(self.implementation_class(), data, fs)
        # 05:30Z rows (idx 0, 2) form partition 0, the 06:10Z row (idx 1) partition 1
        assert result.to_arrow_table().column(_M30).to_pylist() == [0, 1, 0]

    @pytest.mark.parametrize(
        "columns, order_by, bad",
        [
            pytest.param(
                {"ts": (pa.timestamp("us", tz="UTC"), [None, "2024-11-03T10:00:00+00:00", "a"])},
                "ts",
                "a",
                id="source_column",
            ),
            pytest.param(
                {
                    "ts": (pa.timestamp("us", tz="UTC"), ["2024-11-03T10:00:00+00:00"]),
                    "event_time": (pa.string(), ["a"]),
                },
                "event_time",
                "a",
                id="order_by_column",
            ),
            pytest.param({"ts": (pa.int64(), [5])}, "ts", 5, id="integer_column"),
        ],
    )
    def test_unparsable_order_text_raises(self, columns: dict[str, Any], order_by: str, bad: Any) -> None:
        """A value that is no timestamp in the time column raises a ValueError naming column and value."""
        data = sqlite_raw_text_relation(columns)
        fs = make_feature_set(_M30, None, order_by)
        message = (
            f"SQLite sessionization: time column {order_by!r} must hold ISO 8601 timestamps or dates; got {bad!r}."
        )
        with pytest.raises(ValueError, match=re.escape(message)):
            calculate_with(self.implementation_class(), data, fs).to_arrow_table()

    def test_unreadable_partition_key_text_is_not_blamed_on_the_time_column(self) -> None:
        """An unreadable timestamp partition key keeps the engine error when the time column is readable."""
        data = sqlite_raw_text_relation(
            {
                "p": (pa.timestamp("us"), ["a"]),
                "ts": (pa.timestamp("us", tz="UTC"), ["2024-11-03T10:00:00+00:00"]),
            }
        )
        fs = make_feature_set(_M30, ["p"], "ts")
        with pytest.raises(sqlite3.OperationalError) as exc:
            calculate_with(self.implementation_class(), data, fs).to_arrow_table()
        assert "time column 'ts'" not in str(exc.value)


class TestSqliteSessionizationViewInput(SqliteViewTestMixin, TestSqliteSessionization):
    """Runs the Sessionization suite on a view input."""
