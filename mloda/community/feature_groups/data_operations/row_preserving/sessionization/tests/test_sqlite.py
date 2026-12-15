"""Tests for SqliteSessionization compute implementation."""

from __future__ import annotations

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

    def test_unparsable_order_text_raises(self) -> None:
        """Text that is no timestamp in the order column raises instead of reading as a null."""
        ts = pa.timestamp("us", tz="UTC")
        data = sqlite_raw_text_relation({"ts": (ts, ["2024-11-03T10:00:00+00:00", "not a timestamp"])})
        fs = make_feature_set(_M30, None, "ts")
        with pytest.raises(sqlite3.OperationalError, match="user-defined function raised exception"):
            calculate_with(self.implementation_class(), data, fs).to_arrow_table()


class TestSqliteSessionizationViewInput(SqliteViewTestMixin, TestSqliteSessionization):
    """Runs the Sessionization suite on a view input."""
