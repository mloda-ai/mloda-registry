"""Tests for SqliteSessionization compute implementation."""

from __future__ import annotations

import sqlite3
from datetime import datetime, timezone
from typing import Any
from zoneinfo import ZoneInfo

import pyarrow as pa
import pytest
from mloda.user import DataType

from mloda.community.feature_groups.data_operations.row_preserving.sessionization.sqlite_sessionization import (
    SqliteSessionization,
)
from mloda.testing.feature_groups.data_operations.helpers import (
    calculate_with,
    make_feature_set,
    sqlite_raw_text_relation,
)
from mloda.testing.feature_groups.data_operations.mixins.frameworks import SqliteTestMixin, SqliteViewTestMixin
from mloda.testing.feature_groups.data_operations.row_preserving.sessionization.sessionization import (
    SessionizationTestBase,
)
from mloda.testing.typed_data import TypedTestData

_NY = ZoneInfo("America/New_York")
_M30 = "ts__sessionize_30_minute"


def _utc(minute: int, second: int = 0, micro: int = 0) -> datetime:
    return datetime(2023, 1, 1, 10, minute, second, micro, tzinfo=timezone.utc)


def _ny_fall_back(minute: int, *, repeat: bool) -> datetime:
    """01:minute on 2024-11-03 in New York: the first (EDT) pass, or with ``repeat`` the second (EST) pass."""
    return datetime(2024, 11, 3, 1, minute, tzinfo=_NY, fold=int(repeat))


_EDT_30 = _ny_fall_back(30, repeat=False)
_EST_10 = _ny_fall_back(10, repeat=True)

# (partition key type and values, ts values, expected session ids); the sort is by instant, not by ISO text.
_INSTANT_CASES = {
    # 01:30 EDT (05:30Z) then 01:10 EST (06:10Z): the instant gap is 40 minutes, text order would see none
    "dst_order": (None, [_EDT_30, _EST_10], [0, 1]),
    # gaps 30m + 1us (new session), then 30m exactly (stays)
    "microsecond_gap": (
        None,
        [_utc(0, 0), _utc(30, 0, 1), datetime(2023, 1, 1, 11, 0, 0, 1, tzinfo=timezone.utc)],
        [0, 1, 1],
    ),
    # partitions ordered by key instant: 01:30 EDT idx 1 first, then 01:10 EST idx 0 and 2
    "dst_partition_keys": ([_EST_10, _EDT_30, _EST_10], [_utc(0, 0), _utc(0, 0), _utc(10, 0)], [1, 0, 1]),
}


class TestSqliteSessionization(SqliteTestMixin, SessionizationTestBase):
    """All tests inherited from the base class."""

    @classmethod
    def implementation_class(cls) -> Any:
        return SqliteSessionization

    @pytest.mark.parametrize("case", list(_INSTANT_CASES), ids=list(_INSTANT_CASES))
    def test_sessions_follow_instant_order(self, case: str) -> None:
        """Sessions order, gap and partition by instant: DST fall-back and an exact microsecond gap."""
        keys, ts, expected = _INSTANT_CASES[case]
        columns = {"p": (DataType.STRING, ["a"] * len(ts)) if keys is None else (DataType.TIMESTAMP_MICROS_TZ, keys)}
        table = TypedTestData({**columns, "ts": (DataType.TIMESTAMP_MICROS_TZ, ts)})
        fs = make_feature_set(_M30, ["p"], "ts")
        result = calculate_with(self.implementation_class(), self.create_test_data(table), fs)
        assert self.extract_column(result, _M30) == expected

    def test_partition_on_timestamp_key_merges_same_instant_with_two_offsets(self) -> None:
        """The same instant written as -04:00 and +00:00 is one partition, ordered by key instant."""
        ts = pa.timestamp("us", tz="UTC")
        data = sqlite_raw_text_relation(
            {
                "p": (ts, ["2024-11-03T01:30:00-04:00", "2024-11-03T01:10:00-05:00", "2024-11-03T05:30:00+00:00"]),
                "ts": (ts, ["2024-11-03T10:00:00+00:00", "2024-11-03T10:00:00+00:00", "2024-11-03T10:10:00+00:00"]),
            }
        )
        fs = make_feature_set("ts__sessionize_30_minute", ["p"], "ts")
        result = calculate_with(self.implementation_class(), data, fs)
        # 05:30Z rows (idx 0, 2) form partition 0, the 06:10Z row (idx 1) partition 1
        assert result.to_arrow_table().column("ts__sessionize_30_minute").to_pylist() == [0, 1, 0]

    def test_unparsable_order_text_raises(self) -> None:
        """Text that is no timestamp in the order column raises instead of reading as a null."""
        ts = pa.timestamp("us", tz="UTC")
        data = sqlite_raw_text_relation({"ts": (ts, ["2024-11-03T10:00:00+00:00", "not a timestamp"])})
        fs = make_feature_set("ts__sessionize_30_minute", None, "ts")
        with pytest.raises(sqlite3.OperationalError, match="user-defined function raised exception"):
            calculate_with(self.implementation_class(), data, fs).to_arrow_table()


class TestSqliteSessionizationViewInput(SqliteViewTestMixin, TestSqliteSessionization):
    """Runs the Sessionization suite on a view input."""
