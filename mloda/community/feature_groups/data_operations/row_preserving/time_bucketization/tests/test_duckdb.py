"""Tests for DuckdbTimeBucketization compute implementation."""

from __future__ import annotations

from typing import Any

import pytest

pytest.importorskip("duckdb")

from mloda.community.feature_groups.data_operations.row_preserving.time_bucketization.duckdb_time_bucketization import (
    DuckdbTimeBucketization,
)
from mloda.testing.feature_groups.data_operations.helpers import arrow_table_of, calculate_with
from mloda.testing.feature_groups.data_operations.mixins.frameworks import DuckdbTestMixin
from mloda.testing.feature_groups.data_operations.row_preserving.time_bucketization.time_bucketization import (
    EXPECTED_FLOOR_1_DAY,
    TimeBucketizationTestBase,
    _create_bucket_data,
)


class TestDuckdbTimeBucketization(DuckdbTestMixin, TimeBucketizationTestBase):
    """All tests inherited from the base class."""

    @classmethod
    def implementation_class(cls) -> Any:
        return DuckdbTimeBucketization

    @classmethod
    def buckets_tz_aware_nanosecond_source(cls) -> bool:
        """DuckDB rejects a TIMESTAMPTZ_NS source up front."""
        return False


class TestDuckdbDateSourceRejected:
    """DATE and TIMESTAMPTZ_NS source columns are rejected up-front with a clear ValueError.

    DuckDB has a native DATE type, but it is intentionally absent from
    _DUCKDB_TIMESTAMP_PREFIXES, so _assert_source_column_is_timestamp
    rejects a DATE column before any SQL runs. This avoids the cryptic
    BinderException about epoch(BIGINT) that DuckDB would otherwise raise
    when rounding a DATE at sub-day units. Users with DATE columns should
    cast to TIMESTAMP before bucketing.
    """

    def test_date_column_rejected(self) -> None:
        from datetime import date

        import duckdb
        import pyarrow as pa
        from mloda.user.duckdb import DuckdbRelation

        from mloda.testing.feature_groups.data_operations.helpers import make_feature_set

        con = duckdb.connect(":memory:")
        date_table = pa.table({"timestamp": pa.array([date(2023, 1, 1)], type=pa.date32())})
        rel = DuckdbRelation.from_arrow(con, date_table)
        fs = make_feature_set("timestamp__floor_1_day")
        with pytest.raises(ValueError, match=r"(?i)timestamp|datetime|DATE"):
            calculate_with(DuckdbTimeBucketization, rel, fs)

    def test_timestamptz_ns_column_rejected(self) -> None:
        """A TIMESTAMPTZ_NS source is rejected up front, naming the column and the type."""
        from datetime import datetime, timezone

        import duckdb
        import pyarrow as pa
        from mloda.user.duckdb import DuckdbRelation

        from mloda.community.feature_groups.data_operations.duckdb_helpers import column_types
        from mloda.testing.feature_groups.data_operations.helpers import make_feature_set

        con = duckdb.connect(":memory:")
        table = pa.table(
            {"ts": pa.array([datetime(2023, 1, 1, tzinfo=timezone.utc)], type=pa.timestamp("ns", tz="UTC"))}
        )
        rel = DuckdbRelation.from_arrow(con, table)
        if "TIMESTAMPTZ_NS" not in column_types(rel)["ts"].upper():
            pytest.skip("this DuckDB does not map a tz-aware ns column to TIMESTAMPTZ_NS")
        fs = make_feature_set("ts__floor_1_day")
        with pytest.raises(ValueError, match=r"(?s)'ts'.*TIMESTAMPTZ_NS"):
            calculate_with(DuckdbTimeBucketization, rel, fs)


class TestDuckdbTimeBucketizationCalendarRound:
    """Calendar-unit ROUND (week / month / year), which the shared base does not cover.

    Guards the calendar branch of ``_round_expression`` against the PyArrow oracle.
    """

    @pytest.mark.parametrize(
        "feature_name",
        [
            "timestamp__round_1_week",
            "timestamp__round_1_month",
            "timestamp__round_1_year",
        ],
    )
    def test_calendar_round_matches_pyarrow_oracle(self, feature_name: str) -> None:
        from datetime import datetime

        import duckdb
        from mloda.user.duckdb import DuckdbRelation

        from mloda.community.feature_groups.data_operations.row_preserving.time_bucketization.pyarrow_time_bucketization import (  # noqa: E501
            PyArrowTimeBucketization,
        )
        from mloda.testing.feature_groups.data_operations.helpers import make_feature_set
        from mloda.testing.feature_groups.data_operations.mixins.frameworks import pin_connection_utc_via_core

        arrow_table = arrow_table_of(_create_bucket_data())

        con = duckdb.connect()
        pin_connection_utc_via_core(con)
        rel = DuckdbRelation.from_arrow(con, arrow_table)

        fs = make_feature_set(feature_name)
        result = calculate_with(DuckdbTimeBucketization, rel, fs)
        oracle = calculate_with(PyArrowTimeBucketization, arrow_table, fs)

        actual = list(result.to_arrow_table().column(feature_name).to_pylist())
        expected = list(oracle.column(feature_name).to_pylist())

        assert len(actual) == len(expected), f"row count {len(actual)} != oracle {len(expected)}"
        for i, (a, e) in enumerate(zip(actual, expected)):
            if e is None:
                assert a is None, f"row {i}: expected None, got {a!r}"
            else:
                # Both are tz-aware UTC datetimes; ``==`` compares instants.
                if isinstance(a, str):
                    a = datetime.fromisoformat(a)
                assert a == e, f"row {i}: {a!r} != oracle {e!r}"


class TestDuckdbTimeBucketizationNamedZone:
    """A named zone buckets on its own wall clock; a repeated boundary keeps the source offset and a gap moves forward."""

    @pytest.mark.parametrize(
        ("zone", "source_utc", "feature_name", "expected_utc", "expected_offset_hours"),
        [
            # 01:30 EDT and 01:30 EST on the repeated hour of 2023-11-05
            ("America/New_York", (2023, 11, 5, 5, 30), "ts__floor_1_hour", (2023, 11, 5, 5, 0), -4),
            ("America/New_York", (2023, 11, 5, 6, 30), "ts__floor_1_hour", (2023, 11, 5, 6, 0), -5),
            # 01:30 EST on 2023-03-12: the next boundary 02:00 does not exist, so it moves forward to 03:00 EDT
            ("America/New_York", (2023, 3, 12, 6, 30), "ts__ceil_1_hour", (2023, 3, 12, 7, 0), -4),
            # Havana changes at midnight: 2023-03-12 00:00 does not exist, so the day starts at 01:00 CDT
            ("America/Havana", (2023, 3, 12, 14, 0), "ts__floor_1_day", (2023, 3, 12, 5, 0), -4),
            # 00:30 CST is the second pass of 2023-11-05 00:30 (after 01:00 CDT fell back), so the day starts at 00:00 CST
            ("America/Havana", (2023, 11, 5, 5, 30), "ts__floor_1_day", (2023, 11, 5, 5, 0), -5),
        ],
    )
    def test_boundary_resolution(
        self,
        zone: str,
        source_utc: tuple[int, int, int, int, int],
        feature_name: str,
        expected_utc: tuple[int, int, int, int, int],
        expected_offset_hours: int,
    ) -> None:
        from datetime import datetime, timedelta, timezone

        actual = self._bucket(zone, [datetime(*source_utc, tzinfo=timezone.utc)], feature_name)[0]
        assert actual.astimezone(timezone.utc) == datetime(*expected_utc, tzinfo=timezone.utc)
        assert actual.utcoffset() == timedelta(hours=expected_offset_hours)

    def test_null_stays_null(self) -> None:
        from datetime import datetime, timezone

        source = [datetime(2023, 11, 5, 5, 30, tzinfo=timezone.utc), None]
        assert self._bucket("America/New_York", source, "ts__floor_1_hour")[1] is None

    @staticmethod
    def _bucket(zone: str, values: list[Any], feature_name: str) -> list[Any]:
        from datetime import datetime

        import duckdb
        import pyarrow as pa
        from mloda.user.duckdb import DuckdbRelation

        from mloda.testing.feature_groups.data_operations.helpers import make_feature_set
        from mloda.testing.feature_groups.data_operations.mixins.frameworks import pin_connection_utc_via_core

        con = duckdb.connect()
        pin_connection_utc_via_core(con)
        table = pa.table({"ts": pa.array(values, type=pa.timestamp("us", tz=zone))})
        result = calculate_with(
            DuckdbTimeBucketization, DuckdbRelation.from_arrow(con, table), make_feature_set(feature_name)
        )
        column = list(result.to_arrow_table().column(feature_name).to_pylist())
        return [datetime.fromisoformat(v) if isinstance(v, str) else v for v in column]


class TestDuckdbTimeBucketizationNonUtcSession:
    """Flooring stays UTC-anchored on a non-UTC session, via the core chokepoint.

    Presets a non-UTC session, then relies on the core UTC guarantee (not a
    per-FG pin) to anchor the result.
    """

    def test_floor_1_day_utc_anchored_on_non_utc_session(self) -> None:
        from datetime import datetime

        import duckdb
        from mloda.user.duckdb import DuckdbRelation

        from mloda.testing.feature_groups.data_operations.helpers import make_feature_set
        from mloda.testing.feature_groups.data_operations.mixins.frameworks import pin_connection_utc_via_core

        con = duckdb.connect()
        con.execute("SET TimeZone='America/New_York'")
        pin_connection_utc_via_core(con)

        rel = DuckdbRelation.from_arrow(con, arrow_table_of(_create_bucket_data()))
        fs = make_feature_set("timestamp__floor_1_day")
        result = calculate_with(DuckdbTimeBucketization, rel, fs)

        col = list(result.to_arrow_table().column("timestamp__floor_1_day").to_pylist())

        assert len(col) == len(EXPECTED_FLOOR_1_DAY), f"row count {len(col)} != expected {len(EXPECTED_FLOOR_1_DAY)}"
        for i, (actual, expected) in enumerate(zip(col, EXPECTED_FLOOR_1_DAY)):
            if expected is None:
                assert actual is None, f"row {i}: expected None, got {actual!r}"
            else:
                # Both are tz-aware datetimes; ``==`` compares instants.
                if isinstance(actual, str):
                    actual = datetime.fromisoformat(actual)
                assert actual == expected, f"row {i}: {actual!r} != {expected!r}"
