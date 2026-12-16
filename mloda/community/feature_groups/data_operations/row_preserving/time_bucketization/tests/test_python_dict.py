"""Tests for PythonDictTimeBucketization compute implementation."""

from __future__ import annotations

from typing import Any

import pytest

from mloda.community.feature_groups.data_operations.row_preserving.time_bucketization.python_dict_time_bucketization import (  # noqa: E501
    PythonDictTimeBucketization,
)
from mloda.testing.feature_groups.data_operations.helpers import calculate_with
from mloda.testing.feature_groups.data_operations.mixins.frameworks import PythonDictTestMixin
from mloda.testing.feature_groups.data_operations.row_preserving.time_bucketization.time_bucketization import (
    TimeBucketizationTestBase,
)


class TestPythonDictTimeBucketization(PythonDictTestMixin, TimeBucketizationTestBase):
    """All tests inherited from the base class."""

    @classmethod
    def implementation_class(cls) -> Any:
        return PythonDictTimeBucketization

    @classmethod
    def holds_wall_clock_past_nanosecond_range(cls) -> bool:
        return False

    def test_wall_clock_past_nanosecond_range_still_unsupported(self) -> None:
        """Pins core's ValueError for a tz-aware ns value past the ns range locally; flags when core can hold it."""
        from datetime import datetime, timezone
        from zoneinfo import ZoneInfo

        from mloda.user import DataType

        pa = pytest.importorskip("pyarrow")

        from mloda.testing.typed_data import TypedTestData

        instant = datetime(2262, 4, 11, 20, tzinfo=timezone.utc).astimezone(ZoneInfo("Asia/Tokyo"))
        data = TypedTestData({"ts": (DataType.TIMESTAMP_MICROS_TZ, [instant])})
        with pytest.raises(ValueError):
            self.create_test_data(data, arrow_types={"ts": pa.timestamp("ns", tz="Asia/Tokyo")})

    # -- Non-divisor bucket sizes (epoch-anchored floor regression guards) --

    def test_cross_framework_non_divisor_minute_bucket(self) -> None:
        """``n=7`` does not evenly divide 60: ``_floor_dt``'s ``(minute // n) * n``
        anchoring (reset to zero at the top of the enclosing hour) only agrees
        with PyArrow's epoch-anchored ``floor_temporal`` (multiples of the
        bucket duration since 1970-01-01 UTC) when ``n`` divides 60 evenly.
        Must match the live PyArrow oracle row-for-row via the shared
        ``_compare_bucket_with_reference`` mechanism (no hand-computed values).
        """
        self._compare_bucket_with_reference("timestamp__floor_7_minute")

    def test_cross_framework_non_divisor_hour_bucket(self) -> None:
        """``n=5`` does not evenly divide 24: same enclosing-day-vs-epoch
        anchoring mismatch as the 7-minute case, one level up. Must match the
        live PyArrow oracle row-for-row via the shared
        ``_compare_bucket_with_reference`` mechanism (no hand-computed values).
        """
        self._compare_bucket_with_reference("timestamp__floor_5_hour")


class TestPythonDictDateSourceRejected:
    """DATE-only source columns (Python datetime.date, no time component) are rejected.

    A pa.date32() Arrow column round-trips to plain datetime.date objects,
    which lack hour/minute/second and cannot be bucketized. Mirrors the
    DuckDB precedent (test_duckdb.TestDuckdbDateSourceRejected): the
    source-type guard rejects DATE-only columns with a clear ValueError
    before any bucket math runs.
    """

    def test_date_column_rejected(self) -> None:
        from datetime import date

        from mloda.testing.feature_groups.data_operations.helpers import make_feature_set

        data = {"timestamp": [date(2023, 1, 1)]}
        fs = make_feature_set("timestamp__floor_1_day")
        with pytest.raises(ValueError, match=r"(?i)timestamp|datetime|DATE"):
            calculate_with(PythonDictTimeBucketization, data, fs)


class TestPythonDictYear9999EdgeRejected:
    """A bucket boundary past Python's year 9999 raises a ValueError naming the column."""

    def test_ceil_past_year_9999_rejected(self) -> None:
        from datetime import datetime

        from mloda.testing.feature_groups.data_operations.helpers import make_feature_set

        data = {"timestamp": [datetime(9999, 12, 31, 12)]}
        fs = make_feature_set("timestamp__ceil_1_day")
        with pytest.raises(ValueError, match=r"['\"]timestamp['\"]"):
            calculate_with(PythonDictTimeBucketization, data, fs)


class TestPythonDictNonUtcTimezoneSupported:
    """Non-UTC tz-aware sources are fully supported, unlike SQLite's TEXT-storage guard.

    Counterpart to
    test_sqlite_result_type.TestSqliteResultTypeContract.test_dst_zone_month_floor_rejected:
    identical DST-crossing input, opposite contract. The ``zoneinfo.ZoneInfo`` path is covered
    by the pinned ``dst`` rows; this class covers the ``pytz`` path, whose tzinfo *type*
    ``pa.Array.to_pylist()`` yields only when ``pytz`` happens to be importable.
    """

    def test_dst_zone_month_floor_recomputes_offset_for_pytz_tzinfo(self) -> None:
        """A ``pytz`` ``DstTzInfo`` is pinned at construction (offset fixed to
        whatever transition period the original ``localize()`` call resolved)
        and does NOT recompute the DST offset when ``.replace(...)``-ed onto a
        different date -- unlike ``zoneinfo.ZoneInfo``, whose ``utcoffset()``
        resolves dynamically per-datetime. Named zones go through core ``localize``.
        """
        from datetime import datetime, timedelta

        from mloda.testing.feature_groups.data_operations.helpers import make_feature_set

        pytz = pytest.importorskip("pytz")

        berlin = pytz.timezone("Europe/Berlin")
        # DST (CEST, +2:00) is in effect: Europe/Berlin's 2023 DST window runs
        # March 26 - October 29.
        dt = berlin.localize(datetime(2023, 3, 31, 12, 0, 0))
        data = {"timestamp": [dt]}
        fs = make_feature_set("timestamp__floor_1_month")

        result = calculate_with(PythonDictTimeBucketization, data, fs)

        actual = result["timestamp__floor_1_month"][0]
        assert (actual.year, actual.month, actual.day, actual.hour, actual.minute, actual.second) == (
            2023,
            3,
            1,
            0,
            0,
            0,
        ), f"expected floor to 2023-03-01 00:00; got {actual!r}"
        assert actual.utcoffset() == timedelta(hours=1), (
            "March 1 2023 in Europe/Berlin is CET (+1:00); DST (CEST, +2:00) does not start "
            f"until March 26. Got utcoffset {actual.utcoffset()!r} -- the original March 31 "
            "CEST offset was carried over onto the floored March 1 date instead of being "
            "re-resolved for it."
        )

    def test_floor_1_hour_on_repeated_hour_second_pass_for_pytz_tzinfo(self) -> None:
        """The second pass of the repeated 01:30 (06:30Z) floors to 01:00 EST (06:00Z), not the first pass."""
        from datetime import datetime, timedelta, timezone

        from mloda.testing.feature_groups.data_operations.helpers import make_feature_set

        pytz = pytest.importorskip("pytz")

        eastern = pytz.timezone("America/New_York")
        dt = datetime(2023, 11, 5, 6, 30, tzinfo=timezone.utc).astimezone(eastern)
        data = {"timestamp": [dt]}
        fs = make_feature_set("timestamp__floor_1_hour")

        result = calculate_with(PythonDictTimeBucketization, data, fs)

        actual = result["timestamp__floor_1_hour"][0]
        assert actual.astimezone(timezone.utc) == datetime(2023, 11, 5, 6, 0, tzinfo=timezone.utc)
        assert actual.utcoffset() == timedelta(hours=-5)


class TestPythonDictRoundDstCrossing:
    """``round``'s distance-to-boundary math must use absolute (not wall-clock) elapsed time.

    The ``zoneinfo.ZoneInfo`` case is pinned by the ``dst`` rows; this class pins the
    ``pytz`` case, where a baked-in offset would make a 23 hour day look like 24.
    """

    def test_round_1_day_spring_forward_recomputes_offset_for_pytz_tzinfo(self) -> None:
        """Construct the pytz ``DstTzInfo`` directly so this reproduces regardless of the ambient dependency set.

        With a real (dynamic) ``zoneinfo.ZoneInfo`` tzinfo, this rounds DOWN
        to 2023-03-12 00:00 EST: the spring-forward day is 23 real hours (the
        02:00 -> 03:00 jump), so wall-clock noon is only 11 real hours past
        midnight -- short of the 11.5-hour midpoint of a 23-real-hour day.
        A ``pytz`` offset baked in by the original noon ``localize()`` call would make the day look like a plain 24
        real hours (noon is then exactly at, i.e. past-or-at, the midpoint)
        -- rounding UP to 2023-03-13 00:00 instead.
        """
        from datetime import datetime

        from mloda.testing.feature_groups.data_operations.helpers import make_feature_set

        pytz = pytest.importorskip("pytz")

        eastern = pytz.timezone("America/New_York")
        # Local noon, already past the 02:00 -> 03:00 spring-forward transition.
        dt = eastern.localize(datetime(2023, 3, 12, 12, 0, 0))
        data = {"timestamp": [dt]}
        fs = make_feature_set("timestamp__round_1_day")

        result = calculate_with(PythonDictTimeBucketization, data, fs)

        actual = result["timestamp__round_1_day"][0]
        assert (actual.year, actual.month, actual.day, actual.hour, actual.minute, actual.second) == (
            2023,
            3,
            12,
            0,
            0,
            0,
        ), (
            "expected floor to 2023-03-12 00:00 (11 real hours from midnight to noon is short "
            f"of the 23-real-hour day's 11.5-hour midpoint); got {actual!r}"
        )


class TestPythonDictCeilNanosecondTimestamp:
    """ceil advances past a boundary by one nanosecond or one microsecond, with no float rounding."""

    @pytest.mark.parametrize("tz", [None, "UTC", "America/New_York"], ids=["naive", "utc", "new_york"])
    def test_ceil_1_hour_one_nanosecond_past_boundary_advances(self, tz: str | None) -> None:
        from mloda.testing.feature_groups.data_operations.helpers import make_feature_set

        pd = pytest.importorskip("pandas")

        stamp = pd.Timestamp("2023-01-01 00:00:00.000000001")
        expected = pd.Timestamp("2023-01-01 01:00:00")
        if tz is not None:
            stamp = stamp.tz_localize(tz)
            expected = expected.tz_localize(tz)
        result = calculate_with(
            PythonDictTimeBucketization, {"timestamp": [stamp]}, make_feature_set("timestamp__ceil_1_hour")
        )

        assert result["timestamp__ceil_1_hour"][0] == expected

    def test_ceil_1_hour_one_microsecond_past_boundary_far_future_advances(self) -> None:
        from datetime import datetime

        from mloda.testing.feature_groups.data_operations.helpers import make_feature_set

        result = calculate_with(
            PythonDictTimeBucketization,
            {"timestamp": [datetime(2600, 1, 1, 0, 0, 0, 1)]},
            make_feature_set("timestamp__ceil_1_hour"),
        )

        assert result["timestamp__ceil_1_hour"][0] == datetime(2600, 1, 1, 1)
