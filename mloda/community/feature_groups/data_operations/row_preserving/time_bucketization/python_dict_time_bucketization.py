"""PythonDict implementation of time bucketization.

Bucket math runs directly on native ``datetime.datetime`` objects, which
(unlike SQLite's TEXT-stored offsets) carry genuine ``zoneinfo.ZoneInfo``
tzinfo, so DST-aware offsets recompute automatically; a named zone resolves each wall-grid
boundary with core's ``localize`` and compares instants.

Floors: minute/hour/day are all epoch-anchored (multiples of the bucket
duration since 1970-01-01), matching PyArrow's ``floor_temporal`` -- see
``python_dict_helpers.wall_clock_epoch_seconds`` for why the anchor is
computed from *wall-clock* fields rather than the true UTC instant. Week is
ISO-Monday; month/year use a calendar ``.replace(...)`` floor. ``ceil``
derives from floor plus one bucket, matching PyArrow's ``ceil_temporal``
convention; ``round`` is half-up, the distance to the midpoint measured in true
elapsed seconds (see ``_elapsed_seconds``; on a fixed offset that is the wall-clock
midpoint), so a DST-shortened/lengthened day is not silently treated as exactly 24
hours.
"""

from __future__ import annotations

from datetime import date, datetime, timedelta, timezone
from typing import Any

from mloda.provider import DEFAULT_TIME_RULE, ComputeFramework, FeatureSet, Implementation, localize
from mloda.user.python_dict import PythonDictFramework

from mloda.community.feature_groups.data_operations.python_dict_helpers import (
    SECONDS_PER_UNIT,
    floor_fixed_duration,
)
from mloda.community.feature_groups.data_operations.python_dict_helpers import (
    attach_tzinfo as _attach_tzinfo,
)
from mloda.community.feature_groups.data_operations.row_preserving.time_bucketization.base import (
    TIME_BUCKETIZATION_OPS,
    TimeBucketizationFeatureGroup,
)

# Calendar units whose ``ceil`` always advances by one bucket even on aligned
# input (matches PyArrow's ``ceil_temporal`` quirk for ``week`` / ``month`` /
# ``year``; fixed-freq units are idempotent on aligned input).
_CALENDAR_CEIL_ALWAYS_ADVANCES: frozenset[str] = frozenset({"week", "month", "year"})


def _elapsed_seconds(later: datetime, earlier: datetime) -> float:
    """True elapsed real-world seconds from *earlier* to *later*.

    Uses ``datetime.timestamp()`` rather than ``later - earlier``:
    ``datetime.timestamp()`` always resolves against the UTC epoch (a
    datetime with a *different* tzinfo object), so it correctly reflects any
    DST-driven UTC-offset change. Plain subtraction, by contrast, ignores
    ``tzinfo`` -- and any offset change it represents -- whenever both
    operands share the *same* tzinfo object (e.g. two datetimes both derived
    from one ``zoneinfo.ZoneInfo`` instance via ``_floor_dt``/
    ``_next_boundary``), silently assuming every local day/hour has the same
    real length. A day that crosses a DST transition is not 24 real hours;
    without this fix that error would leak into ``_round_dt``'s midpoint
    comparison.
    """

    def _epoch(dt: datetime) -> float:
        if dt.tzinfo is None:
            return dt.replace(tzinfo=timezone.utc).timestamp()
        return dt.timestamp()

    return _epoch(later) - _epoch(earlier)


def _floor_naive(wall: datetime, n: int, unit: str) -> datetime:
    """Floor a naive wall time to the start of its ``(n, unit)`` bucket."""
    if unit in SECONDS_PER_UNIT:
        return floor_fixed_duration(wall, n, unit)
    if unit == "week":
        day_floor = floor_fixed_duration(wall, 1, "day")
        return day_floor - timedelta(days=day_floor.weekday())
    if unit == "month":
        return wall.replace(day=1, hour=0, minute=0, second=0, microsecond=0)
    if unit == "year":
        return wall.replace(month=1, day=1, hour=0, minute=0, second=0, microsecond=0)
    raise ValueError(f"Unsupported time bucketization unit for PythonDict: {unit!r}")


def _next_naive(floored: datetime, n: int, unit: str) -> datetime:
    """The start of the bucket after the naive, already floored wall time ``floored``."""
    if unit == "minute":
        return floored + timedelta(minutes=n)
    if unit == "hour":
        return floored + timedelta(hours=n)
    if unit == "day":
        return floored + timedelta(days=n)
    if unit == "week":
        return floored + timedelta(days=7)
    if unit == "month":
        # floored always has day=1, so no day-of-month clamping is needed.
        year, month = floored.year, floored.month + 1
        if month > 12:
            year, month = year + 1, 1
        return floored.replace(year=year, month=month)
    if unit == "year":
        return floored.replace(year=floored.year + 1)
    raise ValueError(f"Unsupported time bucketization unit for PythonDict: {unit!r}")


def _is_named_zone(dt: datetime) -> bool:
    """Whether ``dt`` carries an IANA-style tzinfo (ZoneInfo, pytz) rather than a fixed offset."""
    return dt.tzinfo is not None and dt.tzinfo.utcoffset(None) is None


def _bounds(dt: datetime, n: int, unit: str) -> tuple[datetime, datetime]:
    """The floor and the next boundary of ``dt``'s bucket, both carrying ``dt``'s tzinfo.

    Boundaries come from the wall clock. A fixed offset re-attaches its tzinfo; a named zone resolves each
    boundary like core's ``localize`` (a gap moves forward, a repeated wall time keeps ``dt``'s offset).
    """
    floor_w = _floor_naive(dt.replace(tzinfo=None), n, unit)
    upper_w = _next_naive(floor_w, n, unit)
    if _is_named_zone(dt):
        offset = dt.utcoffset()
        return (
            localize(floor_w, dt.tzinfo, DEFAULT_TIME_RULE, source_offset=offset),  # type: ignore[arg-type]
            localize(upper_w, dt.tzinfo, DEFAULT_TIME_RULE, source_offset=offset),  # type: ignore[arg-type]
        )
    return _attach_tzinfo(floor_w, dt.tzinfo), _attach_tzinfo(upper_w, dt.tzinfo)


def _floor_dt(dt: datetime, n: int, unit: str) -> datetime:
    """Floor ``dt`` to the start of its ``(n, unit)`` bucket, preserving tzinfo."""
    return _bounds(dt, n, unit)[0]


def _ceil_dt(dt: datetime, n: int, unit: str) -> datetime:
    floored, upper = _bounds(dt, n, unit)
    if unit in _CALENDAR_CEIL_ALWAYS_ADVANCES:
        return upper
    if _elapsed_seconds(floored, dt) == 0:
        return floored
    return upper


def _round_dt(dt: datetime, n: int, unit: str) -> datetime:
    floored, upper = _bounds(dt, n, unit)
    if _elapsed_seconds(dt, floored) * 2 >= _elapsed_seconds(upper, floored):
        return upper
    return floored


_OP_FUNCS: dict[str, Any] = {
    "floor": _floor_dt,
    "ceil": _ceil_dt,
    "round": _round_dt,
}


class PythonDictTimeBucketization(Implementation[TimeBucketizationFeatureGroup]):
    """PythonDict backend for time bucketization."""

    feature_group = TimeBucketizationFeatureGroup
    compute_framework = PythonDictFramework

    @classmethod
    def calculate(
        cls,
        group: type[TimeBucketizationFeatureGroup],
        data: Any,
        features: FeatureSet,
        framework: ComputeFramework | None,
    ) -> Any:
        return group.bucketize(
            data, features, assert_timestamp=cls._assert_source_column_is_timestamp, compute_bucket=cls._compute_bucket
        )

    @classmethod
    def _assert_source_column_is_timestamp(cls, data: dict[str, list[Any]], source_col: str) -> None:
        """Reject ``datetime.date`` (DATE-only, no time component) sources; mirrors the DuckDB DATE-affinity guard."""
        for value in data[source_col]:
            if value is None:
                continue
            if isinstance(value, datetime):
                continue
            if isinstance(value, date):
                TimeBucketizationFeatureGroup._raise_non_timestamp_source(
                    source_col,
                    f"Python {type(value).__name__} (DATE-only value {value!r}, no time component; "
                    "convert to datetime before bucketizing)",
                )
            TimeBucketizationFeatureGroup._raise_non_timestamp_source(
                source_col, f"Python {type(value).__name__} (value {value!r})"
            )

    @classmethod
    def _compute_bucket(
        cls,
        data: dict[str, list[Any]],
        feature_name: str,
        source_col: str,
        op: str,
        n: int,
        unit: str,
    ) -> dict[str, list[Any]]:
        fn = _OP_FUNCS.get(op)
        if fn is None:
            raise ValueError(
                f"Unsupported bucket op {op!r} for PythonDict; supported: {sorted(TIME_BUCKETIZATION_OPS)}."
            )

        data = dict(data)
        col = data[source_col]
        data[feature_name] = [cls._bucket_value(fn, value, n, unit, source_col) for value in col]
        return data

    @staticmethod
    def _bucket_value(fn: Any, value: Any, n: int, unit: str, source_col: str) -> Any:
        """Bucket one value, rejecting a ns value near the range edge or a datetime edge overflow."""
        if value is None:
            return None
        if getattr(value, "unit", None) == "ns":  # duck-typed pd.Timestamp, no pandas import
            lo, hi = TimeBucketizationFeatureGroup._nanosecond_safe_window(n, unit)
            if not lo <= value.value <= hi:
                TimeBucketizationFeatureGroup._raise_boundary_out_of_range(source_col, value)
        try:
            return fn(value, n, unit)
        except (OverflowError, ValueError):
            TimeBucketizationFeatureGroup._raise_boundary_out_of_range(source_col, value)
