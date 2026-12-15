"""Shared by the pure Python references of binning, time bucketization and resample.

Boundaries come from the wall clock. For an IANA zone each boundary is localized under the core rule
(a gap moves forward, a repeated time keeps the value's offset) and ceil and round compare instants.
"""

from __future__ import annotations

import math
import re
from datetime import UTC, datetime, timedelta, tzinfo
from typing import TYPE_CHECKING

from mloda.provider import (
    DEFAULT_TIME_RULE,
    EPOCH_WALL,
    MICROS_PER_SECOND,
    TimeValueError,
    localize,
    wall_micros,
    zone_info,
)

if TYPE_CHECKING:
    import pyarrow as pa

_UNIT_MICROS = {"minute": 60 * MICROS_PER_SECOND, "hour": 3600 * MICROS_PER_SECOND, "day": 86400 * MICROS_PER_SECOND}
_FIXED_OFFSET = re.compile(r"^[+-]\d{2}:\d{2}$")


def bucket_index(offset: int | float, width: int | float) -> int:
    """Floor of offset / width: exact for ints; floats divide first because ``1.0 // 0.1 == 9.0``."""
    if isinstance(offset, int) and isinstance(width, int):
        return offset // width
    return math.floor(offset / width)


def assert_timestamp(
    table: pa.Table, column: str, operation: str = "time bucketization", *, allow_named_zone: bool = True
) -> None:
    """Reject a column that is not a ms or us timestamp with no zone, UTC, a fixed offset or (if allowed) a known zone."""
    import pyarrow as pa

    arrow_type = table.column(column).type
    if not pa.types.is_timestamp(arrow_type):
        raise ValueError(f"Source column {column!r} must be a timestamp for {operation}; got {arrow_type}.")
    if arrow_type.unit not in ("ms", "us"):
        raise ValueError(f"Source column {column!r} has unit {arrow_type.unit!r}; the reference takes ms or us.")
    tz = arrow_type.tz
    if tz is not None and tz != "UTC" and not _FIXED_OFFSET.match(tz):
        if not allow_named_zone:
            raise ValueError(
                f"Source column {column!r} has timezone {tz!r}; the reference takes UTC or a fixed offset."
            )
        try:
            zone_info(tz)
        except TimeValueError as exc:
            raise ValueError(f"Source column {column!r} has an unknown timezone {tz!r}.") from exc


def column_zone(tz: str | None) -> tzinfo | None:
    """The IANA zone of an Arrow timezone string, None for no zone, UTC or a fixed offset."""
    if tz is None or tz == "UTC" or _FIXED_OFFSET.match(tz):
        return None
    return zone_info(tz)


def _month_start(year: int, month: int) -> datetime:
    return datetime(year + (month - 1) // 12, (month - 1) % 12 + 1, 1)


def _bounds(wall: datetime, n: int, unit: str) -> tuple[datetime, datetime]:
    """The floor and the next boundary of the bucket holding ``wall``."""
    if unit in _UNIT_MICROS:
        width = n * _UNIT_MICROS[unit]
        floor = EPOCH_WALL + timedelta(microseconds=bucket_index(wall_micros(wall), width) * width)
        return floor, floor + timedelta(microseconds=width)
    if unit == "week":
        floor = wall.replace(hour=0, minute=0, second=0, microsecond=0) - timedelta(days=wall.weekday())
        return floor, floor + timedelta(days=7)
    if unit == "month":
        return _month_start(wall.year, wall.month), _month_start(wall.year, wall.month + 1)
    return datetime(wall.year, 1, 1), datetime(wall.year + 1, 1, 1)


def bucket_timestamp(value: datetime, op: str, n: int, unit: str, zone: tzinfo | None = None) -> datetime:
    """Floor, ceil or round ``value`` on its wall clock to ``n`` ``unit`` buckets.

    Without ``zone`` tzinfo is re-attached; with an IANA ``zone`` boundaries are localized and compared as instants.
    """
    if zone is None:
        wall = value.replace(tzinfo=None)
        floor, upper = _bounds(wall, n, unit)
        if op == "floor":
            result = floor
        elif op == "ceil":
            result = wall if floor == wall and unit in _UNIT_MICROS else upper
        else:
            result = upper if 2 * (wall - floor) >= upper - floor else floor
        return result.replace(tzinfo=value.tzinfo)
    local = value.astimezone(zone)
    wall = local.replace(tzinfo=None)
    offset = local.utcoffset()
    floor_w, upper_w = _bounds(wall, n, unit)
    floor_i = localize(floor_w, zone, DEFAULT_TIME_RULE, source_offset=offset)
    upper_i = localize(upper_w, zone, DEFAULT_TIME_RULE, source_offset=offset)
    if op == "floor":
        return floor_i
    floor_utc = floor_i.astimezone(UTC)
    local_utc = local.astimezone(UTC)
    if op == "ceil":
        return floor_i if floor_utc == local_utc and unit in _UNIT_MICROS else upper_i
    upper_utc = upper_i.astimezone(UTC)
    return upper_i if 2 * (local_utc - floor_utc) >= upper_utc - floor_utc else floor_i
