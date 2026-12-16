"""Shared PyArrow helper utilities for data operations."""

from __future__ import annotations

import pyarrow as pa
import pyarrow.compute as pc

from mloda.community.feature_groups.data_operations.helper_columns import unique_helper_name


def fixed_offset_unsupported(arrow_type: pa.DataType) -> bool:
    """True when the installed Arrow (< 22) cannot handle this type's numeric fixed-offset timezone."""
    if pa.cpp_version_info.major >= 22 or not pa.types.is_timestamp(arrow_type):
        return False
    zone = arrow_type.tz
    return zone is not None and zone.startswith(("+", "-"))


def assert_temporal_timezone_supported(arrow_type: pa.DataType, source_col: str) -> None:
    """Numeric fixed-offset timezones need Arrow 22, including empty and all-null columns."""
    if fixed_offset_unsupported(arrow_type):
        zone = arrow_type.tz
        raise ValueError(
            f"Source column {source_col!r} has fixed-offset timezone {zone!r}; temporal operations require "
            f"PyArrow >= 22.0.0 for fixed offsets (installed: {pa.__version__}). "
            "Upgrade PyArrow or convert the source to UTC before this operation."
        )


_UNIT_PER_SECOND = {"s": 1, "ms": 10**3, "us": 10**6, "ns": 10**9}


def is_named_zone(arrow_type: pa.DataType) -> bool:
    """Whether ``arrow_type`` is a timestamp with an IANA zone (not naive, UTC or a fixed offset)."""
    zone = arrow_type.tz
    return zone is not None and zone != "UTC" and not zone.startswith(("+", "-"))


def localize_wall(wall: pa.Array | pa.ChunkedArray, source: pa.Array | pa.ChunkedArray) -> pa.Array | pa.ChunkedArray:
    """Instants of naive wall times in the zone of ``source``, as core's ``localize`` with the default rule.

    A gap moves forward by its length; a repeated wall time keeps the offset of the matching ``source`` value,
    the earlier instant when that offset is neither. The result has the type of ``source``.
    """
    unit = source.type.unit
    day = pa.scalar(86400 * _UNIT_PER_SECOND[unit], pa.duration(unit))
    as_int = pa.int64()
    naive = pa.timestamp(unit)

    def offset(naive_instant: pa.Array | pa.ChunkedArray) -> pa.Array | pa.ChunkedArray:
        # the zone's offset at a naive UTC instant: its wall clock minus the instant itself
        zoned = naive_instant.cast(as_int).cast(source.type)
        return pc.subtract(pc.local_timestamp(zoned), naive_instant)

    def candidate(off: pa.Array | pa.ChunkedArray) -> tuple[pa.Array | pa.ChunkedArray, pa.Array | pa.ChunkedArray]:
        instant = pc.subtract(wall, off)
        return instant, pc.equal(pc.local_timestamp(instant.cast(as_int).cast(source.type)), wall)

    before_off = offset(pc.subtract(wall, day))
    after_off = offset(pc.add(wall, day))
    before, before_ok = candidate(before_off)
    after, after_ok = candidate(after_off)
    source_off = pc.subtract(pc.local_timestamp(source), source.cast(as_int).cast(naive))
    repeated = pc.and_(pc.and_(before_ok, after_ok), pc.not_equal(before_off, after_off))
    use_after = pc.if_else(repeated, pc.equal(source_off, after_off), pc.and_(after_ok, pc.invert(before_ok)))
    return pc.if_else(use_after, after, before).cast(as_int).cast(source.type)


def nan_safe_not_equal(
    curr: pa.Array | pa.ChunkedArray, prev: pa.Array | pa.ChunkedArray
) -> pa.Array | pa.ChunkedArray:
    """Like ``pc.not_equal``, but two NaN neighbours compare equal (unlike native ``!=``).

    ``pc.not_equal(nan, nan)`` is ``True`` (Arrow follows IEEE-754 float comparisons),
    which would split a NaN-keyed partition into one row per NaN -- unlike
    ``Table.group_by()``, which merges all NaN keys of a column into a single group. Null
    handling is untouched (a null operand still yields a null result); only the NaN-vs-NaN
    case flips from "changed" to "unchanged". ``curr`` and ``prev`` must be same-typed
    slices of the same column (the float check reads ``curr.type`` only).
    """
    result = pc.not_equal(curr, prev)
    if pa.types.is_floating(curr.type):
        both_nan = pc.and_(pc.fill_null(pc.is_nan(curr), False), pc.fill_null(pc.is_nan(prev), False))
        result = pc.and_(result, pc.invert(both_nan))
    return result


def needs_all_nan_repair(agg: str, arrow_type: pa.DataType) -> bool:
    """True for a float ``min``/``max``, whose all-NaN group older Arrow returns as an infinity."""
    return agg in {"min", "max"} and pa.types.is_floating(arrow_type)


def restore_all_nan_extrema(
    values: pa.Array | pa.ChunkedArray | pa.Scalar, all_nan: pa.Array | pa.ChunkedArray | pa.Scalar
) -> pa.Array | pa.ChunkedArray | pa.Scalar:
    """Put NaN back where ``all_nan`` holds (PyArrow before 26 returns an infinity there)."""
    flag = pc.fill_null(all_nan, False)
    return pc.if_else(flag, pa.scalar(float("nan"), type=values.type), values)


def append_all_nan_flags(
    table: pa.Table, specs: list[tuple[str, str]], taken: set[str], base: str
) -> tuple[pa.Table, dict[str, str]]:
    """Append an ``is_nan`` flag per distinct float min/max source; return the table and ``{source: helper}``."""
    helpers: dict[str, str] = {}
    for agg, source in specs:
        if source not in helpers and needs_all_nan_repair(agg, table.column(source).type):
            helper = unique_helper_name(base, taken)
            taken.add(helper)
            helpers[source] = helper
            table = table.append_column(helper, pc.is_nan(table.column(source)))
    return table, helpers


def repair_all_nan_extrema(result: pa.Table, specs: list[tuple[str, str, str]], helpers: dict[str, str]) -> pa.Table:
    """Restore NaN in min/max features whose source has a flag, then drop the flag columns."""
    for name, agg, source in specs:
        if agg in {"min", "max"} and source in helpers:
            corrected = restore_all_nan_extrema(result.column(name), result.column(helpers[source]))
            result = result.set_column(result.schema.get_field_index(name), name, corrected)
    return result.drop_columns(list(helpers.values()))


def rename_aggregates_by_position(grouped: pa.Table, keys: list[str], names: list[str]) -> pa.Table:
    """Rename the aggregate columns of a ``group_by().aggregate()`` result by position.

    Auto names collide for a shared source + func. Newer PyArrow puts the keys first, older
    puts them last; anything else is an internal invariant violation.
    """
    columns = list(grouped.column_names)
    k = len(keys)
    if columns[:k] == keys:
        offset = k
    elif columns[len(columns) - k :] == keys:
        offset = 0
    else:
        raise ValueError(f"Unexpected group_by output columns {columns}: keys {keys} are neither first nor last.")
    for i, name in enumerate(names):
        columns[offset + i] = name
    return grouped.rename_columns(columns)
