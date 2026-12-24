"""Shared DuckDB helpers for time bucketization, resample, and aggregation.

Holds the epoch-anchored floor expression (so every DuckDB bucket/resample feature group floors identically),
wall-clock and instant SQL for a column's recorded non-UTC zone, a column-type lookup, a cast back to a
column's type, a whole-microsecond guard for ``TIMESTAMP_NS`` columns, and a float-only NaN-to-null wrap shared
by aggregation feature groups.
"""

from __future__ import annotations

import re
from collections.abc import Callable
from typing import TYPE_CHECKING, Any

from mloda.user.duckdb import pick_helper_column_name, quote_ident

if TYPE_CHECKING:
    from mloda.user.duckdb import DuckdbRelation

# DuckDB ``DATE_TRUNC`` unit names per logical unit.
DUCKDB_TRUNC_UNIT: dict[str, str] = {
    "minute": "minute",
    "hour": "hour",
    "day": "day",
    "week": "week",
    "month": "month",
    "year": "year",
}


def interval_literal(n: int, unit: str) -> str:
    """DuckDB interval literal for ``n`` units of ``unit``."""
    if unit == "minute":
        return f"INTERVAL {n} MINUTE"
    if unit == "hour":
        return f"INTERVAL {n} HOUR"
    if unit == "day":
        return f"INTERVAL {n} DAY"
    if unit == "week":
        return "INTERVAL 1 WEEK"
    if unit == "month":
        return "INTERVAL 1 MONTH"
    if unit == "year":
        return "INTERVAL 1 YEAR"
    raise ValueError(f"Unsupported time bucketization unit for DuckDB: {unit!r}")


def floor_expr(quoted_source: str, n: int, unit: str) -> str:
    """SQL flooring a DuckDB timestamp to the ``(n, unit)`` bucket.

    Shared entry point for both DuckDB backends. Requires a UTC session tz,
    guaranteed by ``DuckDBFramework`` (mloda >= 0.9.0); do not add a local pin.
    """
    if n == 1:
        return f"DATE_TRUNC('{DUCKDB_TRUNC_UNIT[unit]}', {quoted_source})"
    # ``n > 1`` is only valid for fixed-freq units (minute/hour/day).
    interval = interval_literal(n, unit)
    # Pin the origin to 1970-01-01 to match PyArrow's bucket alignment
    # (multiples since the epoch). Without an explicit origin, DuckDB's
    # ``time_bucket`` anchors sub-month widths at 2000-01-03, which
    # diverges from PyArrow on multi-day buckets. DATE auto-casts to both
    # TIMESTAMP and TIMESTAMPTZ so the same literal works for either
    # source column type.
    return f"time_bucket({interval}, {quoted_source}, DATE '1970-01-01')"


_FIXED_OFFSET = re.compile(r"^([+-])(\d{2}):(\d{2})$")


def _offset_interval(zone: str) -> str | None:
    """Minute interval literal of a fixed ``+hh:mm`` zone, None for a named zone."""
    match = _FIXED_OFFSET.match(zone)
    if match is None:
        return None
    minutes = int(match.group(2)) * 60 + int(match.group(3))
    return f"INTERVAL '{-minutes if match.group(1) == '-' else minutes}' MINUTE"


def zone_literal(zone: str) -> str:
    return "'" + zone.replace("'", "''") + "'"


def wall_clock_sql(quoted: str, zone: str) -> str:
    """SQL for the wall clock (naive TIMESTAMP) of the instant ``quoted`` in a non-UTC ``zone``.

    ``zone`` is a fixed ``+hh:mm`` offset or an IANA name; DuckDB's ``timezone`` rejects a fixed offset,
    so that case shifts by minutes.
    """
    interval = _offset_interval(zone)
    if interval is not None:
        return f"(timezone('UTC', {quoted}) + {interval})"
    return f"timezone({zone_literal(zone)}, {quoted})"


def localize_candidates(zone: str, wall: str) -> tuple[str, str, str, str, str, str]:
    """Core's ``localize`` candidates for a wall time: (before, after, before_valid, after_valid, before_off, after_off)."""
    z = zone_literal(zone)
    guess = f"timezone('UTC', {wall})"
    day = "INTERVAL '86400' SECOND"
    before_off = f"(timezone({z}, {guess} - {day}) - timezone('UTC', {guess} - {day}))"
    after_off = f"(timezone({z}, {guess} + {day}) - timezone('UTC', {guess} + {day}))"
    before = f"timezone('UTC', {wall} - {before_off})"
    after = f"timezone('UTC', {wall} - {after_off})"
    return (
        before,
        after,
        f"(timezone({z}, {before}) = {wall})",
        f"(timezone({z}, {after}) = {wall})",
        before_off,
        after_off,
    )


def instant_sql(wall: str, quoted_source: str, zone: str) -> str:
    """SQL for the instant (TIMESTAMPTZ) of the wall clock ``wall`` in a non-UTC ``zone``, as core's ``localize``.

    ``quoted_source`` is the instant ``wall`` was derived from. A repeated wall time keeps the source's offset
    (the earlier instant if it matches neither); a gap moves forward by its length.
    """
    interval = _offset_interval(zone)
    if interval is not None:
        return f"timezone('UTC', {wall} - {interval})"
    z = zone_literal(zone)
    row_offset = f"(timezone({z}, {quoted_source}) - timezone('UTC', {quoted_source}))"
    cand = f"timezone('UTC', {wall} - {row_offset})"
    before, after, before_valid, after_valid, before_off, after_off = localize_candidates(zone, wall)
    return (
        f"CASE WHEN timezone({z}, {cand}) = {wall} THEN {cand} "
        f"WHEN {before_valid} AND {after_valid} AND {before_off} <> {after_off} THEN {before} "
        f"WHEN {after_valid} AND NOT {before_valid} THEN {after} ELSE {before} END"
    )


def column_types(data: "DuckdbRelation") -> dict[str, str]:
    """Column name -> DuckDB type string, read from the relation's schema."""
    return dict(zip(data.columns, [str(t) for t in data.types]))


def is_null_type(type_name: str) -> bool:
    """Whether a DuckDB type string is the null type, which DuckDB 2 reports quoted."""
    return type_name.strip('"').upper() == "NULL"


def cast_to_column_type(expr: str, data: "DuckdbRelation", column: str) -> str:
    """Cast ``expr`` back to the type of ``column`` (DATE_TRUNC and interval math return TIMESTAMP us)."""
    return f"CAST(({expr}) AS {column_types(data)[column]})"


def assert_whole_microseconds(data: "DuckdbRelation", column: str, subject: str) -> None:
    """Reject a ``TIMESTAMP_NS`` column holding sub-microsecond digits."""
    if column_types(data)[column].upper() != "TIMESTAMP_NS":
        return
    quoted = quote_ident(column)
    # Projected as VARCHAR: as_py() on a sub-microsecond ns scalar needs pandas.
    sub_us = data.filter(f"epoch_ns({quoted}) % 1000 <> 0").project(f"CAST({quoted} AS VARCHAR)")
    offenders = sub_us.limit(1).to_arrow_table()
    if offenders.num_rows:
        raise ValueError(
            f"{subject} {column!r} has type TIMESTAMP_NS with a sub-microsecond value "
            f"({offenders.column(0)[0].as_py()}); DuckDB rounds nanoseconds to microseconds, "
            "so floor the values to whole microseconds first."
        )


_FLOAT_TYPES = ("FLOAT", "DOUBLE")

# DuckDB integer types narrower than 64 bits: they widen to BIGINT without overflow and fit exactly in a DOUBLE.
NARROW_INTEGER_TYPES = frozenset({"TINYINT", "SMALLINT", "INTEGER", "UTINYINT", "USMALLINT", "UINTEGER"})


def is_float(data: "DuckdbRelation", source_col: str) -> bool:
    """Whether ``source_col`` is a DuckDB FLOAT/DOUBLE column."""
    return column_types(data).get(source_col, "").upper() in _FLOAT_TYPES


_SIGNED_INTEGER_TYPES = frozenset({"TINYINT", "SMALLINT", "INTEGER", "BIGINT"})
_UNSIGNED_INTEGER_TYPES = frozenset({"UTINYINT", "USMALLINT", "UINTEGER", "UBIGINT", "BOOLEAN"})


def sum_cast_type(data: "DuckdbRelation", source_col: str) -> str | None:
    """The pinned SUM type of ``source_col`` (BIGINT signed, UBIGINT unsigned or boolean), None if uncast."""
    source_type = column_types(data).get(source_col, "").upper()
    if source_type in _SIGNED_INTEGER_TYPES:
        return "BIGINT"
    if source_type in _UNSIGNED_INTEGER_TYPES:
        return "UBIGINT"
    return None


def nan_to_null_sql(expr: str, column_type: str) -> str:
    """Wrap ``expr`` so NaN counts as null in aggregate functions, float columns only."""
    if column_type.upper() in _FLOAT_TYPES:
        return f"NULLIF({expr}, 'NaN')"
    return expr


# std/var agg_type -> the COVAR_POP/COVAR_SAMP call it maps to on float columns.
# STDDEV_*/VAR_* raise OutOfRangeException on NaN input; COVAR_*(x, x) equals VAR_*(x)
# but propagates NaN instead of raising.
_FLOAT_VAR_COVAR: dict[str, str] = {"var": "COVAR_POP", "var_pop": "COVAR_POP", "var_samp": "COVAR_SAMP"}
# std agg_type -> the var agg_type it reduces to, before being wrapped in SQRT.
_FLOAT_STD_TO_VAR: dict[str, str] = {"std": "var_pop", "std_pop": "var_pop", "std_samp": "var_samp"}


def nan_policy_agg_sql(
    data: "DuckdbRelation",
    source_col: str,
    source_sql: str,
    agg_type: str,
    agg_func: str,
    order_sql: str | None = None,
    *,
    cast_sum: bool = True,
) -> str:
    """Full aggregate call for ``agg_type``, applying the NaN policy natively.

    An integer or boolean ``sum`` is cast to its pinned type, raising out of range; ``cast_sum=False`` skips it
    (``relation.window()`` takes a single aggregate call, not a cast around it).

    ``mode`` returns a struct, so callers must extract ``.v``. It also needs ``order_sql``
    (a row-position order), because DuckDB's ``MODE`` breaks ties by the largest value.
    Float ``max`` becomes ``-MIN(-x)``: DuckDB sorts NaN highest, so MIN skips it and an all-NaN input stays NaN.
    Float std/var become ``COVAR_POP``/``COVAR_SAMP``, which propagate NaN instead of raising.
    Callers using ``window()`` must go through ``nan_policy_window`` instead: float std here
    returns ``SQRT(...)``, which cannot take an ``OVER`` clause.
    """
    if agg_type == "mode":
        if order_sql is None:
            raise ValueError("DuckDB mode needs a row-position order for first-occurrence ties")
        return f"MODE(CASE WHEN {source_sql} IS NOT NULL THEN struct_pack(v := {source_sql}) END ORDER BY {order_sql})"

    float_source = is_float(data, source_col)

    if float_source and agg_type == "median":
        # CAST to DOUBLE: MEDIAN of a FLOAT stays FLOAT, the pinned type is DOUBLE.
        return f"{agg_func}(CAST({nan_to_null_sql(source_sql, column_types(data).get(source_col, ''))} AS DOUBLE))"
    if float_source and agg_type == "max":
        return f"-MIN(-({source_sql}))"
    if float_source and agg_type in _FLOAT_STD_TO_VAR:
        return f"SQRT({nan_policy_agg_sql(data, source_col, source_sql, _FLOAT_STD_TO_VAR[agg_type], agg_func)})"
    if float_source and agg_type in _FLOAT_VAR_COVAR:
        return f"{_FLOAT_VAR_COVAR[agg_type]}({source_sql}, {source_sql})"
    sum_type = sum_cast_type(data, source_col) if cast_sum and agg_type == "sum" else None
    if sum_type is not None:
        return f"CAST({agg_func}({source_sql}) AS {sum_type})"
    return f"{agg_func}({source_sql})"


def nan_policy_window(
    data: "DuckdbRelation",
    source_col: str,
    source_sql: str,
    agg_type: str,
    agg_func: str,
    feature_name: str,
    order_sql: str | None = None,
    **window_kwargs: Any,
) -> "DuckdbRelation":
    """``data.window(...)`` applying the NaN policy.

    ``window()`` takes a single aggregate call, so std passes the variance call in and
    wraps the resulting column in ``SQRT`` afterward (an integer or boolean sum is cast the same way).
    """
    var_type = _FLOAT_STD_TO_VAR.get(agg_type) if is_float(data, source_col) else None
    agg_call = nan_policy_agg_sql(
        data, source_col, source_sql, var_type or agg_type, agg_func, order_sql, cast_sum=False
    )
    result = data.window(agg_call, feature_name, **window_kwargs)

    sum_type = sum_cast_type(data, source_col) if agg_type == "sum" else None
    if var_type is None and sum_type is None:
        return result

    quoted_feature = quote_ident(feature_name)
    wrapped = f"SQRT({quoted_feature})" if var_type is not None else f"CAST({quoted_feature} AS {sum_type})"
    keep = ", ".join(f"{wrapped} AS {quoted_feature}" if c == feature_name else quote_ident(c) for c in result.columns)
    return result.project(keep)


def with_input_position(
    data: "DuckdbRelation", feature_name: str, compute: Callable[["DuckdbRelation", str], "DuckdbRelation"]
) -> "DuckdbRelation":
    """Run ``compute(tagged, rn)`` with an input-position column ``rn``, then drop it; ``compute`` must keep row order."""
    rn = pick_helper_column_name(taken=set(data.columns) | {feature_name})
    result = compute(data.with_row_number(rn), rn)
    return result.project(", ".join(quote_ident(c) for c in result.columns if c != rn))


def preserve_row_order(
    data: "DuckdbRelation", feature_name: str, compute: Callable[["DuckdbRelation", str], "DuckdbRelation"]
) -> "DuckdbRelation":
    """``with_input_position`` for a ``compute`` that may reorder rows (raw SQL, joins): re-sorts on ``rn`` first."""
    return with_input_position(data, feature_name, lambda tagged, rn: compute(tagged, rn).order(quote_ident(rn)))


def keep_source_zone(
    result: DuckdbRelation, source: DuckdbRelation, source_col: str, feature_name: str
) -> DuckdbRelation:
    """Record the source column's zone on an output that returns a source value (min, max, mode, first, last)."""
    zone = source.time_zone(source_col)
    return result if zone is None else result.with_time_zone(feature_name, zone)
