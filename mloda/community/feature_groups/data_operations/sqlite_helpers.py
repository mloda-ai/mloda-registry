"""Shared SQLite helper utilities: declared column affinities and a native storage-class probe."""

from __future__ import annotations

import sqlite3
from collections.abc import Sequence
from typing import Any

import pyarrow as pa
from mloda.provider import TimeValueError
from mloda.user.sqlite import OrderBy, SqliteRelation, WindowFrame, pick_helper_column_name, quote_ident
from mloda_plugins.compute_framework.base_implementations.sqlite.sqlite_instant import (
    INSTANT_FN,
    register_instant_function,
)


def sqlite_numeric_type(arrow_type: pa.DataType, *, real: bool = False) -> str | None:
    """``INTEGER`` for an integer arrow type, ``REAL`` for a float (or when ``real``), else ``None``."""
    if real:
        return "REAL"
    if pa.types.is_integer(arrow_type):
        return "INTEGER"
    if pa.types.is_floating(arrow_type):
        return "REAL"
    return None


def instant_expr(data: SqliteRelation, column: str) -> str:
    """SQL for the instant of an ISO text column in integer microseconds (raises on unparsable text)."""
    register_instant_function(data.connection)
    return f"{INSTANT_FN}({quote_ident(column)})"


def unreadable_instant_error(data: SqliteRelation, column: str, subject: str) -> TimeValueError | None:
    """Error naming the first non-null value of ``column`` the instant function rejects, else None."""
    quoted = quote_ident(column)
    values = data.connection.execute(
        f"SELECT {quoted} FROM {quote_ident(data.table_name)} WHERE {quoted} IS NOT NULL"  # nosec
    ).fetchall()
    for (value,) in values:
        try:
            data.connection.execute(f"SELECT {INSTANT_FN}(?)", (value,)).fetchone()  # nosec
        except sqlite3.OperationalError:
            return TimeValueError(f"{subject} {column!r} must hold ISO 8601 timestamps or dates; got {value!r}.")
    return None


# Offset that keeps the zero-padded 18 digit instant positive from year 1 (+14:00) to year 9999.
_INSTANT_SHIFT = 10**17
_ENCODED_PREFIX = 18


def register_instant(connection: Any) -> None:
    """Register core's instant function on ``connection``."""
    register_instant_function(connection)


def is_temporal_extreme(agg_func: str, source_type: pa.DataType) -> bool:
    """True for MIN/MAX of a date or timestamp source, ordered by instant and typed as the source."""
    return agg_func in ("MIN", "MAX") and (pa.types.is_timestamp(source_type) or pa.types.is_date(source_type))


def encode_instant(value_sql: str) -> str:
    """SQL for ``value_sql`` prefixed by its zero-padded shifted instant (NULL stays NULL)."""
    return f"(printf('%0{_ENCODED_PREFIX}d', {INSTANT_FN}({value_sql}) + {_INSTANT_SHIFT}) || {value_sql})"


def decode_instant(encoded_sql: str) -> str:
    """SQL for the original text of an ``encode_instant`` value."""
    return f"substr({encoded_sql}, {_ENCODED_PREFIX + 1})"


def instant_extreme(func: str, value_sql: str) -> str:
    """SQL for the ``MIN``/``MAX`` of a date or timestamp text expression by instant, returning the original text."""
    return decode_instant(f"{func}({encode_instant(value_sql)})")


def hinted_types(data: SqliteRelation) -> dict[str, pa.DataType | None]:
    """Column name -> propagated type hint (None when unresolved); never scans rows."""
    hints = data.type_hints
    if hints is None:
        return dict.fromkeys(data.columns)
    return dict(zip(data.columns, hints, strict=True))


def temporal_source_type(data: SqliteRelation, column: str) -> pa.DataType | None:
    """The hinted date or timestamp type of ``column``, else ``None`` (unhinted text is never temporal)."""
    hint = hinted_types(data)[column]
    return hint if hint is not None and (pa.types.is_timestamp(hint) or pa.types.is_date(hint)) else None


def window_temporal_extreme(
    rel: SqliteRelation,
    func: str,
    encoded_sql: str,
    feature_name: str,
    keep: list[str],
    source_type: pa.DataType,
    partition_by: Sequence[str] = (),
    order_by: Sequence[str | OrderBy] = (),
    frame: WindowFrame | None = None,
) -> SqliteRelation:
    """Window ``func`` over an encoded date or timestamp, decode it, and keep ``keep`` plus the typed feature."""
    register_instant_function(rel.connection)
    types = hinted_types(rel)
    helper = pick_helper_column_name(taken=set(rel.columns) | {feature_name})
    windowed = rel.window(f"{func}({encoded_sql})", helper, partition_by=partition_by, order_by=order_by, frame=frame)
    kept = ", ".join(quote_ident(c) for c in keep)
    out = windowed.select(_raw_sql=f"{kept}, {decode_instant(quote_ident(helper))} AS {quote_ident(feature_name)}")
    # Keep core's zero-row probe and fallback types so unhinted columns stay typed on empty input.
    return SqliteRelation(
        out.connection,
        out.table_name,
        _is_view=True,
        _types=[*(types[c] for c in keep), source_type],
        _probe=out._probe,
        _fallback_types=out._fallback_types,
    )


def column_affinities(data: SqliteRelation) -> dict[str, str]:
    """Column name -> upper-cased declared type from ``PRAGMA table_info``; '' marks a computed column."""
    rows = data.connection.execute(f"PRAGMA table_info({quote_ident(data.table_name)})").fetchall()
    return {row[1]: (row[2] or "").upper() for row in rows}


def first_storage_class_outside(data: SqliteRelation, column: str, allowed: frozenset[str]) -> str | None:
    """First non-null value's ``typeof`` outside ``allowed`` (lower-case classes), or ``None``."""
    ordered = sorted(allowed)
    placeholders = ", ".join("?" for _ in ordered)
    sql = (
        f"SELECT typeof({quote_ident(column)}) "  # nosec
        f"FROM {quote_ident(data.table_name)} "
        f"WHERE {quote_ident(column)} IS NOT NULL AND typeof({quote_ident(column)}) NOT IN ({placeholders}) "
        f"LIMIT 1"
    )
    row = data.connection.execute(sql, ordered).fetchone()
    return None if row is None else str(row[0])


_HAS_OFFSET = "substr({q}, -6, 1) IN ('+', '-') AND substr({q}, -3, 1) = ':'"
_HAS_Z = "upper(substr({q}, -1)) = 'Z'"


def wall_clock_expr(quoted: str) -> str:
    """SQL expression that strips a trailing ``+HH:MM`` / ``-HH:MM`` offset or ``Z``, leaving the wall clock."""
    cond = _HAS_OFFSET.format(q=quoted)
    return (
        f"(CASE WHEN {cond} THEN substr({quoted}, 1, length({quoted}) - 6) "
        f"WHEN {_HAS_Z.format(q=quoted)} THEN substr({quoted}, 1, length({quoted}) - 1) ELSE {quoted} END)"
    )


def has_time_of_day_expr(quoted: str) -> str:
    """SQL predicate that is true when the wall clock has a ``HH:`` time of day after the date."""
    wall = wall_clock_expr(quoted)
    return f"(substr({wall}, 11, 1) IN (' ', 'T') AND substr({wall}, 14, 1) = ':')"


def offset_suffix_expr(quoted: str) -> str:
    """SQL expression that yields the trailing ``+HH:MM`` / ``-HH:MM`` offset (``Z`` as ``+00:00``) or ``''``."""
    cond = _HAS_OFFSET.format(q=quoted)
    return f"(CASE WHEN {cond} THEN substr({quoted}, -6) WHEN {_HAS_Z.format(q=quoted)} THEN '+00:00' ELSE '' END)"
