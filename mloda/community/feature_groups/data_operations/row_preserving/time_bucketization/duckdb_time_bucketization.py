"""DuckDB implementation of time bucketization.

Floors use ``DATE_TRUNC`` for calendar/single-unit cases (Mon-anchored for
``week``, verified) and ``time_bucket`` for fixed-freq ``n > 1`` cases.
Ceil uses CASE-based projection that matches PyArrow's
``ceil_temporal(ceil_is_strictly_greater=False)`` per-unit quirk: idempotent
on aligned for fixed-freq, always-advancing for calendar units. Round is
half-up via midpoint comparison on epoch seconds (matches PyArrow's
``round_temporal`` default).

A tz-aware column with a recorded non-UTC zone (fixed offset or IANA name) is bucketed on the column's own
wall clock: the floor and the next boundary are computed there and resolved back to instants (a gap moves
forward, a repeated wall time keeps the row's own offset), ceil is aligned when the instant equals the floor,
and round compares elapsed time to the midpoint. The result keeps the source zone. Naive and UTC columns
use the plain SQL.
"""

from __future__ import annotations

from typing import Any

from mloda.provider import ComputeFramework, FeatureSet, Implementation
from mloda.user.duckdb import DuckDBFramework, DuckdbRelation, quote_ident

from mloda.community.feature_groups.data_operations.duckdb_helpers import (
    cast_to_column_type,
    column_types,
    floor_expr,
    instant_sql,
    interval_literal,
    wall_clock_sql,
)
from mloda.community.feature_groups.data_operations.row_preserving.time_bucketization.base import (
    TIME_BUCKETIZATION_OPS,
    TimeBucketizationFeatureGroup,
)

# Calendar units whose ``ceil`` always advances by one bucket even on
# aligned input (matches PyArrow's ``ceil_temporal`` quirk for
# ``week`` / ``month`` / ``year``).
_CALENDAR_CEIL_ALWAYS_ADVANCES: frozenset[str] = frozenset({"week", "month", "year"})

# DuckDB type names that imply a timestamp source. Parameterized variants
# (``TIMESTAMP_NS``, ``TIMESTAMP WITH TIME ZONE``) are matched as prefixes.
# Bare DATE is intentionally NOT accepted: round at sub-day units fails
# inside the SQL with a cryptic BinderException about epoch(BIGINT). Users
# with DATE columns should cast to TIMESTAMP before bucketing.
_DUCKDB_TIMESTAMP_PREFIXES: tuple[str, ...] = (
    "TIMESTAMP",
    "DATETIME",
)

# DuckDB has no date_trunc / time_bucket kernel for TIMESTAMPTZ_NS (plain TIMESTAMP WITH TIME ZONE is fine).
_UNSUPPORTED_TIMESTAMP_TYPE = "TIMESTAMPTZ_NS"


def _bucket_seconds_for_fixed_freq(n: int, unit: str) -> int:
    """Length of one ``(n, unit)`` bucket in seconds (fixed-freq only)."""
    if unit == "minute":
        return 60 * n
    if unit == "hour":
        return 3600 * n
    if unit == "day":
        return 86400 * n
    raise ValueError(f"Bucket-seconds helper called for non-fixed-freq unit: {unit!r}")


class DuckdbTimeBucketization(Implementation[TimeBucketizationFeatureGroup]):
    """DuckDB backend for time bucketization."""

    feature_group = TimeBucketizationFeatureGroup
    compute_framework = DuckDBFramework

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
    def _assert_source_column_is_timestamp(cls, data: DuckdbRelation, source_col: str) -> None:
        type_by_column = column_types(data)
        dtype_str = type_by_column[source_col]
        upper = dtype_str.upper()
        if not any(upper == p or upper.startswith(p) for p in _DUCKDB_TIMESTAMP_PREFIXES):
            TimeBucketizationFeatureGroup._raise_non_timestamp_source(source_col, dtype_str)
        if upper == _UNSUPPORTED_TIMESTAMP_TYPE:
            raise ValueError(
                f"Source column {source_col!r} has type {dtype_str}, which DuckDB cannot bucketize; "
                f"cast it to TIMESTAMPTZ (microseconds) first."
            )

    @classmethod
    def _compute_bucket(
        cls,
        data: DuckdbRelation,
        feature_name: str,
        source_col: str,
        op: str,
        n: int,
        unit: str,
    ) -> DuckdbRelation:
        if op not in TIME_BUCKETIZATION_OPS:
            raise ValueError(f"Unsupported bucket op {op!r} for DuckDB; supported: {sorted(TIME_BUCKETIZATION_OPS)}.")

        quoted_source = quote_ident(source_col)
        quoted_feature = quote_ident(feature_name)
        interval = interval_literal(n, unit)
        zone = data.time_zone(source_col)
        if zone is not None and zone != "UTC":
            wall_floor = floor_expr(wall_clock_sql(quoted_source, zone), n, unit)
            floor_sql = f"({instant_sql(wall_floor, quoted_source, zone)})"
            ceil_next = f"({instant_sql(f'({wall_floor} + {interval})', quoted_source, zone)})"
        else:
            zone = None
            floor_sql = floor_expr(quoted_source, n, unit)
            ceil_next = f"({floor_sql} + {interval})"

        if op == "floor":
            result_expr = floor_sql
        elif op == "ceil":
            if unit in _CALENDAR_CEIL_ALWAYS_ADVANCES:
                # Calendar units always advance.
                result_expr = f"CASE WHEN {quoted_source} IS NULL THEN NULL ELSE {ceil_next} END"
            else:
                result_expr = (
                    f"CASE "
                    f"WHEN {quoted_source} IS NULL THEN NULL "
                    f"WHEN {quoted_source} = {floor_sql} THEN {floor_sql} "
                    f"ELSE {ceil_next} "
                    f"END"
                )
        else:  # round
            result_expr = cls._round_expression(
                quoted_source, n, unit, floor_sql, ceil_next, elapsed_midpoint=zone is not None
            )

        if column_types(data)[source_col].upper() == "TIMESTAMP_NS":
            cls._assert_boundaries_in_range(data, source_col, quoted_source, n, unit)
            cls._assert_whole_microseconds(data, source_col, quoted_source)
        raw_sql = f"*, {cast_to_column_type(result_expr, data, source_col)} AS {quoted_feature}"
        result: DuckdbRelation = data.project(raw_sql)
        if zone is not None:
            result = result.with_time_zone(feature_name, zone)
        return result

    @staticmethod
    def _assert_boundaries_in_range(
        data: DuckdbRelation, source_col: str, quoted_source: str, n: int, unit: str
    ) -> None:
        """Reject ns values within bucket width + 7 days of the representable range edge."""
        lo, hi = TimeBucketizationFeatureGroup._nanosecond_safe_window(n, unit)
        bad = f"epoch_ns({quoted_source}) < {lo} OR epoch_ns({quoted_source}) > {hi}"
        offenders = data.filter(bad).project(quoted_source).limit(1).to_arrow_table()
        if offenders.num_rows:
            TimeBucketizationFeatureGroup._raise_boundary_out_of_range(source_col, offenders.column(0)[0].as_py())

    @staticmethod
    def _assert_whole_microseconds(data: DuckdbRelation, source_col: str, quoted_source: str) -> None:
        """Reject ns values with sub-microsecond digits."""
        sub_us = data.filter(f"epoch_ns({quoted_source}) % 1000 <> 0").project(quoted_source).limit(1).to_arrow_table()
        if sub_us.num_rows:
            raise ValueError(
                f"Time bucketization source column {source_col!r} has type TIMESTAMP_NS with a sub-microsecond "
                f"value ({sub_us.column(0)[0].as_py()!r}); DuckDB rounds nanoseconds to microseconds before "
                f"bucketing, so floor the values to whole microseconds first."
            )

    @classmethod
    def _round_expression(
        cls,
        quoted_source: str,
        n: int,
        unit: str,
        floor_sql: str,
        ceil_next: str,
        *,
        elapsed_midpoint: bool = False,
    ) -> str:
        """SQL expression for round-half-up bucketization.

        Uses ``EPOCH(col - floored) >= bucket_seconds / 2`` for fixed-freq
        units, and ``EPOCH(col - floored) * 2 >= EPOCH(ceil_next - floored)``
        for calendar units (whose bucket lengths vary per row).
        ``elapsed_midpoint`` uses the second form for every unit: a zoned day can be 23 or 25 hours long.
        """
        offset_seconds = f"EPOCH({quoted_source} - {floor_sql})"
        if unit in {"minute", "hour", "day"} and not elapsed_midpoint:
            half = _bucket_seconds_for_fixed_freq(n, unit) / 2.0
            return (
                f"CASE "
                f"WHEN {quoted_source} IS NULL THEN NULL "
                f"WHEN {offset_seconds} >= {half} THEN {ceil_next} "
                f"ELSE {floor_sql} "
                f"END"
            )
        bucket_seconds = f"EPOCH({ceil_next} - {floor_sql})"
        return (
            f"CASE "
            f"WHEN {quoted_source} IS NULL THEN NULL "
            f"WHEN {offset_seconds} * 2 >= {bucket_seconds} THEN {ceil_next} "
            f"ELSE {floor_sql} "
            f"END"
        )
