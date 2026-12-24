"""DuckDB implementation of resample.

Floors the time column with the shared ``floor_expr`` epoch-anchored
expression (``DATE_TRUNC`` for n=1, ``time_bucket`` with a
``DATE '1970-01-01'`` origin for n>1 -- NOT the native 2000-01-03 anchor) so
buckets align with the reference. A tz-aware column with a recorded non-UTC
zone is bucketed on its own wall clock: the bucket key is the floor of the wall clock resolved back to an
instant, and the label keeps the zone. SQL ``SUM`` / ``AVG`` ignore nulls and
return NULL for all-null groups, and ``COUNT(col)`` counts non-null values,
so the null semantics already match the reference. Float ``max`` also skips
NaN, matching PyArrow's ``pc.max``.
"""

from __future__ import annotations

from typing import Any

from mloda.provider import ComputeFramework, FeatureSet, Implementation
from mloda.user.duckdb import DuckDBFramework, DuckdbRelation, quote_ident

from mloda.community.feature_groups.data_operations.duckdb_helpers import (
    assert_whole_microseconds,
    cast_to_column_type,
    column_types,
    floor_expr,
    instant_sql,
    is_null_type,
    nan_policy_agg_sql,
    wall_clock_sql,
)
from mloda.community.feature_groups.data_operations.row_changing.resample.base import (
    RESAMPLE_AGGS,
    ResampleAgg,
    ResampleFeatureGroup,
)

# Resample agg -> DuckDB aggregate function. SUM/AVG/MIN/MAX ignore nulls and
# return NULL for all-null groups; COUNT(col) counts non-null values. Float
# max additionally skips NaN.
_DUCKDB_AGG_FUNCS: dict[str, str] = {
    "mean": "AVG",
    "sum": "SUM",
    "count": "COUNT",
    "min": "MIN",
    "max": "MAX",
}


class DuckdbResample(Implementation[ResampleFeatureGroup]):
    """DuckDB backend for resample."""

    feature_group = ResampleFeatureGroup
    compute_framework = DuckDBFramework

    @classmethod
    def calculate(
        cls, group: type[ResampleFeatureGroup], data: Any, features: FeatureSet, framework: ComputeFramework | None
    ) -> Any:
        return group.resample(
            data,
            features,
            compute_resample=cls._compute_resample,
            column_semantics=cls.compute_framework.column_semantics,
        )

    @classmethod
    def _compute_resample(
        cls,
        data: DuckdbRelation,
        aggs: list[ResampleAgg],
        time_column: str,
        partition_by: list[str],
        n: int,
        unit: str,
    ) -> DuckdbRelation:
        for spec in aggs:
            if spec.agg not in _DUCKDB_AGG_FUNCS:
                raise ValueError(
                    f"Unsupported resample agg {spec.agg!r} for DuckDB; supported: {sorted(RESAMPLE_AGGS)}."
                )

        types = column_types(data)
        time_type = types[time_column].upper().strip('"')
        if is_null_type(time_type):
            raise ResampleFeatureGroup.time_column_error(time_column, "null")
        if time_type == "TIMESTAMPTZ_NS":
            raise ValueError(
                f"Resample time_column {time_column!r} has type {time_type}, which DuckDB rounds to microseconds "
                "before flooring; cast it to microseconds first."
            )
        assert_whole_microseconds(data, time_column, "Resample time_column")
        for spec in aggs:
            if spec.agg in ("min", "max") and types[spec.source_col].upper() == "INTERVAL":
                raise ResampleFeatureGroup.duration_min_max_error(spec.agg, spec.source_col, "DuckDB")

        quoted_time = quote_ident(time_column)
        zone = data.time_zone(time_column)
        if zone is None or zone == "UTC":
            floor_raw = floor_expr(quoted_time, n, unit)
        else:
            floor_raw = f"({instant_sql(floor_expr(wall_clock_sql(quoted_time, zone), n, unit), quoted_time, zone)})"
        floor_sql = cast_to_column_type(floor_raw, data, time_column)

        # Group keys: partition columns first, then the floored bucket. The
        # bucket is always a key, so the group list is never empty (whole-table
        # case has an empty partition list).
        partition_quoted = [quote_ident(col) for col in partition_by]
        group_exprs = [*partition_quoted, floor_sql]

        agg_parts = [
            nan_policy_agg_sql(
                data,
                spec.source_col,
                floor_sql if spec.source_col == time_column else quote_ident(spec.source_col),
                spec.agg,
                _DUCKDB_AGG_FUNCS[spec.agg],
            )
            + f" AS {quote_ident(spec.feature_name)}"
            for spec in aggs
        ]
        select_parts = [*partition_quoted, f"{floor_sql} AS {quoted_time}", *agg_parts]

        agg_sql = ", ".join(select_parts)
        group_sql = ", ".join(group_exprs)
        result: DuckdbRelation = data.aggregate(agg_sql, group_sql)
        # Order deterministically so the test's two separate ``to_arrow_table()``
        # extractions (bucket column, then agg column) stay row-aligned.
        result = result.order(group_sql)
        if zone is not None and zone != "UTC":
            result = result.with_time_zone(time_column, zone)
        return result
