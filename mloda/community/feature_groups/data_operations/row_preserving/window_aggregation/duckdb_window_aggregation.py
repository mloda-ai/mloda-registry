"""DuckDB implementation for window aggregation feature groups."""

from __future__ import annotations

from typing import Any

from mloda.provider import ComputeFramework, FeatureSet, Implementation
from mloda.user.duckdb import DuckDBFramework, DuckdbRelation, Unbounded, WindowFrame, quote_ident

from mloda.community.feature_groups.data_operations.duckdb_helpers import (
    keep_source_zone,
    nan_policy_window,
    with_input_position,
)
from mloda.community.feature_groups.data_operations.errors import unsupported_agg_type_error
from mloda.community.feature_groups.data_operations.mask_utils import build_sql_case_when
from mloda.community.feature_groups.data_operations.row_preserving.window_aggregation.base import (
    WindowAggregationFeatureGroup,
)

# All aggregation types are natively supported by DuckDB window functions.
_DUCKDB_AGG_FUNCS: dict[str, str] = {
    "sum": "SUM",
    "avg": "AVG",
    "mean": "AVG",
    "count": "COUNT",
    "min": "MIN",
    "max": "MAX",
    "std": "STDDEV_POP",
    "var": "VAR_POP",
    "std_pop": "STDDEV_POP",
    "std_samp": "STDDEV_SAMP",
    "var_pop": "VAR_POP",
    "var_samp": "VAR_SAMP",
    "median": "MEDIAN",
    "mode": "MODE",
    "nunique": "COUNT_DISTINCT",  # handled specially: COUNT(DISTINCT col) syntax
    "first": "FIRST_VALUE",
    "last": "LAST_VALUE",
}


_SOURCE_VALUE_AGGS = ("min", "max", "mode", "first", "last")


class DuckdbWindowAggregation(Implementation[WindowAggregationFeatureGroup]):
    feature_group = WindowAggregationFeatureGroup
    compute_framework = DuckDBFramework

    @classmethod
    def calculate(
        cls,
        group: type[WindowAggregationFeatureGroup],
        data: Any,
        features: FeatureSet,
        framework: ComputeFramework | None,
    ) -> Any:
        return group.aggregate(data, features, compute_window=cls._compute_window)

    @classmethod
    def _compute_window(
        cls,
        data: DuckdbRelation,
        feature_name: str,
        source_col: str,
        partition_by: list[str],
        agg_type: str,
        order_by: str | None = None,
        mask_spec: list[tuple[str, str, Any]] | None = None,
    ) -> DuckdbRelation:
        result = cls._window(data, feature_name, source_col, partition_by, agg_type, order_by, mask_spec)
        if agg_type in _SOURCE_VALUE_AGGS:
            result = keep_source_zone(result, data, source_col, feature_name)
        return result

    @classmethod
    def _window(
        cls,
        data: DuckdbRelation,
        feature_name: str,
        source_col: str,
        partition_by: list[str],
        agg_type: str,
        order_by: str | None = None,
        mask_spec: list[tuple[str, str, Any]] | None = None,
    ) -> DuckdbRelation:
        # Safety: the projection string is composed entirely from quote_ident()-quoted
        # identifiers and hardcoded SQL function names from _DUCKDB_AGG_FUNCS. No
        # user-controlled strings are interpolated without quoting.
        quoted_source = quote_ident(source_col)

        source_sql = quoted_source
        if mask_spec is not None:
            source_sql = build_sql_case_when(DuckDBFramework.mask_engine(), data, mask_spec, quoted_source)

        if agg_type == "nunique":
            return data.window(f"COUNT(DISTINCT {source_sql})", feature_name, partition_by=partition_by)

        if agg_type in ("first", "last"):
            return cls._compute_first_last(data, feature_name, source_sql, partition_by, agg_type, order_by)

        agg_func = _DUCKDB_AGG_FUNCS.get(agg_type)
        if agg_func is None:
            raise unsupported_agg_type_error(agg_type, _DUCKDB_AGG_FUNCS.keys(), framework="DuckDB")

        def window(rel: DuckdbRelation, order_sql: str | None = None) -> DuckdbRelation:
            return nan_policy_window(
                rel,
                source_col,
                source_sql,
                agg_type,
                agg_func,
                feature_name,
                order_sql=order_sql,
                partition_by=partition_by,
            )

        if agg_type != "mode":
            return window(data)
        result = with_input_position(data, feature_name, lambda rel, rn: window(rel, quote_ident(rn)))
        # MODE returns a struct; extract .v with one projection that keeps column order.
        quoted_feature = quote_ident(feature_name)
        keep = ", ".join(
            f"{quoted_feature}.v AS {quoted_feature}" if c == feature_name else quote_ident(c) for c in result.columns
        )
        return result.project(keep)

    @classmethod
    def _compute_first_last(
        cls,
        data: DuckdbRelation,
        feature_name: str,
        source_sql: str,
        partition_by: list[str],
        agg_type: str,
        order_by: str | None = None,
    ) -> DuckdbRelation:
        """PyArrow parity: DuckDB's default ordered-window frame is
        ROWS BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW, which makes
        LAST_VALUE return the current row instead of the partition-wide
        last. Explicit UNBOUNDED PRECEDING AND UNBOUNDED FOLLOWING restores
        full-partition visibility to match PyArrow group_by().aggregate().
        Ties in order_by break by input order."""
        agg_func = _DUCKDB_AGG_FUNCS[agg_type]
        return with_input_position(
            data,
            feature_name,
            lambda rel, rn: rel.window(
                f"{agg_func}({source_sql} IGNORE NULLS)",
                feature_name,
                partition_by=partition_by,
                order_by=[order_by, rn] if order_by else [rn],
                frame=WindowFrame("rows", Unbounded(), Unbounded()),
            ),
        )
