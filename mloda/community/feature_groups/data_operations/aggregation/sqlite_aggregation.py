"""SQLite implementation for aggregation feature groups."""

from __future__ import annotations

from typing import Any

import pyarrow as pa
from mloda.provider import Cause, ComputeFramework, Divergence, DivergenceKind, FeatureSet, Implementation
from mloda.user.sqlite import SqliteFramework, SqliteRelation, quote_ident
from mloda_plugins.compute_framework.base_implementations.sqlite.sqlite_relation import _next_table_name

from mloda.community.feature_groups.data_operations.aggregation.base import (
    AggregationFeatureGroup,
    AggregationSpec,
)
from mloda.community.feature_groups.data_operations.errors import unsupported_agg_type_error
from mloda.community.feature_groups.data_operations.mask_utils import build_sql_case_when
from mloda.community.feature_groups.data_operations.sqlite_helpers import (
    instant_extreme,
    is_temporal_extreme,
    register_instant,
    sqlite_numeric_type,
    temporal_source_type,
)

# Aggregation types that SQLite supports natively.
_SQLITE_AGG_FUNCS: dict[str, str] = {
    "sum": "SUM",
    "avg": "AVG",
    "mean": "AVG",
    "count": "COUNT",
    "min": "MIN",
    "max": "MAX",
}


class SqliteAggregation(Implementation[AggregationFeatureGroup]):
    feature_group = AggregationFeatureGroup
    compute_framework = SqliteFramework
    supported = frozenset(_SQLITE_AGG_FUNCS)
    divergences = (
        Divergence(
            kind=DivergenceKind.VARIANT,
            variant="nan_as_null",
            cause=Cause.BACKEND,
            subtypes=frozenset({"sum", "avg", "mean"}),
            reason="skips NaN",
        ),
        Divergence(
            kind=DivergenceKind.VARIANT,
            variant="nan_as_null",
            cause=Cause.BACKEND,
            subtypes=frozenset({"count"}),
            reason="does not count NaN",
        ),
    )

    @classmethod
    def calculate(
        cls, group: type[AggregationFeatureGroup], data: Any, features: FeatureSet, framework: ComputeFramework | None
    ) -> Any:
        return group.aggregate(data, features, compute_group=cls._compute_group)

    @classmethod
    def _compute_group(
        cls, data: SqliteRelation, specs: list[AggregationSpec], partition_by: list[str]
    ) -> SqliteRelation:
        for spec in specs:
            if spec.agg_type not in _SQLITE_AGG_FUNCS:
                raise unsupported_agg_type_error(spec.agg_type, _SQLITE_AGG_FUNCS.keys(), framework="SQLite")

        source_types = dict(zip(data.columns, data.types, strict=True))
        # Group by core's sort key (instant for hinted dates and timestamps); a temporal key is shown as its MIN text.
        temporal_keys = [col for col in partition_by if temporal_source_type(data, col) is not None]
        group_keys = ", ".join(data._sort_key(col) for col in partition_by)
        partition_cols = ", ".join(
            f"MIN({quote_ident(col)}) AS {quote_ident(col)}" if col in temporal_keys else quote_ident(col)
            for col in partition_by
        )
        typed: dict[str, pa.DataType] = {col: ts for col in temporal_keys if (ts := temporal_source_type(data, col))}
        agg_parts: list[str] = []
        for spec in specs:
            source_sql = quote_ident(spec.source_col)
            agg_func = _SQLITE_AGG_FUNCS[spec.agg_type]
            source_temporal = temporal_source_type(data, spec.source_col)
            if source_temporal is not None and is_temporal_extreme(agg_func, source_temporal):
                register_instant(data.connection)
                if spec.mask_spec is not None:
                    source_sql = build_sql_case_when(SqliteFramework.mask_engine(), data, spec.mask_spec, source_sql)
                typed[spec.feature_name] = source_temporal
                agg_parts.append(f"{instant_extreme(agg_func, source_sql)} AS {quote_ident(spec.feature_name)}")
                continue
            if spec.mask_spec is not None:
                source_sql = build_sql_case_when(SqliteFramework.mask_engine(), data, spec.mask_spec, source_sql)
            agg_expr = f"{agg_func}({source_sql})"
            if spec.agg_type == "count":
                agg_expr = f"CAST({agg_expr} AS INTEGER)"  # the declared type survives zero rows
                typed[spec.feature_name] = pa.int64()
            elif spec.agg_type == "avg" or spec.agg_type == "mean":
                agg_expr = f"CAST({agg_expr} AS REAL)"  # the declared type survives zero rows
                typed[spec.feature_name] = pa.float64()
            else:
                source_type = source_types[spec.source_col]
                sql_type = sqlite_numeric_type(source_type)
                if sql_type is not None:
                    agg_expr = f"CAST({agg_expr} AS {sql_type})"  # the declared type survives zero rows
            agg_parts.append(f"{agg_expr} AS {quote_ident(spec.feature_name)}")

        select_cols = f"{partition_cols}, " if partition_cols else ""
        group_by_clause = f" GROUP BY {group_keys}" if group_keys else ""
        new_name = _next_table_name()
        sql = (
            f"CREATE TEMP VIEW {quote_ident(new_name)} AS "  # nosec
            f"SELECT {select_cols}"
            f"{', '.join(agg_parts)} "
            f"FROM {quote_ident(data.table_name)}"
            f"{group_by_clause}"
        )
        data.connection.execute(sql)
        result = SqliteRelation(data.connection, new_name, _is_view=True)
        if not typed:
            return result
        # Hint only the temporal outputs; other columns stay unhinted so core infers them from values.
        return SqliteRelation(
            data.connection, new_name, _is_view=True, _types=[typed.get(col) for col in result.columns]
        )
