"""DuckDB implementation for datetime extraction feature groups.

A tz-aware column with a recorded non-UTC zone (fixed offset or IANA name) yields the fields of its own wall clock."""

from __future__ import annotations

from typing import Any

from mloda.provider import ComputeFramework, FeatureSet, Implementation
from mloda.user.duckdb import DuckDBFramework, DuckdbRelation, quote_ident

from mloda.community.feature_groups.data_operations.duckdb_helpers import column_types, wall_clock_sql
from mloda.community.feature_groups.data_operations.row_preserving.datetime.base import (
    DateTimeFeatureGroup,
)

# DuckDB native function expressions for datetime extraction.
# dayofweek: DuckDB DAYOFWEEK returns 0=Sunday, 1=Monday, ..., 6=Saturday.
#   Convert to Python convention (0=Monday, 6=Sunday): (DAYOFWEEK(col) + 6) % 7
# is_weekend: DuckDB DAYOFWEEK 0=Sunday, 6=Saturday
_DUCKDB_DATETIME_EXPRS: dict[str, str] = {
    "year": "YEAR({col})",
    "month": "MONTH({col})",
    "day": "DAY({col})",
    "hour": "HOUR({col})",
    "minute": "MINUTE({col})",
    "second": "SECOND({col})",
    "dayofweek": "(DAYOFWEEK({col}) + 6) % 7",
    "is_weekend": "CASE WHEN {col} IS NULL THEN NULL WHEN DAYOFWEEK({col}) IN (0, 6) THEN CAST(1 AS BIGINT) ELSE CAST(0 AS BIGINT) END",
    "quarter": "QUARTER({col})",
}


class DuckdbDateTimeExtraction(Implementation[DateTimeFeatureGroup]):
    feature_group = DateTimeFeatureGroup
    compute_framework = DuckDBFramework

    @classmethod
    def calculate(
        cls, group: type[DateTimeFeatureGroup], data: Any, features: FeatureSet, framework: ComputeFramework | None
    ) -> Any:
        return group.extract_datetime(
            data, features, compute_datetime=cls._compute_datetime, is_date_source=cls._is_date_source
        )

    @staticmethod
    def _is_date_source(data: Any, source_col: str) -> bool:
        return column_types(data)[source_col] == "DATE"

    @classmethod
    def _compute_datetime(
        cls,
        data: Any,
        feature_name: str,
        source_col: str,
        op: str,
    ) -> DuckdbRelation:
        expr_template = _DUCKDB_DATETIME_EXPRS.get(op)
        if expr_template is None:
            raise ValueError(f"Unsupported datetime operation for DuckDB: {op}")

        quoted_source = quote_ident(source_col)
        zone = data.time_zone(source_col)
        column = quoted_source if zone is None or zone == "UTC" else wall_clock_sql(quoted_source, zone)
        expr = expr_template.format(col=column)
        quoted_feature = quote_ident(feature_name)

        raw_sql = f"*, {expr} AS {quoted_feature}"
        result: DuckdbRelation = data.project(raw_sql)
        return result
