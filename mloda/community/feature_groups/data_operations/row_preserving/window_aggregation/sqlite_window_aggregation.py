"""SQLite implementation for window aggregation feature groups."""

from __future__ import annotations

import functools
from typing import Any

from mloda.provider import Cause, ComputeFramework, Divergence, DivergenceKind, FeatureSet, Implementation
from mloda.user.sqlite import SqliteFramework, SqliteRelation, quote_ident

from mloda.community.feature_groups.data_operations.errors import unsupported_agg_type_error
from mloda.community.feature_groups.data_operations.mask_utils import build_sql_case_when
from mloda.community.feature_groups.data_operations.row_preserving.window_aggregation.base import (
    WindowAggregationFeatureGroup,
)
from mloda.community.feature_groups.data_operations.sqlite_helpers import (
    encode_instant,
    is_temporal_extreme,
    readable_source_sql,
    require_readable_keys,
    temporal_source_type,
    window_temporal_extreme,
)

# Aggregation types that SQLite supports natively in window functions.
_SQLITE_AGG_FUNCS: dict[str, str] = {
    "sum": "SUM",
    "avg": "AVG",
    "mean": "AVG",
    "count": "COUNT",
    "min": "MIN",
    "max": "MAX",
}


class SqliteWindowAggregation(Implementation[WindowAggregationFeatureGroup]):
    feature_group = WindowAggregationFeatureGroup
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
        cls,
        group: type[WindowAggregationFeatureGroup],
        data: Any,
        features: FeatureSet,
        framework: ComputeFramework | None,
    ) -> Any:
        return group.aggregate(data, features, compute_window=functools.partial(cls._compute_window, checked=data))

    @classmethod
    def _compute_window(
        cls,
        data: SqliteRelation,
        feature_name: str,
        source_col: str,
        partition_by: list[str],
        agg_type: str,
        order_by: str | None = None,
        mask_spec: list[tuple[str, str, Any]] | None = None,
        *,
        checked: SqliteRelation | None = None,
    ) -> SqliteRelation:
        # The unchained input: checking the chained relation would re-run every earlier window view.
        checked = data if checked is None else checked
        agg_func = _SQLITE_AGG_FUNCS.get(agg_type)
        if agg_func is None:
            raise unsupported_agg_type_error(agg_type, _SQLITE_AGG_FUNCS.keys(), framework="SQLite")

        require_readable_keys(checked, "SQLite window aggregation", partition_by)

        quoted_source = quote_ident(source_col)
        source_type = temporal_source_type(data, source_col)
        if source_type is not None and is_temporal_extreme(agg_func, source_type):
            encoded = encode_instant(readable_source_sql(checked, source_col, mask_spec, "SQLite window aggregation"))
            return window_temporal_extreme(
                data, agg_func, encoded, feature_name, list(data.columns), source_type, partition_by=partition_by
            )

        source_sql = quoted_source
        if mask_spec is not None:
            source_sql = build_sql_case_when(SqliteFramework.mask_engine(), data, mask_spec, quoted_source)

        return data.window(f"{agg_func}({source_sql})", feature_name, partition_by=partition_by)
