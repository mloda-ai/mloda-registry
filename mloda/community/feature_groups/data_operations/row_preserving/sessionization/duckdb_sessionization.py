"""DuckDB implementation of gap-threshold sessionization.

The session id is computed natively with two stacked window functions: an
inner ``LAG`` over ``epoch_us`` produces the per-row ``is_new`` flag (1 when the
row begins a new session; a null timestamp always does, nulls sort last), and
an outer running ``SUM`` over the same ordering turns the flags into a 0-based
session id. The gap is compared in integer microseconds (``epoch_us`` is
instant-based for TIMESTAMPTZ), so the strict ``gap > threshold`` boundary is
exact: threshold plus one microsecond starts a new session. TIMESTAMP_NS and
TIMESTAMPTZ_NS order columns compare ``epoch_ns`` as HUGEINT instead, so the gap
is exact to the nanosecond.
"""

from __future__ import annotations

from typing import Any

from mloda.provider import MICROS_PER_SECOND, ComputeFramework, FeatureSet, Implementation
from mloda.user.duckdb import DuckDBFramework, DuckdbRelation, pick_helper_column_name, quote_ident

from mloda.community.feature_groups.data_operations.duckdb_helpers import column_types, preserve_row_order
from mloda.community.feature_groups.data_operations.row_preserving.sessionization.base import (
    SessionizationFeatureGroup,
)


class DuckdbSessionization(Implementation[SessionizationFeatureGroup]):
    feature_group = SessionizationFeatureGroup
    compute_framework = DuckDBFramework

    @classmethod
    def calculate(
        cls,
        group: type[SessionizationFeatureGroup],
        data: Any,
        features: FeatureSet,
        framework: ComputeFramework | None,
    ) -> Any:
        return group.sessionize(data, features, compute_session=cls._compute_session)

    @classmethod
    def _compute_session(
        cls,
        data: DuckdbRelation,
        feature_name: str,
        order_col: str,
        threshold_seconds: int,
        partition_by: list[str],
    ) -> DuckdbRelation:
        def compute(rel: DuckdbRelation, rn: str) -> DuckdbRelation:
            is_new = pick_helper_column_name(taken=set(rel.columns) | {feature_name})

            # Safety: every identifier (column names, helper is_new, feature name,
            # view name) is quoted via quote_ident(); the only interpolated literal
            # is the integer threshold (microseconds or nanoseconds). No user-controlled string is inlined unquoted.
            order_type = column_types(rel)[order_col].upper().strip('"')
            if order_type in ("TIMESTAMP_NS", "TIMESTAMPTZ_NS"):
                epoch_fn, threshold = "epoch_ns", threshold_seconds * 1_000_000_000
            else:
                epoch_fn, threshold = "epoch_us", threshold_seconds * MICROS_PER_SECOND
            q_order = quote_ident(order_col)
            q_is_new = quote_ident(is_new)
            q_feature = quote_ident(feature_name)
            partition_cols = [quote_ident(c) for c in partition_by]

            partition_clause = f"PARTITION BY {', '.join(partition_cols)} " if partition_cols else ""
            q_rn = quote_ident(rn)
            # rn breaks (partition, order) ties by input position in both windows.
            window_def = f"w AS ({partition_clause}ORDER BY {q_order} NULLS LAST, {q_rn})"
            order_keys = ", ".join([*partition_cols, f"{q_order} NULLS LAST", q_rn])

            is_new_expr = (
                f"CASE WHEN {q_order} IS NULL OR LAG({q_order}) OVER w IS NULL "
                f"OR CAST({epoch_fn}({q_order}) AS HUGEINT) - CAST({epoch_fn}(LAG({q_order}) OVER w) AS HUGEINT) "
                f"> {threshold} "
                f"THEN 1 ELSE 0 END"
            )
            session_expr = (
                f"CAST(SUM({q_is_new}) OVER ("
                f"ORDER BY {order_keys} ROWS BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW"
                f") - 1 AS BIGINT)"
            )

            select_cols = ", ".join(quote_ident(c) for c in rel.columns)
            sql = (
                f"SELECT {select_cols}, {session_expr} AS {q_feature} "  # nosec
                f"FROM (SELECT *, {is_new_expr} AS {q_is_new} FROM session_src WINDOW {window_def})"
            )
            return rel.query("session_src", sql)

        return preserve_row_order(data, feature_name, compute)
