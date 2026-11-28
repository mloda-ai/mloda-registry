"""DuckDB implementation for rank feature groups."""

from __future__ import annotations

from typing import Any

from mloda.provider import ComputeFramework, FeatureSet, Implementation
from mloda.user.duckdb import DuckDBFramework, DuckdbRelation, OrderBy, pick_helper_column_name, quote_ident

from mloda.community.feature_groups.data_operations.duckdb_helpers import is_float, with_input_position
from mloda.community.feature_groups.data_operations.row_preserving.rank.base import (
    RankFeatureGroup,
)

_DUCKDB_RANK_FUNCS: dict[str, str] = {
    "row_number": "ROW_NUMBER()",
    "rank": "RANK()",
    "dense_rank": "DENSE_RANK()",
    "percent_rank": "PERCENT_RANK()",
}


class DuckdbRank(Implementation[RankFeatureGroup]):
    feature_group = RankFeatureGroup
    compute_framework = DuckDBFramework

    @classmethod
    def calculate(
        cls, group: type[RankFeatureGroup], data: Any, features: FeatureSet, framework: ComputeFramework | None
    ) -> Any:
        return group.rank(data, features, compute_rank=cls._compute_rank)

    @classmethod
    def _compute_rank(
        cls,
        data: DuckdbRelation,
        feature_name: str,
        partition_by: list[str],
        order_by: str,
        rank_type: str,
    ) -> DuckdbRelation:
        order_spec = [OrderBy(order_by, nulls="last")]

        if rank_type.startswith(("top_", "bottom_")):
            is_top = rank_type.startswith("top_")
            prefix = "top_" if is_top else "bottom_"
            n_val = int(rank_type[len(prefix) :])

            # The boolean comparison wraps a ROW_NUMBER() window, so compute the
            # row number into a helper column first, then project the comparison
            # (no OVER). DESC for top_, ASC for bottom_; input position breaks ties.
            def cut_window(rel: DuckdbRelation, rn: str) -> DuckdbRelation:
                rank_rn = pick_helper_column_name(taken=set(rel.columns) | {feature_name})
                qhelper = quote_ident(rank_rn)
                row_order = [OrderBy(order_by, descending=is_top, nulls="last")]
                nan_flag = None
                if is_top and is_float(rel, order_by):
                    # DuckDB sorts NaN above every real value; rank NaN after them, before nulls.
                    nan_flag = pick_helper_column_name(taken=set(rel.columns) | {feature_name, rank_rn})
                    cols = ", ".join(quote_ident(c) for c in rel.columns)
                    rel = rel.project(f"{cols}, isnan({quote_ident(order_by)}) AS {quote_ident(nan_flag)}")
                    row_order = [OrderBy(nan_flag, nulls="last"), *row_order]
                rel = rel.window("ROW_NUMBER()", rank_rn, partition_by=partition_by, order_by=[*row_order, rn])
                keep = ", ".join(quote_ident(c) for c in rel.columns if c not in (rank_rn, nan_flag))
                return rel.project(f"{keep}, ({qhelper} <= {n_val}) AS {quote_ident(feature_name)}")

            return with_input_position(data, feature_name, cut_window)

        if rank_type.startswith("ntile_"):
            ntile_n = int(rank_type[len("ntile_") :])
            rank_func = f"NTILE({ntile_n})"
        else:
            mapped = _DUCKDB_RANK_FUNCS.get(rank_type)
            if mapped is None:
                raise ValueError(f"Unsupported rank type for DuckDB: {rank_type}")
            rank_func = mapped

        # row_number and ntile_N break order_by ties by input position; rank/dense_rank/percent_rank must not.
        if rank_type == "row_number" or rank_type.startswith("ntile_"):
            return with_input_position(
                data,
                feature_name,
                lambda rel, rn: rel.window(
                    rank_func, feature_name, partition_by=partition_by, order_by=[*order_spec, rn]
                ),
            )

        return data.window(rank_func, feature_name, partition_by=partition_by, order_by=order_spec)
