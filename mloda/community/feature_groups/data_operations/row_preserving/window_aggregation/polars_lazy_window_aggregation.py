"""Polars Lazy implementation for window aggregation feature groups."""

from __future__ import annotations

from typing import Any

import polars as pl
from mloda.provider import ComputeFramework, FeatureSet, Implementation
from mloda.user.polars import PolarsLazyDataFrame

from mloda.community.feature_groups.data_operations.base import SUM_OVERFLOW_WRAPS
from mloda.community.feature_groups.data_operations.errors import unsupported_agg_type_error
from mloda.community.feature_groups.data_operations.mask_utils import apply_polars_mask
from mloda.community.feature_groups.data_operations.polars_helpers import (
    float_source,
    nan_to_null,
    sum_source,
    two_pass_variance,
)
from mloda.community.feature_groups.data_operations.polars_mode_helpers import (
    ModeHelperCols,
    add_mode_helper_cols,
    drop_mode_helper_cols,
    mode_window_expr,
)
from mloda.community.feature_groups.data_operations.row_preserving.window_aggregation.base import (
    WindowAggregationFeatureGroup,
)

# Mapping from aggregation type to a Polars expression builder.
# Each callable takes a column name and returns a Polars Expr.
_POLARS_AGG_EXPRS: dict[str, Any] = {
    "avg": lambda col: pl.col(col).mean(),
    "mean": lambda col: pl.col(col).mean(),
    "count": lambda col: pl.col(col).count().cast(pl.Int64),
    "min": lambda col: pl.col(col).min(),
    "max": lambda col: pl.col(col).max(),
    "std": lambda col: two_pass_variance(pl.col(col), 0, True),
    "var": lambda col: two_pass_variance(pl.col(col), 0, False),
    "std_pop": lambda col: two_pass_variance(pl.col(col), 0, True),
    "std_samp": lambda col: two_pass_variance(pl.col(col), 1, True),
    "var_pop": lambda col: two_pass_variance(pl.col(col), 0, False),
    "var_samp": lambda col: two_pass_variance(pl.col(col), 1, False),
    "nunique": lambda col: pl.col(col).drop_nulls().n_unique().cast(pl.Int64),
}

_SUPPORTED_AGG_TYPES = {*_POLARS_AGG_EXPRS.keys(), "sum", "mode", "median", "first", "last"}


class PolarsLazyWindowAggregation(Implementation[WindowAggregationFeatureGroup]):
    feature_group = WindowAggregationFeatureGroup
    compute_framework = PolarsLazyDataFrame
    divergences = (SUM_OVERFLOW_WRAPS,)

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
        data: pl.LazyFrame,
        feature_name: str,
        source_col: str,
        partition_by: list[str],
        agg_type: str,
        order_by: str | None = None,
        mask_spec: list[tuple[str, str, Any]] | None = None,
    ) -> pl.LazyFrame:
        actual_source = source_col
        if mask_spec is not None:
            data, actual_source = apply_polars_mask(data, source_col, mask_spec, taken={feature_name})

        mode_cols: ModeHelperCols | None = None
        if agg_type == "mode":
            mode_cols = ModeHelperCols.pick(set(data.collect_schema().names()) | {feature_name})
            data = add_mode_helper_cols(data, actual_source, partition_by, mode_cols)
            expr = mode_window_expr(actual_source, partition_by, feature_name, mode_cols)
        elif agg_type in ("first", "last"):
            expr = cls._build_first_last_expr(actual_source, partition_by, agg_type, order_by, feature_name)
        elif agg_type == "median":
            dtype = data.collect_schema()[actual_source]
            median_col = float_source(nan_to_null(pl.col(actual_source), dtype), dtype)
            expr = median_col.median().over(partition_by).alias(feature_name)
        elif agg_type in ("avg", "mean"):
            dtype = data.collect_schema()[actual_source]
            expr = float_source(pl.col(actual_source), dtype).mean().over(partition_by).alias(feature_name)
        elif agg_type == "sum":
            # All-null groups sum to null, as in PyArrow (Polars gives 0).
            dtype = data.collect_schema()[actual_source]
            total = sum_source(pl.col(actual_source), dtype).sum().over(partition_by)
            has_values = pl.col(actual_source).count().over(partition_by) > 0
            expr = pl.when(has_values).then(total).otherwise(None).alias(feature_name)
        elif agg_type in _POLARS_AGG_EXPRS:
            expr = _POLARS_AGG_EXPRS[agg_type](actual_source).over(partition_by).alias(feature_name)
        else:
            raise unsupported_agg_type_error(agg_type, _SUPPORTED_AGG_TYPES, framework="Polars")

        result = data.with_columns(expr)
        if mode_cols is not None:
            result = drop_mode_helper_cols(result, mode_cols)
        if mask_spec is not None:
            result = result.drop(actual_source)
        return result

    @classmethod
    def _build_first_last_expr(
        cls,
        source_col: str,
        partition_by: list[str],
        agg_type: str,
        order_by: str | None,
        feature_name: str,
    ) -> pl.Expr:
        """Build a Polars expression for first/last with deterministic ordering."""
        base = pl.col(source_col)
        if order_by:
            base = base.sort_by(order_by, nulls_last=True, maintain_order=True)
        base = base.drop_nulls()
        if agg_type == "first":
            return base.first().over(partition_by).alias(feature_name)
        return base.last().over(partition_by).alias(feature_name)
