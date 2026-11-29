"""Pandas implementation for window aggregation feature groups."""

from __future__ import annotations

from typing import Any

import pandas as pd
from mloda.provider import Cause, ComputeFramework, Divergence, DivergenceKind, FeatureSet, Implementation
from mloda.user.pandas import PandasDataFrame

from mloda.community.feature_groups.data_operations.base import SUM_OVERFLOW_WRAPS
from mloda.community.feature_groups.data_operations.errors import unsupported_agg_type_error
from mloda.community.feature_groups.data_operations.helper_columns import unique_helper_name
from mloda.community.feature_groups.data_operations.mask_utils import apply_pandas_mask
from mloda.community.feature_groups.data_operations.pandas_helpers import (
    PANDAS_AGG_FUNCS,
    apply_null_safe_agg,
    coerce_count_dtype,
    coerce_spread_dtype,
    compute_mode_winners,
    null_safe_groupby,
    restore_dtype,
    restore_object_strings,
    widen_source,
)
from mloda.community.feature_groups.data_operations.row_preserving.window_aggregation.base import (
    WindowAggregationFeatureGroup,
)

_SUPPORTED_AGG_TYPES = {*PANDAS_AGG_FUNCS.keys(), "mode"}


class PandasWindowAggregation(Implementation[WindowAggregationFeatureGroup]):
    feature_group = WindowAggregationFeatureGroup
    compute_framework = PandasDataFrame
    divergences = (
        Divergence(
            kind=DivergenceKind.VARIANT,
            variant="nan_as_null",
            cause=Cause.BACKEND,
            subtypes=frozenset(
                {"sum", "avg", "mean", "std", "var", "std_pop", "var_pop", "std_samp", "var_samp", "first", "last"}
            ),
            reason="skips NaN",
        ),
        Divergence(
            kind=DivergenceKind.VARIANT,
            variant="nan_as_null",
            cause=Cause.BACKEND,
            subtypes=frozenset({"count"}),
            reason="does not count NaN",
        ),
        Divergence(
            kind=DivergenceKind.VARIANT,
            variant="nan_as_null",
            cause=Cause.BACKEND,
            subtypes=frozenset({"mode", "nunique"}),
            reason="does not count NaN as a value",
        ),
        SUM_OVERFLOW_WRAPS,
    )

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
        data: pd.DataFrame,
        feature_name: str,
        source_col: str,
        partition_by: list[str],
        agg_type: str,
        order_by: str | None = None,
        mask_spec: list[tuple[str, str, Any]] | None = None,
    ) -> pd.DataFrame:
        # Keys and order stay on the unmasked columns; only the aggregated values are masked.
        agg_source = source_col
        if mask_spec is not None:
            data, agg_source = apply_pandas_mask(
                data, source_col, mask_spec, taken={feature_name}, keep_integer=agg_type == "sum"
            )
            result = cls._compute_unmasked(data, feature_name, agg_source, partition_by, agg_type, order_by, source_col)
            return result.drop(columns=[agg_source])
        return cls._compute_unmasked(data, feature_name, agg_source, partition_by, agg_type, order_by, source_col)

    @classmethod
    def _compute_unmasked(
        cls,
        data: pd.DataFrame,
        feature_name: str,
        source_col: str,
        partition_by: list[str],
        agg_type: str,
        order_by: str | None,
        column: str,
    ) -> pd.DataFrame:
        if agg_type == "mode":
            return cls._compute_mode(data, feature_name, source_col, partition_by)

        if agg_type in ("first", "last") and order_by is not None:
            return cls._compute_ordered(data, feature_name, source_col, partition_by, agg_type, order_by)

        pandas_func = PANDAS_AGG_FUNCS.get(agg_type)
        if pandas_func is None:
            raise unsupported_agg_type_error(agg_type, _SUPPORTED_AGG_TYPES, framework="Pandas")

        data = data.copy()
        agg_source = source_col
        original = data[source_col]
        widened = widen_source(original, agg_type, column)
        string_cast = agg_type in ("min", "max") and widened is not original
        if widened is not original:
            agg_source = unique_helper_name("__mloda_sum_source__", set(data.columns) | {feature_name})
            data[agg_source] = widened

        grouped = null_safe_groupby(data, partition_by, agg_source)
        result_series = apply_null_safe_agg(grouped, pandas_func, agg_type, method="transform")
        if string_cast:
            result_series = restore_object_strings(result_series)

        if agg_source != source_col:
            data = data.drop(columns=[agg_source])
        data[feature_name] = result_series

        coerce_count_dtype(data, feature_name, agg_type)
        coerce_spread_dtype(data, feature_name, agg_type)

        return data

    @classmethod
    def _compute_mode(
        cls,
        data: pd.DataFrame,
        feature_name: str,
        source_col: str,
        partition_by: list[str] | tuple[str, ...],
    ) -> pd.DataFrame:
        """Insertion-order tie-breaking for PyArrow parity."""
        partition_by = list(partition_by)
        if source_col in partition_by:
            data = data.copy()
            data[feature_name] = data[source_col]
            return data

        is_data_col = unique_helper_name("__mloda_mode_is_data__", data.columns)

        winners = compute_mode_winners(data, source_col, partition_by)
        winners = winners.rename(columns={source_col: feature_name})

        carrier = data[partition_by].copy()
        carrier[feature_name] = pd.NA
        carrier[is_data_col] = True

        winners_for_merge = winners.copy()
        winners_for_merge[is_data_col] = False

        combined = pd.concat([winners_for_merge, carrier], ignore_index=True, sort=False)
        combined[feature_name] = combined.groupby(partition_by, dropna=False)[feature_name].transform("first")

        broadcast = combined.loc[combined[is_data_col], feature_name]

        data = data.copy()
        data[feature_name] = restore_dtype(pd.Series(broadcast.to_numpy(), index=data.index), data[source_col].dtype)
        return data

    @classmethod
    def _compute_ordered(
        cls,
        data: pd.DataFrame,
        feature_name: str,
        source_col: str,
        partition_by: list[str],
        agg_type: str,
        order_by: str,
    ) -> pd.DataFrame:
        """PyArrow parity: sort within each partition for first/last semantics,
        then restore input row order via sort_index()."""
        pandas_func = PANDAS_AGG_FUNCS[agg_type]
        sorted_data = data.sort_values(order_by, na_position="last")
        grouped = null_safe_groupby(sorted_data, partition_by, source_col)
        result_series = grouped.transform(pandas_func)

        data = data.copy()
        data[feature_name] = result_series.sort_index()
        return data
