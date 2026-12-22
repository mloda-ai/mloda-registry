"""Polars lazy implementation of gap-threshold sessionization."""

from __future__ import annotations

from typing import Any

import polars as pl
from mloda.provider import ComputeFramework, FeatureSet, Implementation
from mloda.user.polars import PolarsLazyDataFrame

from mloda.community.feature_groups.data_operations.helper_columns import unique_helper_name
from mloda.community.feature_groups.data_operations.row_preserving.sessionization.base import (
    SessionizationFeatureGroup,
)


class PolarsLazySessionization(Implementation[SessionizationFeatureGroup]):
    feature_group = SessionizationFeatureGroup
    compute_framework = PolarsLazyDataFrame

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
        data: pl.LazyFrame,
        feature_name: str,
        order_col: str,
        threshold_seconds: int,
        partition_by: list[str],
    ) -> pl.LazyFrame:
        rn_col = unique_helper_name("__mloda_rn__", set(data.collect_schema().names()) | {feature_name})

        # Tag original row order so we can restore it after sorting.
        data = data.with_row_index(rn_col)

        # Sort within partitions by order_col (nulls last) so each partition is a
        # contiguous, time-ordered slice.
        ordered = data.sort([*partition_by, order_col], nulls_last=True, maintain_order=True)

        gap = pl.col(order_col).diff()
        if partition_by:
            gap = gap.over(partition_by)

        order_dtype = data.collect_schema()[order_col]
        time_unit = order_dtype.time_unit if isinstance(order_dtype, pl.Datetime) else "us"
        threshold = pl.duration(seconds=threshold_seconds, time_unit=time_unit)
        # A null timestamp never ties, so it starts its own session.
        # Rows are sorted ascending, so a negative gap is an int64 wraparound.
        wrapped = gap < pl.duration(seconds=0, time_unit=time_unit)
        is_new = gap.is_null() | (gap > threshold) | wrapped | pl.col(order_col).is_null()
        session = is_new.cast(pl.Int64).cum_sum() - 1
        ordered = ordered.with_columns(session.alias(feature_name))

        # Restore original row order and drop the helper column.
        return ordered.sort(rn_col).drop(rn_col)
