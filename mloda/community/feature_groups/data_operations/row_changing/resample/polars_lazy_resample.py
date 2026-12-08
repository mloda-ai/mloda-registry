"""Polars Lazy implementation of resample.

Floors the time column with ``dt.truncate`` (the same shared duration-token
helper used for bucketization), groups by ``(*partition_by, bucket)`` and
aggregates. Polars ``sum()`` returns ``0`` for an all-null group, so the sum
path coerces all-null buckets to ``None`` to match the reference. ``sum`` and
``mean`` widen their source with the shared ``sum_source`` (Float32 to Float64).
"""

from __future__ import annotations

from typing import Any

import polars as pl
from mloda.provider import ComputeFramework, FeatureSet, Implementation
from mloda.user.polars import PolarsLazyDataFrame

from mloda.community.feature_groups.data_operations.base import SUM_OVERFLOW_WRAPS
from mloda.community.feature_groups.data_operations.polars_helpers import (
    duration_token,
    group_by_first_seen_keys,
    sum_source,
)
from mloda.community.feature_groups.data_operations.row_changing.resample.base import (
    RESAMPLE_AGGS,
    ResampleAgg,
    ResampleFeatureGroup,
)

# Resample agg -> Polars expression builder over the source column.
_POLARS_AGG_EXPRS: dict[str, Any] = {
    "mean": lambda col: pl.col(col).mean(),
    "sum": lambda col: pl.col(col).sum(),
    "count": lambda col: pl.col(col).count().cast(pl.Int64),
    "min": lambda col: pl.col(col).min(),
    "max": lambda col: pl.col(col).max(),
}


class PolarsLazyResample(Implementation[ResampleFeatureGroup]):
    """Polars-lazy backend for resample."""

    feature_group = ResampleFeatureGroup
    compute_framework = PolarsLazyDataFrame
    divergences = (SUM_OVERFLOW_WRAPS,)

    @classmethod
    def calculate(
        cls, group: type[ResampleFeatureGroup], data: Any, features: FeatureSet, framework: ComputeFramework | None
    ) -> Any:
        return group.resample(
            data, features, compute_resample=cls._compute_resample, timestamp_type=cls._timestamp_type
        )

    @classmethod
    def _timestamp_type(cls, data: pl.LazyFrame, col: str) -> object | None:
        dtype = data.collect_schema()[col]
        return dtype if isinstance(dtype, pl.Datetime) else None

    @classmethod
    def _compute_resample(
        cls,
        data: pl.LazyFrame,
        aggs: list[ResampleAgg],
        time_column: str,
        partition_by: list[str],
        n: int,
        unit: str,
    ) -> pl.LazyFrame:
        for spec in aggs:
            if spec.agg not in _POLARS_AGG_EXPRS:
                raise ValueError(
                    f"Unsupported resample agg {spec.agg!r} for Polars; supported: {sorted(RESAMPLE_AGGS)}."
                )

        duration = duration_token(n, unit)
        # Floor the time column in place (bucket start keeps the original name).
        data = data.with_columns(pl.col(time_column).dt.truncate(duration).alias(time_column))

        exprs = []
        for spec in aggs:
            if spec.agg == "sum":
                # Polars sum() returns 0 for all-null groups; correct to None.
                has_values = pl.col(spec.source_col).count() > 0
                total = sum_source(pl.col(spec.source_col), data.collect_schema()[spec.source_col]).sum()
                expr = pl.when(has_values).then(total).otherwise(None).alias(spec.feature_name)
            elif spec.agg == "mean":
                # Float32 sources widen to Float64 per the reference.
                source = sum_source(pl.col(spec.source_col), data.collect_schema()[spec.source_col])
                expr = source.mean().alias(spec.feature_name)
            else:
                expr = _POLARS_AGG_EXPRS[spec.agg](spec.source_col).alias(spec.feature_name)
            exprs.append(expr)

        keys = [*partition_by, time_column]
        # The helper groups in first-seen order (it keeps maintain_order=True), so
        # repeated ``.collect()`` calls (the test extracts each column separately)
        # return a stable row order, keeping bucket keys aligned with their
        # aggregate values.
        return group_by_first_seen_keys(data, keys, exprs)
