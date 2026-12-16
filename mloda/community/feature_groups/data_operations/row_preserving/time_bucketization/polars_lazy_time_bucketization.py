"""Polars Lazy implementation of time bucketization.

Floor is the native ``dt.truncate``. Polars has no ``ceil_temporal`` and its
``dt.round`` does not match the reference midpoint rule on calendar units, so
ceil and round are built from the floor and ``floor.offset_by(duration)``:
ceil keeps an aligned fixed-freq value and always advances a calendar one;
round takes the upper boundary when ``2 * (col - floor) >= upper - floor``.
A named zone is bucketed on its wall clock, each boundary localized like core's ``localize``.
"""

from __future__ import annotations

from typing import Any

import polars as pl
from mloda.provider import ComputeFramework, FeatureSet, Implementation
from mloda.user.polars import PolarsLazyDataFrame

from mloda.community.feature_groups.data_operations.polars_helpers import (
    duration_token,
    is_named_zone,
    localize_wall,
)
from mloda.community.feature_groups.data_operations.row_preserving.time_bucketization.base import (
    TIME_BUCKETIZATION_OPS,
    TimeBucketizationFeatureGroup,
)

# Calendar units whose ``ceil`` always advances by one bucket even on
# aligned input (matches PyArrow's ``ceil_temporal`` behaviour for
# ``week`` / ``month`` / ``year``). Fixed-freq units are idempotent on
# aligned input.
_CALENDAR_CEIL_ALWAYS_ADVANCES: frozenset[str] = frozenset({"week", "month", "year"})


class PolarsLazyTimeBucketization(Implementation[TimeBucketizationFeatureGroup]):
    """Polars-lazy backend for time bucketization."""

    feature_group = TimeBucketizationFeatureGroup
    compute_framework = PolarsLazyDataFrame

    @classmethod
    def calculate(
        cls,
        group: type[TimeBucketizationFeatureGroup],
        data: Any,
        features: FeatureSet,
        framework: ComputeFramework | None,
    ) -> Any:
        return group.bucketize(
            data, features, assert_timestamp=cls._assert_source_column_is_timestamp, compute_bucket=cls._compute_bucket
        )

    @classmethod
    def _assert_source_column_is_timestamp(cls, data: pl.LazyFrame, source_col: str) -> None:
        schema = data.collect_schema()
        dtype = schema[source_col]
        if not (dtype == pl.Datetime or (hasattr(dtype, "base_type") and dtype.base_type() == pl.Datetime)):
            TimeBucketizationFeatureGroup._raise_non_timestamp_source(source_col, dtype)

    @classmethod
    def _compute_bucket(
        cls,
        data: pl.LazyFrame,
        feature_name: str,
        source_col: str,
        op: str,
        n: int,
        unit: str,
    ) -> pl.LazyFrame:
        col = pl.col(source_col)
        duration = duration_token(n, unit)
        if getattr(data.collect_schema()[source_col], "time_unit", None) == "ns":
            cls._assert_boundaries_in_range(data, source_col, n, unit)

        dtype = data.collect_schema()[source_col]
        bounds = cls._named_zone_bounds if is_named_zone(dtype) else cls._floor_and_upper
        if op == "floor":
            expr = bounds(col, duration, dtype)[0]
        elif op == "ceil":
            expr = cls._ceil_expr(col, duration, unit, bounds(col, duration, dtype))
        elif op == "round":
            floored, upper = bounds(col, duration, dtype)
            expr = pl.when(2 * (col - floored) >= upper - floored).then(upper).otherwise(floored)
        else:
            raise ValueError(f"Unsupported bucket op {op!r} for Polars; supported: {sorted(TIME_BUCKETIZATION_OPS)}.")

        return data.with_columns(expr.alias(feature_name))

    @staticmethod
    def _assert_boundaries_in_range(data: pl.LazyFrame, source_col: str, n: int, unit: str) -> None:
        """Reject ns values within bucket width + 7 days of the representable range edge."""
        lo, hi = TimeBucketizationFeatureGroup._nanosecond_safe_window(n, unit)
        col = pl.col(source_col)
        epoch = col.dt.epoch("ns")
        offenders = data.filter(((epoch < lo) | (epoch > hi)).fill_null(False)).select(col).head(1).collect()
        if offenders.height:
            TimeBucketizationFeatureGroup._raise_boundary_out_of_range(source_col, offenders.item())

    @classmethod
    def _ceil_expr(cls, col: pl.Expr, duration: str, unit: str, bounds: tuple[pl.Expr, pl.Expr]) -> pl.Expr:
        """Polars ceil expression matching PyArrow's quirky calendar-unit behaviour."""
        floored, upper = bounds
        if unit in _CALENDAR_CEIL_ALWAYS_ADVANCES:
            # Calendar units always advance even on aligned input.
            return upper
        # Fixed-freq units: idempotent on aligned input.
        return pl.when(col == floored).then(floored).otherwise(upper)

    @staticmethod
    def _floor_and_upper(col: pl.Expr, duration: str, dtype: Any = None) -> tuple[pl.Expr, pl.Expr]:
        """Floor of ``col`` and the next bucket boundary above that floor."""
        floored = col.dt.truncate(duration)
        return floored, floored.dt.offset_by(duration)

    @staticmethod
    def _named_zone_bounds(col: pl.Expr, duration: str, dtype: Any) -> tuple[pl.Expr, pl.Expr]:
        """Floor and next boundary on the zone's wall clock, each localized like core's ``localize``."""
        wall = col.dt.replace_time_zone(None)
        floor_wall = wall.dt.truncate(duration)
        upper_wall = floor_wall.dt.offset_by(duration)
        zone, unit = dtype.time_zone, dtype.time_unit
        return localize_wall(floor_wall, col, zone, unit), localize_wall(upper_wall, col, zone, unit)
