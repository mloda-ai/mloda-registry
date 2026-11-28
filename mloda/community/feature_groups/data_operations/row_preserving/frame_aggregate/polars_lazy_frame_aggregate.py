"""Polars lazy implementation for frame aggregate feature groups."""

from __future__ import annotations

from typing import Any

import polars as pl
from mloda.provider import DEFAULT_TIME_RULE, ComputeFramework, FeatureSet, Implementation
from mloda.user import Options
from mloda_plugins.compute_framework.base_implementations.polars.lazy_dataframe import PolarsLazyDataFrame

from mloda.community.feature_groups.data_operations.errors import (
    unsupported_agg_type_error,
    unsupported_frame_type_error,
)
from mloda.community.feature_groups.data_operations.helper_columns import unique_helper_name
from mloda.community.feature_groups.data_operations.mask_utils import apply_polars_mask
from mloda.community.feature_groups.data_operations.polars_helpers import nan_skipping_extreme, nan_to_null
from mloda.community.feature_groups.data_operations.row_preserving.frame_aggregate.base import (
    FrameAggregateFeatureGroup,
    time_rule_zone,
    unfixed_window_error,
)

_CUMULATIVE_AGG_TYPES = {"sum", "min", "max", "count", "avg"}
_ROLLING_AGG_TYPES = {"sum", "avg", "min", "max", "std", "var", "median", "count"}


def _over(expr: pl.Expr, partition_by: list[str]) -> pl.Expr:
    """expr.over(partition_by) when partitioned; unpartitioned otherwise already spans the whole frame."""
    return expr.over(partition_by) if partition_by else expr


class PolarsLazyFrameAggregate(Implementation[FrameAggregateFeatureGroup]):
    feature_group = FrameAggregateFeatureGroup
    compute_framework = PolarsLazyDataFrame

    @classmethod
    def calculate(
        cls,
        group: type[FrameAggregateFeatureGroup],
        data: Any,
        features: FeatureSet,
        framework: ComputeFramework | None,
    ) -> Any:
        return group.aggregate(data, features, compute_frame=cls._compute_frame)

    @classmethod
    def accepts(cls, feature_name: str, options: Options, *, part: str | None = None) -> bool:
        """Polars cumulative/expanding frames exclude std/var/median; rolling/time support all."""
        cumulative = frozenset(_CUMULATIVE_AGG_TYPES)
        return FrameAggregateFeatureGroup.frame_accepts(
            feature_name, options, agg_types_by_frame={"cumulative": cumulative, "expanding": cumulative}
        )

    @classmethod
    def _compute_frame(
        cls,
        data: pl.LazyFrame,
        feature_name: str,
        source_col: str,
        partition_by: list[str],
        order_by: str,
        agg_type: str,
        frame_type: str,
        frame_size: int | None = None,
        frame_unit: str | None = None,
        mask_spec: list[tuple[str, str, Any]] | None = None,
    ) -> pl.LazyFrame:
        taken = set(data.collect_schema().names()) | {feature_name}
        rn_col = unique_helper_name("__mloda_rn__", taken)
        synth_ts_col = unique_helper_name("__mloda_synth_ts__", taken | {rn_col})

        actual_source = source_col
        if mask_spec is not None:
            data, actual_source = apply_polars_mask(data, source_col, mask_spec, taken={feature_name})

        # Cast Null-typed columns to Float64 so aggregation operations work.
        schema = data.collect_schema()
        source_dtype = schema[actual_source]
        if source_dtype == pl.Null:
            data = data.cast({actual_source: pl.Float64})
            source_dtype = pl.Float64()

        # Tag rows with original position
        data = data.with_row_index(rn_col)

        # Sort within partitions by order_by (nulls last, ties keep input order).
        sort_expr = pl.col(order_by).is_null().cast(pl.Int8)
        sorted_data = data.sort(sort_expr, order_by, maintain_order=True)

        col = pl.col(actual_source)

        if frame_type in ("cumulative", "expanding"):
            # forward_fill() after cumulative ops ensures null source values carry
            # forward the last valid aggregate instead of propagating null.
            if agg_type == "sum":
                expr = col.cum_sum().forward_fill().pipe(_over, partition_by).alias(feature_name)
            elif agg_type == "min":
                expr = col.cum_min().forward_fill().pipe(_over, partition_by).alias(feature_name)
            elif agg_type == "max":
                expr = col.cum_max().forward_fill().pipe(_over, partition_by).alias(feature_name)
            elif agg_type == "count":
                expr = col.cum_count().cast(pl.Int64).pipe(_over, partition_by).alias(feature_name)
            elif agg_type == "avg":
                cum_sum = col.cum_sum().forward_fill().pipe(_over, partition_by)
                cum_count = col.cum_count().pipe(_over, partition_by).cast(pl.Float64)
                expr = (cum_sum / cum_count).alias(feature_name)
            else:
                raise unsupported_agg_type_error(
                    agg_type,
                    _CUMULATIVE_AGG_TYPES,
                    framework="Polars",
                    operation="cumulative/expanding",
                )
        elif frame_type == "rolling":
            window = int(frame_size) if frame_size is not None else 1
            if agg_type == "sum":
                expr = col.rolling_sum(window_size=window, min_samples=1).pipe(_over, partition_by).alias(feature_name)
            elif agg_type == "avg":
                expr = col.rolling_mean(window_size=window, min_samples=1).pipe(_over, partition_by).alias(feature_name)
            elif agg_type == "min":
                expr = (
                    nan_skipping_extreme(lambda c: c.rolling_min(window_size=window, min_samples=1), col, source_dtype)
                    .pipe(_over, partition_by)
                    .alias(feature_name)
                )
            elif agg_type == "max":
                expr = (
                    nan_skipping_extreme(lambda c: c.rolling_max(window_size=window, min_samples=1), col, source_dtype)
                    .pipe(_over, partition_by)
                    .alias(feature_name)
                )
            elif agg_type == "std":
                expr = (
                    col.rolling_std(window_size=window, min_samples=1, ddof=0)
                    .pipe(_over, partition_by)
                    .alias(feature_name)
                )
            elif agg_type == "var":
                expr = (
                    col.rolling_var(window_size=window, min_samples=1, ddof=0)
                    .pipe(_over, partition_by)
                    .alias(feature_name)
                )
            elif agg_type == "median":
                expr = (
                    nan_to_null(col, source_dtype)
                    .rolling_median(window_size=window, min_samples=1)
                    .pipe(_over, partition_by)
                    .alias(feature_name)
                )
            elif agg_type == "count":
                expr = (
                    col.is_not_null()
                    .cast(pl.Int64)
                    .rolling_sum(window_size=window, min_samples=1)
                    .pipe(_over, partition_by)
                    .alias(feature_name)
                )
            else:
                raise unsupported_agg_type_error(
                    agg_type,
                    _ROLLING_AGG_TYPES,
                    framework="Polars",
                    operation="rolling",
                )
        elif frame_type == "time":
            # polars rolling_*_by(ts) panics when ``order_by`` contains nulls. Surface
            # this as an explicit ValueError so users see a clean message instead of a
            # cryptic panic. See known-divergences.md.
            size = int(frame_size) if frame_size is not None else 1
            unit = str(frame_unit or "day")
            # Polars duration strings: 's', 'm', 'h', 'd', 'w', 'mo', 'y'.
            unit_code = {
                "second": "s",
                "minute": "m",
                "hour": "h",
                "day": "d",
                "week": "w",
                "month": "mo",
                "year": "y",
            }[unit]
            schema = sorted_data.collect_schema()
            ts_dtype = schema[order_by]
            tz = getattr(ts_dtype, "time_zone", None)
            zone = time_rule_zone(tz)
            # rolling_*_by never moves a window start back: refuse a calendar start that steps back in a partition.
            checks = [pl.col(order_by).is_null().sum().alias("nulls")]
            if zone is not None and DEFAULT_TIME_RULE.fixed_ns(size, unit, zone) is None:
                start = pl.col(order_by).dt.offset_by(f"-{size}{unit_code}")
                checks.append((start < _over(start.shift(1), partition_by)).any().alias("steps_back"))
            null_count, *steps_back = sorted_data.select(checks).collect().row(0)
            # polars rolling_*_by(ts) panics when ``order_by`` contains nulls. Surface
            # this as an explicit ValueError so users see a clean message instead of a
            # cryptic panic. See known-divergences.md.
            if null_count:
                raise ValueError(
                    f"Polars frame aggregate (time frame): order_by column {order_by!r} "
                    "contains null values, which polars rolling_*_by() does not support. "
                    "See known-divergences.md."
                )
            if any(steps_back):
                raise unfixed_window_error("Polars", order_by, str(tz), unit)
            # Peer handling: polars ``rolling_*_by`` with ``closed="both"`` is value-based
            # and includes every row whose ``by`` value equals the current row's value,
            # even peers that come later in physical position. The reference uses
            # ``rows[:pos+1]`` after a stable sort, excluding later peers. To match, add a
            # 1-nanosecond offset proportional to physical row position (cast to ns precision
            # first so the offset is representable) and extend the window by N nanoseconds
            # so a peer exactly at the lower bound is not lost to the offset.
            target_dtype = pl.Datetime("ns", time_zone=tz)
            row_count = sorted_data.select(pl.len()).collect().item()
            sorted_data = sorted_data.with_columns(
                pl.col(order_by)
                .cast(target_dtype)
                .add(pl.duration(nanoseconds=pl.int_range(pl.len()).cast(pl.Int64)))
                .alias(synth_ts_col)
            )
            by_col = synth_ts_col
            window_str = f"{size}{unit_code}{row_count}ns"
            # closed="both" matches reference semantics: window is [ts - size, ts] inclusive.
            # rolling_sum_by can sum an all-null window to 0, so a non-null-count guard
            # maps an all-null window back to null; count reuses the same rolling count.
            non_null_count = (
                col.is_not_null().cast(pl.Int64).rolling_sum_by(by_col, window_size=window_str, closed="both")
            )
            if agg_type == "sum":
                expr = (
                    pl.when(non_null_count > 0)
                    .then(col.rolling_sum_by(by_col, window_size=window_str, closed="both"))
                    .otherwise(None)
                    .pipe(_over, partition_by)
                    .alias(feature_name)
                )
            elif agg_type == "avg":
                expr = (
                    col.rolling_mean_by(by_col, window_size=window_str, closed="both")
                    .pipe(_over, partition_by)
                    .alias(feature_name)
                )
            elif agg_type == "min":
                expr = (
                    nan_skipping_extreme(
                        lambda c: c.rolling_min_by(by_col, window_size=window_str, closed="both"),
                        col,
                        source_dtype,
                    )
                    .pipe(_over, partition_by)
                    .alias(feature_name)
                )
            elif agg_type == "max":
                expr = (
                    nan_skipping_extreme(
                        lambda c: c.rolling_max_by(by_col, window_size=window_str, closed="both"),
                        col,
                        source_dtype,
                    )
                    .pipe(_over, partition_by)
                    .alias(feature_name)
                )
            elif agg_type == "std":
                expr = (
                    col.rolling_std_by(by_col, window_size=window_str, ddof=0, closed="both")
                    .pipe(_over, partition_by)
                    .alias(feature_name)
                )
            elif agg_type == "var":
                expr = (
                    col.rolling_var_by(by_col, window_size=window_str, ddof=0, closed="both")
                    .pipe(_over, partition_by)
                    .alias(feature_name)
                )
            elif agg_type == "median":
                expr = (
                    nan_to_null(col, source_dtype)
                    .rolling_median_by(by_col, window_size=window_str, closed="both")
                    .pipe(_over, partition_by)
                    .alias(feature_name)
                )
            elif agg_type == "count":
                expr = non_null_count.cast(pl.Int64).pipe(_over, partition_by).alias(feature_name)
            else:
                raise unsupported_agg_type_error(
                    agg_type,
                    _ROLLING_AGG_TYPES,
                    framework="Polars",
                    operation="time",
                )
        else:
            raise unsupported_frame_type_error(
                frame_type,
                FrameAggregateFeatureGroup.SUPPORTED_FRAME_TYPES,
                framework="Polars",
            )

        result = sorted_data.with_columns(expr)

        # Restore original row order and drop helper columns
        result = result.sort(rn_col)
        drop_cols = [rn_col]
        if mask_spec is not None:
            drop_cols.append(actual_source)
        if frame_type == "time":
            drop_cols.append(synth_ts_col)
        result = result.drop(drop_cols)

        return result
