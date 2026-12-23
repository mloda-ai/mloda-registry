"""Polars lazy implementation for frame aggregate feature groups."""

from __future__ import annotations

from typing import Any

import polars as pl
from mloda.provider import DEFAULT_TIME_RULE, ComputeFramework, FeatureSet, Implementation, TimeRule, TimeValueError
from mloda.user import Options
from mloda.user.polars import PolarsLazyDataFrame

from mloda.community.feature_groups.data_operations.base import SUM_OVERFLOW_WRAPS
from mloda.community.feature_groups.data_operations.errors import (
    unsupported_agg_type_error,
    unsupported_frame_type_error,
)
from mloda.community.feature_groups.data_operations.helper_columns import unique_helper_name
from mloda.community.feature_groups.data_operations.mask_utils import apply_polars_mask
from mloda.community.feature_groups.data_operations.polars_helpers import (
    float_source,
    nan_skipping_extreme,
    nan_to_null,
    sum_source,
)
from mloda.community.feature_groups.data_operations.row_preserving.frame_aggregate.base import (
    FrameAggregateFeatureGroup,
    raised_time_rule_error,
    time_rule_zone,
    unfixed_window_error,
    unsupported_time_rule_error,
)

_CUMULATIVE_AGG_TYPES = {"sum", "min", "max", "count", "avg"}
_ROLLING_AGG_TYPES = {"sum", "avg", "min", "max", "std", "var", "median", "count"}


def _over(expr: pl.Expr, partition_by: list[str]) -> pl.Expr:
    """expr.over(partition_by) when partitioned; unpartitioned otherwise already spans the whole frame."""
    return expr.over(partition_by) if partition_by else expr


class PolarsLazyFrameAggregate(Implementation[FrameAggregateFeatureGroup]):
    feature_group = FrameAggregateFeatureGroup
    compute_framework = PolarsLazyDataFrame
    divergences = (SUM_OVERFLOW_WRAPS,)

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
            feature_name,
            options,
            agg_types_by_frame={"cumulative": cumulative, "expanding": cumulative},
        )

    @classmethod
    def _assert_nanosecond_range(
        cls, order_by: str, tz: str | None, first_ns: int, last_ns: int, size: int, unit: str, time_rule: TimeRule
    ) -> None:
        """Refuse rows or window starts outside int64 nanoseconds, the stamps polars rolls on."""
        rule = TimeRule(calendar_units=time_rule.calendar_units)
        floor = -(2**63)
        cause: TimeValueError | None = None
        if first_ns > floor and last_ns < 2**63:
            try:
                if rule.shift_ns(first_ns, -size, unit, time_rule_zone(tz)) > floor:
                    return
            except TimeValueError as exc:
                cause = exc
        zone_text = "" if tz is None else f" with time zone {tz!r}"
        raise ValueError(
            f"Polars frame aggregate (time frame): order_by column {order_by!r}{zone_text} has rows or window starts "
            "outside the supported range of int64 nanoseconds (years 1677 to 2262). Use DuckDB or PythonDict."
        ) from cause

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
        time_rule: TimeRule = DEFAULT_TIME_RULE,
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
        sum_col = sum_source(col, source_dtype)

        if frame_type in ("cumulative", "expanding"):
            # forward_fill() after cumulative ops ensures null source values carry
            # forward the last valid aggregate instead of propagating null.
            if agg_type == "sum":
                expr = sum_col.cum_sum().forward_fill().pipe(_over, partition_by).alias(feature_name)
            elif agg_type == "min":
                expr = col.cum_min().forward_fill().pipe(_over, partition_by).alias(feature_name)
            elif agg_type == "max":
                expr = col.cum_max().forward_fill().pipe(_over, partition_by).alias(feature_name)
            elif agg_type == "count":
                expr = col.cum_count().cast(pl.Int64).pipe(_over, partition_by).alias(feature_name)
            elif agg_type == "avg":
                cum_sum = sum_col.cum_sum().forward_fill().pipe(_over, partition_by)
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
                expr = (
                    sum_col.rolling_sum(window_size=window, min_samples=1).pipe(_over, partition_by).alias(feature_name)
                )
            elif agg_type == "avg":
                expr = (
                    sum_col.rolling_mean(window_size=window, min_samples=1)
                    .pipe(_over, partition_by)
                    .alias(feature_name)
                )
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
                    float_source(col, source_dtype)
                    .rolling_std(window_size=window, min_samples=1, ddof=0)
                    .pipe(_over, partition_by)
                    .alias(feature_name)
                )
            elif agg_type == "var":
                expr = (
                    float_source(col, source_dtype)
                    .rolling_var(window_size=window, min_samples=1, ddof=0)
                    .pipe(_over, partition_by)
                    .alias(feature_name)
                )
            elif agg_type == "median":
                expr = (
                    float_source(nan_to_null(col, source_dtype), source_dtype)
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
            named_zone = time_rule_zone(tz) if time_rule.clock(unit) == "calendar" else None
            zone = named_zone
            on_named_zone = zone is not None and zone.utcoffset(None) is None
            target_dtype = pl.Datetime("ns", time_zone=tz)
            stamp_ns = pl.col(order_by).cast(target_dtype, strict=False).dt.timestamp("ns")
            # A non-temporal column is read as the ns stamps the kernel casts it to.
            stamp_type = pl.Datetime("us", time_zone=tz) if ts_dtype.is_temporal() else target_dtype
            stamp_us = pl.col(order_by).cast(stamp_type).dt.timestamp("us")
            # rolling_*_by never moves a window start back: refuse a calendar start that steps back in a partition.
            checks = [
                pl.col(order_by).is_null().sum().alias("nulls"),
                stamp_us.min().alias("first_us"),
                stamp_us.max().alias("last_us"),
                _over(pl.len(), partition_by).max().alias("max_rows"),
                # Count of powers of ten (10**1..10**9) that divide every stamp: the stamp grid.
                pl.sum_horizontal(*[(stamp_ns % 10**k == 0).all().cast(pl.Int64) for k in range(1, 10)]).alias("grid"),
            ]
            if zone is not None and time_rule.fixed_ns(size, unit, zone) is None:
                start = pl.col(order_by).dt.offset_by(f"-{size}{unit_code}")
                checks.append((start < _over(start.shift(1), partition_by)).any().alias("steps_back"))
            # Knob checks run on the wall clock (zone dropped, shifted, re-localized) and only when the knob applies.
            wall = pl.col(order_by) if tz is None else pl.col(order_by).dt.replace_time_zone(None)
            bound = wall.dt.offset_by(f"-{size}{unit_code}")

            def localized(ambiguous: str) -> pl.Expr:
                return bound.dt.replace_time_zone(tz, ambiguous=ambiguous, non_existent="null")  # type: ignore[arg-type]

            if on_named_zone and time_rule.gap == "raise":
                checks.append((localized("earliest").is_null() & wall.is_not_null()).any().alias("gap_hit"))
            if on_named_zone and time_rule.repeated != "source":
                checks.append((localized("earliest") != localized("latest")).any().alias("repeated_hit"))
            if unit in ("month", "year") and time_rule.clock(unit) == "calendar" and time_rule.month_end == "raise":
                checks.append((bound.dt.day() != wall.dt.day()).any().alias("month_end_hit"))
            stats = sorted_data.select(checks).collect().row(0, named=True)
            # polars rolling_*_by(ts) panics on null order_by values: raise a clean ValueError instead.
            if stats["nulls"]:
                raise ValueError(
                    f"Polars frame aggregate (time frame): order_by column {order_by!r} "
                    "contains null values, which polars rolling_*_by() does not support. "
                    "See known-divergences.md."
                )
            if stats["first_us"] is not None:
                cls._assert_nanosecond_range(
                    order_by, tz, stats["first_us"] * 1000, stats["last_us"] * 1000, size, unit, time_rule
                )
            for knob in ("gap", "repeated", "month_end"):
                if stats.get(f"{knob}_hit"):
                    value = getattr(time_rule, knob)
                    if value == "raise":
                        raise raised_time_rule_error("Polars", order_by, zone, unit, knob, value)
                    raise unsupported_time_rule_error("Polars", order_by, zone, unit, knob, value)
            if stats.get("steps_back"):
                raise unfixed_window_error("Polars", order_by, str(tz), unit)
            # Peer handling: polars ``rolling_*_by`` is value-based and includes every row whose ``by`` value
            # equals the current row's, even later peers. The reference uses ``rows[:pos+1]`` after a stable
            # sort, so add a 1-nanosecond offset per row position within its partition to the ns-cast stamp.
            # With N rows in the largest partition every offset is below m, the smallest power of ten above
            # N - 1. Spans and zone shifts are whole seconds, so on an m-ns stamp grid a row inside a window
            # is at least m ns past its start and the offset cannot move it across the start; refuse otherwise.
            max_rows = stats["max_rows"] or 0
            tie_scale = len(str(max_rows - 1)) if max_rows > 1 else 0
            if tie_scale > stats["grid"]:
                raise ValueError(
                    f"Polars frame aggregate (time frame): order_by column {order_by!r} has a partition of "
                    f"{max_rows} rows whose timestamps are not all multiples of 10**{tie_scale} ns, so the "
                    "per-row tie-break offset could move a row across the window start. "
                    "Use DuckDB or PythonDict, or coarser timestamps."
                )
            sorted_data = sorted_data.with_columns(
                pl.col(order_by)
                .cast(target_dtype)
                .add(pl.duration(nanoseconds=_over(pl.int_range(pl.len()), partition_by).cast(pl.Int64)))
                .alias(synth_ts_col)
            )
            by_col = synth_ts_col
            fixed_ns = time_rule.fixed_ns(size, unit, None)
            window_str = f"{fixed_ns}ns" if time_rule.clock(unit) == "elapsed" and fixed_ns else f"{size}{unit_code}"
            # closed="right" matches reference semantics: window is (ts - size, ts].
            # rolling_sum_by can sum an all-null window to 0, so a non-null-count guard
            # maps an all-null window back to null; count reuses the same rolling count.
            non_null_count = (
                col.is_not_null().cast(pl.Int64).rolling_sum_by(by_col, window_size=window_str, closed="right")
            )
            if agg_type == "sum":
                expr = (
                    pl.when(non_null_count > 0)
                    .then(sum_col.rolling_sum_by(by_col, window_size=window_str, closed="right"))
                    .otherwise(None)
                    .pipe(_over, partition_by)
                    .alias(feature_name)
                )
            elif agg_type == "avg":
                expr = (
                    sum_col.rolling_mean_by(by_col, window_size=window_str, closed="right")
                    .pipe(_over, partition_by)
                    .alias(feature_name)
                )
            elif agg_type == "min":
                expr = (
                    nan_skipping_extreme(
                        lambda c: c.rolling_min_by(by_col, window_size=window_str, closed="right"),
                        col,
                        source_dtype,
                    )
                    .pipe(_over, partition_by)
                    .alias(feature_name)
                )
            elif agg_type == "max":
                expr = (
                    nan_skipping_extreme(
                        lambda c: c.rolling_max_by(by_col, window_size=window_str, closed="right"),
                        col,
                        source_dtype,
                    )
                    .pipe(_over, partition_by)
                    .alias(feature_name)
                )
            elif agg_type == "std":
                expr = (
                    float_source(col, source_dtype)
                    .rolling_std_by(by_col, window_size=window_str, ddof=0, closed="right")
                    .pipe(_over, partition_by)
                    .alias(feature_name)
                )
            elif agg_type == "var":
                expr = (
                    float_source(col, source_dtype)
                    .rolling_var_by(by_col, window_size=window_str, ddof=0, closed="right")
                    .pipe(_over, partition_by)
                    .alias(feature_name)
                )
            elif agg_type == "median":
                expr = (
                    float_source(nan_to_null(col, source_dtype), source_dtype)
                    .rolling_median_by(by_col, window_size=window_str, closed="right")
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
