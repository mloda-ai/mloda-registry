"""Pandas implementation for frame aggregate feature groups."""

from __future__ import annotations

from datetime import date
from typing import Any

import pandas as pd
from mloda.provider import (
    DEFAULT_TIME_RULE,
    Cause,
    ComputeFramework,
    Divergence,
    DivergenceKind,
    FeatureSet,
    Implementation,
    TimeRule,
    TimeValueError,
)
from mloda.user import Options
from mloda.user.pandas import PandasDataFrame

from mloda.community.feature_groups.data_operations.base import overflow_gap
from mloda.community.feature_groups.data_operations.errors import (
    unsupported_agg_type_error,
    unsupported_frame_type_error,
)
from mloda.community.feature_groups.data_operations.helper_columns import unique_helper_name
from mloda.community.feature_groups.data_operations.mask_utils import apply_pandas_mask
from mloda.community.feature_groups.data_operations.pandas_helpers import (
    PANDAS_AGG_FUNCS,
    coerce_count_dtype,
    is_object_bool,
    null_safe_groupby,
    restore_dtype,
)
from mloda.community.feature_groups.data_operations.row_preserving.frame_aggregate.base import (
    ELAPSED_DAYS,
    FrameAggregateFeatureGroup,
    assert_zone_range,
    raised_time_rule_error,
    time_rule_knob_in_effect,
    time_rule_zone,
    unfixed_window_error,
    unsupported_time_rule_error,
)

_PANDAS_FRAME_AGG_FUNCS: dict[str, str] = {
    **PANDAS_AGG_FUNCS,
    "std": "std",
    "var": "var",
    "median": "median",
}


class PandasFrameAggregate(Implementation[FrameAggregateFeatureGroup]):
    feature_group = FrameAggregateFeatureGroup
    compute_framework = PandasDataFrame
    # Pandas .rolling(window="...", on=ts) only accepts fixed-frequency units. Month/year
    # are calendar-anchored and would require a per-row Python loop, which defeats the
    # point of running inside pandas. The calendar clock is rejected by ``accepts``; a month or year
    # that ``calendar_units="fixed_length"`` makes elapsed runs as 30 or 365 days. See known-divergences.md.
    SUPPORTED_TIME_UNITS: set[str] = {"second", "minute", "hour", "day", "week"}
    divergences = (
        Divergence(
            kind=DivergenceKind.VARIANT,
            variant="nan_as_null",
            cause=Cause.BACKEND,
            subtypes=frozenset({"sum", "avg", "std", "var"}),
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
            kind=DivergenceKind.TYPE,
            cause=Cause.BACKEND,
            subtypes=frozenset({"sum"}),
            reason="rolling and expanding sums of an integer or bool column come back as float64",
        ),
        Divergence(
            kind=DivergenceKind.VALUE,
            cause=Cause.BACKEND,
            subtypes=frozenset({"sum"}),
            reason="frame sums compute in float64, so an integer sum loses precision above 2**53",
        ),
        overflow_gap(
            frozenset({"sum"}),
            "frame sums compute in float64, so an integer sum outside int64 or uint64 returns a float instead of raising",
        ),
    )

    @classmethod
    def calculate(
        cls,
        group: type[FrameAggregateFeatureGroup],
        data: Any,
        features: FeatureSet,
        framework: ComputeFramework | None,
    ) -> Any:
        return group.aggregate(
            data,
            features,
            compute_frame=cls._compute_frame,
            column_semantics=cls.compute_framework.column_semantics,
        )

    @classmethod
    def accepts(cls, feature_name: str, options: Options, *, part: str | None = None) -> bool:
        return FrameAggregateFeatureGroup.frame_accepts(feature_name, options, time_units=cls.SUPPORTED_TIME_UNITS)

    _FIXED_FREQ_CODES: dict[str, str] = {
        "second": "s",
        "minute": "min",
        "hour": "h",
        "day": "D",
        "week": "W",
    }

    @classmethod
    def _compute_frame(
        cls,
        data: pd.DataFrame,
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
    ) -> pd.DataFrame:
        pandas_func = _PANDAS_FRAME_AGG_FUNCS.get(agg_type)
        if pandas_func is None:
            raise unsupported_agg_type_error(
                agg_type,
                _PANDAS_FRAME_AGG_FUNCS.keys(),
                framework="Pandas",
                operation="frame aggregate",
            )

        source_kind = (
            "datetime"
            if pd.api.types.is_datetime64_any_dtype(data[source_col])
            else "timedelta"
            if pd.api.types.is_timedelta64_dtype(data[source_col])
            else "date"
            if data[source_col].dtype == object and pd.api.types.infer_dtype(data[source_col], skipna=True) == "date"
            else None
        )
        if agg_type != "count" and source_kind is not None:
            raise ValueError(
                f"Pandas frame aggregate cannot compute {agg_type!r} over {source_kind} column {source_col!r}: "
                "pandas rolling and expanding windows aggregate only numeric columns (count works). "
                "Use Polars or DuckDB."
            )

        data = data.copy()

        taken = set(data.columns) | {feature_name}

        # Save original row order so we can restore it after sorting
        rn_col = unique_helper_name("__mloda_rn__", taken)
        taken = taken | {rn_col}
        data[rn_col] = range(len(data))

        roll_on = order_by
        if frame_type == "time":
            if data[order_by].isna().any():
                # pandas groupby().rolling(on=ts) raises "ts values must not have NaT".
                # Convert that cryptic error into an explicit refusal naming the column.
                # See known-divergences.md.
                raise ValueError(
                    f"Pandas frame aggregate (time frame): order_by column {order_by!r} "
                    "contains null/NaT values, which pandas groupby().rolling(on=...) does "
                    "not support. See known-divergences.md."
                )
            order = data[order_by]
            # Arrow dates count as datetime64 to pandas but cannot be rolled on.
            if not pd.api.types.is_datetime64_any_dtype(order) or order.dtype.type is date:
                # pandas cannot roll on date or datetime objects; the caller's column stays as it is.
                roll_on = unique_helper_name("__mloda_ts__", taken)
                taken = taken | {roll_on}
                try:
                    data[roll_on] = pd.to_datetime(order)
                except ValueError as exc:
                    raise TimeValueError(
                        f"Pandas frame aggregate (time frame): order_by column {order_by!r} cannot be read as one "
                        f"datetime column: {str(exc).rstrip('.')}. "
                        "For mixed UTC offsets or zones, convert the values to UTC."
                    ) from exc

        # kind="mergesort" (stable) preserves original row order on order_by ties.
        data = data.sort_values(by=[*partition_by, roll_on], na_position="last", kind="mergesort")

        # PyArrow parity: sort on unmasked values; masked values go to a temp column.
        agg_col = source_col
        if mask_spec is not None:
            data, agg_col = apply_pandas_mask(data, source_col, mask_spec, taken=taken)

        if agg_type in ("min", "max") and is_object_bool(data[agg_col]):
            raise ValueError(
                f"Pandas frame aggregate cannot compute {agg_type!r} over bool column {source_col!r} holding a null: "
                "pandas rolling and expanding windows return 1.0 or 0.0 instead of a bool. Use Polars or DuckDB."
            )

        # partition_by=[]: apply expanding/rolling directly on the column instead of grouping.
        window_source = data[agg_col] if not partition_by else null_safe_groupby(data, partition_by, agg_col)

        reset_levels = list(range(len(partition_by)))

        if frame_type in ("cumulative", "expanding"):
            window_obj = window_source.expanding(min_periods=1)
        elif frame_type == "rolling":
            window = int(frame_size) if frame_size is not None else 1
            window_obj = window_source.rolling(window=window, min_periods=1)
        elif frame_type == "time":
            size = int(frame_size) if frame_size is not None else 1
            unit = str(frame_unit or "day")
            if unit in ELAPSED_DAYS and time_rule.clock(unit) == "elapsed":
                # An elapsed month or year is a fixed span of days, like a week.
                size, unit = size * ELAPSED_DAYS[unit], "day"
            if unit not in cls._FIXED_FREQ_CODES:
                # Defense-in-depth: a calendar month/year is rejected by ``accepts`` via
                # SUPPORTED_TIME_UNITS. Hitting this path means a caller bypassed it.
                raise unsupported_frame_type_error(
                    f"time:{unit}",
                    {f"time:{u}" for u in cls._FIXED_FREQ_CODES},
                    framework="Pandas",
                )
            cls._assert_time_rule_supported(data[roll_on], order_by, size, unit, time_rule)
            data[feature_name] = cls._compute_fixed_freq_time(
                data, agg_col, partition_by, roll_on, agg_type, size, unit
            )
            if agg_type in ("min", "max"):
                data[feature_name] = cls._restore_extreme(data[feature_name], data[agg_col])
            coerce_count_dtype(data, feature_name, agg_type)
            data = data.sort_values(by=rn_col)
            drop_cols = [rn_col]
            if roll_on != order_by:
                drop_cols.append(roll_on)
            if agg_col != source_col:
                drop_cols.append(agg_col)
            data = data.drop(columns=drop_cols)
            return data
        else:
            raise unsupported_frame_type_error(
                frame_type,
                FrameAggregateFeatureGroup.SUPPORTED_FRAME_TYPES,
                framework="Pandas",
            )

        if agg_type in ("std", "var"):
            result = getattr(window_obj, pandas_func)(ddof=0).reset_index(level=reset_levels, drop=True)
        else:
            result = getattr(window_obj, pandas_func)().reset_index(level=reset_levels, drop=True)

        if agg_type in ("min", "max"):
            # Windows compute in float64; min and max pick a source value, so cast back to the source type.
            result = cls._restore_extreme(result, data[agg_col])
        data[feature_name] = result
        coerce_count_dtype(data, feature_name, agg_type)

        # Restore original row order and drop helper columns
        data = data.sort_values(by=rn_col)
        drop_cols = [rn_col]
        if agg_col != source_col:
            drop_cols.append(agg_col)
        data = data.drop(columns=drop_cols)

        return data

    @staticmethod
    def _restore_extreme(result: pd.Series, source: pd.Series) -> pd.Series:
        """Cast *result* back to the source dtype unless a 64-bit integer beyond 2**53 would round in float64."""
        dtype = source.dtype
        if pd.api.types.is_integer_dtype(dtype) and dtype.itemsize == 8:
            limit = 2**53
            if bool(((source > limit) | (source < -limit)).any()):
                return result
        return restore_dtype(result, dtype)

    @classmethod
    def _assert_time_rule_supported(
        cls, order: pd.Series, order_by: str, size: int, unit: str, time_rule: TimeRule
    ) -> None:
        """Reject an out-of-range zone window, ``repeated`` on a repeated hour, and a window over an offset jump."""
        if time_rule.clock(unit) == "elapsed" or not pd.api.types.is_datetime64_any_dtype(order):
            return
        zone = time_rule_zone(order.dt.tz)
        if zone is not None and zone.utcoffset(None) is None and len(order):
            stamps = order.dt.tz_convert(None).to_numpy().astype("datetime64[us]").astype("int64")
            assert_zone_range("Pandas", order_by, zone, int(stamps.min()), int(stamps.max()), size, unit)
        span = pd.Timedelta(days=size * (7 if unit == "week" else 1))
        if time_rule_knob_in_effect(TimeRule(repeated=time_rule.repeated), unit, zone) == "repeated":
            # The wall bound differs on purpose from the elapsed bound of the offset check below.
            bound = order.dt.tz_localize(None) - span
            placed = bound.dt.tz_localize(order.dt.tz, ambiguous="NaT", nonexistent="shift_forward")
            if placed.isna().any():
                if time_rule.repeated == "raise":
                    raise raised_time_rule_error("Pandas", order_by, zone, unit, "repeated", time_rule.repeated)
                raise unsupported_time_rule_error("Pandas", order_by, zone, unit, "repeated", time_rule.repeated)
        if zone is None or time_rule.fixed_ns(size, unit, zone) is not None:
            return
        if ((order.dt.tz_localize(None) - (order - span).dt.tz_localize(None)) != span).any():
            raise unfixed_window_error("Pandas", order_by, zone, unit)

    @classmethod
    def _compute_fixed_freq_time(
        cls,
        data: pd.DataFrame,
        source_col: str,
        partition_by: list[str],
        order_by: str,
        agg_type: str,
        size: int,
        unit: str,
    ) -> pd.Series:
        """Time window using pandas native rolling on a fixed-frequency offset.

        Uses ``closed="right"`` to match the reference's left-open window.

        ``data`` is already sorted by ``[*partition_by, order_by]``. The
        ``groupby().rolling()`` output preserves that order positionally, so
        the result values are assigned by position (via ``.values``) rather
        than by index, because rolling replaces the index with ``order_by``.
        """
        pandas_func = _PANDAS_FRAME_AGG_FUNCS[agg_type]
        # Convert weeks to days (pandas treats "W" as an anchored, non-fixed offset).
        if unit == "week":
            window_str = f"{size * 7}D"
        else:
            window_str = f"{size}{cls._FIXED_FREQ_CODES[unit]}"
        # partition_by=[]: roll directly on the frame instead of grouping.
        if not partition_by:
            rolling_obj = data.rolling(
                window=window_str,
                on=order_by,
                closed="right",
                min_periods=1,
            )[source_col]
        else:
            by: str | list[str] = partition_by[0] if len(partition_by) == 1 else partition_by
            rolling_obj = data.groupby(by, dropna=False).rolling(
                window=window_str,
                on=order_by,
                closed="right",
                min_periods=1,
            )[source_col]

        if agg_type in ("std", "var"):
            rolled = getattr(rolling_obj, pandas_func)(ddof=0)
        else:
            rolled = getattr(rolling_obj, pandas_func)()
        return pd.Series(rolled.values, index=data.index)
