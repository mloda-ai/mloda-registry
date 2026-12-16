"""Shared pandas helper utilities for group and window aggregation.

Centralizes the dropna=False and min_count=1 patterns so that every
pandas-based aggregation feature group handles null keys and all-null
groups consistently.
"""

from __future__ import annotations

from typing import Any

import pandas as pd

from mloda.community.feature_groups.data_operations.helper_columns import unique_helper_name

# Pandas frequency aliases for fixed-freq dt floor/ceil/round.
FIXED_FREQ_ALIASES: dict[str, str] = {
    "minute": "min",
    "hour": "h",
    "day": "D",
}


def is_named_zone(tz: Any) -> bool:
    """Whether ``tz`` is an IANA-style zone (ZoneInfo, pytz) rather than naive, UTC or a fixed offset."""
    return tz is not None and tz.utcoffset(None) is None


def localize_wall(wall: pd.Series, source: pd.Series) -> pd.Series:
    """Instants of naive ``wall`` times in the zone of ``source``, as core's ``localize`` with the default rule.

    A gap moves forward by its length; a repeated wall time keeps the offset of the matching ``source`` value,
    the earlier instant when that offset is neither. The result has the dtype of ``source``.
    """
    tz = source.dt.tz
    day = pd.Timedelta(days=1).as_unit(source.dt.unit)

    def zoned(naive_utc: pd.Series) -> pd.Series:
        return naive_utc.dt.tz_localize("UTC").dt.tz_convert(tz)

    def offset(naive_utc: pd.Series) -> pd.Series:
        return zoned(naive_utc).dt.tz_localize(None) - naive_utc

    before_off = offset(wall - day)
    after_off = offset(wall + day)
    before = wall - before_off
    after = wall - after_off
    before_ok = zoned(before).dt.tz_localize(None) == wall
    after_ok = zoned(after).dt.tz_localize(None) == wall
    source_off = source.dt.tz_localize(None) - source.dt.tz_convert("UTC").dt.tz_localize(None)
    repeated = before_ok & after_ok & (before_off != after_off)
    use_after = (repeated & (source_off == after_off)) | (~repeated & after_ok & ~before_ok)
    return zoned(before.where(~use_after, after)).dt.as_unit(source.dt.unit)


def nullable(series: pd.Series) -> pd.Series:
    """Map a numpy integer series to its nullable extension dtype so shifts and masks keep the integer type."""
    dtype = series.dtype
    if isinstance(dtype, pd.api.extensions.ExtensionDtype) or not pd.api.types.is_integer_dtype(dtype):
        return series
    return series.astype(("U" if dtype.kind == "u" else "") + "Int" + str(dtype.itemsize * 8))


PANDAS_AGG_FUNCS: dict[str, str] = {
    "sum": "sum",
    "avg": "mean",
    "mean": "mean",
    "count": "count",
    "min": "min",
    "max": "max",
    "std": "std",
    "var": "var",
    "std_pop": "std",
    "std_samp": "std",
    "var_pop": "var",
    "var_samp": "var",
    "nunique": "nunique",
    "first": "first",
    "last": "last",
    "median": "median",
}


def null_safe_groupby(df: Any, partition_by: list[str], col: str) -> Any:
    """Group *df* by *partition_by* keeping null keys, then select *col*.

    Returns ``df.groupby(partition_by, dropna=False)[col]``.  When
    *partition_by* contains a single column the raw string is passed so
    that group keys are scalars rather than single-element tuples.
    """
    by: str | list[str] = partition_by[0] if len(partition_by) == 1 else partition_by
    return df.groupby(by, dropna=False)[col]


# Pandas groupby.agg("std") / .transform("std") always uses ddof=1.
# There is no way to pass ddof through the string-based API, so we
# intercept std/var operations and use a lambda wrapper instead.
_DDOF_BY_AGG_TYPE: dict[str, int] = {
    "std": 0,
    "var": 0,
    "std_pop": 0,
    "var_pop": 0,
    "std_samp": 1,
    "var_samp": 1,
}


def apply_null_safe_agg(
    grouped: Any,
    pandas_func: str,
    agg_type: str,
    *,
    method: str = "agg",
) -> Any:
    """Apply *pandas_func* via *method* on a grouped series.

    When *agg_type* is ``"sum"``, ``min_count=1`` is forwarded so that
    all-NaN groups return NaN rather than 0.

    When *agg_type* is a std/var variant, a lambda wrapper is used to
    pass the correct ``ddof`` (0 for population, 1 for sample) because
    the string-based pandas API does not support a ddof parameter.
    """
    ddof = _DDOF_BY_AGG_TYPE.get(agg_type)
    if ddof is not None:
        _ddof: int = ddof

        def func(x: Any, _d: int = _ddof, _f: str = pandas_func) -> Any:
            return getattr(x, _f)(ddof=_d)

        return getattr(grouped, method)(func)

    kwargs: dict[str, Any] = {}
    if agg_type == "sum":
        kwargs["min_count"] = 1
    return getattr(grouped, method)(pandas_func, **kwargs)


def coerce_count_dtype(data: Any, feature_name: str, agg_type: str) -> None:
    """Cast *feature_name* column to int64 in-place when *agg_type* is ``"count"``."""
    if agg_type == "count":
        data[feature_name] = data[feature_name].astype("int64")


def sum_source(series: Any) -> Any:
    """Widen *series* to the reference sum dtype (int64, uint64 or float64, nullable kept); others unchanged."""
    dtype = series.dtype
    nullable = isinstance(dtype, pd.api.extensions.ExtensionDtype)
    if pd.api.types.is_object_dtype(dtype) and pd.api.types.infer_dtype(series, skipna=True) == "boolean":
        return series.astype("UInt64")  # a bool column with a None is object
    if pd.api.types.is_bool_dtype(dtype) or pd.api.types.is_unsigned_integer_dtype(dtype):
        return series.astype("UInt64" if nullable else "uint64")
    if pd.api.types.is_integer_dtype(dtype):
        return series.astype("Int64" if nullable else "int64")
    if pd.api.types.is_float_dtype(dtype):
        return series.astype("Float64" if nullable else "float64")
    return series


WIDENED_AGG_TYPES = frozenset({"sum", "avg", "mean", "median", *_DDOF_BY_AGG_TYPE})


def widen_source(series: Any, agg_type: str, column: str | None = None) -> Any:
    """*series* prepared for *agg_type*: sums, float aggs and min/max strings widened, mixed min/max objects rejected."""
    if agg_type in ("min", "max"):
        if pd.api.types.is_object_dtype(series.dtype):
            kind = pd.api.types.infer_dtype(series, skipna=True)
            if kind == "string":
                return series.astype("string")
            if kind in ("mixed", "mixed-integer"):
                name = series.name if column is None else column
                raise ValueError(
                    f"Aggregation type '{agg_type}' does not support column '{name}': it mixes value types "
                    f"(inferred '{kind}'). Cast the column to one type first."
                )
        return series
    if agg_type == "sum":
        return sum_source(series)
    if agg_type in WIDENED_AGG_TYPES and pd.api.types.is_float_dtype(series.dtype):
        return series.astype("Float64" if isinstance(series.dtype, pd.api.extensions.ExtensionDtype) else "float64")
    return series


def restore_object_strings(series: Any) -> Any:
    """*series* as object with None for nulls, undoing the min/max string cast."""
    return series.astype(object).where(series.notna(), None)


def restore_object_keys(result: Any, source: Any, keys: list[str]) -> None:
    """Restore object dtype in place on string keys of *result*: pandas reads an object string group key back as str."""
    for key in keys:
        if source[key].dtype == object and isinstance(result[key].dtype, pd.StringDtype):
            result[key] = restore_object_strings(result[key])


def restore_dtype(column: Any, dtype: Any) -> Any:
    """*column* cast back to *dtype*; a numpy dtype is skipped when the column holds a null."""
    if isinstance(pd.api.types.pandas_dtype(dtype), pd.api.extensions.ExtensionDtype):
        return column.astype(dtype)
    return column if column.isna().any() else column.astype(dtype)


def coerce_spread_dtype(data: Any, feature_name: str, agg_type: str) -> None:
    """Cast *feature_name* to float in place for std/var: zero rows keep the integer dtype, nullable singletons give object."""
    column = data[feature_name]
    if agg_type not in _DDOF_BY_AGG_TYPE:
        return
    if pd.api.types.is_integer_dtype(column):
        nullable = isinstance(column.dtype, pd.api.extensions.ExtensionDtype)
        data[feature_name] = column.astype("Float64" if nullable else "float64")
    elif column.dtype == object:
        data[feature_name] = column.astype("Float64")


_MODE_IDX_COL = "__mloda_mode_row_idx__"
_MODE_COUNT_COL = "__mloda_mode_count__"
_MODE_FIRST_IDX_COL = "__mloda_mode_first_idx__"


def compute_mode_winners(
    data: pd.DataFrame,
    source_col: str,
    partition_by: list[str] | tuple[str, ...],
) -> pd.DataFrame:
    """Return one row per partition with the mode value of *source_col*.

    Ties are broken by first occurrence in *data* (matching PyArrow
    ``mode_only``). Null values are ignored when counting (matching
    pandas ``Series.mode`` semantics); partitions whose source values
    are all-null are omitted from the result.

    The returned frame has columns ``partition_by + [source_col]`` and
    contains at most one row per unique partition-key combination.
    """
    partition_by = list(partition_by)
    work = data[partition_by + [source_col]].copy()
    idx_col = unique_helper_name(_MODE_IDX_COL, work.columns)
    count_col = unique_helper_name(_MODE_COUNT_COL, work.columns)
    first_idx_col = unique_helper_name(_MODE_FIRST_IDX_COL, work.columns)
    work[idx_col] = range(len(work))
    work = work[work[source_col].notna()]
    if work.empty:
        return data.iloc[0:0][partition_by + [source_col]].copy()

    counts = work.groupby(partition_by + [source_col], dropna=False, as_index=False).agg(
        **{
            count_col: (idx_col, "size"),
            first_idx_col: (idx_col, "min"),
        }
    )
    counts = counts.sort_values(
        partition_by + [count_col, first_idx_col],
        ascending=[True] * len(partition_by) + [False, True],
        kind="mergesort",
    )
    winners = counts.groupby(partition_by, dropna=False, as_index=False).head(1)
    winners = winners[partition_by + [source_col]].reset_index(drop=True)
    # Cast to object so callers can pd.concat with all-NA frames without
    # tripping the pandas 2.x FutureWarning / pandas 3.0 dtype reconciliation.
    winners[source_col] = winners[source_col].astype(object)
    return winners


def nulls_last_rank_key(col: Any, ascending: bool = True) -> Any:
    """Return an int64 order-preserving key for *col* that ranks nulls last for the given direction.

    pandas 2 ranks nullable Int64 nulls first, ignoring na_option; integer codes avoid that exactly.
    """
    codes, _ = pd.factorize(col, sort=True)
    codes = pd.Series(codes, index=col.index)
    if not ascending:
        return codes
    return codes.where(codes >= 0, codes.max() + 1)
