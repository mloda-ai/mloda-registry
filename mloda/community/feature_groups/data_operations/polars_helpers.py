"""Shared Polars helpers for time bucketization, resample, and aggregation.

Centralizes the unit-alias table and the ``(n, unit)`` -> duration string
formatting so every Polars-based bucket/resample feature group builds the
same ``dt.truncate`` / ``dt.round`` tokens, plus a float-only NaN-to-null
wrap shared by aggregation feature groups.
"""

from __future__ import annotations

from typing import Callable

import polars as pl

from mloda.community.feature_groups.data_operations.helper_columns import unique_helper_name

# Integer dtypes narrower than 64 bits: they widen to Int64 without overflow and fit exactly in a float64.
NARROW_INTEGERS = (pl.Int8, pl.Int16, pl.Int32, pl.UInt8, pl.UInt16, pl.UInt32)

# Polars duration aliases for each unit. Polars' ``dt.truncate('1w')`` is
# Monday-anchored, which matches the ISO week convention pinned by the FG.
POLARS_UNIT_ALIASES: dict[str, str] = {
    "minute": "m",
    "hour": "h",
    "day": "d",
    "week": "w",
    "month": "mo",
    "year": "y",
}


def duration_token(n: int, unit: str) -> str:
    """Format the Polars duration token for ``(n, unit)`` (e.g. ``5m``, ``1d``)."""
    return f"{n}{POLARS_UNIT_ALIASES[unit]}"


def is_named_zone(dtype: pl.DataType) -> bool:
    """Whether ``dtype`` is a Datetime with an IANA zone (not naive, UTC or a fixed offset)."""
    zone = getattr(dtype, "time_zone", None)
    return zone is not None and zone != "UTC" and not zone.startswith(("+", "-"))


def localize_wall(wall: pl.Expr, source: pl.Expr, zone: str, time_unit: str) -> pl.Expr:
    """Instants of naive ``wall`` times in ``zone``, as core's ``localize`` with the default rule.

    A gap moves forward by its length; a repeated wall time keeps the offset of the matching ``source`` value,
    the earlier instant when that offset is neither. The result is a Datetime of ``time_unit`` in ``zone``.
    """
    day = pl.duration(days=1)

    def zoned(naive_utc: pl.Expr) -> pl.Expr:
        return naive_utc.dt.replace_time_zone("UTC").dt.convert_time_zone(zone)

    def offset(naive_utc: pl.Expr) -> pl.Expr:
        return zoned(naive_utc).dt.replace_time_zone(None) - naive_utc

    before_off = offset(wall - day)
    after_off = offset(wall + day)
    before = wall - before_off
    after = wall - after_off
    before_ok = zoned(before).dt.replace_time_zone(None) == wall
    after_ok = zoned(after).dt.replace_time_zone(None) == wall
    source_off = source.dt.replace_time_zone(None) - source.dt.convert_time_zone("UTC").dt.replace_time_zone(None)
    repeated = before_ok & after_ok & (before_off != after_off)
    use_after = pl.when(repeated).then(source_off == after_off).otherwise(after_ok & ~before_ok)
    chosen = pl.when(use_after).then(after).otherwise(before)
    return zoned(chosen).dt.cast_time_unit(time_unit)  # type: ignore[arg-type]


def nan_to_null(expr: pl.Expr, dtype: pl.DataType) -> pl.Expr:
    """Fill NaN with null so NaN counts as null in aggregations, float dtypes only."""
    if dtype.is_float():
        return expr.fill_nan(None)
    return expr


def float_source(expr: pl.Expr, dtype: pl.DataType) -> pl.Expr:
    """``expr`` with Float32 cast to Float64 so means and medians return the pinned Float64."""
    return expr.cast(pl.Float64) if dtype == pl.Float32 else expr


def sum_source(expr: pl.Expr, dtype: pl.DataType) -> pl.Expr:
    """``expr`` cast so its sum has the pinned type: signed -> Int64, unsigned or Boolean -> UInt64, Float32 -> Float64."""
    if dtype == pl.Boolean or dtype.is_unsigned_integer():
        return expr.cast(pl.UInt64)
    if dtype.is_signed_integer():
        return expr.cast(pl.Int64)
    if dtype == pl.Float32:
        return expr.cast(pl.Float64)
    return expr


def two_pass_variance(expr: pl.Expr, ddof: int, sqrt: bool = False) -> pl.Expr:
    """Variance (or std) by the two-pass formula: Polars var/std is nondeterministic in the last bit across runs."""
    f = expr.cast(pl.Float64)
    n = f.count()
    var = pl.when(n > ddof).then(((f - f.mean()) ** 2).sum() / (n - ddof)).otherwise(None)
    return var.sqrt() if sqrt else var


def nan_skipping_extreme(expr_fn: Callable[[pl.Expr], pl.Expr], col: pl.Expr, dtype: pl.DataType) -> pl.Expr:
    """``expr_fn(col)`` with NaN skipped like pc.min/pc.max, an all-NaN window staying NaN.

    Float dtypes run ``expr_fn`` on the NaN-to-null column, then fall back to
    ``expr_fn(col)`` (where NaN propagates) for null results, only true if the window was all-NaN or all-null.
    """
    if not dtype.is_float():
        return expr_fn(col)
    return expr_fn(nan_to_null(col, dtype)).fill_null(expr_fn(col))


def group_by_first_seen_keys(data: pl.LazyFrame, keys: list[str], exprs: list[pl.Expr]) -> pl.LazyFrame:
    """Group by ``keys`` in first-seen order, a merged 0.0/-0.0 float key keeping its first-seen sign."""
    schema = data.collect_schema()
    agg_names = [e.meta.output_name() for e in exprs]
    taken = set(schema.names()) | set(agg_names)
    group_keys: list[str] = []
    firsts: list[pl.Expr] = []
    norms: list[pl.Expr] = []
    for key in keys:
        if schema[key].is_float():
            norm = unique_helper_name("__mloda_key_norm__", taken)
            taken.add(norm)
            norms.append((pl.col(key) + 0.0).alias(norm))
            group_keys.append(norm)
            firsts.append(pl.col(key).first())
        else:
            group_keys.append(key)
    if norms:
        data = data.with_columns(*norms)
    grouped = data.group_by(group_keys, maintain_order=True).agg(*exprs, *firsts)
    return grouped.select(*keys, *agg_names)
