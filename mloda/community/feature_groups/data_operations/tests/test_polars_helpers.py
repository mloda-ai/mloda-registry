"""Tests for the Polars float-only NaN-to-null wrap helper."""

from __future__ import annotations

import math
from typing import Any

import pytest

pl = pytest.importorskip("polars")

from mloda.community.feature_groups.data_operations.polars_helpers import (
    float_source,
    group_by_first_seen_keys,
    nan_skipping_extreme,
    nan_to_null,
    sum_source,
)


class TestNanToNull:
    def test_float_dtype_fills_nan_with_null(self) -> None:
        """A float column gets .fill_nan(None), so NaN counts as null in aggregations."""
        df = pl.DataFrame({"val": [1.0, float("nan"), 2.0]})
        result = df.select(nan_to_null(pl.col("val"), pl.Float64()).alias("val")).to_series().to_list()
        assert result[0] == 1.0
        assert result[1] is None
        assert result[2] == 2.0

    def test_non_float_dtype_passes_through_unchanged(self) -> None:
        """A non-float column (e.g. Int64) is returned unchanged."""
        df = pl.DataFrame({"n": [1, 2, 3]})
        result = df.select(nan_to_null(pl.col("n"), pl.Int64()).alias("n")).to_series().to_list()
        assert result == [1, 2, 3]


# ---------------------------------------------------------------------------
# nan_skipping_extreme: rolling_min/rolling_max should skip NaN like pc.min/pc.max,
# an all-NaN window stays NaN. See
# docs/guides/data-operation-patterns/03-reference-implementation.md.
# ---------------------------------------------------------------------------


def _rolling(expr_fn: Any, values: list[Any], dtype: Any = pl.Float64()) -> list[Any]:
    df = pl.DataFrame({"val": pl.Series(values, dtype=dtype)})
    expr = nan_skipping_extreme(expr_fn, pl.col("val"), dtype)
    result: list[Any] = df.select(expr.alias("result")).to_series().to_list()
    return result


class TestNanSkippingExtreme:
    def test_rolling_max_skips_nan(self) -> None:
        """rolling_max(window=2) over [1.0, nan, 2.0]: the nan-window skips the NaN peer."""
        fn = lambda col: col.rolling_max(window_size=2, min_samples=1)  # noqa: E731
        result = _rolling(fn, [1.0, float("nan"), 2.0])
        assert result[0] == 1.0
        assert result[1] == 1.0
        assert result[2] == 2.0

    def test_rolling_min_skips_nan(self) -> None:
        """rolling_min(window=2) over [2.0, nan, 1.0]: the nan-window skips the NaN peer."""
        fn = lambda col: col.rolling_min(window_size=2, min_samples=1)  # noqa: E731
        result = _rolling(fn, [2.0, float("nan"), 1.0])
        assert result[0] == 2.0
        assert result[1] == 2.0
        assert result[2] == 1.0

    def test_rolling_max_all_nan_window_stays_nan(self) -> None:
        fn = lambda col: col.rolling_max(window_size=2, min_samples=1)  # noqa: E731
        result = _rolling(fn, [float("nan"), float("nan")])
        assert all(v is not None and math.isnan(v) for v in result)

    def test_rolling_max_null_and_nan_window_stays_nan(self) -> None:
        fn = lambda col: col.rolling_max(window_size=2, min_samples=1)  # noqa: E731
        result = _rolling(fn, [None, float("nan")])
        assert result[1] is not None and math.isnan(result[1])

    def test_rolling_max_all_null_window_stays_null(self) -> None:
        fn = lambda col: col.rolling_max(window_size=2, min_samples=1)  # noqa: E731
        result = _rolling(fn, [None, None])
        assert all(v is None for v in result)

    def test_int64_passthrough(self) -> None:
        """A non-float dtype is passed straight to expr_fn, unwrapped."""
        fn = lambda col: col.rolling_max(window_size=2, min_samples=1)  # noqa: E731
        result = _rolling(fn, [1, 2, 3], dtype=pl.Int64())
        assert result == [1, 2, 3]


class TestFloatSource:
    """Float32 -> Float64, every other dtype untouched."""

    @pytest.mark.parametrize(
        ("dtype", "expected"),
        [
            pytest.param(pl.Float32(), pl.Float64(), id="float32"),
            pytest.param(pl.Float64(), pl.Float64(), id="float64_untouched"),
            pytest.param(pl.Int32(), pl.Int32(), id="int32_untouched"),
        ],
    )
    def test_only_float32_is_widened(self, dtype: Any, expected: Any) -> None:
        df = pl.DataFrame({"val": pl.Series([1, 2], dtype=dtype)})
        assert df.select(float_source(pl.col("val"), dtype)).schema["val"] == expected


class TestSumSource:
    """Signed integer -> Int64, unsigned integer or Boolean -> UInt64, Float32 -> Float64."""

    @pytest.mark.parametrize(
        ("dtype", "values", "expected"),
        [
            pytest.param(pl.Int8(), [1, 2], pl.Int64(), id="int8"),
            pytest.param(pl.Int32(), [1, 2], pl.Int64(), id="int32"),
            pytest.param(pl.Int64(), [1, 2], pl.Int64(), id="int64"),
            pytest.param(pl.UInt8(), [1, 2], pl.UInt64(), id="uint8"),
            pytest.param(pl.UInt32(), [1, 2], pl.UInt64(), id="uint32"),
            pytest.param(pl.UInt64(), [1, 2], pl.UInt64(), id="uint64"),
            pytest.param(pl.Boolean(), [True, False], pl.UInt64(), id="bool"),
            pytest.param(pl.Float32(), [1.5, 2.5], pl.Float64(), id="float32"),
            pytest.param(pl.Float64(), [1.5, 2.5], pl.Float64(), id="float64_untouched"),
        ],
    )
    def test_source_is_cast_to_the_pinned_sum_type(self, dtype: Any, values: list[Any], expected: Any) -> None:
        df = pl.DataFrame({"val": pl.Series(values, dtype=dtype)})
        summed = df.select(sum_source(pl.col("val"), dtype).sum().alias("total"))
        assert summed.schema["total"] == expected
        assert summed.to_series().to_list() == [sum(values)]


class TestGroupByFirstSeenKeys:
    """Result is keys then aggregates in the given order, key dtypes kept; helper columns never leak."""

    @pytest.mark.parametrize("dtype", [pl.Float16(), pl.Float32(), pl.Float64()], ids=["float16", "float32", "float64"])
    def test_float_key_keeps_dtype_and_columns_are_keys_then_aggregates(self, dtype: Any) -> None:
        lf = pl.LazyFrame({"k": pl.Series([-0.0, 0.0, 1.5], dtype=dtype), "v": [1, 2, 3]})
        out = group_by_first_seen_keys(lf, ["k"], [pl.col("v").sum().alias("total"), pl.col("v").count().alias("n")])
        assert out.collect_schema().names() == ["k", "total", "n"]
        collected = out.collect()
        assert collected.schema["k"] == dtype
        assert collected["total"].to_list() == [3, 3]
        assert collected["n"].to_list() == [2, 1]
        assert collected["k"].to_list() == [0.0, 1.5]

    def test_string_and_float_keys_keep_order_and_dtypes(self) -> None:
        lf = pl.LazyFrame({"s": ["a", "a", "b"], "k": [-0.0, 0.0, 0.0], "v": [1, 2, 3]})
        out = group_by_first_seen_keys(lf, ["s", "k"], [pl.col("v").sum().alias("total")])
        assert out.collect_schema().names() == ["s", "k", "total"]
        collected = out.collect()
        assert collected.schema["s"] == pl.String()
        assert collected.schema["k"] == pl.Float64()
        assert collected["s"].to_list() == ["a", "b"]
        assert collected["total"].to_list() == [3, 3]

    def test_helper_name_collisions_are_avoided(self) -> None:
        """An input column and an aggregate already named like the temp column leave values and names intact."""
        lf = pl.LazyFrame({"k": [-0.0, 0.0, 1.0], "__mloda_key_norm__": [10, 20, 30]})
        out = group_by_first_seen_keys(
            lf,
            ["k"],
            [pl.col("__mloda_key_norm__").sum().alias("__mloda_key_norm___1")],
        )
        assert out.collect_schema().names() == ["k", "__mloda_key_norm___1"]
        collected = out.collect()
        assert collected["k"].to_list() == [0.0, 1.0]
        assert collected["__mloda_key_norm___1"].to_list() == [30, 30]

    def test_null_keys_stay_a_group_and_nan_keys_merge(self) -> None:
        nan = float("nan")
        lf = pl.LazyFrame({"k": [None, nan, 1.0, None, nan], "v": [1, 2, 3, 4, 5]})
        collected = group_by_first_seen_keys(lf, ["k"], [pl.col("v").sum().alias("total")]).collect()
        keys = collected["k"].to_list()
        assert len(keys) == 3
        assert keys[0] is None
        assert math.isnan(keys[1])
        assert keys[2] == 1.0
        assert collected["total"].to_list() == [5, 7, 3]
