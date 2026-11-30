"""Tests for shared pandas helper utilities used by group and window aggregation."""

from __future__ import annotations

from typing import Any

import pytest

pd = pytest.importorskip("pandas")

from mloda.community.feature_groups.data_operations.pandas_helpers import (
    PANDAS_AGG_FUNCS,
    apply_null_safe_agg,
    coerce_count_dtype,
    coerce_spread_dtype,
    null_safe_groupby,
    restore_dtype,
    restore_object_keys,
    restore_object_strings,
    sum_source,
    widen_source,
)


class TestPandasAggFuncs:
    def test_pandas_agg_funcs_contains_base_mappings(self) -> None:
        """PANDAS_AGG_FUNCS must contain all canonical aggregation mappings."""
        expected = {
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
        assert PANDAS_AGG_FUNCS == expected


class TestNullSafeGroupby:
    def test_null_safe_groupby_preserves_null_keys(self) -> None:
        """Null values in partition columns must form their own group, not be dropped."""
        df = pd.DataFrame(
            {
                "key": ["a", "a", None, None],
                "val": [1.0, 2.0, 3.0, 4.0],
            }
        )
        grouped = null_safe_groupby(df, ["key"], "val")
        group_keys = [k for k, _ in grouped]
        # There should be a group for the null key (represented as NaN in pandas).
        assert any(pd.isna(k) for k in group_keys), (
            "Null group key was dropped; expected null keys to form their own group."
        )

    def test_null_safe_groupby_selects_column(self) -> None:
        """The returned object must be a SeriesGroupBy over the specified column."""
        df = pd.DataFrame(
            {
                "key": ["a", "b"],
                "val": [10, 20],
                "other": [99, 99],
            }
        )
        grouped = null_safe_groupby(df, ["key"], "val")
        assert isinstance(grouped, pd.core.groupby.SeriesGroupBy)


class TestApplyNullSafeAgg:
    def test_apply_null_safe_agg_sum_uses_min_count(self) -> None:
        """Sum of an all-NaN group must return NaN, not 0.

        pandas sum defaults to 0 for empty/all-null groups. Passing min_count=1
        ensures NaN is returned instead, matching PyArrow semantics.
        """
        df = pd.DataFrame(
            {
                "key": ["a", "a"],
                "val": [float("nan"), float("nan")],
            }
        )
        grouped = df.groupby(["key"], dropna=False)["val"]
        result = apply_null_safe_agg(grouped, "sum", "sum")
        assert result.isna().all(), "Expected NaN for all-NaN group under sum with min_count=1, got non-NaN."

    def test_apply_null_safe_agg_non_sum_no_min_count(self) -> None:
        """Non-sum aggregation types (avg, count, min, max) must work without min_count."""
        df = pd.DataFrame(
            {
                "key": ["a", "a", "b", "b"],
                "val": [1.0, 3.0, 2.0, 4.0],
            }
        )
        grouped = df.groupby(["key"], dropna=False)["val"]

        avg_result = apply_null_safe_agg(grouped, "mean", "avg")
        assert avg_result.loc["a"] == pytest.approx(2.0)
        assert avg_result.loc["b"] == pytest.approx(3.0)

        count_result = apply_null_safe_agg(grouped, "count", "count")
        assert count_result.loc["a"] == 2
        assert count_result.loc["b"] == 2

        min_result = apply_null_safe_agg(grouped, "min", "min")
        assert min_result.loc["a"] == pytest.approx(1.0)

        max_result = apply_null_safe_agg(grouped, "max", "max")
        assert max_result.loc["b"] == pytest.approx(4.0)

    def test_apply_null_safe_agg_transform_method(self) -> None:
        """method='transform' must produce row-preserving results (same length as input)."""
        df = pd.DataFrame(
            {
                "key": ["a", "a", "b", "b", "b"],
                "val": [10.0, 20.0, 1.0, 2.0, 3.0],
            }
        )
        grouped = df.groupby(["key"], dropna=False)["val"]
        result = apply_null_safe_agg(grouped, "sum", "sum", method="transform")
        # transform preserves the original number of rows
        assert len(result) == len(df)
        # Each row should carry its group's aggregate
        assert result.iloc[0] == pytest.approx(30.0)  # group "a" sum
        assert result.iloc[1] == pytest.approx(30.0)  # group "a" sum
        assert result.iloc[2] == pytest.approx(6.0)  # group "b" sum
        assert result.iloc[3] == pytest.approx(6.0)  # group "b" sum
        assert result.iloc[4] == pytest.approx(6.0)  # group "b" sum


class TestCoerceCountDtype:
    def test_coerce_count_dtype_converts_to_int64(self) -> None:
        """When agg_type is 'count', the target column must be cast to int64."""
        df = pd.DataFrame({"feature": [1.0, 2.0, 3.0]})
        assert df["feature"].dtype == "float64"
        coerce_count_dtype(df, "feature", "count")
        assert df["feature"].dtype == "int64"

    def test_coerce_count_dtype_noop_for_non_count(self) -> None:
        """For non-count agg types the column dtype must remain unchanged."""
        df = pd.DataFrame({"feature": [1.0, 2.0, 3.0]})
        original_dtype = df["feature"].dtype
        coerce_count_dtype(df, "feature", "sum")
        assert df["feature"].dtype == original_dtype


class TestCoerceSpreadDtype:
    @pytest.mark.parametrize(
        ("values", "source_dtype", "expected_dtype"),
        [
            pytest.param([1, 2], "int64", "float64", id="int64"),
            pytest.param([1, None], "Int64", "Float64", id="nullable_int"),
            pytest.param([1.5, None], "object", "Float64", id="object"),
        ],
    )
    @pytest.mark.parametrize("agg_type", ["std", "std_pop", "std_samp", "var", "var_pop", "var_samp"])
    def test_coerce_spread_dtype_casts_std_var_columns_to_float(
        self, values: list[object], source_dtype: str, expected_dtype: str, agg_type: str
    ) -> None:
        df = pd.DataFrame({"feature": pd.Series(values, dtype=source_dtype)})
        coerce_spread_dtype(df, "feature", agg_type)
        assert str(df["feature"].dtype) == expected_dtype

    @pytest.mark.parametrize("agg_type", ["sum", "min", "max", "avg", "count"])
    @pytest.mark.parametrize(
        ("values", "source_dtype"),
        [([1, 2], "int64"), ([1, None], "Int64"), ([1.5, None], "object")],
        ids=["int64", "nullable_int", "object"],
    )
    def test_coerce_spread_dtype_noop_for_other_agg_types(
        self, values: list[object], source_dtype: str, agg_type: str
    ) -> None:
        df = pd.DataFrame({"feature": pd.Series(values, dtype=source_dtype)})
        coerce_spread_dtype(df, "feature", agg_type)
        assert str(df["feature"].dtype) == source_dtype


class TestSumSource:
    @pytest.mark.parametrize(
        ("values", "source_dtype", "expected_dtype"),
        [
            pytest.param([1, 2], "int8", "int64", id="int8"),
            pytest.param([1, 2], "int32", "int64", id="int32"),
            pytest.param([1, 2], "int64", "int64", id="int64"),
            pytest.param([1, None], "Int8", "Int64", id="nullable_int8"),
            pytest.param([1, None], "Int32", "Int64", id="nullable_int32"),
            pytest.param([1, None], "Int64", "Int64", id="nullable_int64"),
            pytest.param([1, 2], "uint8", "uint64", id="uint8"),
            pytest.param([1, 2], "uint32", "uint64", id="uint32"),
            pytest.param([1, 2], "uint64", "uint64", id="uint64"),
            pytest.param([1, None], "UInt32", "UInt64", id="nullable_uint32"),
            pytest.param([1, None], "UInt64", "UInt64", id="nullable_uint64"),
            pytest.param([True, False], "bool", "uint64", id="bool"),
            pytest.param([True, None], "boolean", "UInt64", id="nullable_bool"),
            pytest.param([1.5, 2.5], "float32", "float64", id="float32"),
            pytest.param([1.5, None], "Float32", "Float64", id="nullable_float32"),
            pytest.param([1.5, 2.5], "float64", "float64", id="float64"),
            pytest.param([1.5, None], "Float64", "Float64", id="nullable_float64"),
            pytest.param([True, None], "object", "UInt64", id="object_bool_with_none"),
            pytest.param(["a", "b"], "object", "object", id="object"),
            pytest.param(["a", None], "string", "string", id="string"),
        ],
    )
    def test_sum_source_widens_to_the_reference_sum_type(
        self, values: list[object], source_dtype: str, expected_dtype: str
    ) -> None:
        source = pd.Series(values, dtype=source_dtype)
        result = sum_source(source)
        assert str(result.dtype) == expected_dtype
        assert result.isna().tolist() == source.isna().tolist()
        assert result.dropna().tolist() == source.dropna().tolist()


class TestWidenSource:
    @pytest.mark.parametrize("agg_type", ["avg", "mean", "median", "std"])
    @pytest.mark.parametrize(
        ("source_dtype", "expected_dtype"),
        [
            pytest.param("float32", "float64", id="float32"),
            pytest.param("Float32", "Float64", id="nullable_float32"),
        ],
    )
    def test_float32_widens_for_float_returning_aggs(
        self, agg_type: str, source_dtype: str, expected_dtype: str
    ) -> None:
        result = widen_source(pd.Series([1.5, 2.5], dtype=source_dtype), agg_type)
        assert str(result.dtype) == expected_dtype

    def test_int_source_is_unchanged_for_mean(self) -> None:
        assert str(widen_source(pd.Series([1, 2], dtype="int32"), "mean").dtype) == "int32"

    @pytest.mark.parametrize("dtype", ["int8", "uint32", "bool", "float32"])
    def test_sum_gives_the_sum_source(self, dtype: str) -> None:
        source = pd.Series([1, 0], dtype=dtype)
        assert widen_source(source, "sum").dtype == sum_source(source).dtype

    @pytest.mark.parametrize("agg_type", ["min", "max"])
    def test_min_max_casts_an_object_string_column_to_string(self, agg_type: str) -> None:
        result = widen_source(pd.Series(["b", None, "a"], dtype=object), agg_type)
        assert str(result.dtype) == "string"
        assert result.isna().tolist() == [False, True, False]

    @pytest.mark.parametrize("agg_type", ["min", "max"])
    @pytest.mark.parametrize(
        ("source", "kind"),
        [
            pytest.param(pd.Series(["a", 1, None], dtype=object, name="v"), "mixed-integer", id="mixed_integer"),
            pytest.param(pd.Series([b"b", "a", None], dtype=object, name="v"), "mixed", id="mixed"),
        ],
    )
    def test_min_max_rejects_a_mixed_object_column(self, source: Any, kind: str, agg_type: str) -> None:
        with pytest.raises(ValueError) as error:
            widen_source(source, agg_type)
        assert "'v'" in str(error.value)
        assert kind in str(error.value)

    @pytest.mark.parametrize(
        ("source", "agg_type"),
        [
            pytest.param(pd.Series(["b", None, "a"], dtype=object), "count", id="string_count"),
            pytest.param(pd.Series(["b", None, "a"], dtype=object), "first", id="string_first"),
            pytest.param(pd.Series([1.5, 2.5], dtype="float64"), "min", id="float_min"),
            pytest.param(pd.Series([1, None, 2], dtype=object), "max", id="numeric_object_max"),
            pytest.param(pd.Series([1, 2.5, None], dtype=object), "min", id="mixed_integer_float_object_min"),
            pytest.param(pd.Series(["a", 1, None], dtype=object), "first", id="mixed_object_first"),
            pytest.param(pd.Series([None, None], dtype=object), "max", id="all_none_object_max"),
        ],
    )
    def test_other_inputs_come_back_as_the_same_object(self, source: Any, agg_type: str) -> None:
        assert widen_source(source, agg_type) is source


class TestRestoreObjectStrings:
    def test_string_result_becomes_object_with_none(self) -> None:
        result = restore_object_strings(pd.Series(["a", None, "c"], dtype="string"))
        assert result.dtype == object
        assert result.tolist() == ["a", None, "c"]
        assert result.iloc[1] is None


class TestRestoreObjectKeys:
    def test_string_result_key_of_an_object_source_becomes_object_with_none(self) -> None:
        source = pd.DataFrame({"g": pd.Series(["a", None, "b"], dtype=object)})
        result = pd.DataFrame({"g": pd.Series(["a", "b", None], dtype="str")})
        restore_object_keys(result, source, ["g"])
        assert result["g"].dtype == object
        assert result["g"].tolist() == ["a", "b", None]
        assert result["g"].iloc[2] is None

    def test_key_that_is_str_in_the_source_stays_str(self) -> None:
        source = pd.DataFrame({"g": pd.Series(["a", "b"], dtype="str")})
        result = pd.DataFrame({"g": pd.Series(["a", "b"], dtype="str")})
        restore_object_keys(result, source, ["g"])
        assert str(result["g"].dtype) == "str"

    def test_non_string_result_key_is_left_untouched(self) -> None:
        source = pd.DataFrame({"g": pd.Series([1, None], dtype=object)})
        result = pd.DataFrame({"g": pd.Series([1.0, None], dtype="float64")})
        restore_object_keys(result, source, ["g"])
        assert str(result["g"].dtype) == "float64"


class TestRestoreDtype:
    def test_column_without_null_is_cast_to_the_dtype(self) -> None:
        result = restore_dtype(pd.Series([1.0, 2.0], dtype="float64"), "int32")
        assert str(result.dtype) == "int32"

    def test_column_with_null_is_returned_unchanged(self) -> None:
        column = pd.Series([1.0, None], dtype="float64")
        result = restore_dtype(column, "int32")
        assert str(result.dtype) == "float64"
        assert result.isna().tolist() == [False, True]

    def test_column_with_null_is_cast_to_a_nullable_extension_dtype(self) -> None:
        result = restore_dtype(pd.Series([1.0, None], dtype="float64"), "Int8")
        assert str(result.dtype) == "Int8"
        assert result.isna().tolist() == [False, True]
