"""Tests for the PandasLookup Implementation."""

from __future__ import annotations

import contextlib
from typing import Any

import pytest
from packaging.version import Version

pytest.importorskip("pandas")

import pandas as pd  # noqa: E402

from mloda.community.feature_groups.data_operations.row_preserving.lookup.pandas_lookup import (
    PandasLookup,
)
from mloda.community.feature_groups.data_operations.row_preserving.lookup.tests.test_base import (
    _EmptyMappingHookLookup,
    _HookLookup,
)
from mloda.testing.feature_groups.data_operations.helpers import calculate_with, make_feature_set
from mloda.testing.feature_groups.data_operations.mixins.frameworks import (
    PandasNullableIntTestMixin,
    PandasTestMixin,
)
from mloda.testing.feature_groups.data_operations.row_preserving.lookup.lookup import (
    LookupTestBase,
)

# future.infer_string arrived in pandas 2.1.
_HAS_INFER_STRING = Version(pd.__version__) >= Version("2.1")


class TestPandasLookup(PandasTestMixin, LookupTestBase):
    """All tests inherited from the base class."""

    @classmethod
    def implementation_class(cls) -> Any:
        return PandasLookup

    @classmethod
    def typed_null_source_becomes_untyped(cls) -> bool:
        return True

    @classmethod
    def typed_null_string_becomes_untyped(cls) -> bool:
        # pandas 2 stores an all-null string column as object, which is untyped
        return int(pd.__version__.split(".")[0]) < 3

    @classmethod
    def int_with_nulls_becomes_float(cls) -> bool:
        return True

    @classmethod
    def hook_group_class(cls) -> Any:
        return _HookLookup

    @classmethod
    def invalid_hook_group_class(cls) -> Any:
        return _EmptyMappingHookLookup


class TestPandasLookupNullableInt(PandasNullableIntTestMixin, TestPandasLookup):
    """Runs the lookup suite on nullable pandas int columns."""

    @classmethod
    def typed_null_source_becomes_untyped(cls) -> bool:
        return False

    @classmethod
    def int_with_nulls_becomes_float(cls) -> bool:
        return False


class TestPandasDivergences:
    """Pins for pandas behavior documented in known-divergences.md."""

    def test_all_null_float64_column_skips_key_family_check(self) -> None:
        fs = make_feature_set("v__lookup", lookup_mapping={"a": "x"}, on_unmatched="null")
        result = calculate_with(PandasLookup, pd.DataFrame({"v": [float("nan")] * 2}), fs)
        assert result["v__lookup"].isna().tolist() == [True, True]

    def test_float64_with_integral_values_accepted_as_int_keys(self) -> None:
        fs = make_feature_set("v__lookup", lookup_mapping={1: "one", 2: "two"}, on_unmatched="null")
        result = calculate_with(PandasLookup, pd.DataFrame({"v": [1.0, 2.0, None, 3.0]}), fs)
        assert result["v__lookup"].tolist()[:2] == ["one", "two"]
        assert result["v__lookup"].isna().tolist()[2:] == [True, True]

    def test_non_integral_float64_rejected_for_int_keys(self) -> None:
        fs = make_feature_set("v__lookup", lookup_mapping={1: "one"}, on_unmatched="null")
        with pytest.raises(ValueError, match="'v'"):
            calculate_with(PandasLookup, pd.DataFrame({"v": [1.0, 2.5]}), fs)

    def test_float64_with_inf_not_classed_int(self) -> None:
        fs = make_feature_set("v__lookup", lookup_mapping={1: "one"}, on_unmatched="null")
        with pytest.raises(ValueError, match="'v'"):
            calculate_with(PandasLookup, pd.DataFrame({"v": [float("inf"), 1.0]}), fs)

    def test_object_column_with_out_of_range_int_rejected(self) -> None:
        fs = make_feature_set("v__lookup", lookup_mapping={1: 10}, on_unmatched="null")
        with pytest.raises(ValueError, match="'v'"):
            calculate_with(PandasLookup, pd.DataFrame({"v": pd.Series([1, 2**70, None], dtype=object)}), fs)

    def test_object_int_column_with_null_maps_large_keys_exactly(self) -> None:
        fs = make_feature_set("v__lookup", lookup_mapping={2**60: "lo", 2**60 + 1: "hi"}, on_unmatched="null")
        source = pd.DataFrame({"v": pd.Series([2**60, 2**60 + 1, None], dtype=object)})
        result = calculate_with(PandasLookup, source, fs)
        values = result["v__lookup"].tolist()
        assert values[:2] == ["lo", "hi"]
        assert pd.isna(values[2])

    @pytest.mark.parametrize(
        ("values", "mapping", "expected_dtype"),
        [
            pytest.param(["a", "b", None], {"a": "x", "b": "y"}, "string", id="str"),
            pytest.param(["a", "b", None], {"a": 1, "b": 2}, "Int64", id="int"),
            pytest.param(["a", "b", None], {"a": 1.5, "b": 2.5}, "float64", id="float"),
            pytest.param(["a", "b", None], {"a": True, "b": False}, "boolean", id="bool"),
        ],
    )
    def test_output_dtype_pinned(self, values: list[Any], mapping: dict[Any, Any], expected_dtype: str) -> None:
        fs = make_feature_set("v__lookup", lookup_mapping=mapping, on_unmatched="null")
        result = calculate_with(PandasLookup, pd.DataFrame({"v": values}), fs)
        assert str(result["v__lookup"].dtype) == expected_dtype

    @pytest.mark.parametrize(
        "infer_string",
        [
            False,
            pytest.param(
                True,
                marks=pytest.mark.skipif(not _HAS_INFER_STRING, reason="future.infer_string needs pandas 2.1"),
            ),
        ],
    )
    def test_string_mapping_keeps_real_nulls_and_the_string_dtype(self, infer_string: bool) -> None:
        fs = make_feature_set("v__lookup", lookup_mapping={"a": "x", "b": "y"}, on_unmatched="null")
        with pd.option_context("future.infer_string", infer_string) if _HAS_INFER_STRING else contextlib.nullcontext():
            source = pd.DataFrame({"v": ["a", None, "zzz", "b"]})
            result = calculate_with(PandasLookup, source, fs)
        column = result["v__lookup"]
        assert column.isna().tolist() == [False, True, True, False]
        assert str(column.dtype) == "string"
        assert column.tolist()[0] == "x"
        assert column.tolist()[3] == "y"
