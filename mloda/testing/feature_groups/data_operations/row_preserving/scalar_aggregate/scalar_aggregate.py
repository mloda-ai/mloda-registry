"""Shared test base class and expected values for single-column aggregate broadcast tests.

Each test verifies that a scalar aggregate (sum, min, max, etc.) is computed
over a single source column and the result is broadcast to every row.

Expected values are computed from the canonical 12-row dataset in
DataOperationsTestDataCreator, using the 'value_int' column.

value_int = [10, -5, 0, 20, None, 50, 30, 60, 15, 15, 40, -10]
Non-null values: [10, -5, 0, 20, 50, 30, 60, 15, 15, 40, -10] (11 values)
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import TYPE_CHECKING, Any

import pytest
from mloda.provider import FeatureSet
from mloda.user import Feature, Options

from mloda.testing.data_creator.base import DataOperationsTestDataCreator
from mloda.testing.feature_groups.data_operations.aggregation_pinning_rows import (
    SCALAR_AGGREGATE_OVERFLOW,
    SCALAR_AGGREGATE_PINNING,
)
from mloda.testing.feature_groups.data_operations.base import DataOpsTestBase
from mloda.testing.feature_groups.data_operations.helpers import (
    calculate_with,
    make_feature_set,
    typed_data_without,
    untyped_agg_types,
)
from mloda.testing.feature_groups.data_operations.mixins.input_validation import (
    InputValidationCase,
    InputValidationTestMixin,
)
from mloda.testing.feature_groups.data_operations.mixins.integer_overflow import IntegerOverflowTestMixin
from mloda.testing.feature_groups.data_operations.mixins.mask import MaskTestMixin
from mloda.testing.feature_groups.data_operations.mixins.nan_policy import NanPolicyTestMixin
from mloda.testing.feature_groups.data_operations.mixins.output_contract import OutputContractTestMixin
from mloda.testing.feature_groups.data_operations.mixins.pinned_rows import PinnedRowTestMixin
from mloda.testing.feature_groups.data_operations.mixins.result_type import ResultTypeTestMixin, name_bound_case_ids
from mloda.testing.feature_groups.data_operations.pinning import PinningTable
from mloda.testing.feature_groups.data_operations.row_preserving.arithmetic.pinning_rows import OverflowRow
from mloda.testing.feature_groups.data_operations.row_preserving.scalar_aggregate.reference import (
    SUPPORTED_SCALAR_AGG_TYPES,
)

if TYPE_CHECKING:
    import pyarrow as pa

# ---------------------------------------------------------------------------
# Expected values (module-level constants)
# ---------------------------------------------------------------------------

# value_int non-null: [10, -5, 0, 20, 50, 30, 60, 15, 15, 40, -10]
EXPECTED_SUM: int = 225
EXPECTED_MIN: int = -10
EXPECTED_MAX: int = 60
EXPECTED_COUNT: int = 11
EXPECTED_AVG: float = 225.0 / 11.0  # ~20.4545...

# Population std/var (ddof=0, matching PyArrow)
_non_null = [10, -5, 0, 20, 50, 30, 60, 15, 15, 40, -10]
_mean = sum(_non_null) / len(_non_null)
EXPECTED_VAR: float = sum((x - _mean) ** 2 for x in _non_null) / len(_non_null)
EXPECTED_STD: float = EXPECTED_VAR**0.5

# Sample std/var (ddof=1)
EXPECTED_VAR_SAMP: float = sum((x - _mean) ** 2 for x in _non_null) / (len(_non_null) - 1)
EXPECTED_STD_SAMP: float = EXPECTED_VAR_SAMP**0.5

# Median of sorted non-null: [-10, -5, 0, 10, 15, 15, 20, 30, 40, 50, 60] -> 15.0
EXPECTED_MEDIAN: float = 15.0

# NaN policy (docs/guides/data-operation-patterns/03-reference-implementation.md), evaluated
# on DataOpsTestBase.nan_policy_table() (grp/ts/val), whole column (no partition).
NAN_POLICY_SCALAR: dict[str, list[float]] = {
    "median": [1.5] * 7,
    "min": [1.0] * 7,
    "max": [3.0] * 7,
    "sum": [float("nan")] * 7,
    "avg": [float("nan")] * 7,
    "mean": [float("nan")] * 7,
    "count": [7] * 7,
    "std": [float("nan")] * 7,
    "var": [float("nan")] * 7,
    "std_pop": [float("nan")] * 7,
    "var_pop": [float("nan")] * 7,
    "std_samp": [float("nan")] * 7,
    "var_samp": [float("nan")] * 7,
}

# Known per-backend divergence, declared by the Implementation's ``divergences``: pandas and
# SQLite can't tell NaN from null, so both skip it in sum/avg/count; pandas also
# skips NaN in std/var.
NAN_DIVERGENT_SCALAR: dict[str, list[float]] = {
    "sum": [7.0] * 7,
    "avg": [1.75] * 7,
    "mean": [1.75] * 7,
    "count": [4] * 7,
    "std": [0.6875**0.5] * 7,
    "std_pop": [0.6875**0.5] * 7,
    "var": [0.6875] * 7,
    "var_pop": [0.6875] * 7,
    "std_samp": [(11 / 12) ** 0.5] * 7,
    "var_samp": [11 / 12] * 7,
}


# ---------------------------------------------------------------------------
# Reusable test base class
# ---------------------------------------------------------------------------


class ScalarAggregateTestBase(
    PinnedRowTestMixin,
    IntegerOverflowTestMixin,
    InputValidationTestMixin,
    OutputContractTestMixin,
    NanPolicyTestMixin,
    MaskTestMixin,
    ResultTypeTestMixin,
    DataOpsTestBase,
):
    """Abstract base class for scalar aggregate framework tests."""

    @classmethod
    def pinning_table(cls) -> PinningTable:
        return SCALAR_AGGREGATE_PINNING

    @classmethod
    def integer_overflow_rows(cls) -> tuple[OverflowRow, ...]:
        return SCALAR_AGGREGATE_OVERFLOW

    @classmethod
    def pinned_divergences(cls) -> Mapping[str, Mapping[str, list[Any]]]:
        if not cls.framework_nan_is_null():
            return {}
        # The framework holds NaN as null: an all-NaN min or max reads back as null.
        return cls.served_pins(
            {
                "1-all_nan-v__min_scalar": {"v__min_scalar": [None, None]},
                "2-all_nan-v__max_scalar": {"v__max_scalar": [None, None]},
            }
        )

    # -- OutputContractTestMixin configuration ----------------------------------

    def output_contract_feature_set(self) -> FeatureSet:
        return make_feature_set("value_int__sum_scalar")

    # -- ResultTypeTestMixin configuration --------------------------------------

    @classmethod
    def result_type_twin_free_ids(cls) -> frozenset[str]:
        """Name-bound cases: the feature name fixes the op, so there is no second option set."""
        return name_bound_case_ids(cls.result_type_cases())

    @classmethod
    def result_type_cases(cls) -> dict[str, FeatureSet]:
        counting = cls.feature_group_class()._COUNTING_AGG_TYPES
        cases = {t: make_feature_set(f"value_int__{t}_scalar") for t in sorted(counting)}
        cases.update(
            {
                t: make_feature_set(f"value_int__{t}_scalar")
                for t in sorted(untyped_agg_types(cls.feature_group_class()))
            }
        )
        cases["options"] = make_feature_set("total_count", aggregation_type="count", in_features="value_int")
        return cases

    @classmethod
    def untyped_result_type_ids(cls) -> frozenset[str]:
        return frozenset(untyped_agg_types(cls.feature_group_class()))

    # -- InputValidationTestMixin configuration ---------------------------------

    @classmethod
    def input_validation_cases(cls) -> dict[str, Any]:
        return {
            "multi_column_in_features": InputValidationCase(
                "bad_multi",
                {"aggregation_type": "sum", "in_features": ["value_int", "value_float"]},
                "at most 1",
            ),
            "missing_source_column": InputValidationCase(
                "value_int__sum_scalar",
                {},
                "Source column 'value_int' is not present",
                data=typed_data_without(DataOperationsTestDataCreator.typed_data(), "value_int"),
            ),
            "empty_partition_by": None,
            "missing_partition_by_column": None,
            "missing_order_by_column": None,
        }

    ALL_AGG_TYPES = set(SUPPORTED_SCALAR_AGG_TYPES)

    @classmethod
    def supported_agg_types(cls) -> set[str]:
        """Subtypes the Implementation declares; the full set for a stub."""
        return cls.declared_supported(cls.ALL_AGG_TYPES)

    # -- MaskTestMixin configuration -------------------------------------------

    @classmethod
    def mask_feature_name(cls) -> str:
        return "value_int__sum_scalar"

    @classmethod
    def mask_companion_feature_name(cls) -> str | None:
        return "value_int__max_scalar"

    @classmethod
    def mask_partition_by(cls) -> list[str] | None:
        return None

    @classmethod
    def mask_equal_expected(cls) -> list[Any]:
        # category='X' rows: value_int = [10, 0, None, 60, 15, -10]
        # Non-null sum: 10 + 0 + 60 + 15 + (-10) = 75, broadcast to all 12 rows
        return [75] * 12

    @classmethod
    def mask_multiple_conditions_expected(cls) -> list[Any]:
        # category='X' AND value_int >= 10: rows with val [10, 60, 15] -> sum = 85
        return [85] * 12

    @classmethod
    def mask_is_in_expected(cls) -> list[Any]:
        # region is_in ['A', 'C']: A=[10,-5,0,20], C=[15,15,40] -> sum = 95
        return [95] * 12

    @classmethod
    def mask_greater_than_expected(cls) -> list[Any]:
        # value_int > 10: [20, 50, 30, 60, 15, 15, 40] -> sum = 230
        return [230] * 12

    @classmethod
    def mask_no_mask_expected(cls) -> list[Any]:
        return [EXPECTED_SUM] * 12

    # -- NanPolicyTestMixin configuration ---------------------------------------

    @classmethod
    def nan_policy_cases(cls) -> dict[str, Any]:
        return NAN_POLICY_SCALAR

    @classmethod
    def nan_policy_divergent_cases(cls) -> dict[str, Any]:
        return NAN_DIVERGENT_SCALAR

    @classmethod
    def nan_policy_feature_name(cls, case: str) -> str:
        return f"val__{case}_scalar"

    @classmethod
    def nan_policy_feature_set(cls, feature_name: str) -> FeatureSet:
        return make_feature_set(feature_name)

    @classmethod
    def reference_calculate(cls, table: pa.Table, features: Any) -> Any:
        """Run the pure Python reference function on the canonical table."""
        from mloda.testing.feature_groups.data_operations.row_preserving.scalar_aggregate.reference import (
            reference_scalar_aggregate,
        )

        return reference_scalar_aggregate(cls.feature_group_class(), table, features)

    # -- Concrete tests ------------------------------------------------------

    def test_sum_scalar(self) -> None:
        """Sum of value_int broadcast to all rows."""
        fs = make_feature_set("value_int__sum_scalar")
        result = calculate_with(self.implementation_class(), self.test_data, fs)

        assert isinstance(result, self.get_expected_type())
        assert self.get_row_count(result) == 12

        result_col = self.extract_column(result, "value_int__sum_scalar")
        assert all(v == EXPECTED_SUM for v in result_col)

    def test_min_scalar(self) -> None:
        fs = make_feature_set("value_int__min_scalar")
        result = calculate_with(self.implementation_class(), self.test_data, fs)

        result_col = self.extract_column(result, "value_int__min_scalar")
        assert all(v == EXPECTED_MIN for v in result_col)

    def test_max_scalar(self) -> None:
        fs = make_feature_set("value_int__max_scalar")
        result = calculate_with(self.implementation_class(), self.test_data, fs)

        result_col = self.extract_column(result, "value_int__max_scalar")
        assert all(v == EXPECTED_MAX for v in result_col)

    def test_avg_scalar(self) -> None:
        fs = make_feature_set("value_int__avg_scalar")
        result = calculate_with(self.implementation_class(), self.test_data, fs)

        result_col = self.extract_column(result, "value_int__avg_scalar")
        assert all(v == pytest.approx(EXPECTED_AVG, rel=1e-6) for v in result_col)

    def test_count_scalar(self) -> None:
        fs = make_feature_set("value_int__count_scalar")
        result = calculate_with(self.implementation_class(), self.test_data, fs)

        result_col = self.extract_column(result, "value_int__count_scalar")
        assert all(v == EXPECTED_COUNT for v in result_col)

    def test_std_scalar(self) -> None:
        self._skip_if_unsupported("std")
        fs = make_feature_set("value_int__std_scalar")
        result = calculate_with(self.implementation_class(), self.test_data, fs)

        result_col = self.extract_column(result, "value_int__std_scalar")
        assert all(v == pytest.approx(EXPECTED_STD, rel=1e-4) for v in result_col)

    def test_var_scalar(self) -> None:
        self._skip_if_unsupported("var")
        fs = make_feature_set("value_int__var_scalar")
        result = calculate_with(self.implementation_class(), self.test_data, fs)

        result_col = self.extract_column(result, "value_int__var_scalar")
        assert all(v == pytest.approx(EXPECTED_VAR, rel=1e-4) for v in result_col)

    def test_std_pop_scalar(self) -> None:
        """Explicit population standard deviation (ddof=0), identical to std."""
        self._skip_if_unsupported("std_pop")
        fs = make_feature_set("value_int__std_pop_scalar")
        result = calculate_with(self.implementation_class(), self.test_data, fs)

        result_col = self.extract_column(result, "value_int__std_pop_scalar")
        assert all(v == pytest.approx(EXPECTED_STD, rel=1e-4) for v in result_col)

    def test_std_samp_scalar(self) -> None:
        """Sample standard deviation (ddof=1)."""
        self._skip_if_unsupported("std_samp")
        fs = make_feature_set("value_int__std_samp_scalar")
        result = calculate_with(self.implementation_class(), self.test_data, fs)

        result_col = self.extract_column(result, "value_int__std_samp_scalar")
        assert all(v == pytest.approx(EXPECTED_STD_SAMP, rel=1e-4) for v in result_col)

    def test_var_pop_scalar(self) -> None:
        """Explicit population variance (ddof=0), identical to var."""
        self._skip_if_unsupported("var_pop")
        fs = make_feature_set("value_int__var_pop_scalar")
        result = calculate_with(self.implementation_class(), self.test_data, fs)

        result_col = self.extract_column(result, "value_int__var_pop_scalar")
        assert all(v == pytest.approx(EXPECTED_VAR, rel=1e-4) for v in result_col)

    def test_var_samp_scalar(self) -> None:
        """Sample variance (ddof=1)."""
        self._skip_if_unsupported("var_samp")
        fs = make_feature_set("value_int__var_samp_scalar")
        result = calculate_with(self.implementation_class(), self.test_data, fs)

        result_col = self.extract_column(result, "value_int__var_samp_scalar")
        assert all(v == pytest.approx(EXPECTED_VAR_SAMP, rel=1e-4) for v in result_col)

    def test_median_scalar(self) -> None:
        self._skip_if_unsupported("median")
        fs = make_feature_set("value_int__median_scalar")
        result = calculate_with(self.implementation_class(), self.test_data, fs)

        result_col = self.extract_column(result, "value_int__median_scalar")
        assert all(v == pytest.approx(EXPECTED_MEDIAN, rel=1e-6) for v in result_col)

    def test_broadcast_uniform(self) -> None:
        """All rows should have the same aggregated value."""
        fs = make_feature_set("value_int__sum_scalar")
        result = calculate_with(self.implementation_class(), self.test_data, fs)

        result_col = self.extract_column(result, "value_int__sum_scalar")
        assert len(set(result_col)) == 1

    def test_unsupported_aggregation_type_raises(self) -> None:
        """An unrecognized aggregation type must raise ValueError."""
        fs = make_feature_set("value_int__bogus_scalar")
        with pytest.raises(ValueError, match="[Uu]nsupported|[Cc]ould not extract"):
            calculate_with(self.implementation_class(), self.test_data, fs)

    def test_option_based_single_column_sum(self) -> None:
        """Option-based configuration (not string pattern) produces the same result."""
        feature = Feature(
            "my_custom_sum",
            options=Options(
                context={
                    "aggregation_type": "sum",
                    "in_features": "value_int",
                }
            ),
        )
        fs = FeatureSet()
        fs.add(feature)
        result = calculate_with(self.implementation_class(), self.test_data, fs)

        result_col = self.extract_column(result, "my_custom_sum")
        assert all(v == EXPECTED_SUM for v in result_col)
        assert len(result_col) == 12

    def test_option_based_single_column_min(self) -> None:
        """Option-based min aggregation produces the correct broadcast value."""
        feature = Feature(
            "my_min",
            options=Options(
                context={
                    "aggregation_type": "min",
                    "in_features": "value_int",
                }
            ),
        )
        fs = FeatureSet()
        fs.add(feature)
        result = calculate_with(self.implementation_class(), self.test_data, fs)

        result_col = self.extract_column(result, "my_min")
        assert all(v == EXPECTED_MIN for v in result_col)
        assert len(result_col) == 12

    def test_option_based_single_column_max(self) -> None:
        """Option-based max aggregation produces the correct broadcast value."""
        feature = Feature(
            "my_max",
            options=Options(
                context={
                    "aggregation_type": "max",
                    "in_features": "value_int",
                }
            ),
        )
        fs = FeatureSet()
        fs.add(feature)
        result = calculate_with(self.implementation_class(), self.test_data, fs)

        result_col = self.extract_column(result, "my_max")
        assert all(v == EXPECTED_MAX for v in result_col)
        assert len(result_col) == 12

    # -- Cross-framework comparison ------------------------------------------

    @pytest.mark.parametrize(
        ("feature_name", "use_approx"),
        [
            pytest.param("value_int__sum_scalar", False, id="sum"),
            pytest.param("value_int__avg_scalar", True, id="avg"),
            pytest.param("value_int__count_scalar", False, id="count"),
            pytest.param("value_int__min_scalar", False, id="min"),
            pytest.param("value_int__max_scalar", False, id="max"),
            # score is all-null
            pytest.param("score__min_scalar", False, id="all_null_min"),
            pytest.param("score__max_scalar", False, id="all_null_max"),
            pytest.param("score__avg_scalar", False, id="all_null_avg"),
            pytest.param("score__count_scalar", False, id="all_null_count"),
            # value_float has 2 nulls (rows 2, 11)
            pytest.param("value_float__sum_scalar", True, id="multi_null_sum"),
            pytest.param("value_float__count_scalar", False, id="multi_null_count"),
            # amount has 2 nulls (rows 1, 7)
            pytest.param("amount__sum_scalar", True, id="amount_sum"),
            pytest.param("amount__count_scalar", False, id="amount_count"),
        ],
    )
    def test_cross_framework(self, feature_name: str, use_approx: bool) -> None:
        self._compare_with_reference(feature_name, use_approx=use_approx)

    # -- Null consistency tests (all-null column: score) ---------------------

    @pytest.mark.parametrize(
        ("feature_name", "skip_op"),
        [
            pytest.param("score__sum_scalar", None, id="sum"),
            pytest.param("score__min_scalar", None, id="min"),
            pytest.param("score__max_scalar", None, id="max"),
            pytest.param("score__avg_scalar", None, id="avg"),
            pytest.param("score__std_scalar", "std", id="std"),
            pytest.param("score__var_scalar", "var", id="var"),
            pytest.param("score__median_scalar", "median", id="median"),
        ],
    )
    def test_all_null_column(self, feature_name: str, skip_op: str | None) -> None:
        """score is all-null. Every aggregate except count should broadcast None to every row.

        count broadcasts 0 instead; see test_null_column_count.
        """
        if skip_op is not None:
            self._skip_if_unsupported(skip_op)
        fs = make_feature_set(feature_name)
        result = calculate_with(self.implementation_class(), self.test_data, fs)
        result_col = self.extract_column(result, feature_name)
        assert all(v is None for v in result_col)

    # -- Null consistency tests (count of non-nulls) -------------------------

    @pytest.mark.parametrize(
        ("feature_name", "expected"),
        [
            # score is all-null
            pytest.param("score__count_scalar", 0, id="all_null"),
            # value_float has 2 nulls (rows 2, 11)
            pytest.param("value_float__count_scalar", 10, id="multi_null"),
            # amount has 2 nulls (rows 1, 7)
            pytest.param("amount__count_scalar", 10, id="amount"),
        ],
    )
    def test_null_column_count(self, feature_name: str, expected: int) -> None:
        """Count should broadcast the number of non-null values to every row."""
        fs = make_feature_set(feature_name)
        result = calculate_with(self.implementation_class(), self.test_data, fs)
        result_col = self.extract_column(result, feature_name)
        assert all(v == expected for v in result_col)

    # -- Mask tests ------------------------------------------------------------

    def test_mask_sum_scalar_equal(self) -> None:
        """Sum of value_int where category='X' (scalar broadcast)."""
        fs = make_feature_set("value_int__sum_scalar", mask=("category", "equal", "X"))
        result = calculate_with(self.implementation_class(), self.test_data, fs)
        assert self.get_row_count(result) == 12
        result_col = self.extract_column(result, "value_int__sum_scalar")
        assert all(v == 75 for v in result_col)

    def test_mask_count_scalar_equal(self) -> None:
        """Count of non-null value_int where category='X' (scalar broadcast)."""
        fs = make_feature_set("value_int__count_scalar", mask=("category", "equal", "X"))
        result = calculate_with(self.implementation_class(), self.test_data, fs)
        assert self.get_row_count(result) == 12
        result_col = self.extract_column(result, "value_int__count_scalar")
        assert all(v == 5 for v in result_col)

    def test_mask_avg_scalar_equal(self) -> None:
        """Avg of value_int where category='X' (scalar broadcast)."""
        fs = make_feature_set("value_int__avg_scalar", mask=("category", "equal", "X"))
        result = calculate_with(self.implementation_class(), self.test_data, fs)
        assert self.get_row_count(result) == 12
        result_col = self.extract_column(result, "value_int__avg_scalar")
        assert all(v == pytest.approx(15.0, rel=1e-3) for v in result_col)

    def test_mask_fully_masked_scalar(self) -> None:
        """Fully masked scalar sum (category='Z') returns None broadcast to all rows."""
        fs = make_feature_set("value_int__sum_scalar", mask=("category", "equal", "Z"))
        result = calculate_with(self.implementation_class(), self.test_data, fs)
        assert self.get_row_count(result) == 12
        result_col = self.extract_column(result, "value_int__sum_scalar")
        assert all(v is None for v in result_col)
