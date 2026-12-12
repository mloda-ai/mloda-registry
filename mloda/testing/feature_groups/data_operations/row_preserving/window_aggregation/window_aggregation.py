"""Shared test base class, data, and helpers for window aggregation tests.

Expected values are computed from the canonical 12-row dataset in
DataOperationsTestDataCreator, partitioned by the 'region' column
(A=rows 0-3, B=rows 4-7, C=rows 8-10, None=row 11).

The ``WindowAggregationTestBase`` class provides concrete test methods that any
framework implementation inherits by subclassing and implementing the abstract
methods. This follows the same pattern as mloda core's ``DataFrameTestBase`` in
``tests/test_plugins/compute_framework/test_tooling/``.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import TYPE_CHECKING, Any

import pytest
from mloda.provider import FeatureSet
from mloda.user import DataType, Options

from mloda.testing.data_creator.base import DataOperationsTestDataCreator
from mloda.testing.feature_groups.data_operations.aggregation_pinning_rows import (
    WINDOW_AGGREGATION_OVERFLOW,
    WINDOW_AGGREGATION_PINNING,
)
from mloda.testing.feature_groups.data_operations.base import DataOpsTestBase, declares_nan_as_null
from mloda.testing.feature_groups.data_operations.helpers import (
    arrow_table_of,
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
from mloda.testing.feature_groups.data_operations.mixins.reserved_columns import ReservedColumnsTestMixin
from mloda.testing.feature_groups.data_operations.mixins.result_type import ResultTypeTestMixin, name_bound_case_ids
from mloda.testing.feature_groups.data_operations.mixins.single_value_std_var import (
    SINGLE_VALUE_STD,
    SINGLE_VALUE_VAR,
    SingleValueStdVarTestMixin,
)
from mloda.testing.feature_groups.data_operations.pinning import PinningTable
from mloda.testing.feature_groups.data_operations.row_preserving.arithmetic.pinning_rows import OverflowRow
from mloda.testing.feature_groups.data_operations.tie_layouts import TIE_LONG, TIE_SMALL
from mloda.testing.typed_data import TypedTestData

if TYPE_CHECKING:
    import pyarrow as pa

# ---------------------------------------------------------------------------
# Expected values (module-level constants, also usable standalone)
# ---------------------------------------------------------------------------

EXPECTED_SUM_BY_REGION: list[int] = [25, 25, 25, 25, 140, 140, 140, 140, 70, 70, 70, -10]
EXPECTED_AVG_BY_REGION: list[float] = [
    6.25,
    6.25,
    6.25,
    6.25,
    46.667,
    46.667,
    46.667,
    46.667,
    23.333,
    23.333,
    23.333,
    -10.0,
]
EXPECTED_COUNT_BY_REGION: list[int] = [4, 4, 4, 4, 3, 3, 3, 3, 3, 3, 3, 1]
EXPECTED_MIN_BY_REGION: list[int] = [-5, -5, -5, -5, 30, 30, 30, 30, 15, 15, 15, -10]
EXPECTED_MAX_BY_REGION: list[int] = [20, 20, 20, 20, 60, 60, 60, 60, 40, 40, 40, -10]

# First/last non-null value_int per region, ordered by value_int (ascending).
# Group A: sorted non-null = [-5, 0, 10, 20] -> first=-5, last=20
# Group B: sorted non-null = [30, 50, 60] -> first=30, last=60
# Group C: sorted non-null = [15, 15, 40] -> first=15, last=40
# None:    sorted non-null = [-10] -> first=-10, last=-10
EXPECTED_FIRST_BY_REGION: list[int] = [-5, -5, -5, -5, 30, 30, 30, 30, 15, 15, 15, -10]
EXPECTED_LAST_BY_REGION: list[int] = [20, 20, 20, 20, 60, 60, 60, 60, 40, 40, 40, -10]

# EC-016: Group B avg when one member (row 4) is null.
GROUP_B_AVG_EXPECTED: float = 140.0 / 3.0

# EC-019: Row 11 has region=None, value_int=-10. Forms its own group.
NULL_GROUP_SUM_EXPECTED: int = -10

# NaN policy (docs/guides/data-operation-patterns/03-reference-implementation.md), evaluated
# on DataOpsTestBase.nan_policy_table() (grp/ts/val), broadcast per grp.
NAN_POLICY_WINDOW: dict[str, list[float]] = {
    "median": [1.5, 1.5, 1.5, 2.0, 2.0, 2.0, 2.0],
    "mode": [2.0, 2.0, 2.0, float("nan"), float("nan"), float("nan"), float("nan")],
    "min": [1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0],
    "max": [2.0, 2.0, 2.0, 3.0, 3.0, 3.0, 3.0],
    "sum": [float("nan"), float("nan"), float("nan"), float("nan"), float("nan"), float("nan"), float("nan")],
    "avg": [float("nan"), float("nan"), float("nan"), float("nan"), float("nan"), float("nan"), float("nan")],
    "mean": [float("nan"), float("nan"), float("nan"), float("nan"), float("nan"), float("nan"), float("nan")],
    "count": [3, 3, 3, 4, 4, 4, 4],
    "std": [float("nan")] * 7,
    "var": [float("nan")] * 7,
    "std_pop": [float("nan")] * 7,
    "var_pop": [float("nan")] * 7,
    "std_samp": [float("nan")] * 7,
    "var_samp": [float("nan")] * 7,
    "nunique": [3] * 7,
    "first": [2.0] * 3 + [1.0] * 4,
    "last": [1.0] * 3 + [float("nan")] * 4,
}
# Known per-backend divergences, declared by the implementation's ``divergences``: pandas' mode()
# drops NaN instead of counting it; pandas and SQLite can't tell NaN from null, so
# both skip it in sum/avg/count; pandas also skips NaN in std/var, drops it in nunique and
# skips it in first/last (first equals the policy here because no group starts with NaN).
NAN_DIVERGENT_WINDOW: dict[str, list[float]] = {
    "mode": [2.0, 2.0, 2.0, 1.0, 1.0, 1.0, 1.0],
    "sum": [3.0, 3.0, 3.0, 4.0, 4.0, 4.0, 4.0],
    "avg": [1.5, 1.5, 1.5, 2.0, 2.0, 2.0, 2.0],
    "mean": [1.5, 1.5, 1.5, 2.0, 2.0, 2.0, 2.0],
    "count": [2, 2, 2, 2, 2, 2, 2],
    "std": [0.5] * 3 + [1.0] * 4,
    "std_pop": [0.5] * 3 + [1.0] * 4,
    "var": [0.25] * 3 + [1.0] * 4,
    "var_pop": [0.25] * 3 + [1.0] * 4,
    "std_samp": [0.5**0.5] * 3 + [2.0**0.5] * 4,
    "var_samp": [0.5] * 3 + [2.0] * 4,
    "nunique": [2] * 7,
    "first": [2.0] * 3 + [1.0] * 4,
    "last": [1.0] * 3 + [3.0] * 4,
}

# Single-value std/var (see SingleValueStdVarTestMixin): grp A=[10,20,30] (population
# std/var), grp B=[40] is a single-value group and must resolve to 0.0, not null.
SINGLE_VALUE_STD_VAR_WINDOW: dict[str, list[float]] = {
    "std": [SINGLE_VALUE_STD, SINGLE_VALUE_STD, SINGLE_VALUE_STD, 0.0],
    "var": [SINGLE_VALUE_VAR, SINGLE_VALUE_VAR, SINGLE_VALUE_VAR, 0.0],
}


# ---------------------------------------------------------------------------
# Reusable test base class
# ---------------------------------------------------------------------------


class WindowAggregationTestBase(
    PinnedRowTestMixin,
    IntegerOverflowTestMixin,
    InputValidationTestMixin,
    OutputContractTestMixin,
    NanPolicyTestMixin,
    SingleValueStdVarTestMixin,
    ReservedColumnsTestMixin,
    MaskTestMixin,
    ResultTypeTestMixin,
    DataOpsTestBase,
):
    """Abstract base class for window aggregation framework tests."""

    @classmethod
    def pinning_table(cls) -> PinningTable:
        return WINDOW_AGGREGATION_PINNING

    @classmethod
    def integer_overflow_rows(cls) -> tuple[OverflowRow, ...]:
        return WINDOW_AGGREGATION_OVERFLOW

    @classmethod
    def pinned_divergences(cls) -> Mapping[str, Mapping[str, list[Any]]]:
        pins: dict[str, Mapping[str, list[Any]]] = {}
        if not cls.merges_signed_zero_keys():
            # The backend groups -0.0 and +0.0 apart as partition keys and unique values.
            pins["4-signed_zero-v__count_window"] = {"v__count_window": [1, 2, 2]}
            pins["5-signed_zero-v__nunique_window"] = {"v__nunique_window": [2, 2, 2]}
        if declares_nan_as_null(cls.implementation_class(), frozenset({"first"})):
            # Declared nan_as_null: first skips a leading NaN.
            pins["3-nan-v__first_window"] = {"v__first_window": [1.0, 1.0]}
        if cls.framework_nan_is_null():
            # The framework holds NaN as null: NaN and None tie in order_by (pins on unserved rows are dropped).
            pins.update(
                cls.served_pins(
                    {
                        "6-order-v__last_window": {"v__last_window": [20, 20, 20]},
                        "7-order-v__first_window": {"v__first_window": [10, 10]},
                        # NaN and None partition keys merge into one group.
                        "8-partition_keys-v__max_window": {"v__max_window": [4, 4, 4]},
                        # An all-NaN min or max reads back as null.
                        "9-all_nan-val__min_window": {"val__min_window": [None, None]},
                        "10-all_nan-val__max_window": {"val__max_window": [None, None]},
                    }
                )
            )
        return pins

    # -- OutputContractTestMixin configuration ----------------------------------

    def output_contract_feature_set(self) -> FeatureSet:
        return make_feature_set("value_int__sum_window", ["region"])

    # -- ResultTypeTestMixin configuration --------------------------------------

    @classmethod
    def result_type_twin_free_ids(cls) -> frozenset[str]:
        """Name-bound cases: the feature name fixes the op, so there is no second option set."""
        return name_bound_case_ids(cls.result_type_cases())

    @classmethod
    def result_type_cases(cls) -> dict[str, FeatureSet]:
        counting = cls.feature_group_class()._COUNTING_AGG_TYPES
        cases = {t: make_feature_set(f"value_int__{t}_window", ["region"]) for t in sorted(counting)}
        order_dependent = {"first", "last"}
        cases.update(
            {
                t: make_feature_set(
                    f"value_int__{t}_window", ["region"], order_by="value_int" if t in order_dependent else None
                )
                for t in sorted(untyped_agg_types(cls.feature_group_class()))
            }
        )
        cases["options"] = make_feature_set(
            "windowed", ["region"], window_aggregation_type="count", in_features="value_int"
        )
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
                {
                    "window_aggregation_type": "sum",
                    "partition_by": ["region"],
                    "in_features": ["value_int", "value_float"],
                },
                "at most 1",
            ),
            "missing_source_column": InputValidationCase(
                "value_int__sum_window",
                {"partition_by": ["region"]},
                "Source column 'value_int' is not present",
                data=typed_data_without(DataOperationsTestDataCreator.typed_data(), "value_int"),
            ),
            "empty_partition_by": InputValidationCase(
                "value_int__sum_window",
                {"partition_by": []},
                "non-empty partition_by",
            ),
            "missing_partition_by_column": InputValidationCase(
                "value_int__sum_window",
                {"partition_by": ["no_such_col"]},
                "partition_by 'no_such_col' is not present",
            ),
            "missing_order_by_column": InputValidationCase(
                "value_int__sum_window",
                {"partition_by": ["region"], "order_by": "no_such_col"},
                "order_by 'no_such_col' is not present",
            ),
        }

    # -- ReservedColumnsTestMixin configuration --------------------------------

    @classmethod
    def reserved_columns_feature_name(cls) -> str:
        return "value_int__sum_window"

    @classmethod
    def reserved_columns_helper_names(cls) -> set[str]:
        # Row helpers differ per backend: pyarrow "__mloda_wa_idx__" and the float min/max repair
        # "__mloda_wa_nan__", duckdb / sqlite "__mloda_rn0__", none for pandas / polars. The NaN repair, mask and mode
        # helpers only run on the extra (float min / masked / mode) features; the mode extra covers the polars mode
        # helpers.
        # The pandas mode helpers are picked on a key / source-only projection, so a user column can only
        # collide as a partition key, which window_aggregation/tests/test_pandas.py covers directly.
        # A user column of any of these names must survive.
        return {
            "__mloda_wa_idx__",
            "__mloda_wa_nan__",
            "__mloda_rn",
            "__mloda_rn0__",
            "__mloda_masked_src__",
            "__mloda_mode_idx__",
            "__mloda_mode_cnt__",
            "__mloda_mode_first__",
        }

    @classmethod
    def reserved_columns_extra_feature_names(cls) -> tuple[str | tuple[str, dict[str, Any]], ...]:
        names: list[str | tuple[str, dict[str, Any]]] = [
            "value_float__min_window",
            (
                cls.mask_feature_name(),
                {
                    "partition_by": cls.mask_partition_by(),
                    "order_by": cls.mask_order_by(),
                    "mask": ("category", "equal", "X"),
                },
            ),
        ]
        if "mode" in cls.supported_agg_types():
            names.append("value_int__mode_window")
        return tuple(names)

    ALL_AGG_TYPES = {
        "sum",
        "avg",
        "count",
        "min",
        "max",
        "std",
        "var",
        "std_pop",
        "std_samp",
        "var_pop",
        "var_samp",
        "median",
        "mode",
        "nunique",
        "first",
        "last",
    }

    @classmethod
    def supported_agg_types(cls) -> set[str]:
        """Subtypes the Implementation declares; the full set for a stub."""
        return cls.declared_supported(cls.ALL_AGG_TYPES)

    # -- MaskTestMixin configuration -------------------------------------------

    @classmethod
    def mask_feature_name(cls) -> str:
        return "value_int__sum_window"

    @classmethod
    def mask_companion_feature_name(cls) -> str | None:
        return "value_int__max_window"

    @classmethod
    def mask_partition_by(cls) -> list[str] | None:
        return ["region"]

    @classmethod
    def mask_equal_expected(cls) -> list[Any]:
        # category='X': A: 10+0=10, B: 60, C: 15, None: -10
        return [10, 10, 10, 10, 60, 60, 60, 60, 15, 15, 15, -10]

    @classmethod
    def mask_multiple_conditions_expected(cls) -> list[Any]:
        # category='X' AND value_int>=10: A: 10, B: 60, C: 15, None: None (-10<10)
        return [10, 10, 10, 10, 60, 60, 60, 60, 15, 15, 15, None]

    @classmethod
    def mask_is_in_expected(cls) -> list[Any]:
        # region is_in ['A','C']: A=all match sum=25, B=none match=None, C=all match sum=70, None=no match=None
        return [25, 25, 25, 25, None, None, None, None, 70, 70, 70, None]

    @classmethod
    def mask_greater_than_expected(cls) -> list[Any]:
        # value_int > 10: A: [20]=20, B: [50,30,60]=140, C: [15,15,40]=70, None: []=None
        return [20, 20, 20, 20, 140, 140, 140, 140, 70, 70, 70, None]

    @classmethod
    def mask_no_mask_expected(cls) -> list[Any]:
        return list(EXPECTED_SUM_BY_REGION)

    # -- SingleValueStdVarTestMixin configuration -------------------------------

    @classmethod
    def single_value_cases(cls) -> dict[str, Any]:
        return SINGLE_VALUE_STD_VAR_WINDOW

    @classmethod
    def single_value_feature_name(cls, case: str) -> str:
        return f"val__{case}_window"

    # -- NanPolicyTestMixin configuration ---------------------------------------

    @classmethod
    def nan_policy_cases(cls) -> dict[str, Any]:
        return NAN_POLICY_WINDOW

    @classmethod
    def nan_policy_divergent_cases(cls) -> dict[str, Any]:
        return NAN_DIVERGENT_WINDOW

    @classmethod
    def nan_policy_feature_name(cls, case: str) -> str:
        return f"val__{case}_window"

    @classmethod
    def nan_policy_feature_set(cls, feature_name: str) -> FeatureSet:
        # first/last are order dependent and need order_by
        if feature_name.startswith(("val__first_", "val__last_")):
            return make_feature_set(feature_name, ["grp"], order_by="ts")
        return make_feature_set(feature_name, ["grp"])

    @classmethod
    def reference_calculate(cls, table: pa.Table, features: Any) -> Any:
        """Run the pure Python reference function on the canonical table."""
        from mloda.testing.feature_groups.data_operations.row_preserving.window_aggregation.reference import (
            reference_window_aggregation,
        )

        return reference_window_aggregation(cls.feature_group_class(), table, features)

    # -- Concrete test methods (inherited for free) --------------------------

    def test_sum_window_region(self) -> None:
        """Sum of value_int partitioned by region, broadcast back to every row."""
        fs = make_feature_set("value_int__sum_window", ["region"])
        result = calculate_with(self.implementation_class(), self.test_data, fs)

        assert isinstance(result, self.get_expected_type())
        assert self.get_row_count(result) == 12

        result_col = self.extract_column(result, "value_int__sum_window")
        assert result_col == EXPECTED_SUM_BY_REGION

    def test_avg_window_region(self) -> None:
        """Average of value_int partitioned by region, broadcast back to every row."""
        fs = make_feature_set("value_int__avg_window", ["region"])
        result = calculate_with(self.implementation_class(), self.test_data, fs)

        assert isinstance(result, self.get_expected_type())
        assert self.get_row_count(result) == 12

        result_col = self.extract_column(result, "value_int__avg_window")
        assert result_col == pytest.approx(EXPECTED_AVG_BY_REGION, rel=1e-3)

    def test_count_window_region(self) -> None:
        """Count of non-null value_int partitioned by region."""
        fs = make_feature_set("value_int__count_window", ["region"])
        result = calculate_with(self.implementation_class(), self.test_data, fs)

        assert isinstance(result, self.get_expected_type())
        assert self.get_row_count(result) == 12

        result_col = self.extract_column(result, "value_int__count_window")
        assert result_col == EXPECTED_COUNT_BY_REGION

    def test_min_window_region(self) -> None:
        """Minimum of value_int partitioned by region."""
        fs = make_feature_set("value_int__min_window", ["region"])
        result = calculate_with(self.implementation_class(), self.test_data, fs)

        assert isinstance(result, self.get_expected_type())
        assert self.get_row_count(result) == 12

        result_col = self.extract_column(result, "value_int__min_window")
        assert result_col == EXPECTED_MIN_BY_REGION

    def test_max_window_region(self) -> None:
        """Maximum of value_int partitioned by region."""
        fs = make_feature_set("value_int__max_window", ["region"])
        result = calculate_with(self.implementation_class(), self.test_data, fs)

        assert isinstance(result, self.get_expected_type())
        assert self.get_row_count(result) == 12

        result_col = self.extract_column(result, "value_int__max_window")
        assert result_col == EXPECTED_MAX_BY_REGION

    def test_null_policy_skip_avg_with_null_values(self) -> None:
        """NullPolicy.SKIP: Group B has a null value_int at row 4. Avg should skip it."""
        fs = make_feature_set("value_int__avg_window", ["region"])
        result = calculate_with(self.implementation_class(), self.test_data, fs)

        result_col = self.extract_column(result, "value_int__avg_window")
        assert result_col[4] == pytest.approx(GROUP_B_AVG_EXPECTED, rel=1e-6)
        assert result_col[5] == pytest.approx(GROUP_B_AVG_EXPECTED, rel=1e-6)
        assert result_col[6] == pytest.approx(GROUP_B_AVG_EXPECTED, rel=1e-6)
        assert result_col[7] == pytest.approx(GROUP_B_AVG_EXPECTED, rel=1e-6)

    def test_null_policy_null_is_group(self) -> None:
        """NullPolicy.NULL_IS_GROUP: Row 11 has region=None. It should form its own group."""
        fs = make_feature_set("value_int__sum_window", ["region"])
        result = calculate_with(self.implementation_class(), self.test_data, fs)

        result_col = self.extract_column(result, "value_int__sum_window")
        assert result_col[11] == NULL_GROUP_SUM_EXPECTED

    # -- Cross-framework comparison (matches reference) --------------

    @pytest.mark.parametrize(
        ("feature_name", "skip_op", "order_by", "use_approx"),
        [
            pytest.param("value_int__sum_window", None, None, False, id="sum"),
            pytest.param("value_int__avg_window", None, None, True, id="avg"),
            # mean is an avg alias
            pytest.param("value_int__mean_window", "mean", None, True, id="mean"),
            pytest.param("value_int__count_window", None, None, False, id="count"),
            pytest.param("value_int__min_window", None, None, False, id="min"),
            pytest.param("value_int__max_window", None, None, False, id="max"),
            pytest.param("value_int__std_window", "std", None, True, id="std"),
            pytest.param("value_int__var_window", "var", None, True, id="var"),
            pytest.param("value_int__median_window", "median", None, True, id="median"),
            pytest.param("value_int__nunique_window", "nunique", None, False, id="nunique"),
            pytest.param("value_int__first_window", "first", "value_int", False, id="first"),
            pytest.param("value_int__last_window", "last", "value_int", False, id="last"),
            # The reference picks the first-encountered value on ties. Frameworks that use
            # different tie-breaking must exclude 'mode' from supported_agg_types().
            pytest.param("value_int__mode_window", "mode", None, False, id="mode"),
        ],
    )
    def test_cross_framework(
        self, feature_name: str, skip_op: str | None, order_by: str | None, use_approx: bool
    ) -> None:
        if skip_op is not None:
            self._skip_if_unsupported(skip_op)
        self._compare_with_reference(feature_name, partition_by=["region"], order_by=order_by, use_approx=use_approx)

    # -- Statistical aggregation tests (skipped if unsupported) --------------

    def test_std_window_region(self) -> None:
        """Population standard deviation of value_int partitioned by region (ddof=0)."""
        self._skip_if_unsupported("std")
        fs = make_feature_set("value_int__std_window", ["region"])
        result = calculate_with(self.implementation_class(), self.test_data, fs)

        result_col = self.extract_column(result, "value_int__std_window")
        # Group A values: [10, -5, 0, 20] -> population std (ddof=0)
        a_vals = [10, -5, 0, 20]
        a_std = (sum((x - 6.25) ** 2 for x in a_vals) / len(a_vals)) ** 0.5
        assert result_col[0] == pytest.approx(a_std, rel=1e-6)
        assert result_col[1] == pytest.approx(a_std, rel=1e-6)
        assert result_col[2] == pytest.approx(a_std, rel=1e-6)
        assert result_col[3] == pytest.approx(a_std, rel=1e-6)

    def test_var_window_region(self) -> None:
        """Population variance of value_int partitioned by region (ddof=0)."""
        self._skip_if_unsupported("var")
        fs = make_feature_set("value_int__var_window", ["region"])
        result = calculate_with(self.implementation_class(), self.test_data, fs)

        result_col = self.extract_column(result, "value_int__var_window")
        a_vals = [10, -5, 0, 20]
        a_var = sum((x - 6.25) ** 2 for x in a_vals) / len(a_vals)
        assert result_col[0] == pytest.approx(a_var, rel=1e-6)
        assert result_col[1] == pytest.approx(a_var, rel=1e-6)

    def test_std_pop_window_region(self) -> None:
        """Explicit population standard deviation (ddof=0), identical to std."""
        self._skip_if_unsupported("std_pop")
        fs = make_feature_set("value_int__std_pop_window", ["region"])
        result = calculate_with(self.implementation_class(), self.test_data, fs)

        result_col = self.extract_column(result, "value_int__std_pop_window")
        a_vals = [10, -5, 0, 20]
        a_std = (sum((x - 6.25) ** 2 for x in a_vals) / len(a_vals)) ** 0.5
        assert result_col[0] == pytest.approx(a_std, rel=1e-6)

    def test_std_samp_window_region(self) -> None:
        """Sample standard deviation (ddof=1)."""
        self._skip_if_unsupported("std_samp")
        fs = make_feature_set("value_int__std_samp_window", ["region"])
        result = calculate_with(self.implementation_class(), self.test_data, fs)

        result_col = self.extract_column(result, "value_int__std_samp_window")
        a_vals = [10, -5, 0, 20]
        a_std = (sum((x - 6.25) ** 2 for x in a_vals) / (len(a_vals) - 1)) ** 0.5
        assert result_col[0] == pytest.approx(a_std, rel=1e-6)

    def test_var_pop_window_region(self) -> None:
        """Explicit population variance (ddof=0), identical to var."""
        self._skip_if_unsupported("var_pop")
        fs = make_feature_set("value_int__var_pop_window", ["region"])
        result = calculate_with(self.implementation_class(), self.test_data, fs)

        result_col = self.extract_column(result, "value_int__var_pop_window")
        a_vals = [10, -5, 0, 20]
        a_var = sum((x - 6.25) ** 2 for x in a_vals) / len(a_vals)
        assert result_col[0] == pytest.approx(a_var, rel=1e-6)

    def test_var_samp_window_region(self) -> None:
        """Sample variance (ddof=1)."""
        self._skip_if_unsupported("var_samp")
        fs = make_feature_set("value_int__var_samp_window", ["region"])
        result = calculate_with(self.implementation_class(), self.test_data, fs)

        result_col = self.extract_column(result, "value_int__var_samp_window")
        a_vals = [10, -5, 0, 20]
        a_var = sum((x - 6.25) ** 2 for x in a_vals) / (len(a_vals) - 1)
        assert result_col[0] == pytest.approx(a_var, rel=1e-6)

    def test_median_window_region(self) -> None:
        """Median of value_int partitioned by region."""
        self._skip_if_unsupported("median")
        fs = make_feature_set("value_int__median_window", ["region"])
        result = calculate_with(self.implementation_class(), self.test_data, fs)

        result_col = self.extract_column(result, "value_int__median_window")
        # Group A sorted: [-5, 0, 10, 20] -> median = 5.0
        assert result_col[0] == pytest.approx(5.0, rel=1e-6)
        # Group B sorted (non-null): [30, 50, 60] -> median = 50
        assert result_col[4] == pytest.approx(50.0, rel=1e-6)
        # Group C sorted: [15, 15, 40] -> median = 15
        assert result_col[8] == pytest.approx(15.0, rel=1e-6)
        # None group: [-10] -> median = -10
        assert result_col[11] == pytest.approx(-10.0, rel=1e-6)

    # -- Advanced aggregation tests (skipped if unsupported) -----------------

    def test_mode_window_region(self) -> None:
        """Mode of value_int partitioned by region.

        reference: [10,10,10,10, 50,50,50,50, 15,15,15, -10].
        On ties (all-unique groups A, B), the reference picks the first-encountered value.
        """
        self._skip_if_unsupported("mode")
        fs = make_feature_set("value_int__mode_window", ["region"])
        result = calculate_with(self.implementation_class(), self.test_data, fs)

        result_col = self.extract_column(result, "value_int__mode_window")
        assert result_col == [10, 10, 10, 10, 50, 50, 50, 50, 15, 15, 15, -10]

    def test_nunique_window_region(self) -> None:
        """Count of unique non-null value_int values partitioned by region.

        reference: nulls are excluded from the distinct count.
        Group B has {None, 50, 30, 60}: 3 distinct non-null values.
        """
        self._skip_if_unsupported("nunique")
        fs = make_feature_set("value_int__nunique_window", ["region"])
        result = calculate_with(self.implementation_class(), self.test_data, fs)

        result_col = self.extract_column(result, "value_int__nunique_window")
        assert result_col[0] == 4  # Group A: {10, -5, 0, 20} (no nulls)
        assert result_col[4] == 3  # Group B: 3 non-null unique values (null skipped)
        assert result_col[8] == 2  # Group C: {15, 40} (no nulls in non-null values)
        assert result_col[11] == 1  # None group: {-10}

    def test_first_window_region(self) -> None:
        """First non-null value_int per region, ordered by value_int ascending.

        Group A: sorted non-null = [-5, 0, 10, 20] -> first=-5
        Group B: sorted non-null = [30, 50, 60] -> first=30
        Group C: sorted non-null = [15, 15, 40] -> first=15
        None:    sorted non-null = [-10] -> first=-10
        """
        self._skip_if_unsupported("first")
        fs = make_feature_set("value_int__first_window", ["region"], order_by="value_int")
        result = calculate_with(self.implementation_class(), self.test_data, fs)

        result_col = self.extract_column(result, "value_int__first_window")
        assert result_col == EXPECTED_FIRST_BY_REGION

    def test_last_window_region(self) -> None:
        """Last non-null value_int per region, ordered by value_int ascending.

        Group A: sorted non-null = [-5, 0, 10, 20] -> last=20
        Group B: sorted non-null = [30, 50, 60] -> last=60
        Group C: sorted non-null = [15, 15, 40] -> last=40
        None:    sorted non-null = [-10] -> last=-10
        """
        self._skip_if_unsupported("last")
        fs = make_feature_set("value_int__last_window", ["region"], order_by="value_int")
        result = calculate_with(self.implementation_class(), self.test_data, fs)

        result_col = self.extract_column(result, "value_int__last_window")
        assert result_col == EXPECTED_LAST_BY_REGION

    # -- Tied order values ---------------------------------------------------

    @pytest.mark.parametrize(
        "g,t,v,op,expected",
        [
            pytest.param(*TIE_SMALL, "first", [3.0] * 3, id="small-first"),
            pytest.param(*TIE_SMALL, "last", [2.0] * 3, id="small-last"),
            pytest.param(*TIE_LONG, "first", [0.0] * 25, id="long-first"),
            pytest.param(*TIE_LONG, "last", [24.0] * 25, id="long-last"),
        ],
    )
    def test_tied_order_matches_reference(
        self, g: list[str], t: list[int], v: list[float], op: str, expected: list[float]
    ) -> None:
        """Tied order values keep input order for first and last."""
        self._skip_if_unsupported(op)
        table = TypedTestData({"g": (DataType.STRING, g), "t": (DataType.INT64, t), "v": (DataType.DOUBLE, v)})
        data = self.create_test_data(table)
        fs = make_feature_set(f"v__{op}_window", ["g"], "t")
        result = calculate_with(self.implementation_class(), data, fs)

        result_col = self.extract_column(result, f"v__{op}_window")
        assert result_col == expected
        ref = self.reference_calculate(arrow_table_of(table), fs)
        assert result_col == ref.column(f"v__{op}_window").to_pylist()

    # -- Null edge case tests ------------------------------------------------

    @pytest.mark.parametrize(
        ("agg_type", "needs_skip", "order_by"),
        [
            # NullPolicy.SKIP: PyArrow/Polars/DuckDB/SQLite return null for the sum of an
            # all-null group. Pandas returns 0 (groupby.transform("sum") treats all-null as 0).
            pytest.param("sum", False, None, id="sum"),
            pytest.param("std", True, None, id="std"),
            pytest.param("var", True, None, id="var"),
            # first/last need an order_by; score (the all-null column) is used as its own key.
            pytest.param("first", True, "score", id="first"),
            pytest.param("last", True, "score", id="last"),
        ],
    )
    def test_all_null_column(self, agg_type: str, needs_skip: bool, order_by: str | None) -> None:
        """score is all-null. Every aggregate listed here should produce None for every row.

        nunique is the exception and produces 0; see test_all_null_column_nunique.
        """
        if needs_skip:
            self._skip_if_unsupported(agg_type)
        feature_name = f"score__{agg_type}_window"
        fs = make_feature_set(feature_name, ["region"], order_by=order_by)
        result = calculate_with(self.implementation_class(), self.test_data, fs)

        result_col = self.extract_column(result, feature_name)
        assert all(v is None for v in result_col)

    def test_all_null_column_nunique(self) -> None:
        """score is all-null. Nunique per group should be 0 (no distinct non-null values).

        reference: count_distinct excludes nulls, returning 0.
        """
        self._skip_if_unsupported("nunique")
        fs = make_feature_set("score__nunique_window", ["region"])
        result = calculate_with(self.implementation_class(), self.test_data, fs)

        result_col = self.extract_column(result, "score__nunique_window")
        assert all(v == 0 for v in result_col)

    # -- Multi-key partition tests -------------------------------------------

    def test_multi_key_partition_sum(self) -> None:
        """Sum of value_int partitioned by [region, category]."""
        fs = make_feature_set("value_int__sum_window", ["region", "category"])
        result = calculate_with(self.implementation_class(), self.test_data, fs)

        result_col = self.extract_column(result, "value_int__sum_window")
        assert result_col[0] == 10  # A/X: [10, 0]
        assert result_col[2] == 10
        assert result_col[1] == 15  # A/Y: [-5, 20]
        assert result_col[3] == 15
        assert result_col[4] == 60  # B/X: [None, 60]
        assert result_col[7] == 60
        assert result_col[5] == 50  # B/Y: [50]
        assert result_col[6] == 30  # B/None: [30]

    def test_multi_key_partition_count(self) -> None:
        """Count of non-null value_int partitioned by [region, category]."""
        fs = make_feature_set("value_int__count_window", ["region", "category"])
        result = calculate_with(self.implementation_class(), self.test_data, fs)

        result_col = self.extract_column(result, "value_int__count_window")
        assert result_col[0] == 2  # A/X: 2 non-null
        assert result_col[2] == 2
        assert result_col[1] == 2  # A/Y: 2 non-null
        assert result_col[3] == 2
        assert result_col[4] == 1  # B/X: 1 non-null (row 4 is null)
        assert result_col[7] == 1

    def test_multiple_null_order_by_first(self) -> None:
        """Two or more null order_by values must not crash when using first aggregation."""
        self._skip_if_unsupported("first")
        table = TypedTestData(
            {
                "region": (DataType.STRING, ["A", "A", "A", "A"]),
                "ts": (DataType.INT64, [None, 1, None, 2]),
                "value": (DataType.INT64, [100, 10, 200, 20]),
            }
        )
        data = self.create_test_data(table)
        fs = make_feature_set("value__first_window", ["region"], order_by="ts")
        result = calculate_with(self.implementation_class(), data, fs)

        result_col = self.extract_column(result, "value__first_window")

        # first with order_by sorts by ts: [1->10, 2->20, None->100, None->200]
        # first non-null = 10, broadcast to all rows
        assert result_col == [10, 10, 10, 10]

    def test_multiple_null_order_by_last(self) -> None:
        """Two or more null order_by values must not crash when using last aggregation."""
        self._skip_if_unsupported("last")
        table = TypedTestData(
            {
                "region": (DataType.STRING, ["A", "A", "A", "A"]),
                "ts": (DataType.INT64, [None, 1, None, 2]),
                "value": (DataType.INT64, [100, 10, 200, 20]),
            }
        )
        data = self.create_test_data(table)
        fs = make_feature_set("value__last_window", ["region"], order_by="ts")
        result = calculate_with(self.implementation_class(), data, fs)

        result_col = self.extract_column(result, "value__last_window")

        # last with order_by sorts by ts: [1->10, 2->20, None->100, None->200]
        # last non-null = 200, broadcast to all rows
        assert result_col == [200, 200, 200, 200]

    def test_signed_zero_partition_keys(self) -> None:
        """Partition keys 0.0 and -0.0: the reference and most backends merge them into one group."""
        table = TypedTestData({"k": (DataType.DOUBLE, [0.0, -0.0, -0.0]), "v": (DataType.INT64, [1, 2, 3])})
        feature_name = "v__count_window"
        fs = make_feature_set(feature_name, ["k"])

        result = calculate_with(self.implementation_class(), self.create_test_data(table), fs)
        expected = [3, 3, 3] if self.merges_signed_zero_keys() else [1, 2, 2]
        assert self.extract_column(result, feature_name) == expected

    def test_signed_zero_nunique_values(self) -> None:
        """nunique over 0.0 and -0.0 values: the reference and merging backends count 1, PyArrow counts 2."""
        self._skip_if_unsupported("nunique")
        table = TypedTestData({"k": (DataType.STRING, ["a", "a", "a"]), "v": (DataType.DOUBLE, [0.0, -0.0, -0.0])})
        feature_name = "v__nunique_window"
        fs = make_feature_set(feature_name, ["k"])

        result = calculate_with(self.implementation_class(), self.create_test_data(table), fs)
        expected = [1, 1, 1] if self.merges_signed_zero_keys() else [2, 2, 2]
        assert self.extract_column(result, feature_name) == expected

    def test_nan_orders_before_none(self) -> None:
        """The reference puts NaN before None in order_by: last on [None, NaN, 1.0], first on [None, NaN]."""
        nan = float("nan")
        cases = [
            ("last", [None, nan, 1.0], [10, 20, 30], [10, 10, 10], [20, 20, 20]),
            ("first", [None, nan], [10, 20], [20, 20], [10, 10]),
        ]
        for agg, order, values, reference, tied in cases:
            if agg not in self.supported_agg_types():
                continue
            table = TypedTestData(
                {
                    "g": (DataType.STRING, ["a"] * len(order)),
                    "o": (DataType.DOUBLE, order),
                    "v": (DataType.INT64, values),
                }
            )
            feature_name = f"v__{agg}_window"
            fs = make_feature_set(feature_name, ["g"], order_by="o")

            self._assert_nan_case(table, fs, feature_name, reference, tied)

    def test_first_keeps_leading_nan(self) -> None:
        """The reference `first` keeps a leading NaN; a backend declaring `first` NaN-divergent skips it."""
        if "first" not in self.supported_agg_types():
            return
        nan = float("nan")
        table = TypedTestData(
            {"g": (DataType.STRING, ["a", "a"]), "o": (DataType.DOUBLE, [1.0, 2.0]), "v": (DataType.DOUBLE, [nan, 1.0])}
        )
        feature_name = "v__first_window"
        fs = make_feature_set(feature_name, ["g"], order_by="o")

        result = calculate_with(self.implementation_class(), self.create_test_data(table), fs)
        expected = [1.0, 1.0] if "first" in self.nan_divergent_agg_types() else [nan, nan]
        assert self.extract_column(result, feature_name) == pytest.approx(expected, nan_ok=True)

    def test_multi_key_float_avg(self) -> None:
        """Avg of value_float partitioned by [region, category]."""
        fs = make_feature_set("value_float__avg_window", ["region", "category"])
        result = calculate_with(self.implementation_class(), self.test_data, fs)

        result_col = self.extract_column(result, "value_float__avg_window")
        # A/X: [1.5, None] -> avg = 1.5
        assert result_col[0] == pytest.approx(1.5, rel=1e-6)
        assert result_col[2] == pytest.approx(1.5, rel=1e-6)
        # A/Y: [2.5, 0.0] -> avg = 1.25
        assert result_col[1] == pytest.approx(1.25, rel=1e-6)
        assert result_col[3] == pytest.approx(1.25, rel=1e-6)

    @pytest.mark.parametrize(
        ("agg_type", "a_x_expected", "a_y_expected", "c_y_expected"),
        [
            pytest.param("median", 5.0, 7.5, 27.5, id="median"),
            # std and var are the population forms (ddof=0)
            pytest.param("std", 5.0, 12.5, 12.5, id="std"),
            pytest.param("var", 25.0, 156.25, 156.25, id="var"),
        ],
    )
    def test_multi_key_partition_stats(
        self, agg_type: str, a_x_expected: float, a_y_expected: float, c_y_expected: float
    ) -> None:
        self._skip_if_unsupported(agg_type)
        feature_name = f"value_int__{agg_type}_window"
        fs = make_feature_set(feature_name, ["region", "category"])
        result = calculate_with(self.implementation_class(), self.test_data, fs)

        result_col = self.extract_column(result, feature_name)
        # Only groups with >= 2 non-null values are checked.
        # (A,X) rows 0,2: values [10, 0]
        assert result_col[0] == pytest.approx(a_x_expected, rel=1e-6)
        assert result_col[2] == pytest.approx(a_x_expected, rel=1e-6)
        # (A,Y) rows 1,3: values [-5, 20]
        assert result_col[1] == pytest.approx(a_y_expected, rel=1e-6)
        assert result_col[3] == pytest.approx(a_y_expected, rel=1e-6)
        # (C,Y) rows 8,10: values [15, 40]
        assert result_col[8] == pytest.approx(c_y_expected, rel=1e-6)
        assert result_col[10] == pytest.approx(c_y_expected, rel=1e-6)

    def test_multi_key_partition_nunique(self) -> None:
        """Nunique of value_int partitioned by [region, category]."""
        self._skip_if_unsupported("nunique")
        fs = make_feature_set("value_int__nunique_window", ["region", "category"])
        result = calculate_with(self.implementation_class(), self.test_data, fs)

        result_col = self.extract_column(result, "value_int__nunique_window")
        assert result_col[0] == 2  # (A,X): {10, 0}
        assert result_col[2] == 2
        assert result_col[1] == 2  # (A,Y): {-5, 20}
        assert result_col[3] == 2
        assert result_col[4] == 1  # (B,X): {60} (null excluded)
        assert result_col[7] == 1
        assert result_col[8] == 2  # (C,Y): {15, 40}
        assert result_col[10] == 2

    def test_multi_key_partition_mode(self) -> None:
        """Mode of value_int partitioned by [region, category].

        reference: [10,-5,10,-5, 60,50,30,60, 15,15,15, -10].
        On ties, the reference picks the first-encountered value.
        """
        self._skip_if_unsupported("mode")
        fs = make_feature_set("value_int__mode_window", ["region", "category"])
        result = calculate_with(self.implementation_class(), self.test_data, fs)

        result_col = self.extract_column(result, "value_int__mode_window")
        assert result_col == [10, -5, 10, -5, 60, 50, 30, 60, 15, 15, 15, -10]

    def test_multi_key_partition_first(self) -> None:
        """First non-null value_int per [region, category], ordered by value_int."""
        self._skip_if_unsupported("first")
        fs = make_feature_set("value_int__first_window", ["region", "category"], order_by="value_int")
        result = calculate_with(self.implementation_class(), self.test_data, fs)

        result_col = self.extract_column(result, "value_int__first_window")
        # (A,X) rows 0,2: sorted [0, 10] -> first = 0
        assert result_col[0] == 0
        assert result_col[2] == 0
        # (A,Y) rows 1,3: sorted [-5, 20] -> first = -5
        assert result_col[1] == -5
        assert result_col[3] == -5
        # (B,X) rows 4,7: sorted [60] (null excluded) -> first = 60
        assert result_col[7] == 60
        # (C,Y) rows 8,10: sorted [15, 40] -> first = 15
        assert result_col[8] == 15
        assert result_col[10] == 15

    def test_multi_key_partition_last(self) -> None:
        """Last non-null value_int per [region, category], ordered by value_int."""
        self._skip_if_unsupported("last")
        fs = make_feature_set("value_int__last_window", ["region", "category"], order_by="value_int")
        result = calculate_with(self.implementation_class(), self.test_data, fs)

        result_col = self.extract_column(result, "value_int__last_window")
        # (A,X) rows 0,2: sorted [0, 10] -> last = 10
        assert result_col[0] == 10
        assert result_col[2] == 10
        # (A,Y) rows 1,3: sorted [-5, 20] -> last = 20
        assert result_col[1] == 20
        assert result_col[3] == 20
        # (B,X) rows 4,7: sorted [60] -> last = 60
        assert result_col[7] == 60
        # (C,Y) rows 8,10: sorted [15, 40] -> last = 40
        assert result_col[8] == 40
        assert result_col[10] == 40

    # -- Mask tests ------------------------------------------------------------

    def test_mask_sum_window_equal(self) -> None:
        """Sum of value_int where category='X', partitioned by region."""
        fs = make_feature_set("value_int__sum_window", ["region"], mask=("category", "equal", "X"))
        result = calculate_with(self.implementation_class(), self.test_data, fs)

        assert isinstance(result, self.get_expected_type())
        assert self.get_row_count(result) == 12

        result_col = self.extract_column(result, "value_int__sum_window")
        assert result_col == [10, 10, 10, 10, 60, 60, 60, 60, 15, 15, 15, -10]

    def test_mask_avg_window_equal(self) -> None:
        """Avg of value_int where category='X', partitioned by region."""
        fs = make_feature_set("value_int__avg_window", ["region"], mask=("category", "equal", "X"))
        result = calculate_with(self.implementation_class(), self.test_data, fs)

        assert self.get_row_count(result) == 12
        result_col = self.extract_column(result, "value_int__avg_window")
        assert result_col == pytest.approx(
            [5.0, 5.0, 5.0, 5.0, 60.0, 60.0, 60.0, 60.0, 15.0, 15.0, 15.0, -10.0], rel=1e-3
        )

    def test_mask_count_window_equal(self) -> None:
        """Count of non-null value_int where category='X', partitioned by region."""
        fs = make_feature_set("value_int__count_window", ["region"], mask=("category", "equal", "X"))
        result = calculate_with(self.implementation_class(), self.test_data, fs)

        assert self.get_row_count(result) == 12
        result_col = self.extract_column(result, "value_int__count_window")
        assert result_col == [2, 2, 2, 2, 1, 1, 1, 1, 1, 1, 1, 1]

    def test_mask_min_window_equal(self) -> None:
        """Min of value_int where category='X', partitioned by region."""
        fs = make_feature_set("value_int__min_window", ["region"], mask=("category", "equal", "X"))
        result = calculate_with(self.implementation_class(), self.test_data, fs)

        assert self.get_row_count(result) == 12
        result_col = self.extract_column(result, "value_int__min_window")
        assert result_col == [0, 0, 0, 0, 60, 60, 60, 60, 15, 15, 15, -10]

    def test_mask_max_window_equal(self) -> None:
        """Max of value_int where category='X', partitioned by region."""
        fs = make_feature_set("value_int__max_window", ["region"], mask=("category", "equal", "X"))
        result = calculate_with(self.implementation_class(), self.test_data, fs)

        assert self.get_row_count(result) == 12
        result_col = self.extract_column(result, "value_int__max_window")
        assert result_col == [10, 10, 10, 10, 60, 60, 60, 60, 15, 15, 15, -10]

    def test_mask_multiple_conditions(self) -> None:
        """Sum with AND-combined mask: category='X' AND value_int >= 10."""
        fs = make_feature_set(
            "value_int__sum_window",
            ["region"],
            mask=[("category", "equal", "X"), ("value_int", "greater_equal", 10)],
        )
        result = calculate_with(self.implementation_class(), self.test_data, fs)

        assert self.get_row_count(result) == 12
        result_col = self.extract_column(result, "value_int__sum_window")
        # Region A: only row 0 (val=10, cat=X, >=10) -> 10
        # Region B: only row 7 (val=60, cat=X, >=10) -> 60
        # Region C: only row 9 (val=15, cat=X, >=10) -> 15
        # None: row 11 (val=-10, cat=X, <10) -> None (all masked out)
        assert result_col == [10, 10, 10, 10, 60, 60, 60, 60, 15, 15, 15, None]

    def test_mask_no_mask_unchanged(self) -> None:
        """Without mask, results match the standard unmasked test."""
        fs = make_feature_set("value_int__sum_window", ["region"])
        result = calculate_with(self.implementation_class(), self.test_data, fs)

        result_col = self.extract_column(result, "value_int__sum_window")
        assert result_col == [25, 25, 25, 25, 140, 140, 140, 140, 70, 70, 70, -10]

    def test_mask_first_window_equal(self) -> None:
        """First of value_int where category='X', ordered by timestamp, partitioned by region."""
        self._skip_if_unsupported("first")
        fs = make_feature_set(
            "value_int__first_window", ["region"], order_by="timestamp", mask=("category", "equal", "X")
        )
        result = calculate_with(self.implementation_class(), self.test_data, fs)
        assert self.get_row_count(result) == 12
        result_col = self.extract_column(result, "value_int__first_window")
        assert result_col == [10, 10, 10, 10, 60, 60, 60, 60, 15, 15, 15, -10]

    def test_mask_last_window_equal(self) -> None:
        """Last of value_int where category='X', ordered by timestamp, partitioned by region."""
        self._skip_if_unsupported("last")
        fs = make_feature_set(
            "value_int__last_window", ["region"], order_by="timestamp", mask=("category", "equal", "X")
        )
        result = calculate_with(self.implementation_class(), self.test_data, fs)
        assert self.get_row_count(result) == 12
        result_col = self.extract_column(result, "value_int__last_window")
        assert result_col == [0, 0, 0, 0, 60, 60, 60, 60, 15, 15, 15, -10]

    def test_mask_nunique_window_equal(self) -> None:
        """Nunique of value_int where category='X', partitioned by region."""
        self._skip_if_unsupported("nunique")
        fs = make_feature_set("value_int__nunique_window", ["region"], mask=("category", "equal", "X"))
        result = calculate_with(self.implementation_class(), self.test_data, fs)
        assert self.get_row_count(result) == 12
        result_col = self.extract_column(result, "value_int__nunique_window")
        assert result_col == [2, 2, 2, 2, 1, 1, 1, 1, 1, 1, 1, 1]

    def test_mask_fully_masked_window(self) -> None:
        """All rows masked out (category='Z') should produce None for every row."""
        fs = make_feature_set("value_int__sum_window", ["region"], mask=("category", "equal", "Z"))
        result = calculate_with(self.implementation_class(), self.test_data, fs)
        assert self.get_row_count(result) == 12
        result_col = self.extract_column(result, "value_int__sum_window")
        assert all(v is None for v in result_col)

    def test_mask_mode_window_equal(self) -> None:
        """Mode of value_int where category='X', partitioned by region (row-preserving)."""
        self._skip_if_unsupported("mode")
        fs = make_feature_set("value_int__mode_window", ["region"], mask=("category", "equal", "X"))
        result = calculate_with(self.implementation_class(), self.test_data, fs)
        assert self.get_row_count(result) == 12
        result_col = self.extract_column(result, "value_int__mode_window")
        assert result_col == [10, 10, 10, 10, 60, 60, 60, 60, 15, 15, 15, -10]

    @pytest.mark.parametrize(
        ("agg_type", "partition_by", "order_by", "expected"),
        [
            # Groups come from unmasked value_int; only rows passing the mask count.
            pytest.param(
                "count", ["value_int"], None, [1, 0, 1, 0, 0, 0, 0, 1, 1, 1, 0, 1], id="count_partition_by_source"
            ),
            pytest.param(
                "sum",
                ["value_int"],
                None,
                [10, None, 0, None, None, None, None, 60, 15, 15, None, -10],
                id="sum_partition_by_source",
            ),
            # Order from unmasked value_int; first/last skip masked-out rows.
            pytest.param(
                "first",
                ["region"],
                "value_int",
                [0, 0, 0, 0, 60, 60, 60, 60, 15, 15, 15, -10],
                id="first_order_by_source",
            ),
            pytest.param(
                "last",
                ["region"],
                "value_int",
                [10, 10, 10, 10, 60, 60, 60, 60, 15, 15, 15, -10],
                id="last_order_by_source",
            ),
        ],
    )
    def test_mask_source_column_as_key_uses_unmasked_values(
        self, agg_type: str, partition_by: list[str], order_by: str | None, expected: list[Any]
    ) -> None:
        """A masked source that is also a partition or order key keys on its unmasked values."""
        self._skip_if_unsupported(agg_type)
        feature_name = f"value_int__{agg_type}_window"
        fs = make_feature_set(feature_name, partition_by, order_by, mask=("category", "equal", "X"))
        result = calculate_with(self.implementation_class(), self.test_data, fs)
        assert self.get_row_count(result) == 12
        assert self.extract_column(result, feature_name) == expected

    # -- Option-based config tests -------------------------------------------

    def test_option_based_sum_window(self) -> None:
        """Option-based configuration (not string pattern) produces the same result."""
        from mloda.provider import FeatureSet
        from mloda.user import Feature

        feature = Feature(
            "my_window_sum",
            options=Options(
                context={
                    "window_aggregation_type": "sum",
                    "in_features": "value_int",
                    "partition_by": ["region"],
                }
            ),
        )
        fs = FeatureSet()
        fs.add(feature)
        result = calculate_with(self.implementation_class(), self.test_data, fs)

        result_col = self.extract_column(result, "my_window_sum")
        assert result_col == EXPECTED_SUM_BY_REGION

    def test_unsupported_aggregation_type_raises(self) -> None:
        """Computing an unknown aggregation type should raise."""
        from mloda.provider import FeatureSet
        from mloda.user import Feature

        feature = Feature(
            "value_int__evil_type_window",
            options=Options(
                context={
                    "partition_by": ["region"],
                }
            ),
        )
        fs = FeatureSet()
        fs.add(feature)
        with pytest.raises((ValueError, KeyError)):
            calculate_with(self.implementation_class(), self.test_data, fs)

    # -- Matching tests -------------------------------------------------------

    def test_match_rejects_empty_partition_by(self) -> None:
        """Empty partition_by must be rejected at match time, not reach backend-specific compute."""
        options = Options(context={"partition_by": [], "order_by": "value_int"})
        assert not self.feature_group_class().match_feature_group_criteria("value_int__sum_window", options, None)

        valid_options = Options(context={"partition_by": ["region"]})
        assert self.feature_group_class().match_feature_group_criteria("value_int__sum_window", valid_options, None)

    # -- Row-order preservation ------------------------------------------------

    def test_row_order_preserved_first(self) -> None:
        """Original columns must remain in input row order after first.

        PyArrow parity: the ordered SQL window must keep input row order.

        Compares (value_int, category) tuples to detect tied-row swaps
        (rows 8 and 9 both have value_int=15).
        """
        self._skip_if_unsupported("first")
        fs = make_feature_set("value_int__first_window", ["region"], "value_int")
        result = calculate_with(self.implementation_class(), self.test_data, fs)

        input_id = list(
            zip(
                self.extract_column(self.test_data, "value_int"),
                self.extract_column(self.test_data, "category"),
            )
        )
        output_id = list(
            zip(
                self.extract_column(result, "value_int"),
                self.extract_column(result, "category"),
            )
        )
        assert output_id == input_id

    def test_row_order_preserved_sum(self) -> None:
        """Original columns must remain in input row order after sum.

        Compares (value_int, category) tuples to detect tied-row swaps.
        """
        fs = make_feature_set("value_int__sum_window", ["region"])
        result = calculate_with(self.implementation_class(), self.test_data, fs)

        input_id = list(
            zip(
                self.extract_column(self.test_data, "value_int"),
                self.extract_column(self.test_data, "category"),
            )
        )
        output_id = list(
            zip(
                self.extract_column(result, "value_int"),
                self.extract_column(result, "category"),
            )
        )
        assert output_id == input_id
