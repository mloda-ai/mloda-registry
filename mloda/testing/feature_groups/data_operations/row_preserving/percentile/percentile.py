"""Shared test base class and expected values for percentile tests.

Expected values are computed from the canonical 12-row dataset in
DataOperationsTestDataCreator, partitioned by the 'region' column
(A=rows 0-3, B=rows 4-7, C=rows 8-10, None=row 11).

Uses PERCENTILE_CONT with linear interpolation.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import TYPE_CHECKING, Any

import pytest
from mloda.provider import FeatureSet
from mloda.user import DataType, Feature, Options

from mloda.testing.data_creator.base import DataOperationsTestDataCreator
from mloda.testing.feature_groups.data_operations.base import DataOpsTestBase
from mloda.testing.feature_groups.data_operations.helpers import (
    calculate_with,
    is_null,
    make_feature_set,
    typed_data_without,
)
from mloda.testing.feature_groups.data_operations.mixins.input_validation import (
    InputValidationCase,
    InputValidationTestMixin,
)
from mloda.testing.feature_groups.data_operations.mixins.mask import MaskTestMixin
from mloda.testing.feature_groups.data_operations.mixins.nan_policy import NanPolicyTestMixin
from mloda.testing.feature_groups.data_operations.mixins.output_contract import OutputContractTestMixin
from mloda.testing.feature_groups.data_operations.mixins.pinned_rows import PinnedRowTestMixin
from mloda.testing.feature_groups.data_operations.mixins.result_type import ResultTypeTestMixin, name_bound_case_ids
from mloda.testing.feature_groups.data_operations.pinning import PinningTable
from mloda.testing.feature_groups.data_operations.row_preserving.percentile.pinning_rows import PERCENTILE_PINNING
from mloda.testing.typed_data import TypedTestData

if TYPE_CHECKING:
    import pyarrow as pa

# ---------------------------------------------------------------------------
# Expected values (module-level constants)
# ---------------------------------------------------------------------------

# value_int per region (non-null, sorted):
# A (rows 0-3): [-5, 0, 10, 20]
# B (rows 4-7): [30, 50, 60]  (row 4 is null)
# C (rows 8-10): [15, 15, 40]
# None (row 11): [-10]
#
# PERCENTILE_CONT linear interpolation:
#   index = (n-1) * q, then interpolate between surrounding values.

EXPECTED_P50_BY_REGION: list[float] = [5.0, 5.0, 5.0, 5.0, 50.0, 50.0, 50.0, 50.0, 15.0, 15.0, 15.0, -10.0]
EXPECTED_P25_BY_REGION: list[float] = [-1.25, -1.25, -1.25, -1.25, 40.0, 40.0, 40.0, 40.0, 15.0, 15.0, 15.0, -10.0]
EXPECTED_P75_BY_REGION: list[float] = [12.5, 12.5, 12.5, 12.5, 55.0, 55.0, 55.0, 55.0, 27.5, 27.5, 27.5, -10.0]
EXPECTED_P0_BY_REGION: list[float] = [-5.0, -5.0, -5.0, -5.0, 30.0, 30.0, 30.0, 30.0, 15.0, 15.0, 15.0, -10.0]
EXPECTED_P100_BY_REGION: list[float] = [20.0, 20.0, 20.0, 20.0, 60.0, 60.0, 60.0, 60.0, 40.0, 40.0, 40.0, -10.0]

# Multi-key partition [region, category] p50 expected values:
# A/X: rows 0,2 values [10,0] sorted=[0,10] p50=5.0
# A/Y: rows 1,3 values [-5,20] sorted=[-5,20] p50=7.5
# B/X: rows 4,7 values [None,60] sorted=[60] p50=60.0
# B/Y: row 5 values [50] p50=50.0
# B/None: row 6 values [30] p50=30.0
# C/Y: rows 8,10 values [15,40] sorted=[15,40] p50=27.5
# C/X: row 9 values [15] p50=15.0
# None/X: row 11 values [-10] p50=-10.0

# NaN policy (docs/guides/data-operation-patterns/03-reference-implementation.md), evaluated
# on DataOpsTestBase.nan_policy_table() (grp/ts/val), broadcast per grp. p50 == median.
NAN_POLICY_P50: list[float] = [1.5, 1.5, 1.5, 2.0, 2.0, 2.0, 2.0]


# ---------------------------------------------------------------------------
# Reusable test base class
# ---------------------------------------------------------------------------


class PercentileTestBase(
    PinnedRowTestMixin,
    InputValidationTestMixin,
    OutputContractTestMixin,
    NanPolicyTestMixin,
    MaskTestMixin,
    ResultTypeTestMixin,
    DataOpsTestBase,
):
    """Abstract base class for percentile framework tests."""

    @classmethod
    def pinning_table(cls) -> PinningTable:
        return PERCENTILE_PINNING

    @classmethod
    def pinned_divergences(cls) -> Mapping[str, Mapping[str, list[Any]]]:
        if not cls.framework_nan_is_null():
            return {}
        # The framework holds NaN as null: NaN and None partition keys merge, sharing one median.
        return cls.served_pins({"16-partition_keys-v__p50_percentile": {"v__p50_percentile": [6.5, 6.5, 6.5, 6.5]}})

    # -- OutputContractTestMixin configuration ----------------------------------

    def output_contract_feature_set(self) -> FeatureSet:
        return make_feature_set("value_int__p50_percentile", ["region"])

    # -- ResultTypeTestMixin configuration --------------------------------------

    @classmethod
    def result_type_twin_free_ids(cls) -> frozenset[str]:
        """Name-bound cases: the feature name fixes the op, so there is no second option set."""
        return name_bound_case_ids(cls.result_type_cases())

    @classmethod
    def result_type_cases(cls) -> dict[str, FeatureSet]:
        return {
            "p50": make_feature_set("value_int__p50_percentile", ["region"]),
            "options": make_feature_set("quantile", ["region"], percentile=0.5, in_features="value_int"),
        }

    @classmethod
    def result_type_twin_options(cls) -> dict[str, Options]:
        """The options case reruns under a second percentile."""
        return {"options": Options(context={"percentile": 0.9})}

    # -- InputValidationTestMixin configuration ---------------------------------

    @classmethod
    def input_validation_cases(cls) -> dict[str, Any]:
        return {
            "multi_column_in_features": InputValidationCase(
                "bad_multi",
                {"percentile": 0.5, "in_features": ["value_int", "value_float"], "partition_by": ["region"]},
                "at most 1",
            ),
            "missing_source_column": InputValidationCase(
                "value_int__p50_percentile",
                {"partition_by": ["region"]},
                "Source column 'value_int' is not present",
                data=typed_data_without(DataOperationsTestDataCreator.typed_data(), "value_int"),
            ),
            "empty_partition_by": InputValidationCase(
                "my_result",
                {"percentile": 0.5, "in_features": "value_int", "partition_by": []},
                "non-empty partition_by",
            ),
            "missing_partition_by_column": InputValidationCase(
                "value_int__p50_percentile",
                {"partition_by": ["no_such_col"]},
                "partition_by 'no_such_col' is not present",
            ),
            # percentile has no order column.
            "missing_order_by_column": None,
        }

    # -- MaskTestMixin configuration -------------------------------------------

    @classmethod
    def mask_feature_name(cls) -> str:
        return "value_int__p50_percentile"

    @classmethod
    def mask_companion_feature_name(cls) -> str | None:
        return "value_int__p75_percentile"

    @classmethod
    def mask_partition_by(cls) -> list[str] | None:
        return ["region"]

    @classmethod
    def mask_use_approx(cls) -> bool:
        return True

    @classmethod
    def mask_equal_expected(cls) -> list[Any]:
        # category='X': A=[10,0] p50=5.0, B=[60] p50=60.0, C=[15] p50=15.0, None=[-10] p50=-10.0
        return [5.0, 5.0, 5.0, 5.0, 60.0, 60.0, 60.0, 60.0, 15.0, 15.0, 15.0, -10.0]

    @classmethod
    def mask_multiple_conditions_expected(cls) -> list[Any]:
        # category='X' AND value_int>=10: A=[10] p50=10, B=[60] p50=60, C=[15] p50=15, None=[] p50=None
        return [10.0, 10.0, 10.0, 10.0, 60.0, 60.0, 60.0, 60.0, 15.0, 15.0, 15.0, None]

    @classmethod
    def mask_is_in_expected(cls) -> list[Any]:
        # region is_in ['A','C']: A=all match, B=none match, C=all match, None=no match
        # A: [-5,0,10,20] p50=5.0, B: None, C: [15,15,40] p50=15.0, None: None
        return [5.0, 5.0, 5.0, 5.0, None, None, None, None, 15.0, 15.0, 15.0, None]

    @classmethod
    def mask_greater_than_expected(cls) -> list[Any]:
        # value_int > 10: A=[20] p50=20.0, B=[50,30,60] sorted=[30,50,60] p50=50.0,
        # C=[15,15,40] p50=15.0, None=[] p50=None
        return [20.0, 20.0, 20.0, 20.0, 50.0, 50.0, 50.0, 50.0, 15.0, 15.0, 15.0, None]

    @classmethod
    def mask_no_mask_expected(cls) -> list[Any]:
        return list(EXPECTED_P50_BY_REGION)

    # -- NanPolicyTestMixin configuration ---------------------------------------

    @classmethod
    def nan_policy_cases(cls) -> dict[str, Any]:
        return {"p50": NAN_POLICY_P50}

    @classmethod
    def nan_policy_feature_name(cls, case: str) -> str:
        return f"val__{case}_percentile"

    def nan_policy_skip_if_unsupported(self, case: str, agg_type: str, feature_name: str) -> None:
        """p50/median has no unsupported case; percentile skips nothing."""

    @classmethod
    def reference_calculate(cls, table: pa.Table, features: Any) -> Any:
        """Run the PyArrow-backed reference function on the canonical table."""
        from mloda.testing.feature_groups.data_operations.row_preserving.percentile.reference import (
            reference_percentile,
        )

        return reference_percentile(cls.feature_group_class(), table, features)

    # -- Concrete test methods (inherited for free) --------------------------

    def test_p50_percentile_region(self) -> None:
        """P50 of value_int partitioned by region, broadcast back to every row."""
        fs = make_feature_set("value_int__p50_percentile", ["region"])
        result = calculate_with(self.implementation_class(), self.test_data, fs)

        assert isinstance(result, self.get_expected_type())
        assert self.get_row_count(result) == 12

        result_col = self.extract_column(result, "value_int__p50_percentile")
        assert result_col == pytest.approx(EXPECTED_P50_BY_REGION, rel=1e-6)

    def test_p25_percentile_region(self) -> None:
        """P25 of value_int partitioned by region."""
        fs = make_feature_set("value_int__p25_percentile", ["region"])
        result = calculate_with(self.implementation_class(), self.test_data, fs)

        result_col = self.extract_column(result, "value_int__p25_percentile")
        assert result_col == pytest.approx(EXPECTED_P25_BY_REGION, rel=1e-6)

    def test_p75_percentile_region(self) -> None:
        """P75 of value_int partitioned by region."""
        fs = make_feature_set("value_int__p75_percentile", ["region"])
        result = calculate_with(self.implementation_class(), self.test_data, fs)

        result_col = self.extract_column(result, "value_int__p75_percentile")
        assert result_col == pytest.approx(EXPECTED_P75_BY_REGION, rel=1e-6)

    def test_p0_percentile_region(self) -> None:
        """P0 equals the minimum of value_int per region."""
        fs = make_feature_set("value_int__p0_percentile", ["region"])
        result = calculate_with(self.implementation_class(), self.test_data, fs)

        result_col = self.extract_column(result, "value_int__p0_percentile")
        assert result_col == pytest.approx(EXPECTED_P0_BY_REGION, rel=1e-6)

    def test_p100_percentile_region(self) -> None:
        """P100 equals the maximum of value_int per region."""
        fs = make_feature_set("value_int__p100_percentile", ["region"])
        result = calculate_with(self.implementation_class(), self.test_data, fs)

        result_col = self.extract_column(result, "value_int__p100_percentile")
        assert result_col == pytest.approx(EXPECTED_P100_BY_REGION, rel=1e-6)

    def test_null_policy_skip_p50_with_null_values(self) -> None:
        """NullPolicy.SKIP: Group B has a null value_int at row 4. P50 should skip it."""
        fs = make_feature_set("value_int__p50_percentile", ["region"])
        result = calculate_with(self.implementation_class(), self.test_data, fs)

        result_col = self.extract_column(result, "value_int__p50_percentile")
        assert result_col[4] == pytest.approx(50.0, rel=1e-6)
        assert result_col[5] == pytest.approx(50.0, rel=1e-6)
        assert result_col[6] == pytest.approx(50.0, rel=1e-6)
        assert result_col[7] == pytest.approx(50.0, rel=1e-6)

    def test_null_policy_null_is_group(self) -> None:
        """NullPolicy.NULL_IS_GROUP: Row 11 has region=None. It should form its own group."""
        fs = make_feature_set("value_int__p50_percentile", ["region"])
        result = calculate_with(self.implementation_class(), self.test_data, fs)

        result_col = self.extract_column(result, "value_int__p50_percentile")
        assert result_col[11] == pytest.approx(-10.0, rel=1e-6)

    def test_null_policy_skip_all_null_column(self) -> None:
        """NullPolicy.SKIP: score column is all null. Percentile should produce all nulls."""
        fs = make_feature_set("score__p50_percentile", ["region"])
        result = calculate_with(self.implementation_class(), self.test_data, fs)

        result_col = self.extract_column(result, "score__p50_percentile")
        assert all(v is None for v in result_col)

    def test_multi_key_partition_p50(self) -> None:
        """P50 of value_int partitioned by [region, category]."""
        fs = make_feature_set("value_int__p50_percentile", ["region", "category"])
        result = calculate_with(self.implementation_class(), self.test_data, fs)

        result_col = self.extract_column(result, "value_int__p50_percentile")
        assert result_col[0] == pytest.approx(5.0, rel=1e-6)  # A/X
        assert result_col[2] == pytest.approx(5.0, rel=1e-6)  # A/X
        assert result_col[1] == pytest.approx(7.5, rel=1e-6)  # A/Y
        assert result_col[3] == pytest.approx(7.5, rel=1e-6)  # A/Y
        assert result_col[4] == pytest.approx(60.0, rel=1e-6)  # B/X (null skipped)
        assert result_col[7] == pytest.approx(60.0, rel=1e-6)  # B/X
        assert result_col[5] == pytest.approx(50.0, rel=1e-6)  # B/Y
        assert result_col[6] == pytest.approx(30.0, rel=1e-6)  # B/None
        assert result_col[8] == pytest.approx(27.5, rel=1e-6)  # C/Y
        assert result_col[10] == pytest.approx(27.5, rel=1e-6)  # C/Y
        assert result_col[9] == pytest.approx(15.0, rel=1e-6)  # C/X
        assert result_col[11] == pytest.approx(-10.0, rel=1e-6)  # None/X

    def test_option_based_p50_percentile(self) -> None:
        """Option-based configuration (not string pattern) produces the same result."""
        feature = Feature(
            "my_custom_percentile",
            options=Options(
                context={
                    "percentile": 0.5,
                    "in_features": "value_int",
                    "partition_by": ["region"],
                }
            ),
        )
        fs = FeatureSet()
        fs.add(feature)
        result = calculate_with(self.implementation_class(), self.test_data, fs)

        result_col = self.extract_column(result, "my_custom_percentile")
        assert result_col == pytest.approx(EXPECTED_P50_BY_REGION, rel=1e-6)

    # -- Float column tests ----------------------------------------------------

    def test_multi_key_float_p50(self) -> None:
        """P50 of value_float partitioned by [region, category]."""
        fs = make_feature_set("value_float__p50_percentile", ["region", "category"])
        result = calculate_with(self.implementation_class(), self.test_data, fs)

        result_col = self.extract_column(result, "value_float__p50_percentile")
        # A/X: [1.5, None] -> p50 = 1.5
        assert result_col[0] == pytest.approx(1.5, rel=1e-6)
        assert result_col[2] == pytest.approx(1.5, rel=1e-6)
        # A/Y: [2.5, 0.0] -> sorted = [0.0, 2.5] -> p50 = 1.25
        assert result_col[1] == pytest.approx(1.25, rel=1e-6)
        assert result_col[3] == pytest.approx(1.25, rel=1e-6)

    # -- Null consistency tests (multi-null columns) ---------------------------

    def test_multi_null_column_p50(self) -> None:
        """value_float has 2 nulls (rows 2, 11). Percentile should skip them."""
        fs = make_feature_set("value_float__p50_percentile", ["region"])
        result = calculate_with(self.implementation_class(), self.test_data, fs)

        result_col = self.extract_column(result, "value_float__p50_percentile")
        # A: value_float non-null = [1.5, 0.0, 2.5] -> sorted [0.0, 1.5, 2.5] -> p50 = 1.5
        assert result_col[0] == pytest.approx(1.5, rel=1e-6)
        # None group: value_float = [None] -> all null -> result is None
        assert result_col[11] is None

    def test_amount_p50_by_region(self) -> None:
        """amount has 2 nulls (rows 1, 7). Percentile should skip them."""
        fs = make_feature_set("amount__p50_percentile", ["region"])
        result = calculate_with(self.implementation_class(), self.test_data, fs)

        result_col = self.extract_column(result, "amount__p50_percentile")
        # A: amount non-null = [100.0, 250.0, 75.0] -> sorted [75.0, 100.0, 250.0] -> p50 = 100.0
        assert result_col[0] == pytest.approx(100.0, rel=1e-6)

    # -- Cross-framework comparison (matches reference) ----------------

    @pytest.mark.parametrize(
        ("feature_name", "use_approx"),
        [
            pytest.param("value_int__p50_percentile", True, id="p50"),
            pytest.param("value_int__p25_percentile", True, id="p25"),
            pytest.param("value_int__p75_percentile", True, id="p75"),
            # score is all null, so the comparison is exact (no approx needed).
            pytest.param("score__p50_percentile", False, id="all_null_p50"),
            # value_float has 2 nulls (rows 2, 11).
            pytest.param("value_float__p50_percentile", True, id="multi_null_p50"),
            # amount has 2 nulls (rows 1, 7).
            pytest.param("amount__p50_percentile", True, id="amount_p50"),
        ],
    )
    def test_cross_framework(self, feature_name: str, use_approx: bool) -> None:
        self._compare_with_reference(feature_name, partition_by=["region"], use_approx=use_approx)

    # -- Edge case tests -------------------------------------------------------

    def test_single_row_partitions_return_own_value(self) -> None:
        """Each partition has 1 row: percentile at any level equals the single value."""

        # 3 rows, each in its own partition
        arrow = TypedTestData(
            {"region": (DataType.STRING, ["A", "B", "C"]), "value_int": (DataType.INT64, [10, 20, 30])}
        )
        custom_data = self.create_test_data(arrow)

        for pctl in ("p0", "p50", "p100"):
            feature_name = f"value_int__{pctl}_percentile"
            fs = make_feature_set(feature_name, ["region"])
            result = calculate_with(self.implementation_class(), custom_data, fs)

            result_col = self.extract_column(result, feature_name)
            assert result_col == pytest.approx([10.0, 20.0, 30.0], rel=1e-6), (
                f"{pctl}: single-row partitions should return the value itself"
            )

    # -- Mask tests ------------------------------------------------------------

    def test_mask_p50_percentile_equal(self) -> None:
        """P50 of value_int where category='X', partitioned by region."""
        fs = make_feature_set("value_int__p50_percentile", ["region"], mask=("category", "equal", "X"))
        result = calculate_with(self.implementation_class(), self.test_data, fs)
        assert self.get_row_count(result) == 12
        result_col = self.extract_column(result, "value_int__p50_percentile")
        assert result_col == pytest.approx(
            [5.0, 5.0, 5.0, 5.0, 60.0, 60.0, 60.0, 60.0, 15.0, 15.0, 15.0, -10.0], rel=1e-3
        )

    def test_mask_source_column_as_partition_key_uses_unmasked_values(self) -> None:
        """A masked source that is also partition_by groups on its unmasked values."""
        fs = make_feature_set("value_int__p50_percentile", ["value_int"], mask=("category", "equal", "X"))
        result = calculate_with(self.implementation_class(), self.test_data, fs)
        assert self.get_row_count(result) == 12
        result_col = self.extract_column(result, "value_int__p50_percentile")
        # Groups by unmasked value_int; only rows passing the mask contribute.
        expected = [10.0, None, 0.0, None, None, None, None, 60.0, 15.0, 15.0, None, -10.0]
        assert len(result_col) == len(expected)
        for i, (actual, exp) in enumerate(zip(result_col, expected)):
            if exp is None:
                assert is_null(actual), f"row {i}: expected null, got {actual}"
            else:
                assert actual == pytest.approx(exp, rel=1e-3), f"row {i}: {actual} != {exp}"

    def test_mask_multiple_conditions_percentile(self) -> None:
        """P50 with AND-combined mask: category='X' AND value_int >= 10."""
        fs = make_feature_set(
            "value_int__p50_percentile",
            ["region"],
            mask=[("category", "equal", "X"), ("value_int", "greater_equal", 10)],
        )
        result = calculate_with(self.implementation_class(), self.test_data, fs)
        assert self.get_row_count(result) == 12
        result_col = self.extract_column(result, "value_int__p50_percentile")
        # A: [10] -> 10.0, B: [60] -> 60.0, C: [15] -> 15.0, None: [] -> None
        assert result_col[:4] == pytest.approx([10.0, 10.0, 10.0, 10.0], rel=1e-3)
        assert result_col[4:8] == pytest.approx([60.0, 60.0, 60.0, 60.0], rel=1e-3)
        assert result_col[8:11] == pytest.approx([15.0, 15.0, 15.0], rel=1e-3)
        assert result_col[11] is None

    def test_unicode_column_names(self) -> None:
        """Unicode characters in source and partition_by column names must work."""

        arrow = TypedTestData(
            {"r\u00e9gion": (DataType.STRING, ["A", "A", "B", "B"]), "w\u00e9rt": (DataType.INT64, [10, 20, 30, 40])}
        )
        custom_data = self.create_test_data(arrow)

        fs = make_feature_set("w\u00e9rt__p50_percentile", ["r\u00e9gion"])
        result = calculate_with(self.implementation_class(), custom_data, fs)

        result_col = self.extract_column(result, "w\u00e9rt__p50_percentile")
        # A: [10, 20] -> p50 = 15.0, B: [30, 40] -> p50 = 35.0
        assert result_col == pytest.approx([15.0, 15.0, 35.0, 35.0], rel=1e-6)
