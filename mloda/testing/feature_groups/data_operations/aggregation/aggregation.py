"""Shared test base class, data, and helpers for aggregation tests.

Expected values are computed from the canonical 12-row dataset in
DataOperationsTestDataCreator, partitioned by the 'region' column
(A=rows 0-3, B=rows 4-7, C=rows 8-10, None=row 11).

Aggregation reduces to one row per unique group key. With
partition_by=["region"], the 12 input rows collapse to 4 output rows
(A, B, C, None).

The ``AggregationTestBase`` class provides concrete test methods
that any framework implementation inherits by subclassing and implementing
5 abstract methods.
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from typing import TYPE_CHECKING, Any, Callable

import pytest
from mloda.provider import FeatureSet
from mloda.user import DataType, Options

from mloda.testing.data_creator.base import DataOperationsTestDataCreator
from mloda.testing.feature_groups.data_operations.aggregation_pinning_rows import (
    AGGREGATION_OVERFLOW,
    AGGREGATION_PINNING,
)
from mloda.testing.feature_groups.data_operations.base import DataOpsTestBase, declares_nan_as_null
from mloda.testing.feature_groups.data_operations.helpers import (
    arrow_table_of,
    assert_values_with_nulls,
    calculate_with,
    canonical_data_empty,
    extract_column,
    is_null,
    make_feature_set,
    make_multi_feature_set,
    result_column_names,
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
from mloda.testing.feature_groups.data_operations.mixins.single_value_std_var import (
    SINGLE_VALUE_STD,
    SINGLE_VALUE_VAR,
    SingleValueStdVarTestMixin,
)
from mloda.testing.feature_groups.data_operations.pinning import PinningTable
from mloda.testing.feature_groups.data_operations.row_preserving.arithmetic.pinning_rows import OverflowRow
from mloda.testing.typed_data import TypedTestData

if TYPE_CHECKING:
    import pyarrow as pa

# ---------------------------------------------------------------------------
# Expected values (module-level constants)
# ---------------------------------------------------------------------------
# After GROUP BY region, output has 4 rows: A, B, C, None
# Order depends on implementation but values per group are deterministic.

EXPECTED_SUM_BY_REGION: dict[Any, int] = {"A": 25, "B": 140, "C": 70, None: -10}
EXPECTED_AVG_BY_REGION: dict[Any, float] = {"A": 6.25, "B": 46.667, "C": 23.333, None: -10.0}
EXPECTED_COUNT_BY_REGION: dict[Any, int] = {"A": 4, "B": 3, "C": 3, None: 1}
EXPECTED_MIN_BY_REGION: dict[Any, int] = {"A": -5, "B": 30, "C": 15, None: -10}
EXPECTED_MAX_BY_REGION: dict[Any, int] = {"A": 20, "B": 60, "C": 40, None: -10}

# Single-value std/var (see SingleValueStdVarTestMixin): grp A=[10,20,30] (population
# std/var), grp B=[40] is a single-value group and must resolve to 0.0, not null.
SINGLE_VALUE_STD_VAR_AGG: dict[str, dict[str, float]] = {
    "std": {"A": SINGLE_VALUE_STD, "B": 0.0},
    "var": {"A": SINGLE_VALUE_VAR, "B": 0.0},
}


# ---------------------------------------------------------------------------
# Parametrized case tables
# ---------------------------------------------------------------------------

# (agg_type, needs_skip, use_approx). ``needs_skip`` is False for the operations
# every framework must support; True means the case skips when the agg type is
# missing from supported_agg_types().
CROSS_FRAMEWORK_AGG_CASES: list[tuple[str, bool, bool]] = [
    ("sum", False, False),
    ("avg", False, True),
    ("mean", True, True),
    ("count", False, False),
    ("min", False, False),
    ("max", False, False),
    ("std", True, True),
    ("var", True, True),
    ("median", True, True),
    ("nunique", True, False),
    # The reference skips nulls (Group B returns 50, not None).
    ("first", True, False),
    ("last", True, False),
    # The reference picks the first-encountered value on ties (Group A=10, Group B=50).
    ("mode", True, False),
]

# (agg_type, expected {region: value}) for the advanced aggregations.
ADVANCED_AGG_CASES: list[tuple[str, dict[Any, int]]] = [
    # On ties (the all-unique groups A and B), the reference picks the first-encountered value.
    # Frameworks that use different tie-breaking must exclude 'mode' from supported_agg_types().
    ("mode", {"A": 10, "B": 50, "C": 15, None: -10}),
    # Distinct non-null values: A={10,-5,0,20}, B={50,30,60}, C={15,40}, None={-10}.
    ("nunique", {"A": 4, "B": 3, "C": 2, None: 1}),
    # The reference skips nulls, so Group B returns 50 (first non-null), not None.
    # Frameworks that cannot match must exclude 'first' from supported_agg_types().
    ("first", {"A": 10, "B": 50, "C": 15, None: -10}),
    # Group values in insertion order: A=[10,-5,0,20], B=[None,50,30,60], C=[15,15,40],
    # None=[-10]. No group has a trailing null, so all frameworks agree on the last value.
    ("last", {"A": 20, "B": 60, "C": 40, None: -10}),
]

# NaN policy (docs/guides/data-operation-patterns/03-reference-implementation.md): the
# reference returns what PyArrow's ungrouped kernel returns for each op, evaluated on
# DataOpsTestBase.nan_policy_table() (grp/ts/val), grouped by grp.
NAN_POLICY_AGG: dict[str, dict[Any, float]] = {
    "median": {"A": 1.5, "B": 2.0},
    "mode": {"A": 2.0, "B": float("nan")},
    "min": {"A": 1.0, "B": 1.0},
    "max": {"A": 2.0, "B": 3.0},
    "sum": {"A": float("nan"), "B": float("nan")},
    "avg": {"A": float("nan"), "B": float("nan")},
    "mean": {"A": float("nan"), "B": float("nan")},
    "count": {"A": 3, "B": 4},
    "std": {"A": float("nan"), "B": float("nan")},
    "var": {"A": float("nan"), "B": float("nan")},
    "std_pop": {"A": float("nan"), "B": float("nan")},
    "var_pop": {"A": float("nan"), "B": float("nan")},
    "std_samp": {"A": float("nan"), "B": float("nan")},
    "var_samp": {"A": float("nan"), "B": float("nan")},
    "nunique": {"A": 3, "B": 3},
    "first": {"A": 2.0, "B": 1.0},
    "last": {"A": 1.0, "B": float("nan")},
}
# Known per-backend divergences, declared by the implementation's ``divergences``: pandas' mode()
# drops NaN instead of counting it; pandas and SQLite can't tell NaN from null, so
# both skip it in sum/avg/count; pandas also skips NaN in std/var, drops it in nunique and
# skips it in first/last (first equals the policy here because no group starts with NaN).
NAN_DIVERGENT_AGG: dict[str, dict[Any, float]] = {
    "mode": {"A": 2.0, "B": 1.0},
    "sum": {"A": 3.0, "B": 4.0},
    "avg": {"A": 1.5, "B": 2.0},
    "mean": {"A": 1.5, "B": 2.0},
    "count": {"A": 2, "B": 2},
    "std": {"A": 0.5, "B": 1.0},
    "std_pop": {"A": 0.5, "B": 1.0},
    "var": {"A": 0.25, "B": 1.0},
    "var_pop": {"A": 0.25, "B": 1.0},
    "std_samp": {"A": 0.5**0.5, "B": 2.0**0.5},
    "var_samp": {"A": 0.5, "B": 2.0},
    "nunique": {"A": 2, "B": 2},
    "first": {"A": 2.0, "B": 1.0},
    "last": {"A": 1.0, "B": 3.0},
}

# (agg_type, needs_skip) for aggregations over the all-null ``score`` column.
ALL_NULL_COLUMN_AGG_CASES: list[tuple[str, bool]] = [
    ("sum", False),
    ("min", False),
    ("max", False),
    ("avg", False),
    ("median", True),
    ("mode", True),
    ("std", True),
    ("var", True),
    ("first", True),
    ("last", True),
]


# ---------------------------------------------------------------------------
# Standalone helpers
# ---------------------------------------------------------------------------


def _build_result_map(
    region_col: list[Any],
    value_col: list[Any],
) -> dict[Any, Any]:
    """Build a {region: value} mapping from result columns."""
    return {region_col[i]: value_col[i] for i in range(len(region_col))}


# ---------------------------------------------------------------------------
# Reusable test base class
# ---------------------------------------------------------------------------


class AggregationTestBase(
    PinnedRowTestMixin,
    IntegerOverflowTestMixin,
    InputValidationTestMixin,
    OutputContractTestMixin,
    NanPolicyTestMixin,
    SingleValueStdVarTestMixin,
    MaskTestMixin,
    ResultTypeTestMixin,
    DataOpsTestBase,
):
    """Abstract base class for aggregation framework tests.

    Subclasses implement 5 abstract methods to wire up their framework,
    then inherit concrete test methods for free.

    Simple frameworks (PyArrow, Pandas, Polars) need ~15 lines.
    Connection-based frameworks (DuckDB, SQLite) need ~25 lines
    (add setup_method/teardown_method for connection lifecycle).
    """

    @classmethod
    def pinning_table(cls) -> PinningTable:
        return AGGREGATION_PINNING

    @classmethod
    def integer_overflow_rows(cls) -> tuple[OverflowRow, ...]:
        return AGGREGATION_OVERFLOW

    @classmethod
    def pinned_divergences(cls) -> Mapping[str, Mapping[str, list[Any]]]:
        pins: dict[str, Mapping[str, list[Any]]] = {}
        if not cls.merges_signed_zero_keys():
            # The backend groups -0.0 and +0.0 apart as partition keys and unique values.
            pins["6-signed_zero-v__count_agg"] = {"k": [-0.0, 0.0], "v__count_agg": [1, 2]}
            pins["7-signed_zero-v__nunique_agg"] = {"v__nunique_agg": [2]}
        impl = cls.implementation_class()
        # Declared nan_as_null: NaN is excluded from nunique and a leading NaN is skipped by first.
        if declares_nan_as_null(impl, frozenset({"nunique"})):
            pins["0-nan-v__nunique_agg"] = {"v__nunique_agg": [1]}
        if declares_nan_as_null(impl, frozenset({"first"})):
            pins["1-nan-val__first_agg"] = {"val__first_agg": [1.0]}
        if cls.framework_nan_is_null():
            # The framework holds NaN as null: NaN and None partition keys merge into one group, and an
            # all-NaN min or max reads back as null.
            pins.update(
                cls.served_pins(
                    {
                        "11-partition_keys-v__sum_agg": {"k": [None], "v__sum_agg": [7]},
                        "12-all_nan-val__min_agg": {"val__min_agg": [None]},
                        "13-all_nan-val__max_agg": {"val__max_agg": [None]},
                    }
                )
            )
        return pins

    # -- OutputContractTestMixin configuration ----------------------------------

    def output_contract_feature_set(self) -> FeatureSet:
        return make_feature_set("value_int__max_agg", ["region"])

    def output_contract_expected_row_count(self) -> int:
        # One row per region group (A, B, C, None); the null region is its own group.
        return 4

    # -- Overridable methods --------------------------------------------------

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
        return "value_int__sum_agg"

    @classmethod
    def mask_partition_by(cls) -> list[str] | None:
        return ["region"]

    @classmethod
    def mask_expected_row_count(cls) -> int:
        return 4

    @classmethod
    def mask_is_reducing(cls) -> bool:
        return True

    @classmethod
    def mask_equal_expected(cls) -> dict[Any, Any]:
        # category='X': A: 10+0=10, B: 60, C: 15, None: -10
        return {"A": 10, "B": 60, "C": 15, None: -10}

    @classmethod
    def mask_multiple_conditions_expected(cls) -> dict[Any, Any]:
        # category='X' AND value_int>=10: A: 10, B: 60, C: 15, None: None (-10<10)
        return {"A": 10, "B": 60, "C": 15, None: None}

    @classmethod
    def mask_is_in_expected(cls) -> dict[Any, Any]:
        # region is_in ['A','C']: A=25 (all match), B=None, C=70, None=None
        return {"A": 25, "B": None, "C": 70, None: None}

    @classmethod
    def mask_greater_than_expected(cls) -> dict[Any, Any]:
        # value_int > 10: A: [20]=20, B: [50,30,60]=140, C: [15,15,40]=70, None: None
        return {"A": 20, "B": 140, "C": 70, None: None}

    @classmethod
    def mask_no_mask_expected(cls) -> dict[Any, Any]:
        return dict(EXPECTED_SUM_BY_REGION)

    # -- ResultTypeTestMixin configuration --------------------------------------

    @classmethod
    def result_type_twin_free_ids(cls) -> frozenset[str]:
        """Name-bound cases: the ``options`` case twin-checks their compute path."""
        return name_bound_case_ids(cls.result_type_cases())

    @classmethod
    def result_type_cases(cls) -> dict[str, FeatureSet]:
        counting = cls.feature_group_class()._COUNTING_AGG_TYPES
        cases = {t: make_feature_set(f"value_int__{t}_agg", ["region"]) for t in sorted(counting)}
        cases.update(
            {
                t: make_feature_set(f"value_int__{t}_agg", ["region"])
                for t in sorted(untyped_agg_types(cls.feature_group_class()))
            }
        )
        cases["options"] = make_feature_set(
            "region_count", ["region"], aggregation_type="count", in_features="value_int"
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
                {"aggregation_type": "sum", "partition_by": ["region"], "in_features": ["value_int", "value_float"]},
                "at most 1",
            ),
            "missing_source_column": InputValidationCase(
                "value_int__sum_agg",
                {"partition_by": ["region"]},
                r"Source column 'value_int' is not present",
                data=typed_data_without(DataOperationsTestDataCreator.typed_data(), "value_int"),
            ),
            # partition_by=[] means one whole-table group; every backend must support it.
            "empty_partition_by": None,
            "missing_partition_by_column": InputValidationCase(
                "value_int__sum_agg",
                {"partition_by": ["no_such_col"]},
                "partition_by 'no_such_col' is not present",
            ),
            # aggregation has no order column.
            "missing_order_by_column": None,
        }

    # -- SingleValueStdVarTestMixin configuration -------------------------------

    @classmethod
    def single_value_cases(cls) -> dict[str, Any]:
        return SINGLE_VALUE_STD_VAR_AGG

    @classmethod
    def single_value_feature_name(cls, case: str) -> str:
        return f"val__{case}_agg"

    def single_value_extract_values(
        self, result: Any, feature_name: str, column: Callable[[Any, str], list[Any]]
    ) -> Any:
        return _build_result_map(column(result, "grp"), column(result, feature_name))

    # -- NanPolicyTestMixin configuration ---------------------------------------

    @classmethod
    def nan_policy_cases(cls) -> dict[str, Any]:
        return NAN_POLICY_AGG

    @classmethod
    def nan_policy_divergent_cases(cls) -> dict[str, Any]:
        return NAN_DIVERGENT_AGG

    @classmethod
    def nan_policy_feature_name(cls, case: str) -> str:
        return f"val__{case}_agg"

    def nan_policy_extract_values(self, result: Any, feature_name: str, column: Callable[[Any, str], list[Any]]) -> Any:
        return _build_result_map(column(result, "grp"), column(result, feature_name))

    # -- Reference implementation (for cross-framework comparison) -------------------

    @classmethod
    def reference_calculate(cls, table: pa.Table, features: Any) -> Any:
        """Run the pure Python reference function on the canonical table."""
        from mloda.testing.feature_groups.data_operations.aggregation.reference import reference_aggregation

        return reference_aggregation(cls.feature_group_class(), table, features)

    # -- Concrete test methods (inherited for free) --------------------------

    @pytest.mark.parametrize("partition_by", [["region"], ["region", "category"]], ids=["one_key", "two_keys"])
    def test_requested_key_part_equals_its_key_column(self, partition_by: list[str]) -> None:
        """A requested ``<name>~<key>`` part is returned next to the aggregate, equal to the key column."""
        fs = make_feature_set("value_int__sum_agg", partition_by)
        next(iter(fs.features)).requested_parts = frozenset(partition_by)

        result = calculate_with(self.implementation_class(), self.test_data, fs)

        assert isinstance(result, self.get_expected_type())
        for key in partition_by:
            part = self.extract_column(result, f"value_int__sum_agg~{key}")
            assert part == self.extract_column(result, key), key

    def test_sum_agg_region(self) -> None:
        """Sum of value_int grouped by region."""
        fs = make_feature_set("value_int__sum_agg", ["region"])
        result = calculate_with(self.implementation_class(), self.test_data, fs)

        assert isinstance(result, self.get_expected_type())
        assert self.get_row_count(result) == 4

        region_col = self.extract_column(result, "region")
        result_col = self.extract_column(result, "value_int__sum_agg")
        result_map = _build_result_map(region_col, result_col)
        for region, expected in EXPECTED_SUM_BY_REGION.items():
            assert result_map[region] == expected, f"region={region}"

    def test_avg_agg_region(self) -> None:
        """Average of value_int grouped by region."""
        fs = make_feature_set("value_int__avg_agg", ["region"])
        result = calculate_with(self.implementation_class(), self.test_data, fs)

        assert isinstance(result, self.get_expected_type())
        assert self.get_row_count(result) == 4

        region_col = self.extract_column(result, "region")
        result_col = self.extract_column(result, "value_int__avg_agg")
        result_map = _build_result_map(region_col, result_col)
        for region, expected in EXPECTED_AVG_BY_REGION.items():
            assert result_map[region] == pytest.approx(expected, rel=1e-3), f"region={region}"

    def test_count_agg_region(self) -> None:
        """Count of non-null value_int grouped by region."""
        fs = make_feature_set("value_int__count_agg", ["region"])
        result = calculate_with(self.implementation_class(), self.test_data, fs)

        assert isinstance(result, self.get_expected_type())
        assert self.get_row_count(result) == 4

        region_col = self.extract_column(result, "region")
        result_col = self.extract_column(result, "value_int__count_agg")
        result_map = _build_result_map(region_col, result_col)
        for region, expected in EXPECTED_COUNT_BY_REGION.items():
            assert result_map[region] == expected, f"region={region}"

    def test_min_agg_region(self) -> None:
        """Minimum of value_int grouped by region."""
        fs = make_feature_set("value_int__min_agg", ["region"])
        result = calculate_with(self.implementation_class(), self.test_data, fs)

        assert isinstance(result, self.get_expected_type())
        assert self.get_row_count(result) == 4

        region_col = self.extract_column(result, "region")
        result_col = self.extract_column(result, "value_int__min_agg")
        result_map = _build_result_map(region_col, result_col)
        for region, expected in EXPECTED_MIN_BY_REGION.items():
            assert result_map[region] == expected, f"region={region}"

    def test_max_agg_region(self) -> None:
        """Maximum of value_int grouped by region."""
        fs = make_feature_set("value_int__max_agg", ["region"])
        result = calculate_with(self.implementation_class(), self.test_data, fs)

        assert isinstance(result, self.get_expected_type())
        assert self.get_row_count(result) == 4

        region_col = self.extract_column(result, "region")
        result_col = self.extract_column(result, "value_int__max_agg")
        result_map = _build_result_map(region_col, result_col)
        for region, expected in EXPECTED_MAX_BY_REGION.items():
            assert result_map[region] == expected, f"region={region}"

    def test_null_policy_skip_avg_with_null_values(self) -> None:
        """NullPolicy.SKIP: Group B has a null value_int at row 4. Avg should skip it."""
        fs = make_feature_set("value_int__avg_agg", ["region"])
        result = calculate_with(self.implementation_class(), self.test_data, fs)

        region_col = self.extract_column(result, "region")
        result_col = self.extract_column(result, "value_int__avg_agg")
        result_map = _build_result_map(region_col, result_col)
        # B has [None, 50, 30, 60] -> avg of non-null = 140/3
        assert result_map["B"] == pytest.approx(140.0 / 3.0, rel=1e-6)

    def test_null_policy_null_is_group(self) -> None:
        """NullPolicy.NULL_IS_GROUP: Row 11 has region=None. It should form its own group."""
        fs = make_feature_set("value_int__sum_agg", ["region"])
        result = calculate_with(self.implementation_class(), self.test_data, fs)

        region_col = self.extract_column(result, "region")
        result_col = self.extract_column(result, "value_int__sum_agg")
        result_map = _build_result_map(region_col, result_col)
        assert result_map[None] == -10

    def test_output_rows_reduced(self) -> None:
        """Output must have exactly 4 rows (one per group), fewer than 12 input rows."""
        fs = make_feature_set("value_int__sum_agg", ["region"])
        result = calculate_with(self.implementation_class(), self.test_data, fs)

        assert self.get_row_count(result) == 4

    # -- Cross-framework comparison (matches reference) --------------

    def _compare_agg_with_reference(
        self,
        feature_name: str,
        partition_by: list[str],
        use_approx: bool = False,
        table: TypedTestData | None = None,
    ) -> None:
        """Run the feature through this framework and the reference, assert results match.

        The reference implementation produces the canonical results.  Every
        framework must produce identical results.  If a framework cannot match
        the reference for a given operation, it should exclude that operation
        from supported_agg_types().

        ``partition_by=[]`` means one whole-table group: the comparison collapses to a
        single scalar, and the result's column set must be exactly ``{feature_name}``
        (catches a leaked helper column). ``table`` defaults to the canonical 12-row
        table; pass an alternate (e.g. an empty variant) to exercise edge cases.
        """
        test_data = self.test_data if table is None else self.create_test_data(table)
        fs = make_feature_set(feature_name, partition_by)
        result = calculate_with(self.implementation_class(), test_data, fs)

        if not partition_by:
            assert self.get_row_count(result) == 1, (
                f"partition_by=[] must produce one row, got {self.get_row_count(result)}"
            )
            assert set(result_column_names(result)) == {feature_name}, (
                f"partition_by=[] must produce only {feature_name!r}, got {result_column_names(result)}"
            )

        arrow_table = self._arrow_table if table is None else arrow_table_of(table)
        ref = self.reference_calculate(arrow_table, fs)

        if not partition_by:
            assert_values_with_nulls(
                self.extract_column(result, feature_name), extract_column(ref, feature_name), approx=use_approx
            )
            return

        self._assert_groups_match_reference(result, ref, feature_name, partition_by[0], use_approx)

    def _assert_groups_match_reference(
        self, result: Any, ref: Any, feature_name: str, group_column: str, use_approx: bool
    ) -> None:
        """Compare one feature's {group: value} map in ``result`` with the reference's, group by group."""
        result_map = _build_result_map(
            self.extract_column(result, group_column), self.extract_column(result, feature_name)
        )
        ref_map = _build_result_map(extract_column(ref, group_column), extract_column(ref, feature_name))

        assert len(result_map) == len(ref_map), (
            f"{feature_name}: group count {len(result_map)} != reference {len(ref_map)}"
        )
        for key in ref_map:
            assert key in result_map, f"{feature_name}: group {key} missing from result"
            if use_approx:
                if ref_map[key] is None:
                    assert result_map[key] is None, f"group {key}: expected None, got {result_map[key]}"
                else:
                    assert result_map[key] == pytest.approx(ref_map[key], rel=1e-6), (
                        f"group {key}: {result_map[key]} != reference {ref_map[key]}"
                    )
            else:
                assert result_map[key] == ref_map[key], f"group {key}: {result_map[key]} != reference {ref_map[key]}"

    @pytest.mark.parametrize("partition_by", [["region"], []], ids=["region", "global"])
    @pytest.mark.parametrize(
        ("agg_type", "needs_skip", "use_approx"),
        CROSS_FRAMEWORK_AGG_CASES,
        ids=[case[0] for case in CROSS_FRAMEWORK_AGG_CASES],
    )
    def test_cross_framework_agg(
        self, agg_type: str, needs_skip: bool, use_approx: bool, partition_by: list[str]
    ) -> None:
        if needs_skip:
            self._skip_if_unsupported(agg_type)
        self._compare_agg_with_reference(f"value_int__{agg_type}_agg", partition_by, use_approx=use_approx)

    # -- Several features in one FeatureSet (aggregated together from the original input) ----

    def _assert_multi_matches_reference(
        self, specs: list[tuple[str, dict[str, Any]]], use_approx: bool = False
    ) -> None:
        """Run all specs in one FeatureSet; each column must equal its single-feature and its multi-feature reference run."""
        result = calculate_with(self.implementation_class(), self.test_data, make_multi_feature_set(specs))
        partition_by = list(specs[0][1]["partition_by"])
        names = [name for name, _ in specs]
        assert set(result_column_names(result)) == {*partition_by, *names}, (
            f"expected columns {sorted({*partition_by, *names})}, got {result_column_names(result)}"
        )
        full_ref = self.reference_calculate(self._arrow_table, make_multi_feature_set(specs))
        for name, context in specs:
            single_ref = self.reference_calculate(self._arrow_table, make_multi_feature_set([(name, context)]))
            for ref in (single_ref, full_ref):
                assert self.get_row_count(result) == ref.num_rows, f"{name}: row count differs from reference"
                if not partition_by:
                    assert_values_with_nulls(
                        self.extract_column(result, name), extract_column(ref, name), approx=use_approx
                    )
                else:
                    self._assert_groups_match_reference(result, ref, name, partition_by[0], use_approx)

    @pytest.mark.parametrize("partition_by", [["region"], []], ids=["region", "global"])
    @pytest.mark.parametrize(
        ("agg_type", "needs_skip", "use_approx"),
        [case for case in CROSS_FRAMEWORK_AGG_CASES if case[0] != "sum"],
        ids=[case[0] for case in CROSS_FRAMEWORK_AGG_CASES if case[0] != "sum"],
    )
    def test_multi_feature_set_sum_and_other(
        self, agg_type: str, needs_skip: bool, use_approx: bool, partition_by: list[str]
    ) -> None:
        """sum plus another aggregation in one FeatureSet match their single-feature reference runs."""
        if needs_skip:
            self._skip_if_unsupported(agg_type)
        context = {"partition_by": partition_by}
        self._assert_multi_matches_reference(
            [("value_int__sum_agg", context), (f"value_int__{agg_type}_agg", context)], use_approx=use_approx
        )

    def test_multi_feature_set_avg_and_mean(self) -> None:
        """avg and mean in one FeatureSet (same function on some backends) both give the average."""
        self._skip_if_unsupported("mean")
        context = {"partition_by": ["region"]}
        specs = [("value_int__avg_agg", context), ("value_int__mean_agg", context)]
        self._assert_multi_matches_reference(specs, use_approx=True)

    @pytest.mark.parametrize(
        "mask",
        [("category", "equal", "X"), ("value_int", "greater_than", 10)],
        ids=["other_column", "source_column"],
    )
    def test_multi_feature_set_two_sources_shared_mask(self, mask: tuple[Any, ...]) -> None:
        """Two source columns under one shared mask (the mask column may be a source column)."""
        context = {"partition_by": ["region"], "mask": mask}
        self._assert_multi_matches_reference(
            [("value_int__sum_agg", context), ("value_float__sum_agg", context)], use_approx=True
        )

    @pytest.mark.parametrize(
        ("agg_type", "expected"),
        [
            # Groups come from unmasked value_int; only rows with category 'X' count.
            pytest.param(
                "count",
                {10: 1, -5: 0, 0: 1, 20: 0, None: 0, 50: 0, 30: 0, 60: 1, 15: 1, 40: 0, -10: 1},
                id="count_partition_by_source",
            ),
            pytest.param(
                "sum",
                {10: 10, -5: None, 0: 0, 20: None, None: None, 50: None, 30: None, 60: 60, 15: 15, 40: None, -10: -10},
                id="sum_partition_by_source",
            ),
        ],
    )
    def test_mask_source_column_as_key_uses_unmasked_values(self, agg_type: str, expected: dict[Any, Any]) -> None:
        """A masked source that is also a partition key groups on its unmasked values."""
        feature_name = f"value_int__{agg_type}_agg"
        fs = make_feature_set(feature_name, ["value_int"], mask=("category", "equal", "X"))
        result = calculate_with(self.implementation_class(), self.test_data, fs)
        keys = self.extract_column(result, "value_int")
        values = self.extract_column(result, feature_name)
        assert len(keys) == len(expected)
        assert {(None if is_null(k) else int(k)): (None if is_null(v) else v) for k, v in zip(keys, values)} == expected

    def test_multi_feature_set_masked_and_unmasked(self) -> None:
        """A masked and an unmasked aggregate share one FeatureSet; each keeps its own mask."""
        base = {"aggregation_type": "sum", "in_features": "value_int", "partition_by": ["region"]}
        self._assert_multi_matches_reference(
            [
                ("total", base),
                ("masked_total", {**base, "mask": ("category", "equal", "X")}),
            ]
        )

    @pytest.mark.parametrize(
        ("first_mask", "second_mask"),
        [
            (("category", "equal", "X"), ("value_int", "greater_than", 10)),
            (("region", "is_in", ["A", "C"]), None),
            (None, ("region", "is_in", ["A", "C"])),
        ],
        ids=["first_masks_second_mask_column", "partition_column_mask_then_unmasked", "unmasked_then_partition_mask"],
    )
    def test_multi_feature_set_masks_do_not_contaminate(
        self, first_mask: tuple[Any, ...] | None, second_mask: tuple[Any, ...] | None
    ) -> None:
        """Each feature's mask applies to the original input: no feature sees another's masked column.

        ``a_int`` sorts first; with different masks per feature, masking in place one spec after another
        would make ``b_float`` read a masked ``value_int``. A mask on the partition column ``region`` must
        leave the other feature's groups intact.
        """
        partition = {"partition_by": ["region"]}
        a_ctx: dict[str, Any] = {"aggregation_type": "sum", "in_features": "value_int", **partition}
        b_ctx: dict[str, Any] = {"aggregation_type": "sum", "in_features": "value_float", **partition}
        if first_mask is not None:
            a_ctx["mask"] = first_mask
        if second_mask is not None:
            b_ctx["mask"] = second_mask
        self._assert_multi_matches_reference([("a_int", a_ctx), ("b_float", b_ctx)], use_approx=True)

    def test_multi_feature_set_two_mode_features(self) -> None:
        """Two mode features on different source columns in one FeatureSet."""
        self._skip_if_unsupported("mode")
        context = {"partition_by": ["region"]}
        self._assert_multi_matches_reference([("value_int__mode_agg", context), ("value_float__mode_agg", context)])

    def test_multi_feature_set_mixed_partition_by_rejected(self) -> None:
        """Features with different partition_by in one FeatureSet raise, naming the remedy."""
        fs = make_multi_feature_set(
            [
                ("value_int__sum_agg", {"partition_by": ["region"]}),
                ("value_int__max_agg", {"partition_by": []}),
            ]
        )
        with pytest.raises(ValueError, match="run_all"):
            calculate_with(self.implementation_class(), self.test_data, fs)

    @pytest.mark.parametrize(
        ("feature_name", "partition_by", "extra", "agg_type"),
        [
            pytest.param("value_int__sum_agg", ["region"], {}, "sum", id="partitioned"),
            pytest.param("value_int__sum_agg", [], {}, "sum", id="whole_table"),
            pytest.param("value_int__sum_agg", ["region"], {"mask": ("category", "equal", "X")}, "sum", id="masked"),
            pytest.param("value_int__sum_agg", ["value_int"], {}, "sum", id="source_is_partition_key"),
            pytest.param(
                "value_int__sum_agg",
                ["value_int"],
                {"mask": ("category", "equal", "X")},
                "sum",
                id="masked_source_is_partition_key",
            ),
            pytest.param("value_int__mode_agg", ["region"], {}, "mode", id="mode"),
        ],
    )
    def test_input_not_mutated(
        self, feature_name: str, partition_by: list[str], extra: dict[str, Any], agg_type: str
    ) -> None:
        """Aggregating leaves the input frame's columns and values unchanged."""
        self._skip_if_unsupported(agg_type)
        before = self._snapshot(self.test_data)
        fs = make_feature_set(feature_name, partition_by, **extra)
        calculate_with(self.implementation_class(), self.test_data, fs)
        self._assert_snapshot_unchanged(before, self.test_data)

    def test_empty_feature_set_returns_input(self) -> None:
        """A FeatureSet without features returns the input unchanged and never calls compute_group."""

        def fail(*args: Any, **kwargs: Any) -> Any:
            raise AssertionError("compute_group must not run for an empty FeatureSet")

        result = self.feature_group_class().aggregate(self.test_data, FeatureSet(), compute_group=fail)
        assert result is self.test_data

    # -- partition_by=[] on an empty table (one row: sum None, count 0) ------

    @pytest.mark.parametrize(
        ("agg_type", "needs_skip", "use_approx"),
        CROSS_FRAMEWORK_AGG_CASES,
        ids=[case[0] for case in CROSS_FRAMEWORK_AGG_CASES],
    )
    def test_cross_framework_agg_global_empty_input(self, agg_type: str, needs_skip: bool, use_approx: bool) -> None:
        """partition_by=[] on a zero-row table must still produce one row, like the reference."""
        if needs_skip:
            self._skip_if_unsupported(agg_type)
        self._compare_agg_with_reference(
            f"value_int__{agg_type}_agg", [], use_approx=use_approx, table=canonical_data_empty()
        )

    def test_sum_agg_global(self) -> None:
        """Sum of value_int with partition_by=[]: the whole-table total, in one row."""
        fs = make_feature_set("value_int__sum_agg", [])
        result = calculate_with(self.implementation_class(), self.test_data, fs)

        assert isinstance(result, self.get_expected_type())
        assert self.get_row_count(result) == 1

        result_col = self.extract_column(result, "value_int__sum_agg")
        # 25 (A) + 140 (B) + 70 (C) + -10 (None) = 225.
        assert result_col == [225]

    def test_match_accepts_empty_partition_by(self) -> None:
        options = Options(context={"partition_by": []})
        assert self.feature_group_class().match_feature_group_criteria("value_int__sum_agg", options)

    # -- Statistical aggregation tests (skipped if unsupported) --------------

    def test_std_agg_region(self) -> None:
        """Population standard deviation of value_int grouped by region (ddof=0)."""
        self._skip_if_unsupported("std")
        fs = make_feature_set("value_int__std_agg", ["region"])
        result = calculate_with(self.implementation_class(), self.test_data, fs)

        region_col = self.extract_column(result, "region")
        result_col = self.extract_column(result, "value_int__std_agg")
        result_map = _build_result_map(region_col, result_col)
        # Group A values: [10, -5, 0, 20] -> population std (ddof=0)
        a_vals = [10, -5, 0, 20]
        a_std = (sum((x - 6.25) ** 2 for x in a_vals) / len(a_vals)) ** 0.5
        assert result_map["A"] == pytest.approx(a_std, rel=1e-6)

    def test_var_agg_region(self) -> None:
        """Population variance of value_int grouped by region (ddof=0)."""
        self._skip_if_unsupported("var")
        fs = make_feature_set("value_int__var_agg", ["region"])
        result = calculate_with(self.implementation_class(), self.test_data, fs)

        region_col = self.extract_column(result, "region")
        result_col = self.extract_column(result, "value_int__var_agg")
        result_map = _build_result_map(region_col, result_col)
        a_vals = [10, -5, 0, 20]
        a_var = sum((x - 6.25) ** 2 for x in a_vals) / len(a_vals)
        assert result_map["A"] == pytest.approx(a_var, rel=1e-6)

    def test_std_pop_agg_region(self) -> None:
        """Explicit population standard deviation (ddof=0), identical to std."""
        self._skip_if_unsupported("std_pop")
        fs = make_feature_set("value_int__std_pop_agg", ["region"])
        result = calculate_with(self.implementation_class(), self.test_data, fs)

        region_col = self.extract_column(result, "region")
        result_col = self.extract_column(result, "value_int__std_pop_agg")
        result_map = _build_result_map(region_col, result_col)
        a_vals = [10, -5, 0, 20]
        a_std = (sum((x - 6.25) ** 2 for x in a_vals) / len(a_vals)) ** 0.5
        assert result_map["A"] == pytest.approx(a_std, rel=1e-6)

    def test_std_samp_agg_region(self) -> None:
        """Sample standard deviation (ddof=1)."""
        self._skip_if_unsupported("std_samp")
        fs = make_feature_set("value_int__std_samp_agg", ["region"])
        result = calculate_with(self.implementation_class(), self.test_data, fs)

        region_col = self.extract_column(result, "region")
        result_col = self.extract_column(result, "value_int__std_samp_agg")
        result_map = _build_result_map(region_col, result_col)
        a_vals = [10, -5, 0, 20]
        a_std = (sum((x - 6.25) ** 2 for x in a_vals) / (len(a_vals) - 1)) ** 0.5
        assert result_map["A"] == pytest.approx(a_std, rel=1e-6)

    def test_var_pop_agg_region(self) -> None:
        """Explicit population variance (ddof=0), identical to var."""
        self._skip_if_unsupported("var_pop")
        fs = make_feature_set("value_int__var_pop_agg", ["region"])
        result = calculate_with(self.implementation_class(), self.test_data, fs)

        region_col = self.extract_column(result, "region")
        result_col = self.extract_column(result, "value_int__var_pop_agg")
        result_map = _build_result_map(region_col, result_col)
        a_vals = [10, -5, 0, 20]
        a_var = sum((x - 6.25) ** 2 for x in a_vals) / len(a_vals)
        assert result_map["A"] == pytest.approx(a_var, rel=1e-6)

    def test_var_samp_agg_region(self) -> None:
        """Sample variance (ddof=1)."""
        self._skip_if_unsupported("var_samp")
        fs = make_feature_set("value_int__var_samp_agg", ["region"])
        result = calculate_with(self.implementation_class(), self.test_data, fs)

        region_col = self.extract_column(result, "region")
        result_col = self.extract_column(result, "value_int__var_samp_agg")
        result_map = _build_result_map(region_col, result_col)
        a_vals = [10, -5, 0, 20]
        a_var = sum((x - 6.25) ** 2 for x in a_vals) / (len(a_vals) - 1)
        assert result_map["A"] == pytest.approx(a_var, rel=1e-6)

    def test_median_agg_region(self) -> None:
        """Median of value_int grouped by region."""
        self._skip_if_unsupported("median")
        fs = make_feature_set("value_int__median_agg", ["region"])
        result = calculate_with(self.implementation_class(), self.test_data, fs)

        region_col = self.extract_column(result, "region")
        result_col = self.extract_column(result, "value_int__median_agg")
        result_map = _build_result_map(region_col, result_col)
        assert result_map["A"] == pytest.approx(5.0, rel=1e-6)
        assert result_map["B"] == pytest.approx(50.0, rel=1e-6)
        assert result_map["C"] == pytest.approx(15.0, rel=1e-6)
        assert result_map[None] == pytest.approx(-10.0, rel=1e-6)

    # -- Advanced aggregation tests (skipped if unsupported) -----------------

    @pytest.mark.parametrize(
        ("agg_type", "expected"),
        ADVANCED_AGG_CASES,
        ids=[case[0] for case in ADVANCED_AGG_CASES],
    )
    def test_advanced_agg_region(self, agg_type: str, expected: dict[Any, int]) -> None:
        self._skip_if_unsupported(agg_type)
        feature_name = f"value_int__{agg_type}_agg"
        fs = make_feature_set(feature_name, ["region"])
        result = calculate_with(self.implementation_class(), self.test_data, fs)

        region_col = self.extract_column(result, "region")
        result_col = self.extract_column(result, feature_name)
        result_map = _build_result_map(region_col, result_col)
        for region, value in expected.items():
            assert result_map[region] == value, f"region={region}"

    # -- Null edge case tests ------------------------------------------------

    @pytest.mark.parametrize(
        ("agg_type", "needs_skip"),
        ALL_NULL_COLUMN_AGG_CASES,
        ids=[case[0] for case in ALL_NULL_COLUMN_AGG_CASES],
    )
    def test_all_null_column_per_group(self, agg_type: str, needs_skip: bool) -> None:
        """NullPolicy.SKIP: score is all-null, so each group aggregates to None."""
        if needs_skip:
            self._skip_if_unsupported(agg_type)
        feature_name = f"score__{agg_type}_agg"
        fs = make_feature_set(feature_name, ["region"])
        result = calculate_with(self.implementation_class(), self.test_data, fs)

        result_col = self.extract_column(result, feature_name)
        assert all(v is None for v in result_col)

    def test_all_null_column_count_per_group(self) -> None:
        """score is all-null. Count per group should be 0."""
        fs = make_feature_set("score__count_agg", ["region"])
        result = calculate_with(self.implementation_class(), self.test_data, fs)

        result_col = self.extract_column(result, "score__count_agg")
        assert all(v == 0 for v in result_col)

    def test_all_null_column_nunique_per_group(self) -> None:
        """score is all-null. Nunique per group should be 0 (no distinct non-null values).

        reference: count_distinct excludes nulls, returning 0.
        """
        self._skip_if_unsupported("nunique")
        fs = make_feature_set("score__nunique_agg", ["region"])
        result = calculate_with(self.implementation_class(), self.test_data, fs)

        result_col = self.extract_column(result, "score__nunique_agg")
        assert all(v == 0 for v in result_col)

    # -- Cross-framework null comparisons ------------------------------------

    def test_cross_framework_all_null_sum(self) -> None:
        """score sum aggregation must match reference."""
        self._compare_agg_with_reference("score__sum_agg", ["region"])

    def test_cross_framework_all_null_count(self) -> None:
        """score count aggregation must match reference."""
        self._compare_agg_with_reference("score__count_agg", ["region"])

    # -- Multi-key partition tests -------------------------------------------

    def test_multi_key_partition_sum(self) -> None:
        """Sum of value_int grouped by [region, category]."""
        fs = make_feature_set("value_int__sum_agg", ["region", "category"])
        result = calculate_with(self.implementation_class(), self.test_data, fs)

        region_col = self.extract_column(result, "region")
        category_col = self.extract_column(result, "category")
        result_col = self.extract_column(result, "value_int__sum_agg")
        result_map = {(region_col[i], category_col[i]): result_col[i] for i in range(len(region_col))}

        assert result_map[("A", "X")] == 10  # [10, 0]
        assert result_map[("A", "Y")] == 15  # [-5, 20]
        assert result_map[("B", "X")] == 60  # [None, 60]
        assert result_map[("B", "Y")] == 50  # [50]
        assert result_map[("B", None)] == 30  # [30]

    def test_multi_key_partition_count(self) -> None:
        """Count of non-null value_int grouped by [region, category]."""
        fs = make_feature_set("value_int__count_agg", ["region", "category"])
        result = calculate_with(self.implementation_class(), self.test_data, fs)

        region_col = self.extract_column(result, "region")
        category_col = self.extract_column(result, "category")
        result_col = self.extract_column(result, "value_int__count_agg")
        result_map = {(region_col[i], category_col[i]): result_col[i] for i in range(len(region_col))}

        assert result_map[("A", "X")] == 2
        assert result_map[("A", "Y")] == 2
        assert result_map[("B", "X")] == 1  # row 4 is null

    def test_multi_key_float_avg(self) -> None:
        """Avg of value_float grouped by [region, category]."""
        fs = make_feature_set("value_float__avg_agg", ["region", "category"])
        result = calculate_with(self.implementation_class(), self.test_data, fs)

        region_col = self.extract_column(result, "region")
        category_col = self.extract_column(result, "category")
        result_col = self.extract_column(result, "value_float__avg_agg")
        result_map = {(region_col[i], category_col[i]): result_col[i] for i in range(len(region_col))}

        # A/X: [1.5, None] -> avg = 1.5
        assert result_map[("A", "X")] == pytest.approx(1.5, rel=1e-6)
        # A/Y: [2.5, 0.0] -> avg = 1.25
        assert result_map[("A", "Y")] == pytest.approx(1.25, rel=1e-6)

    def _build_multi_key_map(self, result: Any, feature_name: str) -> dict[tuple[Any, ...], Any]:
        """Build a {(region, category): value} map from a multi-key aggregation result."""
        region_col = self.extract_column(result, "region")
        category_col = self.extract_column(result, "category")
        result_col = self.extract_column(result, feature_name)
        return {(region_col[i], category_col[i]): result_col[i] for i in range(len(region_col))}

    def test_multi_key_partition_median(self) -> None:
        """Median of value_int grouped by [region, category]."""
        self._skip_if_unsupported("median")
        fs = make_feature_set("value_int__median_agg", ["region", "category"])
        result = calculate_with(self.implementation_class(), self.test_data, fs)
        result_map = self._build_multi_key_map(result, "value_int__median_agg")

        # (A,X): [10, 0] -> median = 5.0
        assert result_map[("A", "X")] == pytest.approx(5.0, rel=1e-6)
        # (A,Y): [-5, 20] -> median = 7.5
        assert result_map[("A", "Y")] == pytest.approx(7.5, rel=1e-6)
        # (C,Y): [15, 40] -> median = 27.5
        assert result_map[("C", "Y")] == pytest.approx(27.5, rel=1e-6)
        # Single-value groups
        assert result_map[("B", "Y")] == pytest.approx(50.0, rel=1e-6)
        assert result_map[("C", "X")] == pytest.approx(15.0, rel=1e-6)

    def test_multi_key_partition_std(self) -> None:
        """Population std of value_int grouped by [region, category].

        Only groups with >= 2 non-null values are checked. Single-value
        groups produce 0 (population std) but the assertion is kept
        to groups where the result is non-trivial.
        """
        self._skip_if_unsupported("std")
        fs = make_feature_set("value_int__std_agg", ["region", "category"])
        result = calculate_with(self.implementation_class(), self.test_data, fs)
        result_map = self._build_multi_key_map(result, "value_int__std_agg")

        # (A,X): [10, 0] -> pop std = 5.0
        assert result_map[("A", "X")] == pytest.approx(5.0, rel=1e-6)
        # (A,Y): [-5, 20] -> pop std = 12.5
        assert result_map[("A", "Y")] == pytest.approx(12.5, rel=1e-6)
        # (C,Y): [15, 40] -> pop std = 12.5
        assert result_map[("C", "Y")] == pytest.approx(12.5, rel=1e-6)

    def test_multi_key_partition_var(self) -> None:
        """Population variance of value_int grouped by [region, category]."""
        self._skip_if_unsupported("var")
        fs = make_feature_set("value_int__var_agg", ["region", "category"])
        result = calculate_with(self.implementation_class(), self.test_data, fs)
        result_map = self._build_multi_key_map(result, "value_int__var_agg")

        # (A,X): [10, 0] -> pop var = 25.0
        assert result_map[("A", "X")] == pytest.approx(25.0, rel=1e-6)
        # (A,Y): [-5, 20] -> pop var = 156.25
        assert result_map[("A", "Y")] == pytest.approx(156.25, rel=1e-6)
        # (C,Y): [15, 40] -> pop var = 156.25
        assert result_map[("C", "Y")] == pytest.approx(156.25, rel=1e-6)

    def test_multi_key_partition_nunique(self) -> None:
        """Nunique of value_int grouped by [region, category]."""
        self._skip_if_unsupported("nunique")
        fs = make_feature_set("value_int__nunique_agg", ["region", "category"])
        result = calculate_with(self.implementation_class(), self.test_data, fs)
        result_map = self._build_multi_key_map(result, "value_int__nunique_agg")

        assert result_map[("A", "X")] == 2  # {10, 0}
        assert result_map[("A", "Y")] == 2  # {-5, 20}
        assert result_map[("B", "X")] == 1  # {60} (null excluded)
        assert result_map[("B", "Y")] == 1  # {50}
        assert result_map[("C", "Y")] == 2  # {15, 40}
        assert result_map[("C", "X")] == 1  # {15}

    def test_multi_key_partition_mode(self) -> None:
        """Mode of value_int grouped by [region, category].

        reference: on ties, picks the first-encountered value.
        """
        self._skip_if_unsupported("mode")
        fs = make_feature_set("value_int__mode_agg", ["region", "category"])
        result = calculate_with(self.implementation_class(), self.test_data, fs)
        result_map = self._build_multi_key_map(result, "value_int__mode_agg")

        assert result_map[("A", "X")] == 10
        assert result_map[("A", "Y")] == -5
        assert result_map[("B", "X")] == 60
        assert result_map[("B", "Y")] == 50
        assert result_map[("B", None)] == 30
        assert result_map[("C", "X")] == 15
        assert result_map[("C", "Y")] == 15
        assert result_map[(None, "X")] == -10

    def test_multi_key_partition_first(self) -> None:
        """First value of value_int grouped by [region, category] (insertion order).

        The reference skips nulls: (B,X) has [None, 60], first non-null = 60.
        """
        self._skip_if_unsupported("first")
        fs = make_feature_set("value_int__first_agg", ["region", "category"])
        result = calculate_with(self.implementation_class(), self.test_data, fs)
        result_map = self._build_multi_key_map(result, "value_int__first_agg")

        assert result_map[("A", "X")] == 10
        assert result_map[("A", "Y")] == -5
        assert result_map[("B", "X")] == 60
        assert result_map[("B", "Y")] == 50
        assert result_map[("B", None)] == 30
        assert result_map[("C", "Y")] == 15
        assert result_map[("C", "X")] == 15
        assert result_map[(None, "X")] == -10

    def test_multi_key_partition_last(self) -> None:
        """Last value of value_int grouped by [region, category] (insertion order).

        No multi-key group has a trailing null, so all frameworks agree.
        """
        self._skip_if_unsupported("last")
        fs = make_feature_set("value_int__last_agg", ["region", "category"])
        result = calculate_with(self.implementation_class(), self.test_data, fs)
        result_map = self._build_multi_key_map(result, "value_int__last_agg")

        assert result_map[("A", "X")] == 0
        assert result_map[("A", "Y")] == 20
        assert result_map[("B", "X")] == 60
        assert result_map[("B", "Y")] == 50
        assert result_map[("B", None)] == 30
        assert result_map[("C", "Y")] == 40
        assert result_map[("C", "X")] == 15
        assert result_map[(None, "X")] == -10

    def test_first_keeps_leading_nan(self) -> None:
        """The reference `first` keeps a leading NaN; a backend declaring `first` NaN-divergent skips it."""
        self._skip_if_unsupported("first")
        nan = float("nan")
        table = TypedTestData({"grp": (DataType.STRING, ["a", "a"]), "val": (DataType.DOUBLE, [nan, 1.0])})
        feature_name = "val__first_agg"
        fs = make_feature_set(feature_name, ["grp"])

        result = calculate_with(self.implementation_class(), self.create_test_data(table), fs)
        actual = _build_result_map(self.extract_column(result, "grp"), self.extract_column(result, feature_name))
        expected = {"a": 1.0 if "first" in self.nan_divergent_agg_types() else nan}
        assert actual == pytest.approx(expected, nan_ok=True)

    # -- Unsupported operation raises ----------------------------------------

    def test_unsupported_aggregation_type_raises(self) -> None:
        """Calling calculate_feature with an unknown aggregation type should raise."""
        from mloda.provider import FeatureSet
        from mloda.user import Feature, Options

        feature = Feature(
            "value_int__evil_type_agg",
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

    # -- Mask (conditional aggregation) tests ----------------------------------

    def test_mask_sum_agg_equal(self) -> None:
        """Sum of value_int where category='X', grouped by region."""
        fs = make_feature_set("value_int__sum_agg", ["region"], mask=("category", "equal", "X"))
        result = calculate_with(self.implementation_class(), self.test_data, fs)
        assert self.get_row_count(result) == 4
        result_col = self.extract_column(result, "value_int__sum_agg")
        result_map = _build_result_map(self.extract_column(result, "region"), result_col)
        assert result_map["A"] == 10
        assert result_map["B"] == 60
        assert result_map["C"] == 15
        assert result_map[None] == -10

    def test_mask_count_agg_equal(self) -> None:
        """Count of non-null value_int where category='X', grouped by region."""
        fs = make_feature_set("value_int__count_agg", ["region"], mask=("category", "equal", "X"))
        result = calculate_with(self.implementation_class(), self.test_data, fs)
        assert self.get_row_count(result) == 4
        result_col = self.extract_column(result, "value_int__count_agg")
        result_map = _build_result_map(self.extract_column(result, "region"), result_col)
        assert result_map["A"] == 2
        assert result_map["B"] == 1
        assert result_map["C"] == 1
        assert result_map[None] == 1

    def test_mask_multiple_conditions_agg(self) -> None:
        """Sum with AND-combined mask: category='X' AND value_int >= 10."""
        fs = make_feature_set(
            "value_int__sum_agg",
            ["region"],
            mask=[("category", "equal", "X"), ("value_int", "greater_equal", 10)],
        )
        result = calculate_with(self.implementation_class(), self.test_data, fs)
        assert self.get_row_count(result) == 4
        result_col = self.extract_column(result, "value_int__sum_agg")
        # A: only row 0 (10) -> 10, B: only row 7 (60) -> 60, C: only row 9 (15) -> 15, None: row 11 (-10<10) -> None
        result_pairs = sorted(
            zip(self.extract_column(result, "region"), result_col),
            key=lambda x: (x[0] is None, x[0] or ""),
        )
        assert result_pairs[0] == ("A", 10)
        assert result_pairs[1] == ("B", 60)
        assert result_pairs[2] == ("C", 15)
        assert result_pairs[3][0] is None
        assert result_pairs[3][1] is None

    def test_mask_is_in_agg(self) -> None:
        """Sum of value_int where region is_in ['A', 'C'], grouped by region."""
        fs = make_feature_set("value_int__sum_agg", ["region"], mask=("region", "is_in", ["A", "C"]))
        result = calculate_with(self.implementation_class(), self.test_data, fs)
        assert self.get_row_count(result) == 4
        result_col = self.extract_column(result, "value_int__sum_agg")
        result_map = _build_result_map(self.extract_column(result, "region"), result_col)
        assert result_map["A"] == 25  # All A rows match
        assert result_map["C"] == 70  # All C rows match
        assert result_map["B"] is None  # No B rows match
        assert result_map[None] is None  # None group doesn't match

    def test_mask_fully_masked_agg(self) -> None:
        """All rows masked out (category='Z') should produce None for every group."""
        fs = make_feature_set("value_int__sum_agg", ["region"], mask=("category", "equal", "Z"))
        result = calculate_with(self.implementation_class(), self.test_data, fs)
        assert self.get_row_count(result) == 4
        result_col = self.extract_column(result, "value_int__sum_agg")
        assert all(v is None for v in result_col)

    def test_mask_greater_than_agg(self) -> None:
        """Sum of value_int where value_int > 10, grouped by region."""
        fs = make_feature_set("value_int__sum_agg", ["region"], mask=("value_int", "greater_than", 10))
        result = calculate_with(self.implementation_class(), self.test_data, fs)
        assert self.get_row_count(result) == 4
        result_col = self.extract_column(result, "value_int__sum_agg")
        result_map = _build_result_map(self.extract_column(result, "region"), result_col)
        assert result_map["A"] == 20  # Only [20] > 10
        assert result_map["B"] == 140  # [50, 30, 60] > 10
        assert result_map["C"] == 70  # [15, 15, 40] > 10
        assert result_map[None] is None  # [-10] not > 10

    def test_mask_mode_agg_equal(self) -> None:
        """Mode of value_int where category='X', grouped by region."""
        self._skip_if_unsupported("mode")
        fs = make_feature_set("value_int__mode_agg", ["region"], mask=("category", "equal", "X"))
        result = calculate_with(self.implementation_class(), self.test_data, fs)
        assert self.get_row_count(result) == 4
        result_col = self.extract_column(result, "value_int__mode_agg")
        result_map = _build_result_map(self.extract_column(result, "region"), result_col)
        assert result_map["A"] == 10
        assert result_map["B"] == 60
        assert result_map["C"] == 15
        assert result_map[None] == -10

    # -- Signed-zero partition keys -------------------------------------------

    def test_signed_zero_partition_keys(self) -> None:
        """Partition keys 0.0 and -0.0: the reference and most backends merge them into one group."""
        table = TypedTestData({"k": (DataType.DOUBLE, [0.0, -0.0, -0.0]), "v": (DataType.INT64, [1, 2, 3])})
        feature_name = "v__count_agg"
        fs = make_feature_set(feature_name, ["k"])

        result = calculate_with(self.implementation_class(), self.create_test_data(table), fs)
        result_counts = sorted(self.extract_column(result, feature_name))
        row_count = self.get_row_count(result)
        if self.merges_signed_zero_keys():
            assert row_count == 1, f"expected one merged group, got {row_count} rows"
            assert result_counts == [3]
        else:
            assert row_count == 2, f"expected two split groups, got {row_count} rows"
            assert result_counts == [1, 2]
            signs = sorted(math.copysign(1, v) for v in self.extract_column(result, "k"))
            assert signs == [-1.0, 1.0]

    def test_signed_zero_nunique_values(self) -> None:
        """nunique over 0.0 and -0.0 values: the reference and merging backends count 1, PyArrow counts 2."""
        self._skip_if_unsupported("nunique")
        table = TypedTestData({"k": (DataType.STRING, ["a", "a", "a"]), "v": (DataType.DOUBLE, [0.0, -0.0, -0.0])})
        feature_name = "v__nunique_agg"
        fs = make_feature_set(feature_name, ["k"])

        result = calculate_with(self.implementation_class(), self.create_test_data(table), fs)
        expected = 1 if self.merges_signed_zero_keys() else 2
        assert self.extract_column(result, feature_name) == [expected]
