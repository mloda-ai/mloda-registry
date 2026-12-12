"""Shared test base class, data, and helpers for rank tests.

Expected values are computed from the canonical 12-row dataset in
DataOperationsTestDataCreator, partitioned by the 'region' column and
ordered by 'value_int'.

Group compositions (ordered by value_int, nulls last):
  A: [-5, 0, 10, 20]  (rows 1, 2, 0, 3)
  B: [30, 50, 60, None] (rows 6, 5, 7, 4)  -- null last
  C: [15, 15, 40]      (rows 8, 9, 10)     -- tie at 15
  None: [-10]           (row 11)

The ``RankTestBase`` class provides concrete test methods
that any framework implementation inherits by subclassing and implementing
the abstract adapter methods from ``DataOpsTestBase``.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import TYPE_CHECKING, Any, Callable

import pytest
from mloda.provider import FeatureSet
from mloda.user import DataType

from mloda.testing.feature_groups.data_operations.base import DataOpsTestBase, declares_nan_as_null, divergent_subtypes
from mloda.testing.feature_groups.data_operations.helpers import (
    arrow_table_of,
    calculate_with,
    make_feature_set,
)
from mloda.testing.feature_groups.data_operations.helpers import extract_column as _extract_column
from mloda.testing.feature_groups.data_operations.mixins.input_validation import (
    InputValidationCase,
    InputValidationTestMixin,
)
from mloda.testing.feature_groups.data_operations.mixins.output_contract import OutputContractTestMixin
from mloda.testing.feature_groups.data_operations.mixins.pinned_rows import PinnedRowTestMixin
from mloda.testing.feature_groups.data_operations.mixins.result_type import ResultTypeTestMixin, name_bound_case_ids
from mloda.testing.feature_groups.data_operations.pinning import PinningTable
from mloda.testing.feature_groups.data_operations.row_preserving.rank.pinning_rows import RANK_PINNING
from mloda.testing.feature_groups.data_operations.tie_layouts import TIE_LONG, TIE_SMALL
from mloda.testing.typed_data import TypedTestData

if TYPE_CHECKING:
    import pyarrow as pa

# ---------------------------------------------------------------------------
# Expected values (module-level constants)
# ---------------------------------------------------------------------------
# Row order in the 12-row dataset (by index):
#   region:    [A,  A,  A,  A,  B,    B,  B,  B,  C,  C,  C,  None]
#   value_int: [10, -5, 0,  20, None, 50, 30, 60, 15, 15, 40, -10]
#
# Within each partition, ordered by value_int ASC (nulls last):
#   A: -5(1), 0(2), 10(3), 20(4)   => row indices 1, 2, 0, 3
#   B: 30(6), 50(5), 60(7), None(4) => row indices 6, 5, 7, 4
#   C: 15(8), 15(9), 40(10)         => row indices 8, 9, 10
#   None: -10(11)                    => row index 11

# row_number: unique sequential (1-based), ties broken by insertion order
EXPECTED_ROW_NUMBER = [3, 1, 2, 4, 4, 2, 1, 3, 1, 2, 3, 1]

# rank: same rank for ties, gaps after
EXPECTED_RANK = [3, 1, 2, 4, 4, 2, 1, 3, 1, 1, 3, 1]

# dense_rank: same rank for ties, no gaps
EXPECTED_DENSE_RANK = [3, 1, 2, 4, 4, 2, 1, 3, 1, 1, 2, 1]

# top_3: ROW_NUMBER() OVER (PARTITION BY region ORDER BY value_int DESC NULLS LAST) <= 3
# Returns boolean: True if row is in the top 3 by value_int within its partition.
#   A (DESC): 20, 10, 0, -5 => top 3 = {20, 10, 0}
#   B (DESC): 60, 50, 30, None => top 3 = {60, 50, 30}
#   C (DESC): 40, 15, 15 => all 3 qualify
#   None: -10 => qualifies (N >= group_size)
EXPECTED_TOP_3 = [True, False, True, True, False, True, True, True, True, True, True, True]

# bottom_2: ROW_NUMBER() OVER (PARTITION BY region ORDER BY value_int ASC NULLS LAST) <= 2
# Returns boolean: True if row is in the bottom 2 by value_int within its partition.
#   A (ASC): -5, 0, 10, 20 => bottom 2 = {-5, 0}
#   B (ASC): 30, 50, 60, None => bottom 2 = {30, 50}
#   C (ASC): 15, 15, 40 => bottom 2 = {15, 15}
#   None: -10 => qualifies (N >= group_size)
EXPECTED_BOTTOM_2 = [False, True, True, False, False, True, True, False, True, True, False, True]

# None/NaN mixed in order_by (grp: [1, 1, 1, 1], val: [None, NaN, None, 1.0]).
# Not in the canonical fixture because backends genuinely disagree: "apart" ranks
# NaN and None as two nulls-last tiers (NaN before None), "tied" ranks them as one run.
# dense_rank matches rank here (three distinct tiers: 1.0, NaN, None).
EXPECTED_NONE_NAN_RANK_APART = [3, 2, 3, 1]
EXPECTED_NONE_NAN_RANK_TIED = [2, 2, 2, 1]
EXPECTED_NONE_NAN_PERCENT_RANK_APART = [2 / 3, 1 / 3, 2 / 3, 0.0]
EXPECTED_NONE_NAN_PERCENT_RANK_TIED = [1 / 3, 1 / 3, 1 / 3, 0.0]


# ---------------------------------------------------------------------------
# Reusable test base class
# ---------------------------------------------------------------------------


class RankTestBase(
    PinnedRowTestMixin, InputValidationTestMixin, OutputContractTestMixin, ResultTypeTestMixin, DataOpsTestBase
):
    """Abstract base class for rank framework tests.

    Subclasses implement the abstract adapter methods from ``DataOpsTestBase``
    to wire up their framework, then inherit concrete test methods for free.
    """

    @classmethod
    def pinning_table(cls) -> PinningTable:
        return RANK_PINNING

    @classmethod
    def pinned_divergences(cls) -> Mapping[str, Mapping[str, list[Any]]]:
        pins: dict[str, Mapping[str, list[Any]]] = {}
        if cls.framework_nan_is_null() or declares_nan_as_null(
            cls.implementation_class(), frozenset({"rank", "dense_rank"})
        ):
            # NaN and None tie in order_by (the framework holds NaN as null, or the operation declares it;
            # row_number and top_N follow).
            pins["3-order_tiers-o__row_number_ranked"] = {"o__row_number_ranked": [2, 3, 1]}
            pins["4-order_tiers-o__rank_ranked"] = {"o__rank_ranked": [2, 1, 2, 2, 2]}
            pins["5-order_tiers-o__dense_rank_ranked"] = {"o__dense_rank_ranked": [2, 1, 2, 2, 2]}
            pins["17-top_bottom-o__top_2_ranked"] = {"o__top_2_ranked": [True, False, True]}
        if cls.framework_nan_is_null():
            # NaN and None partition keys merge, so row_number crosses the reference partition boundary.
            pins.update(
                cls.served_pins({"20-partition_keys-o__row_number_ranked": {"o__row_number_ranked": [3, 4, 1, 2]}})
            )
        return pins

    # -- OutputContractTestMixin configuration ----------------------------------

    def output_contract_feature_set(self) -> FeatureSet:
        return make_feature_set("value_int__row_number_ranked", ["region"], "value_int")

    ALL_RANK_TYPES = {"row_number", "rank", "dense_rank", "percent_rank", "ntile", "top", "bottom"}

    # -- ResultTypeTestMixin configuration --------------------------------------

    @classmethod
    def result_type_twin_free_ids(cls) -> frozenset[str]:
        """Name-bound cases: the feature name fixes the op, so there is no second option set."""
        return name_bound_case_ids(cls.result_type_cases())

    @classmethod
    def result_type_cases(cls) -> dict[str, FeatureSet]:
        names = {
            "row_number": "value_float__row_number_ranked",
            "rank": "value_float__rank_ranked",
            "dense_rank": "value_float__dense_rank_ranked",
            "percent_rank": "value_float__percent_rank_ranked",
            "ntile": "value_float__ntile_4_ranked",
        }
        names.update({rank_type: f"value_float__{rank_type}_2_ranked" for rank_type in cls._UNTYPED_RANK_TYPES})
        cases = {rank_type: make_feature_set(name, ["region"], "value_int") for rank_type, name in names.items()}
        cases["options"] = make_feature_set(
            "ranked", ["region"], "value_int", rank_type="rank", in_features="value_float"
        )
        return cases

    _UNTYPED_RANK_TYPES = ("bottom", "top")

    @classmethod
    def untyped_result_type_ids(cls) -> frozenset[str]:
        return frozenset(cls._UNTYPED_RANK_TYPES)

    # -- InputValidationTestMixin configuration ---------------------------------

    @classmethod
    def input_validation_cases(cls) -> dict[str, Any]:
        return {
            "multi_column_in_features": InputValidationCase(
                "bad_multi",
                {
                    "rank_type": "row_number",
                    "in_features": ["value_int", "value_float"],
                    "partition_by": ["region"],
                    "order_by": "value_int",
                },
                "at most 1",
            ),
            # rank never reads its source column, so there is nothing to reject here.
            "missing_source_column": None,
            "empty_partition_by": InputValidationCase(
                "value_int__row_number_ranked",
                {"partition_by": [], "order_by": "value_int"},
                "non-empty partition_by",
            ),
            "missing_partition_by_column": InputValidationCase(
                "value_int__row_number_ranked",
                {"partition_by": ["no_such_col"], "order_by": "value_int"},
                "partition_by 'no_such_col' is not present",
            ),
            "missing_order_by_column": InputValidationCase(
                "value_int__row_number_ranked",
                {"partition_by": ["region"], "order_by": "no_such_col"},
                "order_by 'no_such_col' is not present",
            ),
        }

    @classmethod
    def supported_rank_types(cls) -> set[str]:
        """Subtypes the Implementation declares; the full set for a stub."""
        return cls.declared_supported(cls.ALL_RANK_TYPES)

    @classmethod
    def ranks_none_and_nan_apart(cls) -> bool:
        """Whether a None/NaN mix in order_by ranks as two tiers or one tie.

        The reference, PyArrow >= 25, DuckDB and Polars rank NaN and None as two
        nulls-last tiers (NaN before None). A framework that holds NaN as null, or an implementation
        that declares ``rank``, ``dense_rank`` or ``percent_rank`` in its ``divergences``, ties them into one run.
        """
        if cls.framework_nan_is_null():
            return False
        return not {"rank", "dense_rank", "percent_rank"} & divergent_subtypes(cls.implementation_class())

    # -- Reference implementation override --------------------------------------------

    @classmethod
    def reference_calculate(cls, table: pa.Table, features: Any) -> Any:
        """Run the PyArrow-backed reference function on the canonical table."""
        from mloda.testing.feature_groups.data_operations.row_preserving.rank.reference import reference_rank

        return reference_rank(cls.feature_group_class(), table, features)

    # -- Concrete test methods (inherited for free) --------------------------

    def test_row_number_ranked(self) -> None:
        """Row number of value_int partitioned by region, ordered by value_int."""
        fs = make_feature_set("value_int__row_number_ranked", ["region"], "value_int")
        result = calculate_with(self.implementation_class(), self.test_data, fs)

        assert isinstance(result, self.get_expected_type())
        assert self.get_row_count(result) == 12

        result_col = self.extract_column(result, "value_int__row_number_ranked")
        assert result_col == EXPECTED_ROW_NUMBER

    def test_rank_ranked(self) -> None:
        """Standard rank of value_int partitioned by region, ordered by value_int."""
        fs = make_feature_set("value_int__rank_ranked", ["region"], "value_int")
        result = calculate_with(self.implementation_class(), self.test_data, fs)

        assert isinstance(result, self.get_expected_type())
        assert self.get_row_count(result) == 12

        result_col = self.extract_column(result, "value_int__rank_ranked")
        assert result_col == EXPECTED_RANK

    def test_dense_rank_ranked(self) -> None:
        """Dense rank of value_int partitioned by region, ordered by value_int."""
        fs = make_feature_set("value_int__dense_rank_ranked", ["region"], "value_int")
        result = calculate_with(self.implementation_class(), self.test_data, fs)

        assert isinstance(result, self.get_expected_type())
        assert self.get_row_count(result) == 12

        result_col = self.extract_column(result, "value_int__dense_rank_ranked")
        assert result_col == EXPECTED_DENSE_RANK

    def test_percent_rank_ranked(self) -> None:
        """Percent rank of value_int partitioned by region, ordered by value_int."""
        self._skip_if_unsupported("percent_rank")
        fs = make_feature_set("value_int__percent_rank_ranked", ["region"], "value_int")
        result = calculate_with(self.implementation_class(), self.test_data, fs)

        assert isinstance(result, self.get_expected_type())
        assert self.get_row_count(result) == 12

        result_col = self.extract_column(result, "value_int__percent_rank_ranked")
        # A: 4 rows => (rank-1)/(4-1): [-5=>0/3=0.0, 0=>1/3, 10=>2/3, 20=>3/3=1.0]
        assert result_col[0] == pytest.approx(2 / 3, rel=1e-6)  # row 0: value 10, rank 3
        assert result_col[1] == pytest.approx(0.0, rel=1e-6)  # row 1: value -5, rank 1
        assert result_col[2] == pytest.approx(1 / 3, rel=1e-6)  # row 2: value 0, rank 2
        assert result_col[3] == pytest.approx(1.0, rel=1e-6)  # row 3: value 20, rank 4
        # None group: single row => percent_rank = 0.0
        assert result_col[11] == pytest.approx(0.0, rel=1e-6)

    def test_ntile_ranked(self) -> None:
        """Ntile_2 of value_int partitioned by region, ordered by value_int."""
        fs = make_feature_set("value_int__ntile_2_ranked", ["region"], "value_int")
        result = calculate_with(self.implementation_class(), self.test_data, fs)

        assert isinstance(result, self.get_expected_type())
        assert self.get_row_count(result) == 12

        result_col = self.extract_column(result, "value_int__ntile_2_ranked")
        # A: 4 rows, ntile(2) => [1,1,2,2] ordered by value
        # row 0 (value 10, rank 3) => bucket 2
        # row 1 (value -5, rank 1) => bucket 1
        # row 2 (value 0, rank 2) => bucket 1
        # row 3 (value 20, rank 4) => bucket 2
        assert result_col[0] == 2
        assert result_col[1] == 1
        assert result_col[2] == 1
        assert result_col[3] == 2
        # None group: 1 row, ntile(2) => 1
        assert result_col[11] == 1

    def test_top_n_ranked(self) -> None:
        """Top 3 of value_int partitioned by region, ordered by value_int."""
        fs = make_feature_set("value_int__top_3_ranked", ["region"], "value_int")
        result = calculate_with(self.implementation_class(), self.test_data, fs)

        assert isinstance(result, self.get_expected_type())
        assert self.get_row_count(result) == 12

        result_col = self.extract_column(result, "value_int__top_3_ranked")
        assert result_col == EXPECTED_TOP_3

    def test_bottom_n_ranked(self) -> None:
        """Bottom 2 of value_int partitioned by region, ordered by value_int."""
        fs = make_feature_set("value_int__bottom_2_ranked", ["region"], "value_int")
        result = calculate_with(self.implementation_class(), self.test_data, fs)

        assert isinstance(result, self.get_expected_type())
        assert self.get_row_count(result) == 12

        result_col = self.extract_column(result, "value_int__bottom_2_ranked")
        assert result_col == EXPECTED_BOTTOM_2

    def test_null_policy_nulls_last(self) -> None:
        """NullPolicy.NULLS_LAST: null values in order_by column rank last."""
        fs = make_feature_set("value_int__row_number_ranked", ["region"], "value_int")
        result = calculate_with(self.implementation_class(), self.test_data, fs)

        result_col = self.extract_column(result, "value_int__row_number_ranked")
        # Row 4 has value_int=None in group B. It should rank last (4).
        assert result_col[4] == 4

    # -- Edge case tests ------------------------------------------------------

    def test_ntile_1_all_bucket_1(self) -> None:
        """Ntile_1: every row gets bucket 1."""
        fs = make_feature_set("value_int__ntile_1_ranked", ["region"], "value_int")
        result = calculate_with(self.implementation_class(), self.test_data, fs)

        result_col = self.extract_column(result, "value_int__ntile_1_ranked")
        assert all(v == 1 for v in result_col)

    def test_ntile_n_exceeds_group_size(self) -> None:
        """Ntile_10 on groups smaller than 10: all buckets in 1..10, all unique per group."""
        fs = make_feature_set("value_int__ntile_10_ranked", ["region"], "value_int")
        result = calculate_with(self.implementation_class(), self.test_data, fs)

        region_col = self.extract_column(result, "region")
        result_col = self.extract_column(result, "value_int__ntile_10_ranked")

        # Group by region and check bucket values
        groups: dict[Any, list[int]] = {}
        for region, bucket in zip(region_col, result_col):
            groups.setdefault(region, []).append(bucket)

        for region, buckets in groups.items():
            # All buckets must be in range 1..10
            assert all(1 <= b <= 10 for b in buckets), f"region={region}: buckets out of range: {buckets}"
            # Each row in the group gets a distinct bucket
            assert len(set(buckets)) == len(buckets), f"region={region}: expected unique buckets, got {buckets}"

    def test_rank_all_ties(self) -> None:
        """Group C has two tied values (15, 15). Rank and dense_rank must agree on those rows."""
        fs = make_feature_set("value_int__rank_ranked", ["region"], "value_int")
        result = calculate_with(self.implementation_class(), self.test_data, fs)

        result_col = self.extract_column(result, "value_int__rank_ranked")
        # Rows 8 and 9 are both value_int=15 in group C: both get rank 1
        assert result_col[8] == 1
        assert result_col[9] == 1

    def test_top_n_exceeds_group_size(self) -> None:
        """Top 10 on groups smaller than 10: all rows are True."""
        fs = make_feature_set("value_int__top_10_ranked", ["region"], "value_int")
        result = calculate_with(self.implementation_class(), self.test_data, fs)

        result_col = self.extract_column(result, "value_int__top_10_ranked")
        assert all(v is True for v in result_col)

    def test_bottom_n_exceeds_group_size(self) -> None:
        """Bottom 10 on groups smaller than 10: all rows are True."""
        fs = make_feature_set("value_int__bottom_10_ranked", ["region"], "value_int")
        result = calculate_with(self.implementation_class(), self.test_data, fs)

        result_col = self.extract_column(result, "value_int__bottom_10_ranked")
        assert all(v is True for v in result_col)

    def test_top_1_selects_maximum(self) -> None:
        """Top 1: only the row with the highest value in each partition is True."""
        fs = make_feature_set("value_int__top_1_ranked", ["region"], "value_int")
        result = calculate_with(self.implementation_class(), self.test_data, fs)

        result_col = self.extract_column(result, "value_int__top_1_ranked")
        # A: max=20 at row 3 -> True, rest False
        assert result_col[3] is True
        assert result_col[0] is False  # val=10
        assert result_col[1] is False  # val=-5
        # B: max=60 at row 7 -> True
        assert result_col[7] is True
        assert result_col[6] is False  # val=30
        # None group: single row -> True
        assert result_col[11] is True

    # -- Cross-framework comparison (matches reference) --------------

    @pytest.mark.parametrize(
        ("feature_name", "skip_rank_type", "use_approx"),
        [
            pytest.param("value_int__row_number_ranked", None, False, id="row_number"),
            pytest.param("value_int__rank_ranked", None, False, id="rank"),
            pytest.param("value_int__dense_rank_ranked", None, False, id="dense_rank"),
            # percent_rank is fractional, so it is compared approximately and only
            # on frameworks that support it.
            pytest.param("value_int__percent_rank_ranked", "percent_rank", True, id="percent_rank"),
            pytest.param("value_int__ntile_2_ranked", None, False, id="ntile"),
            pytest.param("value_int__top_3_ranked", None, False, id="top_n"),
            pytest.param("value_int__bottom_2_ranked", None, False, id="bottom_n"),
        ],
    )
    def test_cross_framework(self, feature_name: str, skip_rank_type: str | None, use_approx: bool) -> None:
        if skip_rank_type is not None:
            self._skip_if_unsupported(skip_rank_type)
        self._compare_with_reference(feature_name, partition_by=["region"], order_by="value_int", use_approx=use_approx)

    @pytest.mark.parametrize(
        "g,t,rank_type,expected",
        [
            pytest.param(*TIE_LONG[:2], "row_number", list(range(1, 26)), id="long-row_number"),
            pytest.param(*TIE_LONG[:2], "ntile_5", [b for b in range(1, 6) for _ in range(5)], id="long-ntile_5"),
            pytest.param(*TIE_LONG[:2], "rank", [1] * 25, id="long-rank"),
            pytest.param(*TIE_SMALL[:2], "row_number", [2, 3, 1], id="small-row_number"),
            pytest.param(*TIE_SMALL[:2], "ntile_2", [1, 2, 1], id="small-ntile_2"),
        ],
    )
    def test_tied_order_matches_reference(
        self, g: list[str], t: list[int], rank_type: str, expected: list[int]
    ) -> None:
        """Tied order values keep input order for row_number and ntile; rank stays tied."""
        self._skip_if_unsupported(rank_type.split("_")[0] if rank_type.startswith("ntile") else rank_type)
        table = TypedTestData({"g": (DataType.STRING, g), "t": (DataType.INT64, t)})
        data = self.create_test_data(table)
        feature_name = f"t__{rank_type}_ranked"
        fs = make_feature_set(feature_name, ["g"], "t")
        result = calculate_with(self.implementation_class(), data, fs)

        result_col = self.extract_column(result, feature_name)
        assert result_col == expected
        ref = self.reference_calculate(arrow_table_of(table), fs)
        assert result_col == _extract_column(ref, feature_name)

    # -- All-null column tests -----------------------------------------------

    def test_all_null_column_row_number(self) -> None:
        """Row number on an all-null order_by column should still produce valid ranks."""
        table = TypedTestData(
            {"region": (DataType.STRING, ["A", "A", "A"]), "score": (DataType.INT64, [None, None, None])}
        )
        data = self.create_test_data(table)
        fs = make_feature_set("score__row_number_ranked", ["region"], "score")
        result = calculate_with(self.implementation_class(), data, fs)

        result_col = self.extract_column(result, "score__row_number_ranked")
        assert len(result_col) == 3
        # All values are null/tied, so row_number should assign 1, 2, 3
        assert sorted(result_col) == [1, 2, 3]

    def test_all_null_column_rank(self) -> None:
        """Rank on an all-null order_by column should assign rank 1 to all (all tied)."""
        table = TypedTestData(
            {"region": (DataType.STRING, ["A", "A", "A"]), "score": (DataType.INT64, [None, None, None])}
        )
        data = self.create_test_data(table)
        fs = make_feature_set("score__rank_ranked", ["region"], "score")
        result = calculate_with(self.implementation_class(), data, fs)

        result_col = self.extract_column(result, "score__rank_ranked")
        assert len(result_col) == 3
        # All nulls are tied, so all get rank 1
        assert all(v == 1 for v in result_col)

    # -- None/NaN order_by per-backend semantics -----------------------------
    # Not in the canonical cross-framework fixture because backends genuinely
    # disagree. The reference assertion pins "apart"; the
    # ``ranks_none_and_nan_apart`` hook pins each backend's own choice.

    def test_none_and_nan_order_by_rank(self) -> None:
        """Rank on a None/NaN order_by mix: apart or tied per backend."""
        reference_col, result_col = self._none_and_nan_order_by("rank")
        expected = EXPECTED_NONE_NAN_RANK_APART if self.ranks_none_and_nan_apart() else EXPECTED_NONE_NAN_RANK_TIED
        assert result_col == expected, f"backend: expected {expected!r}, got {result_col!r}"

        ref_col = reference_col()
        assert ref_col == EXPECTED_NONE_NAN_RANK_APART, f"reference: expected apart, got {ref_col!r}"

    def test_none_and_nan_order_by_dense_rank(self) -> None:
        """Dense rank on a None/NaN order_by mix: apart or tied per backend."""
        reference_col, result_col = self._none_and_nan_order_by("dense_rank")
        expected = EXPECTED_NONE_NAN_RANK_APART if self.ranks_none_and_nan_apart() else EXPECTED_NONE_NAN_RANK_TIED
        assert result_col == expected, f"backend: expected {expected!r}, got {result_col!r}"

        ref_col = reference_col()
        assert ref_col == EXPECTED_NONE_NAN_RANK_APART, f"reference: expected apart, got {ref_col!r}"

    def test_none_and_nan_order_by_percent_rank(self) -> None:
        """Percent rank on a None/NaN order_by mix: apart or tied per backend."""
        reference_col, result_col = self._none_and_nan_order_by("percent_rank")
        expected = (
            EXPECTED_NONE_NAN_PERCENT_RANK_APART
            if self.ranks_none_and_nan_apart()
            else EXPECTED_NONE_NAN_PERCENT_RANK_TIED
        )
        assert result_col == pytest.approx(expected), f"backend: expected {expected!r}, got {result_col!r}"

        ref_col = reference_col()
        assert ref_col == pytest.approx(EXPECTED_NONE_NAN_PERCENT_RANK_APART), (
            f"reference: expected apart, got {ref_col!r}"
        )

    # -- None/NaN partition keys ---------------------------------------------

    @pytest.mark.parametrize(
        ("rank_type", "subtype", "reference", "merged"),
        [
            pytest.param("row_number", "row_number", [1, 1, 2], [1, 2, 3], id="row_number"),
            pytest.param("rank", "rank", [1, 1, 2], [1, 2, 3], id="rank"),
            pytest.param("dense_rank", "dense_rank", [1, 1, 2], [1, 2, 3], id="dense_rank"),
            pytest.param("percent_rank", "percent_rank", [0.0, 0.0, 1.0], [0.0, 0.5, 1.0], id="percent_rank"),
            pytest.param("ntile_3", "ntile", [1, 1, 2], [1, 2, 3], id="ntile"),
            pytest.param("top_1", "top", [False, True, True], [False, False, True], id="top"),
            pytest.param("bottom_1", "bottom", [True, True, False], [True, False, False], id="bottom"),
        ],
    )
    def test_nan_and_none_partition_keys(
        self, rank_type: str, subtype: str, reference: list[Any], merged: list[Any]
    ) -> None:
        """Partition keys [None, NaN, None]: the reference keeps None and NaN apart, some backends merge them."""
        self._skip_if_unsupported(subtype)
        table = TypedTestData(
            {
                "k": (DataType.DOUBLE, [None, float("nan"), None]),
                "o": (DataType.INT64, [1, 2, 3]),
            }
        )
        feature_name = f"o__{rank_type}_ranked"
        fs = make_feature_set(feature_name, ["k"], "o")

        result = calculate_with(self.implementation_class(), self.create_test_data(table), fs)
        result_col = self.extract_column(result, feature_name)
        expected = merged if self.framework_nan_is_null() else reference
        approx = rank_type == "percent_rank"
        if approx:
            assert result_col == pytest.approx(expected), f"backend: expected {expected!r}, got {result_col!r}"
        else:
            assert result_col == expected, f"backend: expected {expected!r}, got {result_col!r}"

        ref_col = _extract_column(self.reference_calculate(arrow_table_of(table), fs), feature_name)
        if approx:
            assert ref_col == pytest.approx(reference), f"reference: expected {reference!r}, got {ref_col!r}"
        else:
            assert ref_col == reference, f"reference: expected {reference!r}, got {ref_col!r}"

    # -- Option-based config tests -------------------------------------------

    def test_option_based_row_number(self) -> None:
        """Option-based configuration (not string pattern) produces the same result."""
        from mloda.provider import FeatureSet
        from mloda.user import Feature, Options

        feature = Feature(
            "my_row_number",
            options=Options(
                context={
                    "rank_type": "row_number",
                    "in_features": "value_int",
                    "partition_by": ["region"],
                    "order_by": "value_int",
                }
            ),
        )
        fs = FeatureSet()
        fs.add(feature)
        result = calculate_with(self.implementation_class(), self.test_data, fs)

        result_col = self.extract_column(result, "my_row_number")
        assert result_col == EXPECTED_ROW_NUMBER

    def test_option_based_top_n(self) -> None:
        """Option-based top_N produces the same result as string pattern."""
        from mloda.provider import FeatureSet
        from mloda.user import Feature, Options

        feature = Feature(
            "my_top_3",
            options=Options(
                context={
                    "rank_type": "top_3",
                    "in_features": "value_int",
                    "partition_by": ["region"],
                    "order_by": "value_int",
                }
            ),
        )
        fs = FeatureSet()
        fs.add(feature)
        result = calculate_with(self.implementation_class(), self.test_data, fs)

        result_col = self.extract_column(result, "my_top_3")
        assert result_col == EXPECTED_TOP_3

    def test_unsupported_rank_type_raises(self) -> None:
        """Calling calculate_feature with an unknown rank type should raise."""
        from mloda.provider import FeatureSet
        from mloda.user import Feature, Options

        feature = Feature(
            "value_int__evil_type_ranked",
            options=Options(
                context={
                    "partition_by": ["region"],
                    "order_by": "value_int",
                }
            ),
        )
        fs = FeatureSet()
        fs.add(feature)
        with pytest.raises((ValueError, KeyError)):
            calculate_with(self.implementation_class(), self.test_data, fs)

    # -- Tier 3: Partition / order_by null tests ------------------------------

    def test_null_partition_key_rank(self) -> None:
        """Null in partition_by forms its own group. Row 11 has region=None."""
        fs = make_feature_set("value_int__row_number_ranked", ["region"], "value_int")
        result = calculate_with(self.implementation_class(), self.test_data, fs)

        result_col = self.extract_column(result, "value_int__row_number_ranked")
        # Row 11 has region=None, single row in its group -> row_number = 1
        assert result_col[11] == 1

    def test_multi_key_partition_rank(self) -> None:
        """Rank partitioned by [region, category] produces correct grouping."""
        fs = make_feature_set("value_int__row_number_ranked", ["region", "category"], "value_int")
        result = calculate_with(self.implementation_class(), self.test_data, fs)

        result_col = self.extract_column(result, "value_int__row_number_ranked")
        # Group A/X: values [10, 0] sorted -> [0, 10], row_number = [1, 2]
        #   row 2 (val 0): row_number = 1
        #   row 0 (val 10): row_number = 2
        assert result_col[2] == 1
        assert result_col[0] == 2

    def test_null_order_by_produces_valid_rank(self) -> None:
        """Null in order_by column should rank last (nulls last)."""
        table = TypedTestData(
            {
                "region": (DataType.STRING, ["A", "A", "A"]),
                "ts": (DataType.INT64, [None, 1, 2]),
                "value": (DataType.INT64, [100, 10, 20]),
            }
        )
        data = self.create_test_data(table)
        fs = make_feature_set("value__row_number_ranked", ["region"], "ts")
        result = calculate_with(self.implementation_class(), data, fs)

        result_col = self.extract_column(result, "value__row_number_ranked")
        # Sorted by ts: 1->row_num 1, 2->row_num 2, None->row_num 3
        # Map back: row 0 (ts=None) -> 3, row 1 (ts=1) -> 1, row 2 (ts=2) -> 2
        assert result_col[1] == 1  # ts=1, first in sorted order
        assert result_col[2] == 2  # ts=2, second
        assert result_col[0] == 3  # ts=None, last (nulls last)

    def test_top_n_string_order_by(self) -> None:
        """Top 2 with a string order_by column: DESC sort must not use negation."""
        table = TypedTestData(
            {
                "region": (DataType.STRING, ["A", "A", "A", "A"]),
                "label": (DataType.STRING, ["cherry", "apple", "banana", None]),
            }
        )
        data = self.create_test_data(table)
        fs = make_feature_set("label__top_2_ranked", ["region"], "label")
        result = calculate_with(self.implementation_class(), data, fs)

        result_col = self.extract_column(result, "label__top_2_ranked")
        # DESC with nulls last: cherry(0), banana(2), apple(1), None(3)
        # Top 2 = rows 0 and 2 -> True; rows 1 and 3 -> False
        assert result_col == [True, False, True, False]

    def test_bottom_n_string_order_by(self) -> None:
        """Bottom 2 with a string order_by column: ASC sort on non-numeric types."""
        table = TypedTestData(
            {
                "region": (DataType.STRING, ["A", "A", "A", "A"]),
                "label": (DataType.STRING, ["cherry", "apple", "banana", None]),
            }
        )
        data = self.create_test_data(table)
        fs = make_feature_set("label__bottom_2_ranked", ["region"], "label")
        result = calculate_with(self.implementation_class(), data, fs)

        result_col = self.extract_column(result, "label__bottom_2_ranked")
        # ASC with nulls last: apple(1), banana(2), cherry(0), None(3)
        # Bottom 2 = rows 1 and 2 -> True; rows 0 and 3 -> False
        assert result_col == [False, True, True, False]

    # -- Row-order preservation ------------------------------------------------

    def test_row_order_preserved(self) -> None:
        """Original non-rank columns must remain in input row order.

        PyArrow parity: without the ROW_NUMBER + restore pattern, SQL
        backends return rows sorted by the window ORDER BY clause.

        Compares (value_int, category) tuples to detect tied-row swaps
        (rows 8 and 9 both have value_int=15).
        """
        fs = make_feature_set("value_int__row_number_ranked", ["region"], "value_int")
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

    # -- Helper methods ------------------------------------------------------

    def _none_and_nan_order_by(self, rank_type: str) -> tuple[Callable[[], list[Any]], list[Any]]:
        """Run ``val__<rank_type>_ranked`` on a None/NaN order_by mix.

        Returns ``(reference_col, backend_col)``; the reference column is computed lazily on call.
        """
        self._skip_if_unsupported(rank_type)
        table = TypedTestData(
            {"grp": (DataType.INT64, [1, 1, 1, 1]), "val": (DataType.DOUBLE, [None, float("nan"), None, 1.0])}
        )
        feature_name = f"val__{rank_type}_ranked"
        fs = make_feature_set(feature_name, ["grp"], "val")

        result = calculate_with(self.implementation_class(), self.create_test_data(table), fs)

        def reference_col() -> list[Any]:
            return _extract_column(self.reference_calculate(arrow_table_of(table), fs), feature_name)

        return reference_col, self.extract_column(result, feature_name)
