"""Tests for SqliteRank compute implementation."""

from __future__ import annotations

from typing import Any

import pyarrow as pa
import pytest
from mloda.user import DataType, Options

from mloda.community.feature_groups.data_operations.row_preserving.offset.sqlite_offset import SqliteOffset
from mloda.community.feature_groups.data_operations.row_preserving.rank.sqlite_rank import (
    SqliteRank,
    _BoolCastRelation,
)
from mloda.testing.feature_groups.data_operations.helpers import calculate_with, make_feature_set
from mloda.testing.feature_groups.data_operations.mixins.capability import CapabilityHookTestMixin
from mloda.testing.feature_groups.data_operations.mixins.frameworks import SqliteTestMixin, SqliteViewTestMixin
from mloda.testing.feature_groups.data_operations.mixins.reserved_columns import ReservedColumnsTestMixin
from mloda.testing.feature_groups.data_operations.row_preserving.rank.rank import (
    RankTestBase,
)
from mloda.testing.typed_data import TypedTestData


class TestSqliteRank(CapabilityHookTestMixin, ReservedColumnsTestMixin, SqliteTestMixin, RankTestBase):
    """All tests inherited from the base class."""

    @classmethod
    def implementation_class(cls) -> Any:
        return SqliteRank

    @classmethod
    def capability_supported(cls) -> tuple[tuple[str, Options], ...]:
        return (("value__percent_rank_ranked", Options()),)

    @classmethod
    def reserved_columns_feature_name(cls) -> str:
        return "value_int__row_number_ranked"

    @classmethod
    def reserved_columns_order_by(cls) -> str | None:
        return "value_int"

    @classmethod
    def reserved_columns_helper_names(cls) -> set[str]:
        return {"__mloda_rn0__", "__mloda_rn1__"}

    @classmethod
    def reserved_columns_extra_feature_names(cls) -> tuple[str, ...]:
        return ("value_int__top_3_ranked", "value_int__bottom_2_ranked")

    def test_bool_flag_column_is_reported_as_bool(self) -> None:
        """The relation's reported type of the top-n flag matches its arrow table."""
        fs = make_feature_set("value_int__top_3_ranked", ["region"], "value_int")
        result = calculate_with(self.implementation_class(), self.test_data, fs)
        name = "value_int__top_3_ranked"
        reported = result.types[result.columns.index(name)]
        assert reported == pa.bool_()
        assert result.to_arrow_table().schema.field(name).type == reported

    @pytest.mark.parametrize("rank_type", ["top_1", "bottom_1"])
    def test_all_null_lag_column_keeps_its_type_through_top_and_bottom_n(self, rank_type: str) -> None:
        """An all-null lag column chained into top_n/bottom_n stays int64, not string."""
        # One row per partition, so the lag is null on every row.
        table = TypedTestData({"region": (DataType.STRING, ["A", "B"]), "value_int": (DataType.INT64, [10, 20])})
        lagged = calculate_with(
            SqliteOffset,
            self.create_test_data(table),
            make_feature_set("value_int__lag_1_offset", ["region"], "value_int"),
        )
        fs = make_feature_set(f"value_int__{rank_type}_ranked", ["region"], "value_int")
        result = calculate_with(self.implementation_class(), lagged, fs)
        lag = "value_int__lag_1_offset"
        assert result.types[result.columns.index(lag)] == pa.int64()
        assert result.to_arrow_table().schema.field(lag).type == pa.int64()

    def test_bool_cast_wrapper_keeps_all_null_lag_column_typed(self) -> None:
        """The top_n/bottom_n wrapper keeps the probe that types an unresolved all-null lag column.

        Core resolves the lag hint in the chain above, so pin the wrapper directly: with the
        probe dropped, the all-null lag column falls back to string.
        """
        table = TypedTestData({"region": (DataType.STRING, ["A", "B"]), "value_int": (DataType.INT64, [10, 20])})
        lagged = self.create_test_data(table).window(
            'LAG("value_int")', "value_int__lag_1_offset", partition_by=["region"], order_by=["value_int"]
        )
        # The shape _compute_rank hands the wrapper: the original columns plus the 0/1 flag.
        base = lagged.select(_raw_sql='*, ("value_int" <= 10) AS "value_int__top_1_ranked"')
        result = _BoolCastRelation(base, {"value_int__top_1_ranked"})
        lag = "value_int__lag_1_offset"
        assert result.types[result.columns.index(lag)] == pa.int64()
        assert result.to_arrow_table().schema.field(lag).type == pa.int64()
        assert result.to_arrow_table().schema.field("value_int__top_1_ranked").type == pa.bool_()


class TestSqliteRankViewInput(SqliteViewTestMixin, TestSqliteRank):
    """Runs the Rank suite on a view input."""
