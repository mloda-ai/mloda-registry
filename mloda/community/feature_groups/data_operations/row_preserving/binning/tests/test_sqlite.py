"""Tests for SqliteBinning compute implementation."""

from __future__ import annotations

import sqlite3
from contextlib import closing
from typing import Any

import pyarrow as pa
import pytest
from mloda.user.sqlite import SqliteRelation

from mloda.community.feature_groups.data_operations.row_preserving.binning.sqlite_binning import (
    SqliteBinning,
)
from mloda.testing.feature_groups.data_operations.helpers import calculate_with, make_feature_set
from mloda.testing.feature_groups.data_operations.mixins.frameworks import (
    SqliteComputedColumnTestMixin,
    SqliteTestMixin,
    SqliteViewTestMixin,
)
from mloda.testing.feature_groups.data_operations.mixins.reserved_columns import ReservedColumnsTestMixin
from mloda.testing.feature_groups.data_operations.row_preserving.binning.binning import (
    BinningTestBase,
)


class TestSqliteBinning(ReservedColumnsTestMixin, SqliteTestMixin, BinningTestBase):
    """All tests inherited from the base class."""

    @classmethod
    def implementation_class(cls) -> Any:
        return SqliteBinning

    @classmethod
    def detects_non_numeric_source(cls) -> set[str]:
        # sqlite3 rejects a Decimal binding.
        return {"string", "boolean"}

    @classmethod
    def reserved_columns_feature_name(cls) -> str:
        return "value_int__bin_3"

    @classmethod
    def reserved_columns_partition_by(cls) -> list[str] | None:
        return None

    @classmethod
    def reserved_columns_helper_names(cls) -> set[str]:
        return {"__mloda_rn0__", "__mloda_rn1__", "__mloda_rn2__", "__mloda_rn3__"}

    @classmethod
    def reserved_columns_extra_feature_names(cls) -> tuple[str, ...]:
        return ("value_int__qbin_3",)


class TestSqliteBinningViewInput(SqliteViewTestMixin, TestSqliteBinning):
    """Runs the Binning suite on a view input."""


class TestSqliteBinningComputedInput(SqliteComputedColumnTestMixin, TestSqliteBinning):
    """Runs the Binning suite on computed (empty declared type) input columns."""

    @classmethod
    def detects_non_numeric_source(cls) -> set[str]:
        # A computed column has no type hint, so a bool looks like an integer.
        return {"string"}


@pytest.mark.parametrize("hint", [pa.date32(), pa.date64(), pa.timestamp("us")])
@pytest.mark.parametrize("op", ["bin", "qbin"])
def test_rejects_date_or_timestamp_hint_on_integer_values(op: str, hint: pa.DataType) -> None:
    # With no declared type and integer storage, only the hint identifies the temporal column.
    with closing(sqlite3.connect(":memory:")) as con:
        con.execute("CREATE TABLE t (v)")
        con.execute("INSERT INTO t VALUES (1), (2), (3), (4)")
        data = SqliteRelation(con, "t", _types=[hint])
        fs = make_feature_set(f"v__{op}_2")
        with pytest.raises(ValueError, match="'v'"):
            calculate_with(SqliteBinning, data, fs)
