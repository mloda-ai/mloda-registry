"""Tests for SqliteDateTimeExtraction compute implementation."""

from __future__ import annotations

import sqlite3
from collections.abc import Callable
from typing import Any

import pytest

pytest.importorskip("pyarrow")

import pyarrow as pa
from mloda.user.sqlite import SqliteRelation

from mloda.community.feature_groups.data_operations.row_preserving.datetime.sqlite_datetime import (
    SqliteDateTimeExtraction,
)
from mloda.testing.feature_groups.data_operations.helpers import calculate_with, make_feature_set
from mloda.testing.feature_groups.data_operations.mixins.frameworks import (
    SqliteComputedColumnTestMixin,
    SqliteTestMixin,
    SqliteViewTestMixin,
)
from mloda.testing.feature_groups.data_operations.mixins.reserved_columns import ReservedColumnsTestMixin
from mloda.testing.feature_groups.data_operations.row_preserving.datetime.datetime import (
    DateTimeTestBase,
)


class TestSqliteDateTimeExtraction(ReservedColumnsTestMixin, SqliteTestMixin, DateTimeTestBase):
    """All tests inherited from the base class."""

    @classmethod
    def implementation_class(cls) -> Any:
        return SqliteDateTimeExtraction

    @classmethod
    def reserved_columns_feature_name(cls) -> str:
        return "timestamp__year"

    @classmethod
    def reserved_columns_partition_by(cls) -> list[str] | None:
        return None


class TestSqliteDateTimeExtractionViewInput(SqliteViewTestMixin, TestSqliteDateTimeExtraction):
    """Runs the DateTimeExtraction suite on a view input."""


class TestSqliteDateTimeExtractionComputedInput(SqliteComputedColumnTestMixin, TestSqliteDateTimeExtraction):
    """Runs the DateTimeExtraction suite on computed (empty declared type) input columns."""


def _string_source(*values: str) -> Callable[[], SqliteRelation]:
    def build() -> SqliteRelation:
        tbl = pa.table({"timestamp": pa.array(list(values), type=pa.string())})
        return SqliteRelation.from_arrow(sqlite3.connect(":memory:"), tbl)

    return build


def _julian_integer_source() -> SqliteRelation:
    con = sqlite3.connect(":memory:")
    con.execute('CREATE TABLE t ("timestamp" DATETIME)')
    con.execute("INSERT INTO t VALUES (2460000)")
    return SqliteRelation(con, "t")


class TestSqliteSourceShapes:
    """Hour on a source without a time of day is rejected; one with a time of day is accepted."""

    @pytest.mark.parametrize(
        "build_source",
        [
            pytest.param(_string_source("2024-01-01"), id="date-text"),
            pytest.param(_string_source("2024-01-01T14:00:00", "2024-01-01"), id="date-later-row"),
            pytest.param(_julian_integer_source, id="julian-integer"),
        ],
    )
    def test_source_without_time_of_day_rejected(self, build_source: Callable[[], SqliteRelation]) -> None:
        with pytest.raises(ValueError, match="needs a time of day"):
            calculate_with(SqliteDateTimeExtraction, build_source(), make_feature_set("timestamp__hour"))

    def test_string_timestamp_accepted(self) -> None:
        source = _string_source("2024-01-01 14:00:00")()
        result = calculate_with(SqliteDateTimeExtraction, source, make_feature_set("timestamp__hour"))
        assert result.to_arrow_table().column("timestamp__hour").to_pylist() == [14]
