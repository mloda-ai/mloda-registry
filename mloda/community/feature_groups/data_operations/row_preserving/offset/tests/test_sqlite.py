"""Tests for SqliteOffset compute implementation."""

from __future__ import annotations

from datetime import date, datetime, timezone
from typing import Any

import pyarrow as pa
import pytest
from mloda.user import DataType

from mloda.community.feature_groups.data_operations.row_preserving.offset.sqlite_offset import SqliteOffset
from mloda.testing.feature_groups.data_operations.helpers import calculate_with, make_feature_set
from mloda.testing.feature_groups.data_operations.mixins.frameworks import SqliteTestMixin, SqliteViewTestMixin
from mloda.testing.feature_groups.data_operations.row_preserving.offset.offset import (
    OffsetTestBase,
)
from mloda.testing.typed_data import TypedTestData


class TestSqliteOffset(SqliteTestMixin, OffsetTestBase):
    @classmethod
    def implementation_class(cls) -> Any:
        return SqliteOffset

    @classmethod
    def holds_uint64_above_int64(cls) -> bool:
        return False

    @pytest.mark.parametrize("source_type", [pa.int64(), pa.float64()])
    @pytest.mark.parametrize("op", ["first_value", "last_value"])
    def test_all_null_source_keeps_source_type(self, op: str, source_type: pa.DataType) -> None:
        # Keeps the source type, as DuckDB does; the reference gives a null-typed column.
        table = TypedTestData({"region": (DataType.STRING, ["A"] * 3), "score": (DataType.INT64, [None] * 3)})
        data = self.create_test_data(table, {"score": source_type})  # parametrized physical type
        fs = make_feature_set(f"score__{op}_offset", ["region"], "score")
        result = calculate_with(self.implementation_class(), data, fs)

        assert result.to_arrow_table().schema.field(f"score__{op}_offset").type == source_type

    @pytest.mark.parametrize("source_type", [pa.int64(), pa.float64()])
    @pytest.mark.parametrize("op", ["lag_1", "lead_1", "diff_1", "pct_change_1"])
    def test_all_null_source_keeps_type_for_row_offsets(self, op: str, source_type: pa.DataType) -> None:
        expected = pa.float64() if op == "pct_change_1" else source_type
        table = TypedTestData({"region": (DataType.STRING, ["A"] * 3), "score": (DataType.INT64, [None] * 3)})
        data = self.create_test_data(table, {"score": source_type})  # parametrized physical type
        fs = make_feature_set(f"score__{op}_offset", ["region"], "score")
        result = calculate_with(self.implementation_class(), data, fs)

        assert result.to_arrow_table().schema.field(f"score__{op}_offset").type == expected

    @pytest.mark.parametrize(
        "op, data_type, values",
        [
            pytest.param(
                "diff_1",
                DataType.TIMESTAMP_MICROS_TZ,
                [datetime(2024, 1, 1, 10, 0, tzinfo=timezone.utc), datetime(2024, 1, 1, 10, 20, tzinfo=timezone.utc)],
                id="diff_timestamp",
            ),
            pytest.param(
                "pct_change_1",
                DataType.TIMESTAMP_MICROS_TZ,
                [datetime(2024, 1, 1, 10, 0, tzinfo=timezone.utc), datetime(2024, 1, 1, 10, 20, tzinfo=timezone.utc)],
                id="pct_change_timestamp",
            ),
            pytest.param("diff_1", DataType.DATE, [date(2024, 1, 1), date(2024, 1, 2)], id="diff_date"),
            pytest.param("diff_1", DataType.STRING, ["a", "b"], id="diff_string"),
            pytest.param("diff_1", DataType.TIMESTAMP_MICROS_TZ, [None, None], id="diff_all_null_timestamp"),
        ],
    )
    def test_non_numeric_source_rejected_for_diff_and_pct_change(
        self, op: str, data_type: DataType, values: list[Any]
    ) -> None:
        table = TypedTestData(
            {"region": (DataType.STRING, ["A"] * 2), "k": (DataType.INT64, [1, 2]), "v": (data_type, values)}
        )
        data = self.create_test_data(table)
        fs = make_feature_set(f"v__{op}_offset", ["region"], "k")
        with pytest.raises(ValueError, match=r"'v' must be numeric"):
            calculate_with(self.implementation_class(), data, fs)

    @pytest.mark.parametrize(
        ("op", "expected"),
        [
            pytest.param("lag_1", [None, 0], id="lag_1"),
            pytest.param("lead_1", [1, None], id="lead_1"),
            pytest.param("first_value", [0, 0], id="first_value"),
            pytest.param("last_value", [1, 1], id="last_value"),
        ],
    )
    def test_ungated_offsets_pass_timestamps_through(self, op: str, expected: list[int | None]) -> None:
        stamps = [datetime(2024, 1, 1, 10, 0, tzinfo=timezone.utc), datetime(2024, 1, 1, 10, 20, tzinfo=timezone.utc)]
        table = TypedTestData(
            {
                "region": (DataType.STRING, ["A"] * 2),
                "k": (DataType.INT64, [1, 2]),
                "v": (DataType.TIMESTAMP_MICROS_TZ, stamps),
            }
        )
        data = self.create_test_data(table)
        fs = make_feature_set(f"v__{op}_offset", ["region"], "k")
        result = calculate_with(self.implementation_class(), data, fs)

        assert self.extract_column(result, f"v__{op}_offset") == [None if i is None else stamps[i] for i in expected]


class TestSqliteOffsetViewInput(SqliteViewTestMixin, TestSqliteOffset):
    """Runs the Offset suite on a view input."""
