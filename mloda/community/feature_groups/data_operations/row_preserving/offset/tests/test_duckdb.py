"""Tests for DuckdbOffset compute implementation."""

from __future__ import annotations

from typing import Any

import pytest
from mloda.user import DataType

pytest.importorskip("duckdb")
pa = pytest.importorskip("pyarrow")

from mloda.community.feature_groups.data_operations.row_preserving.offset.duckdb_offset import DuckdbOffset
from mloda.testing.feature_groups.data_operations.helpers import calculate_with, make_feature_set
from mloda.testing.feature_groups.data_operations.mixins.frameworks import DuckdbTestMixin
from mloda.testing.feature_groups.data_operations.row_preserving.offset.offset import OffsetTestBase
from mloda.testing.typed_data import TypedTestData

_BASE_NS = 1_700_000_000_000_000_000


class TestDuckdbOffset(DuckdbTestMixin, OffsetTestBase):
    @classmethod
    def implementation_class(cls) -> Any:
        return DuckdbOffset

    def _ns_source(self, gap_ns: int, tz: str | None) -> Any:
        table = TypedTestData(
            {
                "region": (DataType.STRING, ["A"] * 2),
                "k": (DataType.INT64, [1, 2]),
                "v": (DataType.INT64, [_BASE_NS, _BASE_NS + gap_ns]),
            }
        )
        return self.create_test_data(table, arrow_types={"v": pa.timestamp("ns", tz=tz)})

    @pytest.mark.parametrize(
        ("tz", "gap_ns", "match"),
        [
            pytest.param(None, 1_500, r"(?is)'v'.*sub-microsecond", id="naive_sub_microsecond"),
            pytest.param("UTC", 1_500_000, r"(?s)'v'.*TIMESTAMPTZ_NS", id="tz_aware"),
        ],
    )
    def test_diff_over_nanosecond_source_rejected(self, tz: str | None, gap_ns: int, match: str) -> None:
        """diff rejects a ns source DuckDB cannot subtract exactly, naming the column."""
        if not self.holds_sub_microsecond_timestamps(tz):
            pytest.skip("framework cannot hold an aware nanosecond column")
        data = self._ns_source(gap_ns, tz)
        fs = make_feature_set("v__diff_1_offset", ["region"], "k")
        with pytest.raises(ValueError, match=match):
            calculate_with(self.implementation_class(), data, fs)

    def test_diff_over_whole_microsecond_nanosecond_source_is_exact(self) -> None:
        data = self._ns_source(1_500_000, None)
        fs = make_feature_set("v__diff_1_offset", ["region"], "k")
        result = calculate_with(self.implementation_class(), data, fs)

        assert self.extract_column(result, "v__diff_1_offset") == [None, pa.MonthDayNano([0, 0, 1_500_000])]

    def test_lead_over_sub_microsecond_nanosecond_source_keeps_nanoseconds(self) -> None:
        """Only diff is gated: lead still takes a sub-microsecond source, without rounding it."""
        data = self._ns_source(1_500, None)
        fs = make_feature_set("v__lead_1_offset", ["region"], "k")
        result = calculate_with(self.implementation_class(), data, fs)

        column = result.to_arrow_table().column("v__lead_1_offset")
        assert column.cast(pa.int64()).to_pylist() == [_BASE_NS + 1_500, None]
