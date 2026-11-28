"""Tests for DuckdbScalarAggregate compute implementation."""

from __future__ import annotations

from typing import Any

import pytest

pytest.importorskip("duckdb")

from mloda.user import DataType

from mloda.community.feature_groups.data_operations.row_preserving.scalar_aggregate.duckdb_scalar_aggregate import (
    DuckdbScalarAggregate,
)
from mloda.testing.feature_groups.data_operations.helpers import calculate_with, make_feature_set
from mloda.testing.feature_groups.data_operations.mixins.frameworks import DuckdbTestMixin
from mloda.testing.feature_groups.data_operations.mixins.integer_overflow import OVERFLOW_MESSAGE
from mloda.testing.feature_groups.data_operations.row_preserving.scalar_aggregate.scalar_aggregate import (
    ScalarAggregateTestBase,
)
from mloda.testing.typed_data import TypedTestData


class TestDuckdbScalarAggregate(DuckdbTestMixin, ScalarAggregateTestBase):
    @classmethod
    def implementation_class(cls) -> Any:
        return DuckdbScalarAggregate

    def test_integer_sum_outside_int64_raises(self) -> None:
        """The window sum is held to its pinned INT64 type, so an out-of-range total raises instead of HUGEINT."""
        data = self.create_test_data(TypedTestData({"v": (DataType.INT64, (2**62, 2**62))}))
        with pytest.raises(Exception, match=OVERFLOW_MESSAGE):
            result = calculate_with(DuckdbScalarAggregate, data, make_feature_set("v__sum_scalar"))
            self.extract_column(result, "v__sum_scalar")
