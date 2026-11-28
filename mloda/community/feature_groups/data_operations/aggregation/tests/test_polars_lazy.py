"""Tests for PolarsLazyAggregation compute implementation."""

from __future__ import annotations

from typing import Any

import pytest

pytest.importorskip("polars")

from mloda.community.feature_groups.data_operations.aggregation.polars_lazy_aggregation import (
    PolarsLazyAggregation,
)
from mloda.testing.feature_groups.data_operations.aggregation.aggregation import (
    AggregationTestBase,
)
from mloda.testing.feature_groups.data_operations.mixins.frameworks import PolarsLazyTestMixin
from mloda.testing.feature_groups.data_operations.mixins.reserved_columns import ReservedColumnsTestMixin


class TestPolarsLazyAggregation(ReservedColumnsTestMixin, PolarsLazyTestMixin, AggregationTestBase):
    """All tests inherited from the base class."""

    @classmethod
    def checks_pinned_types(cls) -> bool:
        """A uint64 sum comes back as int64."""
        return False

    @classmethod
    def implementation_class(cls) -> Any:
        return PolarsLazyAggregation

    @classmethod
    def reserved_columns_feature_name(cls) -> str:
        return "value_int__sum_agg"
