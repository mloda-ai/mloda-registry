"""Tests for PolarsLazyScalarAggregate compute implementation."""

from __future__ import annotations

from typing import Any

import pytest

pytest.importorskip("polars")

from mloda.community.feature_groups.data_operations.row_preserving.scalar_aggregate.polars_lazy_scalar_aggregate import (
    PolarsLazyScalarAggregate,
)
from mloda.testing.feature_groups.data_operations.mixins.frameworks import PolarsLazyTestMixin
from mloda.testing.feature_groups.data_operations.mixins.reserved_columns import ReservedColumnsTestMixin
from mloda.testing.feature_groups.data_operations.row_preserving.scalar_aggregate.scalar_aggregate import (
    ScalarAggregateTestBase,
)


class TestPolarsLazyScalarAggregate(ReservedColumnsTestMixin, PolarsLazyTestMixin, ScalarAggregateTestBase):
    @classmethod
    def checks_pinned_types(cls) -> bool:
        """A uint64 sum comes back without a mapped type."""
        return False

    @classmethod
    def implementation_class(cls) -> Any:
        return PolarsLazyScalarAggregate

    @classmethod
    def reserved_columns_feature_name(cls) -> str:
        return "value_int__sum_scalar"

    @classmethod
    def reserved_columns_partition_by(cls) -> list[str] | None:
        return None
