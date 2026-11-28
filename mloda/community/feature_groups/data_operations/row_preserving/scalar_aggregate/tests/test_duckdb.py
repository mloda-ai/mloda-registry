"""Tests for DuckdbScalarAggregate compute implementation."""

from __future__ import annotations

from typing import Any

import pytest

pytest.importorskip("duckdb")

from mloda.community.feature_groups.data_operations.row_preserving.scalar_aggregate.duckdb_scalar_aggregate import (
    DuckdbScalarAggregate,
)
from mloda.testing.feature_groups.data_operations.mixins.frameworks import DuckdbTestMixin
from mloda.testing.feature_groups.data_operations.row_preserving.scalar_aggregate.scalar_aggregate import (
    ScalarAggregateTestBase,
)


class TestDuckdbScalarAggregate(DuckdbTestMixin, ScalarAggregateTestBase):
    @classmethod
    def checks_pinned_types(cls) -> bool:
        """A uint64 sum comes back as HUGEINT, which maps to no DataType."""
        return False

    @classmethod
    def implementation_class(cls) -> Any:
        return DuckdbScalarAggregate
