"""Tests for DuckdbScalarAggregate compute implementation."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import pytest

pytest.importorskip("duckdb")

from mloda.community.feature_groups.data_operations.row_preserving.scalar_aggregate.duckdb_scalar_aggregate import (
    DuckdbScalarAggregate,
)
from mloda.testing.feature_groups.data_operations.aggregation_pinning_rows import utc_instant
from mloda.testing.feature_groups.data_operations.mixins.frameworks import DuckdbTestMixin
from mloda.testing.feature_groups.data_operations.row_preserving.scalar_aggregate.scalar_aggregate import (
    ScalarAggregateTestBase,
)


class TestDuckdbScalarAggregate(DuckdbTestMixin, ScalarAggregateTestBase):
    @classmethod
    def implementation_class(cls) -> Any:
        return DuckdbScalarAggregate

    @classmethod
    def pinned_divergences(cls) -> Mapping[str, Mapping[str, list[Any]]]:
        return {
            **super().pinned_divergences(),
            # min and max of a named-zone timestamp column come back in UTC, at the same instants.
            "202-instant-v__min_scalar": {"v__min_scalar": [utc_instant(5, 50)] * 3},
            "203-instant-v__max_scalar": {"v__max_scalar": [utc_instant(6, 10)] * 3},
        }
