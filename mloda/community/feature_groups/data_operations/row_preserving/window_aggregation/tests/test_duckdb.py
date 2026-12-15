"""Tests for DuckdbWindowAggregation compute implementation."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import pytest

duckdb = pytest.importorskip("duckdb")

from mloda.user import Options

from mloda.community.feature_groups.data_operations.row_preserving.window_aggregation.duckdb_window_aggregation import (
    DuckdbWindowAggregation,
)
from mloda.testing.feature_groups.data_operations.aggregation_pinning_rows import utc_instant
from mloda.testing.feature_groups.data_operations.mixins.capability import CapabilityHookTestMixin
from mloda.testing.feature_groups.data_operations.mixins.frameworks import DuckdbTestMixin
from mloda.testing.feature_groups.data_operations.row_preserving.window_aggregation.window_aggregation import (
    WindowAggregationTestBase,
)


class TestDuckdbWindowAggregation(CapabilityHookTestMixin, DuckdbTestMixin, WindowAggregationTestBase):
    """Standard tests inherited from the base class."""

    @classmethod
    def implementation_class(cls) -> Any:
        return DuckdbWindowAggregation

    @classmethod
    def pinned_divergences(cls) -> Mapping[str, Mapping[str, list[Any]]]:
        return {
            **super().pinned_divergences(),
            # min, max and mode of a named-zone timestamp column come back in UTC, at the same instants.
            "277-instant-v__min_window": {"v__min_window": [utc_instant(5, 50)] * 3},
            "278-instant-v__max_window": {"v__max_window": [utc_instant(6, 10)] * 3},
            "280-instant-v__mode_window": {"v__mode_window": [utc_instant(5, 50)] * 4},
        }

    @classmethod
    def capability_supported(cls) -> tuple[tuple[str, Options], ...]:
        return (("value__median_window", Options()),)
