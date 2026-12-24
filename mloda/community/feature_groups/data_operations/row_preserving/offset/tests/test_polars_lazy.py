"""Tests for PolarsLazyOffset compute implementation."""

from __future__ import annotations

from typing import Any

import pytest

pytest.importorskip("polars")

from mloda.community.feature_groups.data_operations.row_preserving.offset.polars_lazy_offset import PolarsLazyOffset
from mloda.testing.feature_groups.data_operations.mixins.frameworks import PolarsLazyTestMixin
from mloda.testing.feature_groups.data_operations.row_preserving.offset.offset import OffsetTestBase


class TestPolarsLazyOffset(PolarsLazyTestMixin, OffsetTestBase):
    @classmethod
    def implementation_class(cls) -> Any:
        return PolarsLazyOffset

    def duration_ns(self, result: Any, column_name: str) -> list[int | None]:
        # to_list() truncates durations to microseconds.
        values: list[int | None] = result.collect()[column_name].dt.total_nanoseconds().to_list()
        return values
