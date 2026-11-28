"""Tests for PolarsLazyOffset compute implementation."""

from __future__ import annotations

from typing import Any

import pytest

pytest.importorskip("polars")

from mloda.community.feature_groups.data_operations.row_preserving.offset.polars_lazy_offset import PolarsLazyOffset
from mloda.testing.feature_groups.data_operations.mixins.frameworks import PolarsLazyTestMixin
from mloda.testing.feature_groups.data_operations.row_preserving.arithmetic.pinning_rows import OverflowRow
from mloda.testing.feature_groups.data_operations.row_preserving.offset.offset import OffsetTestBase


class TestPolarsLazyOffset(PolarsLazyTestMixin, OffsetTestBase):
    @classmethod
    def implementation_class(cls) -> Any:
        return PolarsLazyOffset

    def overflow_match(self, row: OverflowRow) -> str | None:
        """Polars' strict cast reports an i128 result that does not fit i64."""
        pattern = super().overflow_match(row)
        return None if pattern is None else f"{pattern}|i128.*i64.*failed"
