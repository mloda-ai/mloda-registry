"""Tests for DuckdbPointArithmetic compute implementation."""

from __future__ import annotations

from typing import Any

import pytest

pytest.importorskip("duckdb")

from mloda.community.feature_groups.data_operations.row_preserving.point_arithmetic.duckdb_point_arithmetic import (
    DuckdbPointArithmetic,
)
from mloda.testing.feature_groups.data_operations.mixins.frameworks import DuckdbTestMixin
from mloda.testing.feature_groups.data_operations.row_preserving.point_arithmetic.point_arithmetic import (
    PointArithmeticTestBase,
)


class TestDuckdbPointArithmetic(DuckdbTestMixin, PointArithmeticTestBase):
    @classmethod
    def checks_pinned_types(cls) -> bool:
        """Integer operands keep their width instead of the int64 the table pins, and float32 stays float32."""
        return False

    @classmethod
    def implementation_class(cls) -> Any:
        return DuckdbPointArithmetic
