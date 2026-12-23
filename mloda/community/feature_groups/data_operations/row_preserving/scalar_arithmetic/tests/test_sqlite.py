"""Tests for SqliteScalarArithmetic compute implementation."""

from __future__ import annotations

from typing import Any

from mloda.community.feature_groups.data_operations.row_preserving.scalar_arithmetic.sqlite_scalar_arithmetic import (
    SqliteScalarArithmetic,
)
from mloda.testing.feature_groups.data_operations.mixins.frameworks import (
    SqliteComputedColumnTestMixin,
    SqliteTestMixin,
)
from mloda.testing.feature_groups.data_operations.row_preserving.scalar_arithmetic.scalar_arithmetic import (
    ScalarArithmeticTestBase,
)


class TestSqliteScalarArithmetic(SqliteTestMixin, ScalarArithmeticTestBase):
    @classmethod
    def implementation_class(cls) -> Any:
        return SqliteScalarArithmetic

    @classmethod
    def keeps_zero_sign(cls) -> bool:
        return False


class TestSqliteScalarArithmeticComputedInput(SqliteComputedColumnTestMixin, TestSqliteScalarArithmetic):
    """Runs the ScalarArithmetic suite on computed (empty declared type) input columns."""

    @classmethod
    def detects_non_numeric_source(cls) -> set[str]:
        # A computed column has no type hint, so a bool looks like an integer.
        return {"string"}
