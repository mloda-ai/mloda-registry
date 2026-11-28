"""Tests for PandasScalarArithmetic compute implementation."""

from __future__ import annotations

from typing import Any

import pytest

pytest.importorskip("pandas")

from mloda.community.feature_groups.data_operations.row_preserving.scalar_arithmetic.pandas_scalar_arithmetic import (
    PandasScalarArithmetic,
)
from mloda.testing.feature_groups.data_operations.mixins.frameworks import (
    PandasNullableIntTestMixin,
    PandasTestMixin,
)
from mloda.testing.feature_groups.data_operations.row_preserving.scalar_arithmetic.scalar_arithmetic import (
    ScalarArithmeticTestBase,
)


class TestPandasScalarArithmetic(PandasTestMixin, ScalarArithmeticTestBase):
    @classmethod
    def checks_pinned_types(cls) -> bool:
        """Integer operands keep their width instead of the int64 the table pins."""
        return False

    @classmethod
    def implementation_class(cls) -> Any:
        return PandasScalarArithmetic


class TestPandasScalarArithmeticNullableInt(PandasNullableIntTestMixin, TestPandasScalarArithmetic):
    """Runs the scalar_arithmetic suite on nullable pandas int columns."""
