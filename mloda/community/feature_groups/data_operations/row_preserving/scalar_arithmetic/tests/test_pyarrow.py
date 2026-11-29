"""Tests for PyArrowScalarArithmetic compute implementation."""

from __future__ import annotations

from typing import Any

import pyarrow as pa
import pytest

from mloda.community.feature_groups.data_operations.row_preserving.scalar_arithmetic.pyarrow_scalar_arithmetic import (
    PyArrowScalarArithmetic,
)
from mloda.testing.feature_groups.data_operations.helpers import calculate_with, make_feature_set
from mloda.testing.feature_groups.data_operations.mixins.frameworks import PyArrowTestMixin
from mloda.testing.feature_groups.data_operations.row_preserving.scalar_arithmetic.scalar_arithmetic import (
    ScalarArithmeticTestBase,
)


class TestPyArrowScalarArithmetic(PyArrowTestMixin, ScalarArithmeticTestBase):
    @classmethod
    def implementation_class(cls) -> Any:
        return PyArrowScalarArithmetic

    @pytest.mark.parametrize(
        ("source_type", "values", "constant", "expected", "expected_type"),
        [
            (pa.uint8(), [3], -2, [1], pa.int64()),
            (pa.int8(), [10], -5, [5], pa.int8()),
            (pa.int8(), [10], 200, [210], pa.int64()),
        ],
        ids=["uint8-negative", "int8-negative-fits", "int8-above-high"],
    )
    def test_integer_constant_keeps_the_source_type_only_when_it_fits(
        self, source_type: Any, values: Any, constant: int, expected: Any, expected_type: Any
    ) -> None:
        table = pa.table({"a": pa.array(values, type=source_type)})
        fs = make_feature_set("a__add_constant", constant=constant)
        result = calculate_with(self.implementation_class(), table, fs)
        assert result.column("a__add_constant").to_pylist() == expected
        assert result.schema.field("a__add_constant").type == expected_type
