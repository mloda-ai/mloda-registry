"""PyArrow implementation for single-column element-wise scalar arithmetic."""

from __future__ import annotations

from typing import Any

import pyarrow as pa
import pyarrow.compute as pc
from mloda.provider import ComputeFramework, FeatureSet, Implementation
from mloda.user.pyarrow import PyArrowTable

from mloda.community.feature_groups.data_operations.errors import unsupported_op_error
from mloda.community.feature_groups.data_operations.row_preserving.arithmetic.pyarrow_numeric_source import (
    pyarrow_non_numeric_descriptor,
)
from mloda.community.feature_groups.data_operations.row_preserving.scalar_arithmetic.base import (
    ARITHMETIC_OPERATIONS,
    ScalarArithmeticFeatureGroup,
)


class PyArrowScalarArithmetic(Implementation[ScalarArithmeticFeatureGroup]):
    feature_group = ScalarArithmeticFeatureGroup
    compute_framework = PyArrowTable

    @classmethod
    def calculate(
        cls,
        group: type[ScalarArithmeticFeatureGroup],
        data: Any,
        features: FeatureSet,
        framework: ComputeFramework | None,
    ) -> Any:
        return group.apply_arithmetic(
            data,
            features,
            non_numeric=pyarrow_non_numeric_descriptor,
            compute_arithmetic=cls._compute_arithmetic,
        )

    @staticmethod
    def _constant_scalar(source_type: pa.DataType, constant: int | float) -> pa.Scalar:
        """The constant in the source's integer type when it fits, else pa.scalar's default."""
        if pa.types.is_integer(source_type) and isinstance(constant, int) and not isinstance(constant, bool):
            bits = source_type.bit_width
            signed = pa.types.is_signed_integer(source_type)
            low, high = (-(2 ** (bits - 1)), 2 ** (bits - 1) - 1) if signed else (0, 2**bits - 1)
            if low <= constant <= high:
                return pa.scalar(constant, type=source_type)
        return pa.scalar(constant)

    @classmethod
    def _compute_arithmetic(
        cls,
        data: pa.Table,
        feature_name: str,
        source_col: str,
        op: str,
        constant: int | float,
    ) -> pa.Table:
        column = data.column(source_col)
        scalar = cls._constant_scalar(column.type, constant)

        if op == "add":
            result = pc.add_checked(column, scalar)
        elif op == "subtract":
            result = pc.subtract_checked(column, scalar)
        elif op == "multiply":
            result = pc.multiply_checked(column, scalar)
        elif op == "divide":
            result = pc.divide(pc.cast(column, pa.float64()), scalar)
        else:
            raise unsupported_op_error(op, ARITHMETIC_OPERATIONS, framework="PyArrow")

        return data.append_column(feature_name, result)
