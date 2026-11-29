"""Pandas implementation for single-column global aggregate broadcast."""

from __future__ import annotations

from typing import Any

import pandas as pd
from mloda.provider import Cause, ComputeFramework, Divergence, DivergenceKind, FeatureSet, Implementation
from mloda.user.pandas import PandasDataFrame

from mloda.community.feature_groups.data_operations.base import SUM_OVERFLOW_WRAPS
from mloda.community.feature_groups.data_operations.errors import unsupported_agg_type_error
from mloda.community.feature_groups.data_operations.mask_utils import apply_pandas_mask
from mloda.community.feature_groups.data_operations.pandas_helpers import widen_source
from mloda.community.feature_groups.data_operations.row_preserving.scalar_aggregate.base import (
    ScalarAggregateFeatureGroup,
)


class PandasScalarAggregate(Implementation[ScalarAggregateFeatureGroup]):
    feature_group = ScalarAggregateFeatureGroup
    compute_framework = PandasDataFrame
    divergences = (
        Divergence(
            kind=DivergenceKind.VARIANT,
            variant="nan_as_null",
            cause=Cause.BACKEND,
            subtypes=frozenset({"sum", "avg", "mean", "std", "var", "std_pop", "var_pop", "std_samp", "var_samp"}),
            reason="skips NaN",
        ),
        Divergence(
            kind=DivergenceKind.VARIANT,
            variant="nan_as_null",
            cause=Cause.BACKEND,
            subtypes=frozenset({"count"}),
            reason="does not count NaN",
        ),
        SUM_OVERFLOW_WRAPS,
    )

    @classmethod
    def calculate(
        cls,
        group: type[ScalarAggregateFeatureGroup],
        data: Any,
        features: FeatureSet,
        framework: ComputeFramework | None,
    ) -> Any:
        return group.aggregate(data, features, compute_aggregation=cls._compute_aggregation)

    @classmethod
    def _compute_aggregation(
        cls,
        data: pd.DataFrame,
        feature_name: str,
        source_col: str,
        agg_type: str,
        mask_spec: list[tuple[str, str, Any]] | None = None,
    ) -> pd.DataFrame:
        agg_source = source_col
        if mask_spec is not None:
            data, agg_source = apply_pandas_mask(
                data, source_col, mask_spec, taken={feature_name}, keep_integer=agg_type == "sum"
            )
        else:
            data = data.copy()
        col = data[agg_source]

        col = widen_source(col, agg_type, source_col)
        if agg_type == "sum":
            result = col.sum(min_count=1)
        elif agg_type == "min":
            result = col.min()
        elif agg_type == "max":
            result = col.max()
        elif agg_type in ("avg", "mean"):
            result = col.mean()
        elif agg_type == "count":
            result = col.count()
        elif agg_type in ("std", "std_pop"):
            result = col.std(ddof=0)
        elif agg_type in ("var", "var_pop"):
            result = col.var(ddof=0)
        elif agg_type == "std_samp":
            result = col.std(ddof=1)
        elif agg_type == "var_samp":
            result = col.var(ddof=1)
        elif agg_type == "median":
            if col.isna().all():
                result = float("nan")
            else:
                result = col.median()
        else:
            raise unsupported_agg_type_error(
                agg_type, ScalarAggregateFeatureGroup._SUPPORTED_AGG_TYPES, framework="Pandas"
            )

        nullable = isinstance(col.dtype, pd.api.extensions.ExtensionDtype) and (
            pd.api.types.is_integer_dtype(col.dtype) or pd.api.types.is_float_dtype(col.dtype)
        )
        if nullable and agg_type != "count":
            # A nullable source keeps its dtype for sum, min, max and gives Float64 otherwise, null or not.
            dtype = col.dtype if agg_type in ("sum", "min", "max") else pd.Float64Dtype()
            result = pd.Series(result, index=data.index, dtype=dtype)
        elif agg_type in ("min", "max") and pd.isna(result):
            # An all-null or empty source: the column itself is the typed null result.
            result = col
        elif result is pd.NA:
            # A null scalar would broadcast as object.
            result = pd.Series(float("nan"), index=data.index, dtype="float64")
        data[feature_name] = result
        if mask_spec is not None:
            data = data.drop(columns=[agg_source])
        return data
