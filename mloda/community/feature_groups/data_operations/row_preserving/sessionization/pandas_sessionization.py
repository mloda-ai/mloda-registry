"""Pandas implementation of gap-threshold sessionization."""

from __future__ import annotations

from typing import Any

import pandas as pd
from mloda.provider import ComputeFramework, FeatureSet, Implementation
from mloda.user.pandas import PandasDataFrame

from mloda.community.feature_groups.data_operations.helper_columns import unique_helper_name
from mloda.community.feature_groups.data_operations.row_preserving.sessionization.base import (
    SessionizationFeatureGroup,
)


class PandasSessionization(Implementation[SessionizationFeatureGroup]):
    feature_group = SessionizationFeatureGroup
    compute_framework = PandasDataFrame

    @classmethod
    def calculate(
        cls,
        group: type[SessionizationFeatureGroup],
        data: Any,
        features: FeatureSet,
        framework: ComputeFramework | None,
    ) -> Any:
        return group.sessionize(data, features, compute_session=cls._compute_session)

    @classmethod
    def _compute_session(
        cls,
        data: pd.DataFrame,
        feature_name: str,
        order_col: str,
        threshold_seconds: int,
        partition_by: list[str],
    ) -> pd.DataFrame:
        data = data.copy()

        rn_col = unique_helper_name("__mloda_rn__", set(data.columns) | {feature_name})

        # Tag original row order so we can restore it after sorting.
        data[rn_col] = range(len(data))

        ordered = data.sort_values(by=[*partition_by, order_col], na_position="last", kind="stable")

        order = ordered[order_col]
        source = ordered.groupby(partition_by, dropna=False)[order_col] if partition_by else order
        if order.dtype.kind == "M":
            # numpy datetime subtraction wraps on int64 overflow instead of raising.
            unit = f"datetime64[{order.dt.unit}]"
            gap = pd.Series(order.to_numpy(unit) - source.shift().to_numpy(unit), index=order.index)
        else:
            gap = source.diff()

        threshold = pd.Timedelta(seconds=threshold_seconds)
        # A null timestamp never ties, so it starts its own session.
        # Rows are sorted ascending, so a negative gap is an int64 wraparound.
        is_new = gap.isna() | (gap > threshold) | (gap < pd.Timedelta(0)) | order.isna()
        ordered[feature_name] = is_new.cumsum().astype("int64") - 1

        # Restore original row order, drop the helper column.
        result = ordered.sort_values(by=rn_col).drop(columns=[rn_col])
        return result
