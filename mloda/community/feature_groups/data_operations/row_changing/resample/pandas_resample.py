"""Pandas implementation of resample.

Floors the time column with ``Series.dt.floor`` (the same shared fixed-freq
aliases used for bucketization), groups by ``(*partition_by, bucket)`` with
``dropna=False`` and aggregates via the shared pandas helpers. ``sum`` widens
its source per the reference and uses ``min_count=1`` so an all-null bucket is
null, matching the reference rather than pandas' default ``0.0``.
"""

from __future__ import annotations

from typing import Any

import pandas as pd
from mloda.provider import Cause, ComputeFramework, Divergence, DivergenceKind, FeatureSet, Implementation
from mloda.user.pandas import PandasDataFrame

from mloda.community.feature_groups.data_operations.helper_columns import unique_helper_name
from mloda.community.feature_groups.data_operations.pandas_helpers import (
    FIXED_FREQ_ALIASES,
    PANDAS_AGG_FUNCS,
    apply_null_safe_agg,
    coerce_count_dtype,
    null_safe_groupby,
    string_source,
    sum_source,
)
from mloda.community.feature_groups.data_operations.row_changing.resample.base import (
    RESAMPLE_AGGS,
    ResampleAgg,
    ResampleFeatureGroup,
)


class PandasResample(Implementation[ResampleFeatureGroup]):
    """Pandas backend for resample."""

    feature_group = ResampleFeatureGroup
    compute_framework = PandasDataFrame
    divergences = (
        Divergence(
            kind=DivergenceKind.VARIANT,
            variant="nan_as_null",
            cause=Cause.BACKEND,
            subtypes=frozenset({"sum", "mean"}),
            reason="skips NaN",
        ),
        Divergence(
            kind=DivergenceKind.VARIANT,
            variant="nan_as_null",
            cause=Cause.BACKEND,
            subtypes=frozenset({"count"}),
            reason="does not count NaN",
        ),
    )

    @classmethod
    def calculate(
        cls, group: type[ResampleFeatureGroup], data: Any, features: FeatureSet, framework: ComputeFramework | None
    ) -> Any:
        return group.resample(
            data, features, compute_resample=cls._compute_resample, timestamp_type=cls._timestamp_type
        )

    @classmethod
    def _timestamp_type(cls, data: pd.DataFrame, col: str) -> object | None:
        return data[col].dtype if pd.api.types.is_datetime64_any_dtype(data[col]) else None

    @classmethod
    def _compute_resample(
        cls,
        data: pd.DataFrame,
        aggs: list[ResampleAgg],
        time_column: str,
        partition_by: list[str],
        n: int,
        unit: str,
    ) -> pd.DataFrame:
        for spec in aggs:
            if spec.agg not in PANDAS_AGG_FUNCS:
                raise ValueError(
                    f"Unsupported resample agg {spec.agg!r} for Pandas; supported: {sorted(RESAMPLE_AGGS)}."
                )

        data = data.copy()
        # Floor the time column in place (bucket start keeps the original name).
        data[time_column] = data[time_column].dt.floor(f"{n}{FIXED_FREQ_ALIASES[unit]}")

        keys = [*partition_by, time_column]
        result: pd.DataFrame | None = None
        for spec in aggs:
            source_col = spec.source_col
            frame = data
            restore_object = False
            converted: pd.Series[Any] | None = None
            if spec.agg == "sum":
                converted = sum_source(data[spec.source_col])
            elif spec.agg in ("min", "max"):
                original = data[spec.source_col]
                converted = string_source(original)
                restore_object = converted is not original
                if not restore_object:
                    converted = None
            if converted is not None:
                # Convert into a helper column: data is shared and the source may be a key.
                source_col = unique_helper_name("__mloda_agg_source__", set(data.columns) | {spec.feature_name})
                frame = data[keys].assign(**{source_col: converted})
            grouped = null_safe_groupby(frame, keys, source_col)
            part = (
                apply_null_safe_agg(grouped, PANDAS_AGG_FUNCS[spec.agg], spec.agg)
                .rename(spec.feature_name)
                .reset_index()
            )
            if restore_object:
                part[spec.feature_name] = (
                    part[spec.feature_name].astype(object).where(part[spec.feature_name].notna(), None)
                )
            coerce_count_dtype(part, spec.feature_name, spec.agg)

            if result is None:
                result = part
            else:
                # Same data and keys, so the group order is identical: attach positionally (keys may be null).
                result[spec.feature_name] = part[spec.feature_name].array

        assert result is not None
        return result
