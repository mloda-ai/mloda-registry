"""PyArrow implementation of resample (a first backend).

Epoch-anchored ``pyarrow.compute.floor_temporal`` floor, then ``Table.group_by`` /
``aggregate``. PyArrow's ``sum`` / ``mean`` over an all-null bucket return
``None`` and ``count`` returns the non-null count (0), which matches the reference.
"""

from __future__ import annotations

from typing import Any

import pyarrow as pa
import pyarrow.compute as pc
from mloda.provider import ComputeFramework, FeatureSet, Implementation
from mloda.user.pyarrow import PyArrowTable

from mloda.community.feature_groups.data_operations.base import SUM_OVERFLOW_WRAPS
from mloda.community.feature_groups.data_operations.pyarrow_helpers import (
    append_all_nan_flags,
    assert_temporal_timezone_supported,
    rename_aggregates_by_position,
    repair_all_nan_extrema,
)
from mloda.community.feature_groups.data_operations.row_changing.resample.base import (
    RESAMPLE_AGGS,
    ResampleAgg,
    ResampleFeatureGroup,
)

# Resample agg -> PyArrow group_by aggregate func name.
_PA_AGG_FUNCS: dict[str, str] = {
    "mean": "mean",
    "sum": "sum",
    "count": "count",
    "min": "min",
    "max": "max",
}


class PyArrowResample(Implementation[ResampleFeatureGroup]):
    """PyArrow backend."""

    feature_group = ResampleFeatureGroup
    compute_framework = PyArrowTable
    divergences = (SUM_OVERFLOW_WRAPS,)

    @classmethod
    def calculate(
        cls, group: type[ResampleFeatureGroup], data: Any, features: FeatureSet, framework: ComputeFramework | None
    ) -> Any:
        return group.resample(
            data,
            features,
            compute_resample=cls._compute_resample,
            column_semantics=cls.compute_framework.column_semantics,
        )

    @classmethod
    def _compute_resample(
        cls,
        data: pa.Table,
        aggs: list[ResampleAgg],
        time_column: str,
        partition_by: list[str],
        n: int,
        unit: str,
    ) -> pa.Table:
        for spec in aggs:
            if spec.agg not in _PA_AGG_FUNCS:
                raise ValueError(
                    f"Unsupported resample agg {spec.agg!r} for PyArrow; supported: {sorted(RESAMPLE_AGGS)}."
                )

        time_type = data.column(time_column).type
        if pa.types.is_null(time_type):
            raise ResampleFeatureGroup.time_column_error(time_column, "null")
        for spec in aggs:
            if spec.agg in ("min", "max") and pa.types.is_duration(data.column(spec.source_col).type):
                raise ValueError(
                    f"Resample {spec.agg!r} over duration source column {spec.source_col!r} "
                    "is not supported by PyArrow; use count."
                )

        assert_temporal_timezone_supported(time_type, time_column)

        # Floor the time column in place (bucket start keeps the original name).
        bucket = pc.floor_temporal(data.column(time_column), multiple=n, unit=unit)
        data = data.set_column(data.schema.get_field_index(time_column), time_column, bucket)

        keys = [*partition_by, time_column]
        names = [spec.feature_name for spec in aggs]
        taken = set(data.column_names) | set(names)
        data, nan_helpers = append_all_nan_flags(
            data, [(spec.agg, spec.source_col) for spec in aggs], taken, "__mloda_resample_nan__"
        )

        entries = [(spec.source_col, _PA_AGG_FUNCS[spec.agg]) for spec in aggs]
        entries.extend((helper, "all") for helper in nan_helpers.values())
        grouped = data.group_by(keys).aggregate(entries)
        result = rename_aggregates_by_position(grouped, keys, [*names, *nan_helpers.values()])

        # Older Arrow returns +/-inf for all-NaN extrema; repair only those buckets.
        specs = [(spec.feature_name, spec.agg, spec.source_col) for spec in aggs]
        return repair_all_nan_extrema(result, specs, nan_helpers)
