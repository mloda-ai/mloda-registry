"""PyArrow implementation for window aggregation feature groups.

Uses PyArrow's native ``Table.group_by().aggregate()`` API for vectorized,
C++-backed aggregation. The aggregate is computed per partition in C++ and
then broadcast back to every row via an index-list collected during the
same group_by call.
"""

from __future__ import annotations

from typing import Any

import pyarrow as pa
import pyarrow.compute as pc
from mloda.provider import ComputeFramework, FeatureSet, Implementation
from mloda.user.pyarrow import PyArrowTable

from mloda.community.feature_groups.data_operations.base import SUM_OVERFLOW_WRAPS
from mloda.community.feature_groups.data_operations.errors import unsupported_agg_type_error
from mloda.community.feature_groups.data_operations.helper_columns import unique_helper_name
from mloda.community.feature_groups.data_operations.mask_utils import MASKED_SOURCE_HELPER, apply_pyarrow_mask
from mloda.community.feature_groups.data_operations.pyarrow_helpers import (
    needs_all_nan_repair,
    restore_all_nan_extrema,
)
from mloda.community.feature_groups.data_operations.row_preserving.window_aggregation.base import (
    WindowAggregationFeatureGroup,
)

_PA_AGG_FUNCS: dict[str, str] = {
    "sum": "sum",
    "avg": "mean",
    "mean": "mean",
    "count": "count",
    "min": "min",
    "max": "max",
    "nunique": "count_distinct",
}

_VARIANCE_FUNCS: dict[str, tuple[str, int]] = {
    "std": ("stddev", 0),
    "var": ("variance", 0),
    "std_pop": ("stddev", 0),
    "std_samp": ("stddev", 1),
    "var_pop": ("variance", 0),
    "var_samp": ("variance", 1),
}

_ORDERED_FUNCS: dict[str, str] = {
    "first": "first",
    "last": "last",
}

_SUPPORTED_AGG_TYPES = {*_PA_AGG_FUNCS, *_VARIANCE_FUNCS, *_ORDERED_FUNCS}


class PyArrowWindowAggregation(Implementation[WindowAggregationFeatureGroup]):
    feature_group = WindowAggregationFeatureGroup
    compute_framework = PyArrowTable
    divergences = (SUM_OVERFLOW_WRAPS,)
    supported = frozenset(_SUPPORTED_AGG_TYPES)

    @classmethod
    def calculate(
        cls,
        group: type[WindowAggregationFeatureGroup],
        data: Any,
        features: FeatureSet,
        framework: ComputeFramework | None,
    ) -> Any:
        return group.aggregate(data, features, compute_window=cls._compute_window)

    @classmethod
    def _compute_window(
        cls,
        table: pa.Table,
        feature_name: str,
        source_col: str,
        partition_by: list[str],
        agg_type: str,
        order_by: str | None = None,
        mask_spec: list[tuple[str, str, Any]] | None = None,
    ) -> pa.Table:
        # ``idx_col`` itself is collision-free, but the group-by below derives
        # ``f"{idx_col}_list"`` (and ``agg_col = f"{source_col}_{pa_func}"``, ``f"{nan_col}_all"``) on the
        # grouped table without re-checking. These derived names are assumed absent
        # from the input; a user column named exactly ``{idx_col}_list`` could shadow
        # the list column. This is the same naming assumption as the pre-existing
        # ``agg_col`` and is not separately guarded.
        idx_col = unique_helper_name("__mloda_wa_idx__", set(table.column_names) | {feature_name})

        num_rows = table.num_rows
        t_with_idx = table.append_column(idx_col, pa.array(range(num_rows)))

        # Keys and order stay unmasked; the masked values are aggregated under a temp name.
        agg_source = source_col
        if mask_spec is not None:
            agg_source = unique_helper_name(MASKED_SOURCE_HELPER, set(table.column_names) | {feature_name, idx_col})
            t_with_idx = t_with_idx.append_column(agg_source, apply_pyarrow_mask(table, source_col, mask_spec))

        if agg_type in _PA_AGG_FUNCS:
            pa_func = _PA_AGG_FUNCS[agg_type]
            entries: list[tuple[str, str]] = [(agg_source, pa_func), (idx_col, "list")]
            # Older Arrow returns +/-inf for all-NaN extrema: a grouped all(is_nan) flag marks those groups.
            nan_col = None
            if needs_all_nan_repair(agg_type, t_with_idx.column(agg_source).type):
                nan_col = unique_helper_name("__mloda_wa_nan__", set(t_with_idx.column_names) | {feature_name})
                t_with_idx = t_with_idx.append_column(nan_col, pc.is_nan(t_with_idx.column(agg_source)))
                entries.append((nan_col, "all"))
            grouped = t_with_idx.group_by(partition_by).aggregate(entries)
            agg_col = f"{agg_source}_{pa_func}"
            if nan_col is not None:
                corrected = restore_all_nan_extrema(grouped.column(agg_col), grouped.column(f"{nan_col}_all"))
                grouped = grouped.set_column(grouped.schema.get_field_index(agg_col), agg_col, corrected)

        elif agg_type in _VARIANCE_FUNCS:
            pa_func, ddof = _VARIANCE_FUNCS[agg_type]
            grouped = t_with_idx.group_by(partition_by).aggregate(
                [
                    (agg_source, pa_func, pc.VarianceOptions(ddof=ddof)),
                    (idx_col, "list"),
                ]
            )
            agg_col = f"{agg_source}_{pa_func}"

        elif agg_type in _ORDERED_FUNCS:
            return cls._compute_ordered(
                table, t_with_idx, feature_name, agg_source, partition_by, agg_type, order_by, idx_col
            )

        else:
            raise unsupported_agg_type_error(agg_type, _SUPPORTED_AGG_TYPES, framework="PyArrow")

        result_type = pa.int64() if agg_type in ("count", "nunique") else None
        return cls._broadcast(table, grouped, agg_col, feature_name, num_rows, idx_col, result_type)

    @classmethod
    def _compute_ordered(
        cls,
        table: pa.Table,
        t_with_idx: pa.Table,
        feature_name: str,
        source_col: str,
        partition_by: list[str],
        agg_type: str,
        order_by: str | None,
        idx_col: str,
    ) -> pa.Table:
        pa_func = _ORDERED_FUNCS[agg_type]
        sort_keys = [(col, "ascending") for col in partition_by]
        if order_by:
            sort_keys.append((order_by, "ascending"))
        indices = pc.sort_indices(t_with_idx, sort_keys=sort_keys)
        sorted_t = t_with_idx.take(indices)

        grouped = sorted_t.group_by(partition_by, use_threads=False).aggregate(
            [
                (source_col, pa_func),
                (idx_col, "list"),
            ]
        )
        agg_col = f"{source_col}_{pa_func}"

        return cls._broadcast(table, grouped, agg_col, feature_name, table.num_rows, idx_col)

    @classmethod
    def _broadcast(
        cls,
        original_table: pa.Table,
        grouped: pa.Table,
        agg_col: str,
        feature_name: str,
        num_rows: int,
        idx_col: str,
        result_type: pa.DataType | None = None,
    ) -> pa.Table:
        idx_list_col = f"{idx_col}_list"
        result_values: list[Any] = [None] * num_rows

        for g in range(grouped.num_rows):
            agg_val = grouped.column(agg_col)[g].as_py()
            indices = grouped.column(idx_list_col)[g].as_py()
            for idx in indices:
                result_values[idx] = agg_val

        # The aggregate's own type keeps the output type on zero rows, where inference gives a null type.
        result_type = result_type or grouped.schema.field(agg_col).type
        return original_table.append_column(feature_name, pa.array(result_values, type=result_type))
