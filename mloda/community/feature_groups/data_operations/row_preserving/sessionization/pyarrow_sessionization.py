"""PyArrow implementation of gap-threshold sessionization.

The cross-framework reference is the kit's pure Python ``reference_sessionization``. The
computation is fully native (Arrow compute kernels, no per-row Python loop):
rows are sorted by ``[*partition_by, order_col]`` ascending (null timestamps
last), the gap to the previous row and the partition boundary are derived with
shifted-slice comparisons. ``is_new`` is true for a null timestamp (nulls never
tie), a partition change, or a gap above the threshold; it is cumulatively summed
(``pc.cumulative_sum``) to produce the 0-based session id, then the result is
scattered back to the original row order.
"""

from __future__ import annotations

from typing import Any

import pyarrow as pa
import pyarrow.compute as pc
from mloda.provider import MICROS_PER_SECOND, ComputeFramework, FeatureSet, Implementation
from mloda.user.pyarrow import PyArrowTable

from mloda.community.feature_groups.data_operations.pyarrow_helpers import nan_safe_not_equal
from mloda.community.feature_groups.data_operations.row_preserving.sessionization.base import (
    SessionizationFeatureGroup,
)


class PyArrowSessionization(Implementation[SessionizationFeatureGroup]):
    feature_group = SessionizationFeatureGroup
    compute_framework = PyArrowTable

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
        data: pa.Table,
        feature_name: str,
        order_col: str,
        threshold_seconds: int,
        partition_by: list[str],
    ) -> pa.Table:
        order_type = data.column(order_col).type
        if not pa.types.is_timestamp(order_type):
            raise ValueError(f"Order column {order_col!r} must be a timestamp for sessionization; got {order_type}.")

        n = data.num_rows
        if n == 0:
            return data.append_column(feature_name, pa.array([], type=pa.int64()))

        sort_keys = [(col, "ascending") for col in (*partition_by, order_col)]
        perm = pc.sort_indices(data, sort_keys=sort_keys)
        sorted_tbl = data.take(perm)

        # View the timestamp as int64 in its own unit (no lossy cast) and scale the threshold to it.
        col = sorted_tbl.column(order_col)
        ts_int = pc.cast(col, pa.int64())
        unit_per_second = {"s": 1, "ms": 1_000, "us": MICROS_PER_SECOND, "ns": 1_000_000_000}[order_type.unit]
        threshold_scaled = threshold_seconds * unit_per_second

        if n == 1:
            is_new = pa.array([True], type=pa.bool_())
        else:
            diff = pc.subtract(ts_int.slice(1), ts_int.slice(0, n - 1))
            # Rows are sorted ascending, so a negative gap is an int64 wraparound.
            too_far = pc.greater(diff, pa.scalar(threshold_scaled, type=pa.int64()))
            wrapped = pc.less(diff, pa.scalar(0, type=pa.int64()))
            gap_new = pc.fill_null(pc.or_(too_far, wrapped), False)
            ts_null = pc.is_null(ts_int.slice(1))

            part_changed: pa.Array = pa.array([False] * (n - 1), type=pa.bool_())
            for col in partition_by:
                sorted_col = sorted_tbl.column(col)
                # NaN-safe: two NaN neighbours merge into one session, like Table.group_by().
                curr, prev = sorted_col.slice(1), sorted_col.slice(0, n - 1)
                curr_null, prev_null = pc.is_null(curr), pc.is_null(prev)
                # null vs null is the same partition, null vs value is a change.
                changed = pc.if_else(
                    pc.or_(curr_null, prev_null),
                    pc.not_equal(curr_null, prev_null),
                    pc.fill_null(nan_safe_not_equal(curr, prev), False),
                )
                part_changed = pc.or_(part_changed, changed)

            tail = pc.or_(pc.or_(gap_new, part_changed), ts_null)
            tail_arr = pc.cast(tail, pa.bool_())
            if isinstance(tail_arr, pa.ChunkedArray):
                tail_arr = tail_arr.combine_chunks()
            is_new = pa.concat_arrays([pa.array([True], type=pa.bool_()), tail_arr])

        sessions_sorted = pc.subtract(
            pc.cumulative_sum(pc.cast(is_new, pa.int64())),
            pa.scalar(1, type=pa.int64()),
        )

        # Scatter the session ids back to the original row order.
        inv = pc.sort_indices(perm)
        sessions = pc.take(sessions_sorted, inv)

        return data.append_column(feature_name, pc.cast(sessions, pa.int64()))
