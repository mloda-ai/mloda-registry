"""Pure Python reference for frame aggregate: runs the loop of the group passed in with a kernel-backed compute.

pa.Table is only the I/O container; grouping, ordering and windowing run on ``to_pylist()`` lists.
"""

from __future__ import annotations

from datetime import datetime, timezone
from typing import TYPE_CHECKING, Any

from mloda.provider import DEFAULT_TIME_RULE, FeatureSet, TimeRule

from mloda.testing.feature_groups.data_operations.aggregation_helpers import (
    SUPPORTED_AGG_TYPES,
    aggregate,
    declared_type,
    ordered_groups,
    unsupported_agg_type_error,
)
from mloda.testing.feature_groups.data_operations.helpers import masked_column

if TYPE_CHECKING:
    import pyarrow as pa


def _compute_frame(
    table: pa.Table,
    feature_name: str,
    source_col: str,
    partition_by: list[str],
    order_by: str,
    agg_type: str,
    frame_type: str,
    frame_size: int | None = None,
    frame_unit: str | None = None,
    mask_spec: list[tuple[str, str, Any]] | None = None,
    time_rule: TimeRule = DEFAULT_TIME_RULE,
) -> pa.Table:
    import pyarrow as pa

    if agg_type not in SUPPORTED_AGG_TYPES:
        raise unsupported_agg_type_error(agg_type, SUPPORTED_AGG_TYPES, framework="Reference")

    out_type = declared_type(agg_type, table.schema.field(source_col).type)
    num_rows = table.num_rows
    keys = [table.column(col).to_pylist() for col in partition_by]
    order_vals = table.column(order_by).to_pylist()  # unmasked: the mask must not null the order key
    source = masked_column(table, source_col, mask_spec) if mask_spec is not None else table.column(source_col)
    source_vals = source.to_pylist()

    result_values: list[Any] = [None] * num_rows
    instants = [_instant(v) for v in order_vals]
    for indices in ordered_groups(keys, instants, num_rows):
        rows = [(i, order_vals[i], source_vals[i]) for i in indices]
        for pos, (orig_idx, order_val, _) in enumerate(rows):
            if frame_type == "rolling":
                wsize = int(frame_size) if frame_size is not None else 1
                window = [r[2] for r in rows[max(0, pos - wsize + 1) : pos + 1]]
            elif frame_type == "time":
                window = _time_window(rows, pos, order_val, frame_size or 1, str(frame_unit or "day"), time_rule)
            elif frame_type in ("cumulative", "expanding"):
                window = [r[2] for r in rows[: pos + 1]]
            else:
                raise ValueError(f"Unknown frame_type '{frame_type}'")

            result_values[orig_idx] = aggregate(window, agg_type)

    return table.append_column(feature_name, pa.array(result_values, type=out_type))


def _instant(value: Any) -> Any:
    """An aware datetime as its UTC instant (same-zone aware values compare by wall time); anything else unchanged."""
    if isinstance(value, datetime) and value.tzinfo is not None:
        return value.astimezone(timezone.utc)
    return value


def _time_window(
    rows: list[tuple[int, Any, Any]],
    pos: int,
    current_order: Any,
    size: int,
    unit: str,
    time_rule: TimeRule,
) -> list[Any]:
    """Values of the rows after the window start (core's time rule, left-open) through the current row."""
    if current_order is None:
        return [rows[pos][2]]

    window_start = _instant(time_rule.shift(current_order, -size, unit))
    return [r[2] for r in rows[: pos + 1] if r[1] is not None and _instant(r[1]) > window_start]


def reference_frame_aggregate(group: Any, table: pa.Table, features: FeatureSet) -> pa.Table:
    """Run the group's frame aggregate loop with the pure-Python reference compute."""
    return group.aggregate(table, features, compute_frame=_compute_frame)
