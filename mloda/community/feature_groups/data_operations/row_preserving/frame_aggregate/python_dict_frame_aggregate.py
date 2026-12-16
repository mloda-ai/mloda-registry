"""PythonDict implementation for frame aggregate feature groups.

Builds per-partition-group row lists (stable-sorted by ``order_by``, nulls
last), then for each row computes a window of prior/current rows per the
frame type and reduces it with the requested aggregation type. Time windows
are left-open: they start at core's ``TimeRule.shift`` and compare UTC instants.
"""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any

from mloda.provider import DEFAULT_TIME_RULE, ComputeFramework, FeatureSet, Implementation, TimeRule, TimeValueError
from mloda.user.python_dict import (
    PythonDictFramework,
    row_count,
)

from mloda.community.feature_groups.data_operations.base import SUM_OVERFLOW_UNBOUNDED
from mloda.community.feature_groups.data_operations.errors import (
    unsupported_agg_type_error,
    unsupported_frame_type_error,
)
from mloda.community.feature_groups.data_operations.mask_utils import build_mask_from_spec
from mloda.community.feature_groups.data_operations.python_dict_helpers import (
    group_key_value,
    is_nan,
    partition_sort_key,
    reduce_agg,
)
from mloda.community.feature_groups.data_operations.row_preserving.frame_aggregate.base import (
    FrameAggregateFeatureGroup,
)

# Frame aggregation's order-independent aggregation-type subset (no mode/nunique/
# first/last, no ddof-variant spellings); mirrors base.py's ``_AGGREGATION_TYPES``.
_SUPPORTED_AGG_TYPES: frozenset[str] = frozenset({"sum", "avg", "count", "min", "max", "std", "var", "median"})


def _instant(value: Any) -> Any:
    """An aware datetime as its UTC instant (same-zone aware values compare by wall time); anything else unchanged."""
    if isinstance(value, datetime) and value.tzinfo is not None:
        return value.astimezone(timezone.utc)
    return value


class PythonDictFrameAggregate(Implementation[FrameAggregateFeatureGroup]):
    feature_group = FrameAggregateFeatureGroup
    compute_framework = PythonDictFramework
    divergences = (SUM_OVERFLOW_UNBOUNDED,)

    @classmethod
    def calculate(
        cls,
        group: type[FrameAggregateFeatureGroup],
        data: Any,
        features: FeatureSet,
        framework: ComputeFramework | None,
    ) -> Any:
        return group.aggregate(data, features, compute_frame=cls._compute_frame)

    @classmethod
    def _compute_frame(
        cls,
        data: dict[str, list[Any]],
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
    ) -> dict[str, list[Any]]:
        if frame_type not in FrameAggregateFeatureGroup.SUPPORTED_FRAME_TYPES:
            raise unsupported_frame_type_error(
                frame_type, FrameAggregateFeatureGroup.SUPPORTED_FRAME_TYPES, framework="PythonDict"
            )
        if agg_type not in _SUPPORTED_AGG_TYPES:
            raise unsupported_agg_type_error(
                agg_type, _SUPPORTED_AGG_TYPES, framework="PythonDict", operation="frame aggregate"
            )

        partition_by = list(partition_by)
        num_rows = row_count(data)

        order_vals = data[order_by]
        source_values = data[source_col]

        if mask_spec is not None:
            mask = build_mask_from_spec(PythonDictFramework.mask_engine(), data, mask_spec)
            source_values = [v if m else None for v, m in zip(source_values, mask)]

        partition_cols = [data[col] for col in partition_by]

        groups: dict[tuple[Any, ...], list[tuple[int, Any, Any]]] = {}
        for i in range(num_rows):
            key = tuple(group_key_value(col[i]) for col in partition_cols)
            groups.setdefault(key, []).append((i, order_vals[i], source_values[i]))

        for rows in groups.values():
            rows.sort(key=lambda t: partition_sort_key(_instant(t[1])))

        result_values: list[Any] = [None] * num_rows

        for rows in groups.values():
            for pos, (orig_idx, order_val, _val) in enumerate(rows):
                if frame_type == "rolling":
                    wsize = int(frame_size) if frame_size is not None else 1
                    window_start = max(0, pos - wsize + 1)
                    window = [r[2] for r in rows[window_start : pos + 1]]
                elif frame_type in ("cumulative", "expanding"):
                    window = [r[2] for r in rows[: pos + 1]]
                elif frame_type == "time":
                    try:
                        window = cls._time_window(
                            rows, pos, order_val, frame_size or 1, str(frame_unit or "day"), time_rule
                        )
                    except TimeValueError as exc:
                        raise TimeValueError(
                            f"PythonDict frame aggregate (time frame): order_by column {order_by!r}: {exc}"
                        ) from exc
                else:  # pragma: no cover - guarded by the SUPPORTED_FRAME_TYPES check above
                    raise unsupported_frame_type_error(
                        frame_type, FrameAggregateFeatureGroup.SUPPORTED_FRAME_TYPES, framework="PythonDict"
                    )

                result_values[orig_idx] = cls._reduce_window(window, agg_type)

        result = dict(data)
        result[feature_name] = result_values
        return result

    @classmethod
    def _time_window(
        cls,
        rows: list[tuple[int, Any, Any]],
        pos: int,
        current_order: Any,
        size: int,
        unit: str,
        time_rule: TimeRule,
    ) -> list[Any]:
        """Collect values within a time-based window ending at the current row.

        A null or NaN ``current_order`` returns just the row's own value.
        """
        if current_order is None or is_nan(current_order):
            return [rows[pos][2]]

        window_start = _instant(time_rule.shift(current_order, -size, unit))

        return [r[2] for r in rows[: pos + 1] if r[1] is not None and _instant(r[1]) > window_start]

    @classmethod
    def _reduce_window(cls, values: list[Any], agg_type: str) -> Any:
        """Reduce one window's raw (possibly null-containing) values to a single result.

        ``std``/``var`` are always the population variant (ddof=0), matching DuckDB's
        STDDEV_POP/VAR_POP mapping and Polars' rolling_std/var(ddof=0), and matching the
        shared ``reduce_agg``'s ``std``/``var`` keys.
        """
        if agg_type not in _SUPPORTED_AGG_TYPES:
            raise unsupported_agg_type_error(
                agg_type, _SUPPORTED_AGG_TYPES, framework="PythonDict", operation="frame aggregate"
            )
        return reduce_agg(agg_type, values)
