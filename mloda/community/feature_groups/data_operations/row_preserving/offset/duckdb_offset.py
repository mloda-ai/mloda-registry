"""DuckDB implementation for offset feature groups."""

from __future__ import annotations

from typing import Any

from mloda.provider import ComputeFramework, FeatureSet, Implementation
from mloda.user.duckdb import (
    DuckDBFramework,
    DuckdbRelation,
    OrderBy,
    Unbounded,
    WindowFrame,
    pick_helper_column_name,
    quote_ident,
)

from mloda.community.feature_groups.data_operations.duckdb_helpers import (
    NARROW_INTEGER_TYPES,
    assert_whole_microseconds,
    column_types,
    with_input_position,
)
from mloda.community.feature_groups.data_operations.row_preserving.offset.base import (
    OffsetFeatureGroup,
)


def _bool_descriptor(data: DuckdbRelation, source_col: str) -> str | None:
    source_type = column_types(data)[source_col].upper()
    return source_type if source_type == "BOOLEAN" else None


class DuckdbOffset(Implementation[OffsetFeatureGroup]):
    feature_group = OffsetFeatureGroup
    compute_framework = DuckDBFramework

    @classmethod
    def calculate(
        cls, group: type[OffsetFeatureGroup], data: Any, features: FeatureSet, framework: ComputeFramework | None
    ) -> Any:
        return group.offset(data, features, compute_offset=cls._compute_offset, unsupported_source=_bool_descriptor)

    @classmethod
    def _compute_offset(
        cls,
        data: DuckdbRelation,
        feature_name: str,
        source_col: str,
        partition_by: list[str],
        order_by: str,
        offset_type: str,
    ) -> DuckdbRelation:
        # rn breaks order_by ties by input position.
        return with_input_position(
            data,
            feature_name,
            lambda rel, rn: cls._offset_window(rel, rn, feature_name, source_col, partition_by, order_by, offset_type),
        )

    @classmethod
    def _offset_window(
        cls,
        data: DuckdbRelation,
        rn: str,
        feature_name: str,
        source_col: str,
        partition_by: list[str],
        order_by: str,
        offset_type: str,
    ) -> DuckdbRelation:
        quoted_source = quote_ident(source_col)
        numeric_source = quoted_source
        source_type = column_types(data).get(source_col, "").upper()
        if source_type in NARROW_INTEGER_TYPES:
            numeric_source = f"CAST({quoted_source} AS BIGINT)"
        elif source_type == "UBIGINT":
            numeric_source = f"CAST({quoted_source} AS HUGEINT)"  # lossless, so the difference cannot wrap
        order_spec: list[str | OrderBy] = [OrderBy(order_by, nulls="last"), rn]

        if offset_type.startswith("diff_"):
            if source_type == "TIMESTAMPTZ_NS":
                raise ValueError(
                    f"Offset diff source column {source_col!r} has type TIMESTAMPTZ_NS, which DuckDB cannot "
                    "subtract; floor the values to whole microseconds and cast to TIMESTAMPTZ first."
                )
            assert_whole_microseconds(data, source_col, "Offset diff source column")

        offset_expr: str
        frame: WindowFrame | None = None

        if offset_type.startswith("lag_"):
            offset_n = int(offset_type[len("lag_") :])
            offset_expr = f"LAG({quoted_source}, {offset_n})"
        elif offset_type.startswith("lead_"):
            offset_n = int(offset_type[len("lead_") :])
            offset_expr = f"LEAD({quoted_source}, {offset_n})"
        elif offset_type.startswith("diff_") and source_type != "UBIGINT":
            offset_n = int(offset_type[len("diff_") :])
            # SQL binds OVER to the LAG term only, matching the original behaviour.
            offset_expr = f"{numeric_source} - LAG({numeric_source}, {offset_n})"
        elif offset_type.startswith(("diff_", "pct_change_")):
            offset_n = int(offset_type.split("_")[-1])

            # The LAG window is referenced multiple times inside the CASE, so it
            # cannot be a single window func. Precompute LAG into a helper column,
            # then project the CASE referencing that helper (no OVER).
            prev = pick_helper_column_name(taken=set(data.columns) | {feature_name})
            qprev = quote_ident(prev)
            rel = data.window(
                f"LAG({numeric_source}, {offset_n})",
                prev,
                partition_by=partition_by,
                order_by=order_spec,
            )
            if offset_type.startswith("diff_"):
                case_expr = f"CAST({numeric_source} - {qprev} AS BIGINT)"  # strict: out of int64 raises
            else:
                case_expr = (
                    f"CASE WHEN {qprev} IS NOT NULL AND {qprev} != 0 "
                    f"THEN ({numeric_source} - {qprev}) / CAST({qprev} AS DOUBLE) END"
                )
            keep = ", ".join(quote_ident(c) for c in rel.columns if c != prev)
            return rel.project(f"{keep}, {case_expr} AS {quote_ident(feature_name)}")
        elif offset_type == "first_value":
            offset_expr = f"FIRST_VALUE({quoted_source} IGNORE NULLS)"
            # PyArrow parity: the reference scans the entire partition for
            # first/last non-null. DuckDB default ordered-window frame
            # (UNBOUNDED PRECEDING to CURRENT ROW) would make LAST_VALUE
            # return the current row. Explicit UNBOUNDED FOLLOWING gives
            # partition-wide visibility.
            frame = WindowFrame("rows", Unbounded(), Unbounded())
        elif offset_type == "last_value":
            offset_expr = f"LAST_VALUE({quoted_source} IGNORE NULLS)"
            frame = WindowFrame("rows", Unbounded(), Unbounded())
        else:
            raise ValueError(f"Unsupported offset type for DuckDB: {offset_type}")

        return data.window(offset_expr, feature_name, partition_by=partition_by, order_by=order_spec, frame=frame)
