"""SQLite implementation for offset feature groups."""

from __future__ import annotations

from typing import Any

import pyarrow as pa
from mloda.provider import ComputeFramework, FeatureSet, Implementation
from mloda.user.sqlite import OrderBy, SqliteFramework, SqliteRelation, pick_helper_column_name, quote_ident

from mloda.community.feature_groups.data_operations.row_preserving.arithmetic.sqlite_numeric_source import (
    sqlite_non_numeric_descriptor,
)
from mloda.community.feature_groups.data_operations.row_preserving.offset.base import (
    DIFF_OVERFLOW_SQLITE_REAL,
    OffsetFeatureGroup,
)
from mloda.community.feature_groups.data_operations.sqlite_helpers import hinted_types


class SqliteOffset(Implementation[OffsetFeatureGroup]):
    feature_group = OffsetFeatureGroup
    compute_framework = SqliteFramework
    divergences = (DIFF_OVERFLOW_SQLITE_REAL,)

    @classmethod
    def calculate(
        cls, group: type[OffsetFeatureGroup], data: Any, features: FeatureSet, framework: ComputeFramework | None
    ) -> Any:
        return group.offset(data, features, compute_offset=cls._compute_offset)

    @classmethod
    def _compute_offset(
        cls,
        data: SqliteRelation,
        feature_name: str,
        source_col: str,
        partition_by: list[str],
        order_by: str,
        offset_type: str,
    ) -> SqliteRelation:
        if offset_type.startswith(("diff_", "pct_change_")):
            descriptor = sqlite_non_numeric_descriptor(data, source_col)
            # Booleans have INTEGER affinity; only the type hint tells them apart.
            hint = hinted_types(data).get(source_col)
            if descriptor is None and hint is not None and pa.types.is_boolean(hint):
                descriptor = "SQLite type hint 'bool'"
            if descriptor is not None:
                raise ValueError(f"Source column {source_col!r} must be numeric for {offset_type}; got {descriptor}.")

        original_cols = list(data.columns)
        # rn breaks order_by ties by input position.
        rn = pick_helper_column_name(taken=set(data.columns) | {feature_name})
        tagged = data.with_row_number(rn)

        if offset_type in ("first_value", "last_value"):
            return cls._compute_first_last(
                tagged, rn, original_cols, feature_name, source_col, partition_by, order_by, offset_type
            )

        quoted_source = quote_ident(source_col)

        # NullPolicy.NULLS_LAST: ``OrderBy(order_by, nulls="last")`` renders
        # ``ORDER BY ... NULLS LAST``, equivalent to the old
        # ``CASE WHEN order IS NULL THEN 1 ELSE 0 END, order`` sort key.
        order_spec: list[str | OrderBy] = [OrderBy(order_by, nulls="last"), rn]

        if offset_type.startswith("pct_change_"):
            # The window result is wrapped in a CASE expression, so compute LAG into a
            # helper column, then apply the wrapper via a raw projection (Pattern W).
            offset_n = int(offset_type[len("pct_change_") :])
            prev = pick_helper_column_name(taken=set(tagged.columns) | {feature_name})
            rel = tagged.window(
                f"LAG({quoted_source}, {offset_n})",
                prev,
                partition_by=partition_by,
                order_by=order_spec,
            )
            qhelper = quote_ident(prev)
            wrapper = (
                f"CASE WHEN {qhelper} IS NOT NULL AND {qhelper} != 0 "
                f"THEN ({quoted_source} - {qhelper}) * 1.0 / {qhelper} END"
            )
            rel = rel.select(_raw_sql=f"*, {wrapper} AS {quote_ident(feature_name)}")
            return rel.select(*original_cols, feature_name)

        if offset_type.startswith("lag_"):
            offset_n = int(offset_type[len("lag_") :])
            func = f"LAG({quoted_source}, {offset_n})"
        elif offset_type.startswith("lead_"):
            offset_n = int(offset_type[len("lead_") :])
            func = f"LEAD({quoted_source}, {offset_n})"
        elif offset_type.startswith("diff_"):
            offset_n = int(offset_type[len("diff_") :])
            # OVER binds to LAG only, so the subtraction stays outside the window.
            func = f"{quoted_source} - LAG({quoted_source}, {offset_n})"
        else:
            supported = "lag, lead, diff, pct_change, first_value, last_value"
            raise ValueError(f"Unsupported offset type for SQLite: {offset_type}. Supported types: {supported}")

        rel = tagged.window(func, feature_name, partition_by=partition_by, order_by=order_spec)
        return rel.select(*original_cols, feature_name)

    @classmethod
    def _compute_first_last(
        cls,
        tagged: SqliteRelation,
        rn: str,
        original_cols: list[str],
        feature_name: str,
        source_col: str,
        partition_by: list[str],
        order_by: str,
        offset_type: str,
    ) -> SqliteRelation:
        """SQLite lacks IGNORE NULLS, so a null flag sorts non-null sources first."""
        quoted_source = quote_ident(source_col)
        flag = pick_helper_column_name(taken=set(tagged.columns) | {feature_name})
        flagged = tagged.select(_raw_sql=f"*, {quoted_source} IS NULL AS {quote_ident(flag)}")

        order_spec: list[str | OrderBy]
        if offset_type == "first_value":
            order_spec = [flag, OrderBy(order_by, nulls="last"), rn]
        else:
            order_spec = [flag, OrderBy(order_by, descending=True, nulls="first"), OrderBy(rn, descending=True)]
        rel = flagged.window(
            f"FIRST_VALUE({quoted_source})", feature_name, partition_by=partition_by, order_by=order_spec
        )
        return rel.select(*original_cols, feature_name)
