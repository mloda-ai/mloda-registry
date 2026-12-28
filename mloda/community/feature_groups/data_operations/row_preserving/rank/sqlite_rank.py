"""SQLite implementation for rank feature groups."""

from __future__ import annotations

import functools
from typing import Any

import pyarrow as pa
from mloda.provider import ComputeFramework, FeatureSet, Implementation
from mloda.user.sqlite import OrderBy, SqliteFramework, SqliteRelation, pick_helper_column_name, quote_ident

from mloda.community.feature_groups.data_operations.row_preserving.rank.base import (
    RankFeatureGroup,
)
from mloda.community.feature_groups.data_operations.sqlite_helpers import require_readable_keys


class _BoolCastRelation(SqliteRelation):
    """Thin wrapper that casts specified columns from int to boolean in to_arrow_table.

    SQLite has no native boolean type, so boolean comparison results (0/1) are
    stored as INTEGER.  This wrapper ensures the Arrow table produced by
    ``to_arrow_table()`` uses ``pa.bool_()`` for the designated columns so that
    downstream ``to_pylist()`` returns Python ``True``/``False``.
    This ensures parity with the PyArrow reference, which returns native bool.
    """

    def __init__(self, base: SqliteRelation, bool_columns: set[str]) -> None:
        hints = base.type_hints
        if hints is not None:
            hints = [pa.bool_() if name in bool_columns else hint for name, hint in zip(base.columns, hints)]
        super().__init__(
            base.connection,
            base.table_name,
            _is_view=True,
            _types=hints,
            _probe=base._probe,
            _fallback_types=base._fallback_types,
        )
        self._bool_columns = bool_columns

    def to_arrow_table(self) -> pa.Table:
        table = super().to_arrow_table()
        for col_name in self._bool_columns:
            if col_name in table.column_names:
                idx = table.column_names.index(col_name)
                bool_array = pa.array([bool(v) for v in table.column(col_name).to_pylist()], type=pa.bool_())
                table = table.set_column(idx, col_name, bool_array)
        return table


# Rank functions natively supported by SQLite.
_SQLITE_RANK_FUNCS: dict[str, str] = {
    "row_number": "ROW_NUMBER()",
    "rank": "RANK()",
    "dense_rank": "DENSE_RANK()",
    "percent_rank": "PERCENT_RANK()",
}


class SqliteRank(Implementation[RankFeatureGroup]):
    feature_group = RankFeatureGroup
    compute_framework = SqliteFramework

    @classmethod
    def calculate(
        cls, group: type[RankFeatureGroup], data: Any, features: FeatureSet, framework: ComputeFramework | None
    ) -> Any:
        return group.rank(data, features, compute_rank=functools.partial(cls._compute_rank, checked=data))

    @classmethod
    def _compute_rank(
        cls,
        data: SqliteRelation,
        feature_name: str,
        partition_by: list[str],
        order_by: str,
        rank_type: str,
        *,
        checked: SqliteRelation | None = None,
    ) -> SqliteRelation:
        # The unchained input: checking the chained relation would re-run every earlier window view.
        checked = data if checked is None else checked
        require_readable_keys(checked, "SQLite rank", partition_by, order_by)

        # NullPolicy.NULLS_LAST: ``OrderBy(order_by, nulls="last")`` renders
        # ``ORDER BY ... NULLS LAST``, equivalent to the old
        # ``CASE WHEN order IS NULL THEN 1 ELSE 0 END, order`` sort key.
        original_cols = list(data.columns)

        if rank_type.startswith(("top_", "bottom_")):
            # The window result is wrapped in a boolean comparison, so compute
            # ROW_NUMBER() into a helper column, then apply the wrapper via a raw
            # projection (Pattern W). ``descending`` follows the top/bottom direction.
            is_top = rank_type.startswith("top_")
            prefix = "top_" if is_top else "bottom_"
            n_val = int(rank_type[len(prefix) :])
            # rn (input position) breaks order_by ties.
            rn = pick_helper_column_name(taken=set(data.columns) | {feature_name})
            helper = pick_helper_column_name(taken=set(data.columns) | {feature_name, rn})
            rel = data.with_row_number(rn).window(
                "ROW_NUMBER()",
                helper,
                partition_by=partition_by,
                order_by=[OrderBy(order_by, descending=is_top, nulls="last"), rn],
            )
            qhelper = quote_ident(helper)
            # A projection starting with ``*`` keeps the source column types (timestamp, date, bool).
            flagged = rel.select(_raw_sql=f"*, ({qhelper} <= {n_val}) AS {quote_ident(feature_name)}")
            result = flagged.select(*original_cols, feature_name)
            return _BoolCastRelation(result, {feature_name})

        if rank_type.startswith("ntile_"):
            ntile_n = int(rank_type[len("ntile_") :])
            rank_func = f"NTILE({ntile_n})"
        else:
            standard_func = _SQLITE_RANK_FUNCS.get(rank_type)
            if standard_func is None:
                raise ValueError(f"Unsupported rank type for SQLite: {rank_type}")
            rank_func = standard_func

        order_spec = [OrderBy(order_by, nulls="last")]
        if rank_type == "row_number" or rank_type.startswith("ntile_"):
            # rn (input position) breaks order_by ties; rank/dense_rank/percent_rank must not.
            rn = pick_helper_column_name(taken=set(data.columns) | {feature_name})
            return (
                data.with_row_number(rn)
                .window(rank_func, feature_name, partition_by=partition_by, order_by=[*order_spec, rn])
                .select(*original_cols, feature_name)
            )

        return data.window(rank_func, feature_name, partition_by=partition_by, order_by=order_spec)
