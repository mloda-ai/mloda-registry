"""SQLite implementation of gap-threshold sessionization.

SQLite has no native timestamp type and no ``.query()`` relational method, so
the session ids are computed by running raw SQL directly against the relation's
table, fetching them in input order
(a ``ROW_NUMBER()`` tag; views have no ``rowid``), and appending via ``append_column``.

Instant ordering
----------------

The order column is compared as integer microseconds through core's instant
function, so mixed offsets order by instant and the gap test is exact.
"""

from __future__ import annotations

import functools
import sqlite3
from typing import Any

from mloda.provider import MICROS_PER_SECOND, ComputeFramework, FeatureSet, Implementation
from mloda.user.sqlite import SqliteFramework, SqliteRelation, pick_helper_column_name, quote_ident

from mloda.community.feature_groups.data_operations.row_preserving.sessionization.base import (
    SessionizationFeatureGroup,
)
from mloda.community.feature_groups.data_operations.sqlite_helpers import (
    instant_expr,
    require_readable_keys,
    unreadable_instant_error,
)


class SqliteSessionization(Implementation[SessionizationFeatureGroup]):
    feature_group = SessionizationFeatureGroup
    compute_framework = SqliteFramework

    @classmethod
    def calculate(
        cls,
        group: type[SessionizationFeatureGroup],
        data: Any,
        features: FeatureSet,
        framework: ComputeFramework | None,
    ) -> Any:
        return group.sessionize(data, features, compute_session=functools.partial(cls._compute_session, checked=data))

    @classmethod
    def _compute_session(
        cls,
        data: SqliteRelation,
        feature_name: str,
        order_col: str,
        threshold_seconds: int,
        partition_by: list[str],
        *,
        checked: SqliteRelation | None = None,
    ) -> SqliteRelation:
        # The unchained input: checking the chained relation would re-run every earlier window view.
        checked = data if checked is None else checked
        require_readable_keys(checked, partition_by, "SQLite sessionization: partition_by column")
        # Safety: every identifier (order column, partition columns, table name)
        # is quoted via quote_ident(); the only interpolated literal is the
        # integer threshold_seconds. No user-controlled string is inlined unquoted.
        rn = pick_helper_column_name(taken=set(data.columns) | {feature_name})
        q_rn = quote_ident(rn)
        taken = set(data.columns) | {feature_name, rn}
        inst = pick_helper_column_name(taken=taken)
        taken.add(inst)
        q_inst = quote_ident(inst)
        part_names = []
        for _ in partition_by:
            name = pick_helper_column_name(taken=taken)
            taken.add(name)
            part_names.append(quote_ident(name))

        partition_clause = f"PARTITION BY {', '.join(part_names)} " if part_names else ""
        # rn breaks (partition, order) ties by input position in both windows.
        window_def = f"w AS ({partition_clause}ORDER BY {q_inst} NULLS LAST, {q_rn})"
        order_keys = ", ".join([*[f"{c} NULLS LAST" for c in part_names], f"{q_inst} NULLS LAST", q_rn])

        gap_us = f"({q_inst} - LAG({q_inst}) OVER w)"
        # Null timestamps sort last, so a null LAG (first in partition, or previous row null) means new.
        is_new_expr = (
            f"CASE WHEN {q_inst} IS NULL OR LAG({q_inst}) OVER w IS NULL "
            f"OR {gap_us} > {threshold_seconds * MICROS_PER_SECOND} THEN 1 ELSE 0 END"
        )

        # Partition keys follow core's sort key (instant for hinted timestamps); computed once here.
        key_cols = ", ".join(
            [
                *[f"{data._sort_key(c)} AS {n}" for c, n in zip(partition_by, part_names, strict=True)],
                f"{instant_expr(data, order_col)} AS {q_inst}",
            ]
        )
        inner_cols = ", ".join([*part_names, q_inst])
        tagged = data.with_row_number(rn)
        q_table = quote_ident(tagged.table_name)
        sql = (
            f"SELECT sid FROM ("  # nosec
            f"SELECT {q_rn}, "
            f"(SUM(is_new) OVER (ORDER BY {order_keys} ROWS BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW) - 1) AS sid "
            f"FROM ("
            f"SELECT {q_rn}, {inner_cols}, {is_new_expr} AS is_new "
            f"FROM (SELECT {q_rn}, {key_cols} FROM {q_table}) "
            f"WINDOW {window_def}"
            f")"
            f") ORDER BY {q_rn}"
        )
        try:
            values = [int(row[0]) for row in data.connection.execute(sql).fetchall()]
        except sqlite3.OperationalError as exc:
            error = unreadable_instant_error(data, order_col, "SQLite sessionization: time column")
            if error is None:
                raise
            raise error from exc
        finally:
            tagged.drop()

        if not values:
            # The fetch path has no declared type on zero rows; a typed raw select keeps the id integer.
            data._ensure_column_absent(feature_name)
            return data.select(_raw_sql=f"*, CAST(0 AS INTEGER) AS {quote_ident(feature_name)}")
        return data.append_column(feature_name, values)
