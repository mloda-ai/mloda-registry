"""SQLite implementation of ffill-by-time."""

from __future__ import annotations

import functools
from typing import Any

from mloda.provider import ComputeFramework, FeatureSet, Implementation
from mloda.user.sqlite import (
    CurrentRow,
    OrderBy,
    SqliteFramework,
    SqliteRelation,
    Unbounded,
    WindowFrame,
    pick_helper_column_name,
    quote_ident,
)

from mloda.community.feature_groups.data_operations.row_preserving.ffill.base import FfillFeatureGroup
from mloda.community.feature_groups.data_operations.sqlite_helpers import require_readable_keys


class SqliteFfill(Implementation[FfillFeatureGroup]):
    feature_group = FfillFeatureGroup
    compute_framework = SqliteFramework

    @classmethod
    def calculate(
        cls, group: type[FfillFeatureGroup], data: Any, features: FeatureSet, framework: ComputeFramework | None
    ) -> Any:
        return group.ffill(data, features, compute_ffill=functools.partial(cls._compute_ffill, checked=data))

    @classmethod
    def _compute_ffill(
        cls,
        data: SqliteRelation,
        feature_name: str,
        source_col: str,
        partition_by: list[str],
        order_by: str,
        *,
        checked: SqliteRelation | None = None,
    ) -> SqliteRelation:
        # The unchained input: checking the chained relation would re-run every earlier window view.
        checked = data if checked is None else checked
        require_readable_keys(checked, "SQLite ffill", partition_by, order_by)

        original_cols = list(data.columns)

        # SQLite does not support LAST_VALUE(... IGNORE NULLS), so ffill is built
        # from the classic two-window "fill group" idiom, both windows expressed
        # via the typed window helper:
        #   1. grp = COUNT(src) over (... ROWS UNBOUNDED PRECEDING .. CURRENT ROW)
        #      counts non-nulls seen so far; leading nulls get grp = 0.
        #   2. result = MAX(src) over (PARTITION BY [*partition_by, grp])
        #      picks the single non-null value of each fill group (the grp = 0
        #      leading-null group has no non-null -> MAX stays NULL).
        taken = set(data.columns) | {feature_name}
        grp = pick_helper_column_name(taken=taken)

        quoted_source = quote_ident(source_col)

        # Step 1: fill-group id via a running COUNT over the ordered partition.
        # rn breaks order_by ties by input position.
        rn = pick_helper_column_name(taken=taken | {grp})
        tagged = data.with_row_number(rn)
        rel = tagged.window(
            f"COUNT({quoted_source})",
            grp,
            partition_by=partition_by,
            order_by=[OrderBy(order_by, nulls="last"), rn],
            frame=WindowFrame("rows", Unbounded(), CurrentRow()),
        )

        # Step 2: carry the single non-null value across each fill group.
        rel = rel.window(
            f"MAX({quoted_source})",
            feature_name,
            partition_by=[*partition_by, grp],
        )

        return rel.select(*original_cols, feature_name)
