"""Column helpers for the data-operations backends.

``copy_columns`` and ``drop_columns`` add and remove columns natively on every backend, SQL ones included.

``unique_helper_name(base, taken)`` picks a name for a temporary column (for example a row index) in the
non-SQL backends, so that no prefix has to be reserved on user input. ``taken`` holds every name already in
use: input columns, the output feature name and helpers picked earlier. The check is case-sensitive, as
pandas, polars and pyarrow identifiers are. DuckDB and SQLite use ``pick_helper_column_name`` instead.
"""

from __future__ import annotations

from collections.abc import Container, Mapping
from typing import Any


def unique_helper_name(base: str, taken: Container[str]) -> str:
    """Return ``base`` if absent from ``taken``, else the lowest ``base_N`` (N>=1) not in ``taken``.

    The suffix is appended verbatim, so a ``base`` that already ends in ``_``
    (e.g. ``"__mloda_mode_idx__"``) yields ``"__mloda_mode_idx___1"``. That double
    underscore is cosmetic; uniqueness is what matters.
    """
    if base not in taken:
        return base
    i = 1
    while f"{base}_{i}" in taken:
        i += 1
    return f"{base}_{i}"


def _is_relation(data: Any, name: str) -> bool:
    return any(base.__name__ == name for base in type(data).__mro__)


def copy_columns(data: Any, copies: Mapping[str, str]) -> Any:
    """``data`` plus a column ``new`` equal to column ``old`` for each ``new: old``; the input is not mutated."""
    if isinstance(data, dict):
        return {**data, **{new: list(data[old]) for new, old in copies.items()}}
    if _is_relation(data, "DuckdbRelation"):
        from mloda.user.duckdb import quote_ident

        from mloda.community.feature_groups.data_operations.duckdb_helpers import keep_source_zone

        added = ", ".join(f"{quote_ident(old)} AS {quote_ident(new)}" for new, old in copies.items())
        result = data.project(f"*, {added}")
        for new, old in copies.items():
            result = keep_source_zone(result, data, old, new)
        return result
    if _is_relation(data, "SqliteRelation"):
        from mloda.user.sqlite import SqliteRelation, quote_ident

        from mloda.community.feature_groups.data_operations.sqlite_helpers import hinted_types

        types = hinted_types(data)
        added = ", ".join(f"{quote_ident(old)} AS {quote_ident(new)}" for new, old in copies.items())
        out = data.select(_raw_sql=f"*, {added}")
        return SqliteRelation(
            out.connection,
            out.table_name,
            _is_view=True,
            _types=None if data.type_hints is None else [*types.values(), *(types[old] for old in copies.values())],
            _probe=out._probe,
            _fallback_types=out._fallback_types,
        )
    if hasattr(type(data), "collect_schema"):
        import polars as pl

        return data.with_columns([pl.col(old).alias(new) for new, old in copies.items()])
    if hasattr(type(data), "column_names"):
        for new, old in copies.items():
            data = data.append_column(data.schema.field(old).with_name(new), data.column(old))
        return data
    return data.assign(**{new: data[old] for new, old in copies.items()})


def drop_columns(data: Any, columns: Container[str]) -> Any:
    """``data`` without ``columns``; the input is not mutated."""
    if isinstance(data, dict):
        return {name: values for name, values in data.items() if name not in columns}
    if _is_relation(data, "DuckdbRelation"):
        from mloda.user.duckdb import quote_ident

        return data.project(", ".join(quote_ident(name) for name in data.columns if name not in columns))
    if _is_relation(data, "SqliteRelation"):
        return data.select(*(name for name in data.columns if name not in columns))
    if hasattr(type(data), "collect_schema"):
        return data.drop([name for name in data.collect_schema().names() if name in columns])
    if hasattr(type(data), "column_names"):
        return data.drop_columns([name for name in data.column_names if name in columns])
    return data.drop(columns=[name for name in data.columns if name in columns])
