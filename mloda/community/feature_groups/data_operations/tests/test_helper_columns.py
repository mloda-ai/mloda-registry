"""Tests for the shared column helpers: ``unique_helper_name``, ``copy_columns`` and ``drop_columns``.

The ``unique_helper_name`` tests lock in its suffix contract and the ``Container[str]``
acceptance for ``taken`` (plain ``set``, pandas ``DataFrame.columns``, pyarrow
``Table.column_names``). ``copy_columns`` and ``drop_columns`` run on every framework.
"""

from __future__ import annotations

from collections.abc import Callable
from datetime import datetime, timezone
from typing import Any

import pyarrow as pa
import pytest

from mloda.community.feature_groups.data_operations.base import available_columns
from mloda.community.feature_groups.data_operations.helper_columns import (
    copy_columns,
    drop_columns,
    unique_helper_name,
)
from mloda.testing.feature_groups.data_operations.helpers import extract_column


class TestUniqueHelperName:
    def test_returns_base_when_absent(self) -> None:
        """An unused base name is returned verbatim, with no suffix."""
        assert unique_helper_name("__mloda_x", set()) == "__mloda_x"
        assert unique_helper_name("__mloda_x", {"other"}) == "__mloda_x"

    def test_first_collision_appends_suffix_1(self) -> None:
        """A taken base yields ``base_1``; a base ending in ``_`` keeps the double underscore."""
        assert unique_helper_name("base", {"base"}) == "base_1"
        # A base already ending in "_" produces an intentional double underscore.
        assert unique_helper_name("__mloda_x_", {"__mloda_x_"}) == "__mloda_x__1"

    def test_skips_occupied_suffixes_to_lowest_free(self) -> None:
        """The lowest free ``base_N`` (N>=1) is chosen, skipping occupied suffixes."""
        assert unique_helper_name("base", {"base", "base_1"}) == "base_2"
        assert unique_helper_name("base", {"base", "base_1", "base_2"}) == "base_3"

    def test_accepts_plain_set(self) -> None:
        """A plain ``set[str]`` is a valid ``taken`` container for both branches."""
        taken: set[str] = {"col", "__mloda_idx"}
        assert unique_helper_name("__mloda_idx", taken) == "__mloda_idx_1"
        assert unique_helper_name("__mloda_other", taken) == "__mloda_other"

    def test_accepts_pandas_columns_index(self) -> None:
        """A pandas ``DataFrame.columns`` (Index) supports ``in`` and works as ``taken``."""
        pd = pytest.importorskip("pandas")
        df = pd.DataFrame({"a": [1], "__mloda_idx": [2]})
        assert unique_helper_name("__mloda_idx", df.columns) == "__mloda_idx_1"
        assert unique_helper_name("__mloda_absent", df.columns) == "__mloda_absent"

    def test_accepts_pyarrow_column_names(self) -> None:
        """A pyarrow ``Table.column_names`` (list[str]) works as ``taken``."""
        pa = pytest.importorskip("pyarrow")
        table = pa.table({"a": [1], "__mloda_idx": [2]})
        assert unique_helper_name("__mloda_idx", table.column_names) == "__mloda_idx_1"
        assert unique_helper_name("__mloda_absent", table.column_names) == "__mloda_absent"

    def test_collision_check_is_case_sensitive(self) -> None:
        """Different case is not a collision: ``__mloda_x`` vs ``__MLODA_X`` are distinct."""
        assert unique_helper_name("__mloda_x", {"__MLODA_X"}) == "__mloda_x"


_STAMPS = [datetime(2024, 1, 1, 8, tzinfo=timezone.utc), None, datetime(2024, 1, 2, 9, tzinfo=timezone.utc)]
_COPY_SOURCE: dict[str, list[Any]] = {"k": ["b", None, "a"], "n": [1, 2, 3], "ts": _STAMPS}
_COPY = {"k_copy": "k", "n_copy": "n", "ts_copy": "ts"}


def _zoned_table() -> Any:
    return pa.table({**_COPY_SOURCE, "ts": pa.array(_STAMPS, type=pa.timestamp("us", tz="Europe/Berlin"))})


def _copy_dict() -> Any:
    return {name: list(values) for name, values in _COPY_SOURCE.items()}


def _copy_pandas() -> Any:
    pytest.importorskip("pandas")
    return _zoned_table().to_pandas()


def _copy_polars_lazy() -> Any:
    pl = pytest.importorskip("polars")
    return pl.from_arrow(_zoned_table()).lazy()


def _copy_duckdb() -> Any:
    pytest.importorskip("duckdb")
    from mloda.user.duckdb import DuckdbRelation

    from mloda.testing.feature_groups.data_operations.mixins.frameworks import duckdb_test_connection

    return DuckdbRelation.from_arrow(duckdb_test_connection(), _zoned_table())


def _copy_sqlite() -> Any:
    import sqlite3

    from mloda.user.sqlite import SqliteRelation

    return SqliteRelation.from_arrow(sqlite3.connect(":memory:"), _zoned_table())


def _column_type(data: Any, name: str) -> Any:
    """The framework's own type of a column; None for dict data, which carries none."""
    if isinstance(data, dict):
        return None
    if isinstance(data, pa.Table):
        return data.schema.field(name).type
    if hasattr(data, "to_arrow_table"):
        zone = data.time_zone(name) if hasattr(data, "time_zone") else None
        return data.to_arrow_table().schema.field(name).type, zone
    if hasattr(data, "collect_schema"):
        return data.collect_schema()[name]
    return data[name].dtype


@pytest.mark.parametrize(
    "make_data",
    [_copy_dict, _copy_pandas, _zoned_table, _copy_polars_lazy, _copy_duckdb, _copy_sqlite],
    ids=["dict", "pandas", "pyarrow", "polars_lazy", "duckdb", "sqlite"],
)
def test_copy_and_drop_columns_keep_values_and_types_natively(make_data: Callable[[], Any]) -> None:
    data = make_data()
    result = copy_columns(data, _COPY)

    assert type(result) is type(data)
    assert set(available_columns(result)) == {*_COPY_SOURCE, *_COPY}
    assert available_columns(data) == list(_COPY_SOURCE)
    for new, old in _COPY.items():
        expected = [str(value) for value in extract_column(data, old)]
        assert [str(value) for value in extract_column(result, new)] == expected
        assert [str(value) for value in extract_column(result, old)] == expected
        assert _column_type(result, new) == _column_type(data, old)

    dropped = drop_columns(result, list(_COPY))

    assert type(dropped) is type(data)
    assert available_columns(dropped) == list(_COPY_SOURCE)
    assert set(available_columns(result)) == {*_COPY_SOURCE, *_COPY}
    for name in _COPY_SOURCE:
        assert [str(value) for value in extract_column(dropped, name)] == [
            str(value) for value in extract_column(data, name)
        ]
        assert _column_type(dropped, name) == _column_type(data, name)
