"""Tests for the DuckDB float-only NaN-to-null wrap helper."""

from __future__ import annotations

import math
from datetime import datetime, timezone
from decimal import Decimal
from typing import Any, Callable

import pytest

duckdb = pytest.importorskip("duckdb")

import pyarrow as pa
from mloda.user.duckdb import DuckdbRelation

from mloda.community.feature_groups.data_operations.duckdb_helpers import (
    instant_sql,
    nan_policy_agg_sql,
    nan_to_null_sql,
    sum_cast_type,
)
from mloda.testing.feature_groups.data_operations.mixins.frameworks import duckdb_test_connection


class TestNanToNullSql:
    def test_float_type_wraps_with_nullif(self) -> None:
        """FLOAT/DOUBLE columns get NULLIF(expr, 'NaN'), so NaN counts as null in aggregate functions."""
        assert nan_to_null_sql("val", "DOUBLE") == "NULLIF(val, 'NaN')"
        assert nan_to_null_sql("val", "FLOAT") == "NULLIF(val, 'NaN')"

    def test_non_float_type_passes_through_unchanged(self) -> None:
        """A non-float column (e.g. TIMESTAMP, BIGINT) is returned unchanged."""
        assert nan_to_null_sql("ts", "TIMESTAMP") == "ts"
        assert nan_to_null_sql("n", "BIGINT") == "n"


# ---------------------------------------------------------------------------
# nan_policy_agg_sql: executed against a real DuckDB connection, both as a
# GROUP BY aggregate and as a cumulative window (last row == full window).
# ---------------------------------------------------------------------------

_WINDOW_OVER = ' OVER (ORDER BY "o" ROWS BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW)'


def _relation(connection: Any, values: list[Any], dtype: pa.DataType = pa.float64()) -> DuckdbRelation:
    table = pa.table({"v": pa.array(values, type=dtype), "o": list(range(len(values)))})
    return DuckdbRelation.from_arrow(connection, table)


def _run_group(rel: DuckdbRelation, agg_sql: str) -> Any:
    result = rel.aggregate(f"{agg_sql} AS result")
    return result.to_arrow_table().column("result")[0].as_py()


def _run_window(rel: DuckdbRelation, agg_sql: str) -> Any:
    """Last row of the cumulative window equals the full-relation aggregate.

    ``agg_sql`` may be a struct-valued mode call ending in ``.v``; OVER must
    apply to the aggregate call itself, before the struct field access.
    """
    if agg_sql.endswith(".v"):
        base = agg_sql[: -len(".v")]
        window_sql = f"{base}{_WINDOW_OVER}.v"
    else:
        window_sql = f"{agg_sql}{_WINDOW_OVER}"
    result = rel.project(f"{window_sql} AS result")
    return result.to_arrow_table().column("result")[-1].as_py()


_RUNNERS: list[Callable[[DuckdbRelation, str], Any]] = [_run_group, _run_window]
_RUNNER_IDS = ["group_by", "window"]


class TestNanPolicyAggSql:
    """Tests for ``nan_policy_agg_sql``: min/max skip NaN, an all-NaN result stays NaN.

    Mode counts NaN as one value (via struct comparison), ties go to first
    occurrence, and nulls are skipped. See
    docs/guides/data-operation-patterns/03-reference-implementation.md.
    """

    def setup_method(self) -> None:
        self.conn = duckdb_test_connection()

    def teardown_method(self) -> None:
        self.conn.close()

    @pytest.mark.parametrize("run", _RUNNERS, ids=_RUNNER_IDS)
    def test_max_skips_nan(self, run: Callable[[DuckdbRelation, str], Any]) -> None:
        rel = _relation(self.conn, [1.0, float("nan"), 2.0])
        agg_sql = nan_policy_agg_sql(rel, "v", '"v"', "max", "MAX")
        assert run(rel, agg_sql) == 2.0

    @pytest.mark.parametrize("run", _RUNNERS, ids=_RUNNER_IDS)
    def test_max_all_nan_stays_nan(self, run: Callable[[DuckdbRelation, str], Any]) -> None:
        rel = _relation(self.conn, [float("nan"), float("nan")])
        agg_sql = nan_policy_agg_sql(rel, "v", '"v"', "max", "MAX")
        result = run(rel, agg_sql)
        assert result is not None and math.isnan(result)

    @pytest.mark.parametrize("run", _RUNNERS, ids=_RUNNER_IDS)
    def test_max_null_and_nan_stays_nan(self, run: Callable[[DuckdbRelation, str], Any]) -> None:
        rel = _relation(self.conn, [None, float("nan")])
        agg_sql = nan_policy_agg_sql(rel, "v", '"v"', "max", "MAX")
        result = run(rel, agg_sql)
        assert result is not None and math.isnan(result)

    @pytest.mark.parametrize("run", _RUNNERS, ids=_RUNNER_IDS)
    def test_max_all_null_stays_null(self, run: Callable[[DuckdbRelation, str], Any]) -> None:
        rel = _relation(self.conn, [None, None])
        agg_sql = nan_policy_agg_sql(rel, "v", '"v"', "max", "MAX")
        assert run(rel, agg_sql) is None

    def test_bigint_max_stays_unwrapped(self) -> None:
        """A non-float (BIGINT) column is not wrapped, same as today."""
        rel = _relation(self.conn, [1, 2, 3], dtype=pa.int64())
        agg_sql = nan_policy_agg_sql(rel, "v", '"v"', "max", "MAX")
        assert agg_sql == 'MAX("v")'

    def test_integer_sum_is_cast_to_bigint(self) -> None:
        rel = _relation(self.conn, [1, 2, 3], dtype=pa.int64())
        assert nan_policy_agg_sql(rel, "v", '"v"', "sum", "SUM") == 'CAST(SUM("v") AS BIGINT)'

    def test_integer_sum_without_cast_stays_bare(self) -> None:
        rel = _relation(self.conn, [1, 2, 3], dtype=pa.int64())
        assert nan_policy_agg_sql(rel, "v", '"v"', "sum", "SUM", cast_sum=False) == 'SUM("v")'

    def test_decimal_sum_is_not_cast(self) -> None:
        rel = _relation(self.conn, [Decimal("1.50"), Decimal("2.25")], dtype=pa.decimal128(10, 2))
        assert nan_policy_agg_sql(rel, "v", '"v"', "sum", "SUM") == 'SUM("v")'

    @pytest.mark.parametrize("run", _RUNNERS, ids=_RUNNER_IDS)
    def test_min_all_nan_stays_nan_via_plain_min(self, run: Callable[[DuckdbRelation, str], Any]) -> None:
        """MIN needs no wrapping guard: DuckDB's plain MIN already skips NaN and stays NaN when all-NaN."""
        rel = _relation(self.conn, [float("nan"), float("nan")])
        agg_sql = nan_policy_agg_sql(rel, "v", '"v"', "min", "MIN")
        assert agg_sql == 'MIN("v")'
        result = run(rel, agg_sql)
        assert result is not None and math.isnan(result)

    @pytest.mark.parametrize("run", _RUNNERS, ids=_RUNNER_IDS)
    def test_median_skips_nan(self, run: Callable[[DuckdbRelation, str], Any]) -> None:
        rel = _relation(self.conn, [1.0, float("nan"), 3.0])
        agg_sql = nan_policy_agg_sql(rel, "v", '"v"', "median", "MEDIAN")
        assert run(rel, agg_sql) == pytest.approx(2.0)

    @pytest.mark.parametrize("run", _RUNNERS, ids=_RUNNER_IDS)
    @pytest.mark.parametrize(
        ("values", "expected"),
        [
            pytest.param([1.0, float("nan"), float("nan")], float("nan"), id="one_real_two_nan"),
            pytest.param([float("nan"), 1.0, float("nan")], float("nan"), id="nan_real_nan"),
            pytest.param([1.0, float("nan"), float("nan"), 1.0], 1.0, id="tie_first_occurrence"),
            pytest.param([None, None, 1.0], 1.0, id="nulls_skipped"),
        ],
    )
    def test_mode_nan_policy(
        self, run: Callable[[DuckdbRelation, str], Any], values: list[Any], expected: float
    ) -> None:
        rel = _relation(self.conn, values)
        agg_sql = nan_policy_agg_sql(rel, "v", '"v"', "mode", "MODE", order_sql='"o"') + ".v"
        result = run(rel, agg_sql)
        if math.isnan(expected):
            assert result is not None and math.isnan(result)
        else:
            assert result == expected

    def test_mode_requires_order_sql(self) -> None:
        rel = _relation(self.conn, [1.0, 2.0])
        with pytest.raises(ValueError, match="order"):
            nan_policy_agg_sql(rel, "v", '"v"', "mode", "MODE")


class TestSumCastType:
    """Signed integer -> BIGINT, unsigned integer or boolean -> UBIGINT, float -> no cast."""

    def setup_method(self) -> None:
        self.conn = duckdb_test_connection()

    def teardown_method(self) -> None:
        self.conn.close()

    @pytest.mark.parametrize(
        ("dtype", "expected"),
        [
            pytest.param(pa.int8(), "BIGINT", id="int8"),
            pytest.param(pa.int16(), "BIGINT", id="int16"),
            pytest.param(pa.int32(), "BIGINT", id="int32"),
            pytest.param(pa.int64(), "BIGINT", id="int64"),
            pytest.param(pa.uint8(), "UBIGINT", id="uint8"),
            pytest.param(pa.uint16(), "UBIGINT", id="uint16"),
            pytest.param(pa.uint32(), "UBIGINT", id="uint32"),
            pytest.param(pa.uint64(), "UBIGINT", id="uint64"),
            pytest.param(pa.bool_(), "UBIGINT", id="bool"),
            pytest.param(pa.float32(), None, id="float32"),
            pytest.param(pa.float64(), None, id="float64"),
        ],
    )
    def test_cast_target_of_the_source_column(self, dtype: pa.DataType, expected: str | None) -> None:
        values = [True, False] if pa.types.is_boolean(dtype) else [1, 2]
        assert sum_cast_type(_relation(self.conn, values, dtype=dtype), "v") == expected


class TestInstantSql:
    """The instant of a wall time in a named zone: a repeated wall time resolves like core's localize, a gap moves forward."""

    def setup_method(self) -> None:
        self.conn = duckdb_test_connection()

    def teardown_method(self) -> None:
        self.conn.close()

    def _instant(self, wall: str, source: str) -> datetime:
        sql = instant_sql(f"TIMESTAMP '{wall}'", f"TIMESTAMPTZ '{source}'", "America/New_York")
        row = self.conn.execute(f"SELECT timezone('UTC', {sql})").fetchone()
        assert row is not None
        value = row[0]
        assert isinstance(value, datetime)
        return value.replace(tzinfo=timezone.utc)

    def test_repeated_wall_time_with_source_offset_neither_candidate_takes_earlier(self) -> None:
        """A 1850s source (local mean time, -04:56:02) matches neither offset: the earlier instant wins."""
        assert self._instant("2023-11-05 01:30:00", "1850-01-01 12:00:00+00") == datetime(
            2023, 11, 5, 5, 30, tzinfo=timezone.utc
        )

    def test_repeated_wall_time_keeps_source_offset(self) -> None:
        assert self._instant("2023-11-05 01:30:00", "2023-01-15 12:00:00+00") == datetime(
            2023, 11, 5, 6, 30, tzinfo=timezone.utc
        )

    def test_gap_wall_time_moves_forward(self) -> None:
        assert self._instant("2023-03-12 02:30:00", "2023-03-12 12:00:00+00") == datetime(
            2023, 3, 12, 7, 30, tzinfo=timezone.utc
        )
