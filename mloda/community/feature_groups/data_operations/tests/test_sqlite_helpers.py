"""SQLite instant-ordered min/max and key checks: the SQL helpers and the feature groups that use them.

The feature-group tests are SQLite-only: the shared pinning tables cannot name an IANA zone (``DataType`` has no zone
parameter), and in UTC text order is instant order, so a shared row could not tell the two orders apart.
A date source is covered too; its case pins the type and values (ISO date text already sorts by day).
"""

from __future__ import annotations

import re
import sqlite3
from datetime import date, datetime, timedelta, timezone
from typing import Any, NamedTuple

import pyarrow as pa
import pytest
from mloda.user.sqlite import SqliteRelation
from mloda_plugins.compute_framework.base_implementations.sqlite.sqlite_instant import (
    INSTANT_FN,
    register_instant_function,
)

from mloda.community.feature_groups.data_operations import sqlite_helpers
from mloda.community.feature_groups.data_operations.aggregation.sqlite_aggregation import SqliteAggregation
from mloda.community.feature_groups.data_operations.row_preserving.ffill.sqlite_ffill import SqliteFfill
from mloda.community.feature_groups.data_operations.row_preserving.frame_aggregate.sqlite_frame_aggregate import (
    SqliteFrameAggregate,
)
from mloda.community.feature_groups.data_operations.row_preserving.offset.sqlite_offset import SqliteOffset
from mloda.community.feature_groups.data_operations.row_preserving.rank.sqlite_rank import SqliteRank
from mloda.community.feature_groups.data_operations.row_preserving.scalar_aggregate.sqlite_scalar_aggregate import (
    SqliteScalarAggregate,
)
from mloda.community.feature_groups.data_operations.row_preserving.sessionization.sqlite_sessionization import (
    SqliteSessionization,
)
from mloda.community.feature_groups.data_operations.row_preserving.window_aggregation.sqlite_window_aggregation import (
    SqliteWindowAggregation,
)
from mloda.community.feature_groups.data_operations.sqlite_helpers import instant_extreme
from mloda.testing.feature_groups.data_operations.helpers import (
    calculate_with,
    make_feature_set,
    make_multi_feature_set,
    sqlite_raw_text_relation,
)

UTC = timezone.utc
NEW_YORK = pa.timestamp("us", tz="America/New_York")
UTC_TYPE = pa.timestamp("us", tz="UTC")

# 01:30 EDT and 01:10 EST on the fall-back day: the first is the earlier instant, the later one sorts first as text.
EARLY = datetime(2024, 11, 3, 5, 30, tzinfo=UTC)
LATE = datetime(2024, 11, 3, 6, 10, tzinfo=UTC)
BEFORE = datetime(2024, 11, 3, 4, 0, tzinfo=UTC)
OTHER = datetime(2024, 11, 3, 5, 0, tzinfo=UTC)
_MASK = ("c", "equal", "X")
NAIVE = pa.timestamp("us")
# source -> the arrow type of the min/max source column: a zoned timestamp, a naive one and a date.
SOURCE_TYPES: dict[str, pa.DataType] = {"zoned": NEW_YORK, "naive": NAIVE, "date": pa.date32()}
# The shared datetimes share one UTC day, so a date source maps each to its own day, in the same order.
DATES: dict[datetime, date] = {
    BEFORE: date(2024, 11, 1),
    OTHER: date(2024, 11, 2),
    EARLY: date(2024, 11, 3),
    LATE: date(2024, 11, 4),
}
_MOMENTS = {day: moment for moment, day in DATES.items()}

# (g, c, v): the plain table has an all-NULL group b; the masked one hides the rows that would win and fills b.
PLAIN_ROWS: list[tuple[str, str, datetime | None]] = [("a", "X", LATE), ("a", "X", EARLY), ("b", "X", None)]
MASKED_ROWS: list[tuple[str, str, datetime | None]] = [
    ("a", "X", LATE),
    ("a", "X", EARLY),
    ("a", "Y", BEFORE),
    ("b", "Y", OTHER),
]


def _members(rows: list[tuple[str, str, datetime | None]], masked: bool, i: int, last: int | None) -> list[Any]:
    """The values a row's frame holds: the last ``last`` rows of its group up to the row, or the whole group."""
    group = [j for j, row in enumerate(rows) if row[0] == rows[i][0] and (last is None or j <= i)]
    group = group if last is None else group[-last:]
    return [rows[j][2] for j in group if rows[j][2] is not None and (not masked or rows[j][1] == "X")]


def _extreme(agg: str, values: list[Any]) -> datetime | None:
    return (min if agg == "min" else max)(values) if values else None


def _counts(rows: list[tuple[str, str, datetime | None]], masked: bool, i: int) -> int:
    return len(_members(rows, masked, i, None))


def _source_value(value: Any, source: str) -> Any:
    """A naive source holds the wall clock of the UTC value, a date source its mapped day, a zoned one the value."""
    if value is None:
        return None
    if source == "date":
        return DATES[value]
    return value.replace(tzinfo=None) if source == "naive" else value


def _relation(rows: list[tuple[str, str, Any]], order: str | None, step: timedelta, source: str = "zoned") -> Any:
    """The rows as a SqliteRelation; ``order`` is None, ``int`` or ``ts`` (a UTC column ``step`` apart)."""
    columns: dict[str, Any] = {
        "g": pa.array([r[0] for r in rows], type=pa.string()),
        "c": pa.array([r[1] for r in rows], type=pa.string()),
        "v": pa.array([_source_value(r[2], source) for r in rows], type=SOURCE_TYPES[source]),
    }
    if order == "int":
        columns["o"] = pa.array(range(len(rows)), type=pa.int64())
    elif order == "ts":
        columns["o"] = pa.array([datetime(2024, 11, 3, 10, tzinfo=UTC) + i * step for i in range(len(rows))], UTC_TYPE)
    return SqliteRelation.from_arrow(sqlite3.connect(":memory:"), pa.table(columns))


def _column(result: Any, name: str) -> list[Any]:
    """The column as UTC datetimes (the cast keeps the instant, whatever offset the text carries)."""
    column = result.to_arrow_table().column(name)
    if pa.types.is_date32(column.type):
        return [None if d is None else _MOMENTS[d] for d in column.to_pylist()]
    if pa.types.is_timestamp(column.type):
        column = column.cast(UTC_TYPE)
    return list(column.to_pylist())


# kind -> (implementation, feature template, order column, order step, frame size or None)
KINDS: dict[str, tuple[Any, str, str | None, timedelta, int | None]] = {
    "aggregation": (SqliteAggregation, "v__{agg}_agg", None, timedelta(0), None),
    "window": (SqliteWindowAggregation, "v__{agg}_window", None, timedelta(0), None),
    "scalar": (SqliteScalarAggregate, "v__{agg}_scalar", None, timedelta(0), None),
    "rolling": (SqliteFrameAggregate, "v__{agg}_rolling_2", "int", timedelta(0), 2),
    "time_second": (SqliteFrameAggregate, "v__{agg}_2_second_window", "ts", timedelta(seconds=1), 2),
    "time_hour": (SqliteFrameAggregate, "v__{agg}_2_hour_window", "ts", timedelta(hours=1), 2),
}


class TestSqliteTemporalExtremeAcrossDst:
    """min and max of a timestamp source return the instant-earliest and latest original value, keeping its type.

    A naive timestamp has no offset, a date source only pins type and values, and zero rows keep the column types.
    """

    @pytest.mark.parametrize("source", list(SOURCE_TYPES))
    @pytest.mark.parametrize("case", ["plain", "masked", "empty"])
    @pytest.mark.parametrize("agg", ["min", "max"])
    @pytest.mark.parametrize("kind", list(KINDS))
    def test_extreme_follows_the_instant(self, kind: str, agg: str, case: str, source: str) -> None:
        implementation, template, order, step, size = KINDS[kind]
        masked = case == "masked"
        rows: list[tuple[str, str, Any]] = [] if case == "empty" else (MASKED_ROWS if masked else PLAIN_ROWS)
        feature = template.format(agg=agg)
        context: dict[str, Any] = {} if kind == "scalar" else {"partition_by": ["g"]}
        if order is not None:
            context["order_by"] = "o"
        if masked:
            context["mask"] = _MASK
        specs = [(feature, context)]
        if kind in ("aggregation", "window"):
            # Another aggregate in the same request must not disturb the temporal one.
            specs.append((template.format(agg="count"), context))
        result = calculate_with(implementation, _relation(rows, order, step, source), make_multi_feature_set(specs))

        # Every output column keeps its type: the min/max feature the source type, the kept source columns theirs.
        expected_types = {
            "g": pa.string(),
            "c": pa.string(),
            "v": SOURCE_TYPES[source],
            "o": pa.int64() if order == "int" else UTC_TYPE,
            feature: SOURCE_TYPES[source],
            template.format(agg="count"): pa.int64(),
        }
        assert feature in result.columns
        assert result.types == [expected_types[name] for name in result.columns]

        got = _column(result, feature)
        if kind == "aggregation":
            groups = _column(result, "g")
            first = {g: [r[0] for r in rows].index(g) for g in dict.fromkeys(r[0] for r in rows)}
            assert dict(zip(groups, got)) == {
                g: _extreme(agg, _members(rows, masked, i, None)) for g, i in first.items()
            }
            counts = dict(zip(groups, _column(result, "v__count_agg")))
            assert counts == {g: _counts(rows, masked, i) for g, i in first.items()}
            return
        if kind == "scalar":
            everything = [v for _, c, v in rows if v is not None and (not masked or c == "X")]
            assert got == [_extreme(agg, everything)] * len(rows)
            return
        last = size if kind in ("rolling", "time_second", "time_hour") else None
        assert got == [_extreme(agg, _members(rows, masked, i, last)) for i in range(len(rows))]
        if kind == "window":
            assert _column(result, "v__count_window") == [_counts(rows, masked, i) for i in range(len(rows))]


_GOOD = EARLY.isoformat()
_UNREADABLE = "source column 'v' must hold ISO 8601 timestamps or dates; got 'a'."


def _calculate_raw(
    kind: str,
    agg: str,
    values: list[str | None],
    categories: list[str],
    mask: Any = None,
    other: list[str] | None = None,
) -> tuple[Any, str]:
    """Run ``kind`` over raw text in a timestamp-hinted ``v``, one group, rows one order step apart."""
    implementation, template, order, step, _ = KINDS[kind]
    rows = len(values)
    start = datetime(2024, 11, 3, 10, tzinfo=UTC)
    columns: dict[str, tuple[pa.DataType, list[Any]]] = {
        "g": (pa.string(), ["a"] * rows),
        "c": (pa.string(), categories),
        "v": (UTC_TYPE, values),
        "o": (UTC_TYPE, [(start + i * step).isoformat() for i in range(rows)])
        if order == "ts"
        else (pa.int64(), list(range(rows))),
    }
    if other is not None:
        columns["m"] = (UTC_TYPE, other)
    feature = template.format(agg=agg)
    context: dict[str, Any] = {} if kind == "scalar" else {"partition_by": ["g"]}
    if order is not None:
        context["order_by"] = "o"
    if mask is not None:
        context["mask"] = mask
    data = sqlite_raw_text_relation(columns)
    return calculate_with(implementation, data, make_multi_feature_set([(feature, context)])), feature


class TestSqliteTemporalExtremeUnreadableSource:
    """min and max over source text that is no ISO 8601 raise from the operation, unless a mask hides the row."""

    @pytest.mark.parametrize("agg", ["min", "max"])
    @pytest.mark.parametrize("kind", list(KINDS))
    def test_unreadable_source_text_raises(self, kind: str, agg: str) -> None:
        """The error names the source column and the value, without the result being read."""
        with pytest.raises(ValueError, match=re.escape(_UNREADABLE)):
            _calculate_raw(kind, agg, [_GOOD, None, "a"], ["X", "X", "X"])

    @pytest.mark.parametrize("agg", ["min", "max"])
    @pytest.mark.parametrize("kind", list(KINDS))
    @pytest.mark.parametrize(
        "mask",
        [
            pytest.param(_MASK, id="other_column"),
            pytest.param([_MASK, ("v", "greater_than", "2024-01-01")], id="combined_with_source"),
        ],
    )
    def test_masked_out_unreadable_source_text_computes(self, kind: str, agg: str, mask: Any) -> None:
        """An unreadable value hidden by a mask on another column is never parsed."""
        result, feature = _calculate_raw(kind, agg, [_GOOD, "a"], ["X", "Y"], mask)
        # Only the feature is read: the kept source column still holds the unreadable text.
        assert _column(result.select(feature), feature) == [EARLY] * (1 if kind == "aggregation" else 2)

    @pytest.mark.parametrize("kind", ["window", "time_second"])
    def test_mask_on_the_source_keeping_unreadable_text_raises(self, kind: str) -> None:
        """A mask on the source column that keeps the unreadable value does not hide it."""
        with pytest.raises(ValueError, match=re.escape(_UNREADABLE)):
            _calculate_raw(kind, "min", [_GOOD, None, "a"], ["X", "X", "X"], ("v", "greater_than", "2024-01-01"))

    @pytest.mark.parametrize("kind", ["window", "time_second"])
    def test_unreadable_mask_column_is_named_instead_of_the_source(self, kind: str) -> None:
        """A mask that reads unreadable text names its own column, not the source value it hides."""
        message = "mask column 'm' must hold ISO 8601 timestamps or dates; got 'zz'."
        with pytest.raises(ValueError, match=re.escape(message)):
            _calculate_raw(
                kind,
                "min",
                [_GOOD, "a", _GOOD],
                ["X", "X", "X"],
                ("m", "greater_than", "2024-01-01"),
                [_GOOD, "2000-01-01T00:00:00+00:00", "zz"],
            )

    @pytest.mark.parametrize("kind", ["window", "scalar", "rolling"])
    def test_readability_check_does_not_rerun_earlier_features(self, kind: str) -> None:
        """Four min features parse at most four times as many instants as one."""
        assert 0 < _instant_calls(kind, 4) <= 4 * _instant_calls(kind, 1)


def _instant_calls(kind: str, features: int) -> int:
    """How often core's instant function runs while ``kind`` builds ``features`` mins, each over its own column."""
    implementation, template, order, _, _ = KINDS[kind]
    columns: dict[str, tuple[pa.DataType, list[Any]]] = {"g": (pa.string(), ["a"] * 3), "o": (pa.int64(), [0, 1, 2])}
    columns.update({f"v{i}": (UTC_TYPE, [_GOOD] * 3) for i in range(features)})
    context: dict[str, Any] = {} if kind == "scalar" else {"partition_by": ["g"]}
    if order is not None:
        context["order_by"] = "o"
    specs = [(template.format(agg="min").replace("v__", f"v{i}__"), context) for i in range(features)]
    data = sqlite_raw_text_relation(columns)
    calls: list[str | None] = []

    def counting(value: str | None) -> int:
        calls.append(value)
        return 0  # no result is read

    # Registration is skipped once the functions are present, so the override stays.
    register_instant_function(data.connection)
    data.connection.create_function(INSTANT_FN, 1, counting, deterministic=True)
    calculate_with(implementation, data, make_multi_feature_set(specs))
    return len(calls)


class KeyOperation(NamedTuple):
    implementation: Any
    feature: str
    name: str  # as the error names it
    ordered: bool  # takes order_by
    shared_order_error: bool  # words the order_by error as the partition_by one


# Time frames and sessionization word their order_by errors differently; window aggregation ignores order_by.
_KEY_OPERATIONS: dict[str, KeyOperation] = {
    "aggregation": KeyOperation(SqliteAggregation, "v__sum_agg", "aggregation", False, False),
    "window": KeyOperation(SqliteWindowAggregation, "v__min_window", "window aggregation", False, False),
    "rolling": KeyOperation(SqliteFrameAggregate, "v__sum_rolling_2", "frame aggregate", True, True),
    "cumsum": KeyOperation(SqliteFrameAggregate, "v__cumsum", "frame aggregate", True, True),
    "time_window": KeyOperation(SqliteFrameAggregate, "v__sum_1_day_window", "frame aggregate", True, False),
    "sessionization": KeyOperation(SqliteSessionization, "ts__sessionize_30_minute", "sessionization", True, False),
    "rank": KeyOperation(SqliteRank, "v__rank_ranked", "rank", True, True),
    "top": KeyOperation(SqliteRank, "v__top_1_ranked", "rank", True, True),
    "lag": KeyOperation(SqliteOffset, "v__lag_1_offset", "offset", True, True),
    "first_value": KeyOperation(SqliteOffset, "v__first_value_offset", "offset", True, True),
    "ffill": KeyOperation(SqliteFfill, "v__ffill", "ffill", True, True),
}
_KEY_TYPES = [pytest.param(NAIVE, id="timestamp"), pytest.param(pa.date32(), id="date")]


class TestSqliteUnreadableKeys:
    """Unreadable text in a timestamp or date partition_by or order_by column raises from the operation."""

    @pytest.mark.parametrize("key_type", _KEY_TYPES)
    @pytest.mark.parametrize("operation", list(_KEY_OPERATIONS))
    def test_unreadable_partition_key_text_raises(self, operation: str, key_type: pa.DataType) -> None:
        """The error names the partition_by column and the value, without the result being read."""
        implementation, feature, name, ordered, _ = _KEY_OPERATIONS[operation]
        data = sqlite_raw_text_relation(
            {
                "k": (key_type, [None, _GOOD, "a"]),
                "ts": (UTC_TYPE, [_GOOD] * 3),
                "v": (pa.int64(), [1, 2, 3]),
            }
        )
        fs = make_feature_set(feature, ["k"], "ts" if ordered else None)
        message = f"SQLite {name}: partition_by column 'k' must hold ISO 8601 timestamps or dates; got 'a'."
        with pytest.raises(ValueError, match=re.escape(message)):
            calculate_with(implementation, data, fs)

    @pytest.mark.parametrize("key_type", _KEY_TYPES)
    @pytest.mark.parametrize("operation", [k for k, op in _KEY_OPERATIONS.items() if op.shared_order_error])
    def test_unreadable_order_by_text_raises(self, operation: str, key_type: pa.DataType) -> None:
        """The error names the order_by column and the value, without the result being read."""
        implementation, feature, name, _, _ = _KEY_OPERATIONS[operation]
        data = sqlite_raw_text_relation(
            {
                "k": (pa.string(), ["g"] * 3),
                "ts": (key_type, [None, _GOOD, "a"]),
                "v": (pa.int64(), [1, 2, 3]),
            }
        )
        fs = make_feature_set(feature, ["k"], "ts")
        message = f"SQLite {name}: order_by column 'ts' must hold ISO 8601 timestamps or dates; got 'a'."
        with pytest.raises(ValueError, match=re.escape(message)):
            calculate_with(implementation, data, fs)

    @pytest.mark.parametrize("operation", ["window", "rolling", "rank", "lag", "ffill"])
    def test_key_check_reads_the_unchained_input(self, operation: str, monkeypatch: pytest.MonkeyPatch) -> None:
        """The second of two chained features checks its keys on the input, not on the first one's output."""
        implementation, feature, _, ordered, _ = _KEY_OPERATIONS[operation]
        columns: dict[str, tuple[pa.DataType, list[Any]]] = {}
        specs: list[tuple[str, dict[str, Any]]] = []
        for i in range(2):
            columns[f"v{i}"] = (pa.int64(), [1, 2, 3])
            columns[f"k{i}"] = (UTC_TYPE, [_GOOD] * 3)
            context: dict[str, Any] = {"partition_by": [f"k{i}"]}
            if ordered:
                columns[f"o{i}"] = (UTC_TYPE, [_GOOD] * 3)
                context["order_by"] = f"o{i}"
            specs.append((feature.replace("v__", f"v{i}__"), context))
        data = sqlite_raw_text_relation(columns)
        checked: list[str] = []
        check = sqlite_helpers.require_readable_instants

        def recording(data: SqliteRelation, column: str, subject: str, value_sql: str | None = None) -> None:
            checked.append(data.table_name)
            check(data, column, subject, value_sql)

        monkeypatch.setattr(sqlite_helpers, "require_readable_instants", recording)
        calculate_with(implementation, data, make_multi_feature_set(specs))
        assert set(checked) == {data.table_name}


def _extreme_of(values: list[str | None], func: str) -> str | None:
    conn = sqlite3.connect(":memory:")
    register_instant_function(conn)
    conn.execute("CREATE TABLE t (v TEXT)")
    conn.executemany("INSERT INTO t VALUES (?)", [(v,) for v in values])
    row = conn.execute(f"SELECT {instant_extreme(func, 'v')} FROM t").fetchone()  # nosec
    return None if row is None else row[0]


YEAR_1 = "0001-01-01T00:00:00+00:00"
YEAR_9999 = "9999-12-31T23:59:59.999999+00:00"
PRE_1970 = "1969-12-31T23:59:59.999999+00:00"
EPOCH = "1970-01-01T00:00:00+00:00"
EDT = "2024-11-03T01:30:00-04:00"
EST = "2024-11-03T01:10:00-05:00"


class TestInstantExtreme:
    """The encoded key orders by instant and decodes back to the original text."""

    @pytest.mark.parametrize(
        ("values", "low", "high"),
        [
            pytest.param([EST, EDT], EDT, EST, id="dst_pair"),
            pytest.param([EPOCH, PRE_1970, None], PRE_1970, EPOCH, id="pre_1970_and_null"),
            pytest.param([EPOCH, YEAR_9999, YEAR_1, PRE_1970], YEAR_1, YEAR_9999, id="year_1_and_9999"),
            pytest.param([YEAR_1, None, YEAR_9999], YEAR_1, YEAR_9999, id="extremes_with_null"),
            pytest.param([None, None], None, None, id="all_null"),
            pytest.param([], None, None, id="empty"),
            pytest.param(
                ["1970-01-01", "1969-12-31", "0001-01-01", "9999-12-31", None], "0001-01-01", "9999-12-31", id="dates"
            ),
        ],
    )
    def test_min_and_max(self, values: list[str | None], low: str | None, high: str | None) -> None:
        assert _extreme_of(values, "MIN") == low
        assert _extreme_of(values, "MAX") == high
