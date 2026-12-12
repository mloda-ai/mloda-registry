"""SQLite implementation for frame aggregate feature groups."""

from __future__ import annotations

import uuid
from typing import Any

import pyarrow as pa
from mloda.provider import (
    DEFAULT_TIME_RULE,
    Cause,
    ComputeFramework,
    Divergence,
    DivergenceKind,
    FeatureSet,
    Implementation,
    TimeRule,
)
from mloda.user import Options
from mloda.user.sqlite import (
    CurrentRow,
    OrderBy,
    Preceding,
    SqliteFramework,
    SqliteRelation,
    Unbounded,
    WindowFrame,
    pick_helper_column_name,
    quote_ident,
)

from mloda.community.feature_groups.data_operations.errors import (
    unsupported_agg_type_error,
    unsupported_frame_type_error,
)
from mloda.community.feature_groups.data_operations.mask_utils import build_sql_case_when
from mloda.community.feature_groups.data_operations.row_preserving.frame_aggregate.base import (
    FrameAggregateFeatureGroup,
    time_rule_zone,
    unfixed_window_error,
)
from mloda.community.feature_groups.data_operations.sqlite_helpers import sqlite_numeric_type

_SQLITE_AGG_FUNCS: dict[str, str] = {
    "sum": "SUM",
    "avg": "AVG",
    "count": "COUNT",
    "min": "MIN",
    "max": "MAX",
}

_ELAPSED_DAYS = {"month": 30, "year": 365}


class SqliteFrameAggregate(Implementation[FrameAggregateFeatureGroup]):
    feature_group = FrameAggregateFeatureGroup
    compute_framework = SqliteFramework
    # SQLite has no native calendar-anchored INTERVAL arithmetic: ``datetime(ts, '-N months')``
    # uses fixed-day-of-month rollover (Mar 31 -1mo = Mar 3) which diverges from the
    # month-end clamp the reference applies (Mar 31 -1mo = Feb 28). Rather than fall back to
    # Python-side calendar arithmetic (which would defeat the point of running inside the SQLite engine),
    # the calendar month/year clock is rejected by ``accepts``; a month or year that
    # ``calendar_units="fixed_length"`` makes elapsed runs as 30 or 365 days. See known-divergences.md.
    SUPPORTED_TIME_UNITS: set[str] = {"second", "minute", "hour", "day", "week"}
    supported = frozenset(_SQLITE_AGG_FUNCS)
    divergences = (
        Divergence(
            kind=DivergenceKind.VARIANT,
            variant="nan_as_null",
            cause=Cause.BACKEND,
            subtypes=frozenset({"sum", "avg"}),
            reason="skips NaN",
        ),
        Divergence(
            kind=DivergenceKind.VARIANT,
            variant="nan_as_null",
            cause=Cause.BACKEND,
            subtypes=frozenset({"count"}),
            reason="does not count NaN",
        ),
    )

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
    def accepts(cls, feature_name: str, options: Options, *, part: str | None = None) -> bool:
        return FrameAggregateFeatureGroup.frame_accepts(feature_name, options, time_units=cls.SUPPORTED_TIME_UNITS)

    @classmethod
    def _compute_frame(
        cls,
        data: SqliteRelation,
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
    ) -> SqliteRelation:
        agg_func = _SQLITE_AGG_FUNCS.get(agg_type)
        if agg_func is None:
            raise unsupported_agg_type_error(
                agg_type,
                _SQLITE_AGG_FUNCS.keys(),
                framework="SQLite",
                operation="frame aggregate",
            )

        quoted_source = quote_ident(source_col)
        source_sql = quoted_source
        if mask_spec is not None:
            source_sql = build_sql_case_when(SqliteFramework.mask_engine(), data, mask_spec, quoted_source)
        quoted_order = quote_ident(order_by)

        if frame_type == "time":
            return cls._compute_time_frame(
                data=data,
                feature_name=feature_name,
                quoted_source=quoted_source,
                source_type=dict(zip(data.columns, data.types, strict=True))[source_col],
                partition_by=partition_by,
                order_by=order_by,
                quoted_order=quoted_order,
                agg_func=agg_func,
                frame_size=frame_size,
                frame_unit=frame_unit,
                mask_spec=mask_spec,
                time_rule=time_rule,
            )

        frame: WindowFrame
        if frame_type in ("cumulative", "expanding"):
            frame = WindowFrame("rows", Unbounded(), CurrentRow())
        elif frame_type == "rolling":
            window_size = int(frame_size) if frame_size is not None else 1
            frame = WindowFrame("rows", Preceding(window_size - 1), CurrentRow())
        else:
            raise unsupported_frame_type_error(
                frame_type,
                FrameAggregateFeatureGroup.SUPPORTED_FRAME_TYPES,
                framework="SQLite",
            )

        # NullPolicy.NULLS_LAST: ``OrderBy(order_by, nulls="last")`` renders
        # ``ORDER BY ... NULLS LAST``, equivalent to the old
        # ``CASE WHEN order IS NULL THEN 1 ELSE 0 END, order`` sort key.
        original_cols = list(data.columns)
        # rn breaks order_by ties by input position.
        rn = pick_helper_column_name(taken=set(data.columns) | {feature_name})
        tagged = data.with_row_number(rn)
        rel = tagged.window(
            f"{agg_func}({source_sql})",
            feature_name,
            partition_by=partition_by,
            order_by=[OrderBy(order_by, nulls="last"), rn],
            frame=frame,
        )
        return rel.select(*original_cols, feature_name)

    @classmethod
    def _compute_time_frame(
        cls,
        data: SqliteRelation,
        feature_name: str,
        quoted_source: str,
        source_type: pa.DataType,
        partition_by: list[str],
        order_by: str,
        quoted_order: str,
        agg_func: str,
        frame_size: int | None,
        frame_unit: str | None,
        mask_spec: list[tuple[str, str, Any]] | None,
        time_rule: TimeRule,
    ) -> SqliteRelation:
        """Compute a time-based window aggregate via a correlated subquery.

        SQLite lacks RANGE BETWEEN INTERVAL window frames, so for each row ``t``
        the inner SELECT aggregates rows ``s`` in the same partition whose
        ``order_by`` value falls in the left-open ``(t.order_by - delta, t.order_by]``.

        The bound is ``julianday(t.order_by, '-N units')``; ``datetime()`` would strip fractional seconds.

        Only second/minute/hour/day/week units and an elapsed (fixed_length) month/year reach this path.
        A calendar month/year is rejected at ``accepts`` time via ``SUPPORTED_TIME_UNITS`` because SQLite's
        native month/year arithmetic diverges from the reference's month-end clamp. See known-divergences.md.
        """
        size = int(frame_size) if frame_size is not None else 1
        unit = str(frame_unit or "day")
        if unit in _ELAPSED_DAYS and time_rule.clock(unit) == "elapsed":
            # An elapsed month or year is a fixed span of days, like a week.
            size, unit = size * _ELAPSED_DAYS[unit], "day"
        if unit not in cls.SUPPORTED_TIME_UNITS:
            # Defense-in-depth: a calendar month/year is rejected by ``accepts``; reaching here means it was bypassed.
            raise unsupported_frame_type_error(
                f"time:{unit}",
                {f"time:{u}" for u in cls.SUPPORTED_TIME_UNITS},
                framework="SQLite",
            )
        order_type = dict(zip(data.columns, data.types, strict=True))[order_by]
        zone = None if time_rule.clock(unit) == "elapsed" else time_rule_zone(getattr(order_type, "tz", None))
        # SQLite has no zone database: a span that follows a zone's wall clock cannot be computed.
        if zone is not None and time_rule.fixed_ns(size, unit, zone) is None:
            raise unfixed_window_error("SQLite", order_by, zone, unit)
        # SQLite date modifiers have no weeks: a week is 7N days.
        modifier = f"-{size * 7 if unit == 'week' else size} {'day' if unit == 'week' else unit}s"

        # Build the inner aggregate expression with the ``s.`` alias prefix.
        inner_source = f"s.{quoted_source}"
        inner_source_sql = (
            build_sql_case_when(SqliteFramework.mask_engine(), data, mask_spec, inner_source)
            if mask_spec is not None
            else inner_source
        )

        if partition_by:
            partition_eq = " AND ".join(
                f"(s.{quote_ident(col)} = t.{quote_ident(col)} "
                f"OR (s.{quote_ident(col)} IS NULL AND t.{quote_ident(col)} IS NULL))"
                for col in partition_by
            )
        else:
            partition_eq = "1=1"

        quoted_feature = quote_ident(feature_name)
        rn = pick_helper_column_name(taken=set(data.columns) | {feature_name})
        quoted_rn = quote_ident(rn)

        # Safety: identifiers via quote_ident(); agg_func from whitelist; modifier from an int and a whitelisted unit.
        #
        # Peer handling: the reference uses ``rows[:pos+1]`` after a stable
        # sort by order_by, so peers at the same order_by but later physical position
        # are excluded from the current row's window. SQL ``BETWEEN`` would include
        # all same-ts peers (both earlier and later), so the upper bound is split into
        # ``s.ts < t.ts`` plus an explicit input-position tiebreaker for the equal case.
        # The position is a ROW_NUMBER() tag (views have no rowid), matching the
        # reference's stable-sort tie-break behaviour.
        #
        # When the outer row's order_by is NULL, ``julianday(NULL)`` is NULL and the
        # comparison short-circuits to NULL, which would leave the row with a NULL
        # aggregate. The reference returns the source value of just the current
        # row in that case (see ``_time_window`` in the reference). The OR branch matches the
        # self-row only when ``t.{order_by}`` is NULL, restoring reference parity.
        tagged: SqliteRelation | None = None
        tmp_table = f"_frame_agg_{uuid.uuid4().hex}"
        quoted_table = quote_ident(tmp_table)
        try:
            tagged = data.with_row_number(rn)
            # Materialize the tag: the correlated subquery would re-run the tag view per outer row.
            data.connection.execute(
                f"CREATE TEMP TABLE {quoted_table} AS SELECT * FROM {quote_ident(tagged.table_name)}"  # nosec
            )
            sql = " ".join(  # nosec
                [
                    "SELECT",
                    "(SELECT",
                    f"{agg_func}({inner_source_sql})",
                    f"FROM {quoted_table} s",
                    f"WHERE {partition_eq}",
                    "AND (",
                    f"(t.{quoted_order} IS NOT NULL AND s.{quoted_order} IS NOT NULL",
                    f"AND julianday(s.{quoted_order}) > julianday(t.{quoted_order}, '{modifier}')",
                    f"AND (julianday(s.{quoted_order}) < julianday(t.{quoted_order})",
                    f"OR (julianday(s.{quoted_order}) = julianday(t.{quoted_order}) AND s.{quoted_rn} <= t.{quoted_rn})))",
                    f"OR (t.{quoted_order} IS NULL AND s.{quoted_rn} = t.{quoted_rn})",
                    ")",
                    f") AS {quoted_feature}",
                    f"FROM {quoted_table} t",
                    f"ORDER BY t.{quoted_rn}",
                ]
            )
            rows = data.connection.execute(sql).fetchall()
        finally:
            data.connection.execute(f"DROP TABLE IF EXISTS {quoted_table}")  # nosec
            if tagged is not None:
                tagged.drop()

        if not rows and agg_func == "COUNT":
            # The fetch path has no declared type on zero rows; a typed raw select keeps count integer.
            return data.select(_raw_sql=f"*, CAST(0 AS INTEGER) AS {quoted_feature}")
        sql_type = sqlite_numeric_type(source_type, real=agg_func == "AVG")
        if not rows and sql_type is not None:
            # AVG is real, SUM/MIN/MAX keep the source type; a non-null value lets the relation infer it.
            return data.select(_raw_sql=f"*, CAST(0 AS {sql_type}) AS {quoted_feature}")
        result_values = [row[0] for row in rows]
        return data.append_column(feature_name, result_values)
