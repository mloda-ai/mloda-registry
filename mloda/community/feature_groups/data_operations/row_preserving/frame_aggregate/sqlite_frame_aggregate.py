"""SQLite implementation for frame aggregate feature groups."""

from __future__ import annotations

import functools
import sqlite3
import uuid
from typing import Any

import pyarrow as pa
from mloda.provider import (
    DEFAULT_TIME_RULE,
    Cause,
    ColumnKind,
    ColumnSemantics,
    ComputeFramework,
    Divergence,
    DivergenceKind,
    FeatureSet,
    Implementation,
    TimeRule,
    TimeUnit,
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
    ELAPSED_DAYS,
    FrameAggregateFeatureGroup,
    time_rule_zone,
    unfixed_window_error,
)
from mloda.community.feature_groups.data_operations.sqlite_helpers import (
    decode_instant,
    encode_instant,
    instant_expr,
    is_temporal_extreme,
    readable_source_sql,
    require_readable_keys,
    sqlite_numeric_type,
    temporal_source_type,
    unreadable_instant_error,
    window_temporal_extreme,
)

_SQLITE_AGG_FUNCS: dict[str, str] = {
    "sum": "SUM",
    "avg": "AVG",
    "count": "COUNT",
    "min": "MIN",
    "max": "MAX",
}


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
        return group.aggregate(
            data,
            features,
            compute_frame=functools.partial(cls._compute_frame, checked=data),
            column_semantics=cls._column_semantics,
        )

    @classmethod
    def _column_semantics(cls, data: Any, column: str) -> ColumnSemantics | None:
        """Text is unknown: SQLite has no timestamp type, so ISO 8601 timestamps are TEXT."""
        semantics = cls.compute_framework.column_semantics(data, column)
        return None if semantics is not None and semantics.kind is ColumnKind.TEXT else semantics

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
        *,
        checked: SqliteRelation | None = None,
    ) -> SqliteRelation:
        # The unchained input: checking the chained relation would re-run every earlier window view.
        checked = data if checked is None else checked
        agg_func = _SQLITE_AGG_FUNCS.get(agg_type)
        if agg_func is None:
            raise unsupported_agg_type_error(
                agg_type,
                _SQLITE_AGG_FUNCS.keys(),
                framework="SQLite",
                operation="frame aggregate",
            )

        # The time frame runs its own order_by check.
        key_order = None if frame_type == "time" else order_by
        require_readable_keys(checked, "SQLite frame aggregate", partition_by, key_order)

        if frame_type == "time":
            return cls._compute_time_frame(
                data=data,
                feature_name=feature_name,
                source_col=source_col,
                source_type=dict(zip(data.columns, data.types, strict=True))[source_col],
                partition_by=partition_by,
                order_by=order_by,
                agg_func=agg_func,
                frame_size=frame_size,
                frame_unit=frame_unit,
                mask_spec=mask_spec,
                time_rule=time_rule,
                checked=checked,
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
        source_type = temporal_source_type(data, source_col)
        temporal = source_type is not None and is_temporal_extreme(agg_func, source_type)
        if temporal:
            source_sql = readable_source_sql(checked, source_col, mask_spec, "SQLite frame aggregate")
        else:
            source_sql = quote_ident(source_col)
            if mask_spec is not None:
                source_sql = build_sql_case_when(SqliteFramework.mask_engine(), data, mask_spec, source_sql)
        # rn breaks order_by ties by input position.
        rn = pick_helper_column_name(taken=set(data.columns) | {feature_name})
        tagged = data.with_row_number(rn)
        order: list[str | OrderBy] = [OrderBy(order_by, nulls="last"), rn]
        if source_type is not None and temporal:
            return window_temporal_extreme(
                tagged,
                agg_func,
                encode_instant(source_sql),
                feature_name,
                original_cols,
                source_type,
                partition_by=partition_by,
                order_by=order,
                frame=frame,
            )
        rel = tagged.window(
            f"{agg_func}({source_sql})",
            feature_name,
            partition_by=partition_by,
            order_by=order,
            frame=frame,
        )
        return rel.select(*original_cols, feature_name)

    @classmethod
    def _compute_time_frame(
        cls,
        data: SqliteRelation,
        feature_name: str,
        source_col: str,
        source_type: pa.DataType,
        partition_by: list[str],
        order_by: str,
        agg_func: str,
        frame_size: int | None,
        frame_unit: str | None,
        mask_spec: list[tuple[str, str, Any]] | None,
        time_rule: TimeRule,
        checked: SqliteRelation,
    ) -> SqliteRelation:
        """Compute a time-based window aggregate via a correlated subquery.

        SQLite lacks RANGE BETWEEN INTERVAL window frames, so for each row ``t``
        the inner SELECT aggregates rows ``s`` in the same partition whose
        ``order_by`` value falls in the left-open ``(t.order_by - delta, t.order_by]``.

        Order instants and partition keys are precomputed as integer helper columns of the
        materialized table (core's instant function, once per row), so the correlated subquery
        compares integers exact to the microsecond and never calls the function per row pair.
        The span is a fixed count of microseconds from the time rule.

        Only second/minute/hour/day/week units and an elapsed (fixed_length) month/year reach this path.
        A calendar month/year is rejected at ``accepts`` time via ``SUPPORTED_TIME_UNITS`` because SQLite's
        native month/year arithmetic diverges from the reference's month-end clamp. See known-divergences.md.
        """
        size = int(frame_size) if frame_size is not None else 1
        unit = str(frame_unit or "day")
        if unit in ELAPSED_DAYS and time_rule.clock(unit) == "elapsed":
            # An elapsed month or year is a fixed span of days, like a week.
            size, unit = size * ELAPSED_DAYS[unit], "day"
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
        span_us = time_rule.fixed_count(size, unit, zone, TimeUnit.MICROSECOND)
        if span_us is None:
            raise unfixed_window_error("SQLite", order_by, zone or "UTC", unit)

        quoted_feature = quote_ident(feature_name)
        rn = pick_helper_column_name(taken=set(data.columns) | {feature_name})
        quoted_rn = quote_ident(rn)
        taken = set(data.columns) | {feature_name, rn}
        inst = pick_helper_column_name(taken=taken)
        taken.add(inst)
        quoted_inst = quote_ident(inst)
        temporal = is_temporal_extreme(agg_func, source_type)
        enc = pick_helper_column_name(taken=taken)
        taken.add(enc)
        quoted_enc = quote_ident(enc)
        key_names: list[str] = []
        for _ in partition_by:
            key = pick_helper_column_name(taken=taken)
            taken.add(key)
            key_names.append(quote_ident(key))
        # Inner aggregate over ``s``: temporal min/max decodes a pre-masked helper column, others mask here.
        encoded_cols: list[str] = []
        if temporal:
            source_sql = readable_source_sql(checked, source_col, mask_spec, "SQLite frame aggregate")
            encoded_cols.append(f"{encode_instant(source_sql)} AS {quoted_enc}")
            aggregate_sql = decode_instant(f"{agg_func}(s.{quoted_enc})")
        else:
            inner_source_sql = f"s.{quote_ident(source_col)}"
            if mask_spec is not None:
                inner_source_sql = build_sql_case_when(SqliteFramework.mask_engine(), data, mask_spec, inner_source_sql)
            aggregate_sql = f"{agg_func}({inner_source_sql})"
        if key_names:
            partition_eq = " AND ".join(f"(s.{k} = t.{k} OR (s.{k} IS NULL AND t.{k} IS NULL))" for k in key_names)
        else:
            partition_eq = "1=1"

        # Safety: identifiers via quote_ident(); agg_func from whitelist; span_us is an int.
        #
        # Peer handling: the reference uses ``rows[:pos+1]`` after a stable
        # sort by order_by, so peers at the same order_by but later physical position
        # are excluded from the current row's window. SQL ``BETWEEN`` would include
        # all same-ts peers (both earlier and later), so the upper bound is split into
        # ``s.ts < t.ts`` plus an explicit input-position tiebreaker for the equal case.
        # The position is a ROW_NUMBER() tag (views have no rowid), matching the
        # reference's stable-sort tie-break behaviour.
        #
        # When the outer row's order instant is NULL, the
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
            # Partition keys follow core's sort key (instant for hinted dates and timestamps).
            helper_cols = ", ".join(
                [
                    f"{instant_expr(data, order_by)} AS {quoted_inst}",
                    *encoded_cols,
                    *[f"{data._sort_key(c)} AS {k}" for c, k in zip(partition_by, key_names, strict=True)],
                ]
            )
            try:
                data.connection.execute(
                    f"CREATE TEMP TABLE {quoted_table} AS SELECT *, {helper_cols} "  # nosec
                    f"FROM {quote_ident(tagged.table_name)}"
                )
            except sqlite3.OperationalError as exc:
                error = unreadable_instant_error(data, order_by, "SQLite frame aggregate (time frame): order_by column")
                if error is None:
                    raise
                raise error from exc
            sql = " ".join(  # nosec
                [
                    "SELECT",
                    "(SELECT",
                    aggregate_sql,
                    f"FROM {quoted_table} s",
                    f"WHERE {partition_eq}",
                    "AND (",
                    f"(t.{quoted_inst} IS NOT NULL AND s.{quoted_inst} IS NOT NULL",
                    f"AND s.{quoted_inst} > t.{quoted_inst} - {span_us}",
                    f"AND (s.{quoted_inst} < t.{quoted_inst}",
                    f"OR (s.{quoted_inst} = t.{quoted_inst} AND s.{quoted_rn} <= t.{quoted_rn})))",
                    f"OR (t.{quoted_inst} IS NULL AND s.{quoted_rn} = t.{quoted_rn})",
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
        result = data.append_column(feature_name, [row[0] for row in rows])
        if temporal:
            return SqliteRelation(
                result.connection, result.table_name, _is_view=True, _types=[*data.types, source_type]
            )
        return result
