"""DuckDB implementation for frame aggregate feature groups."""

from __future__ import annotations

from typing import Any

from mloda.provider import DEFAULT_TIME_RULE, ComputeFramework, FeatureSet, Implementation, TimeRule, TimeUnit
from mloda.user.duckdb import (
    CurrentRow,
    DuckDBFramework,
    DuckdbRelation,
    OrderBy,
    Preceding,
    Unbounded,
    WindowFrame,
    quote_ident,
)

from mloda.community.feature_groups.data_operations.duckdb_helpers import (
    instant_sql,
    keep_source_zone,
    nan_policy_agg_sql,
    nan_policy_window,
    preserve_row_order,
    wall_clock_sql,
    with_input_position,
)
from mloda.community.feature_groups.data_operations.errors import (
    unsupported_agg_type_error,
    unsupported_frame_type_error,
)
from mloda.community.feature_groups.data_operations.mask_utils import build_sql_case_when
from mloda.community.feature_groups.data_operations.row_preserving.frame_aggregate.base import (
    FrameAggregateFeatureGroup,
    raised_time_rule_error,
    time_rule_zone,
)

_DUCKDB_AGG_FUNCS: dict[str, str] = {
    "sum": "SUM",
    "avg": "AVG",
    "count": "COUNT",
    "min": "MIN",
    "max": "MAX",
    "std": "STDDEV_POP",
    "var": "VAR_POP",
    "median": "MEDIAN",
}


def _quote_zone(zone_name: str) -> str:
    """A zone name as a SQL string literal; the name was validated by ZoneInfo and is escaped."""
    return "'" + zone_name.replace("'", "''") + "'"


class DuckdbFrameAggregate(Implementation[FrameAggregateFeatureGroup]):
    feature_group = FrameAggregateFeatureGroup
    compute_framework = DuckDBFramework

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
    def _compute_frame(
        cls,
        data: DuckdbRelation,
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
    ) -> DuckdbRelation:
        result = cls._frame(
            data,
            feature_name,
            source_col,
            partition_by,
            order_by,
            agg_type,
            frame_type,
            frame_size,
            frame_unit,
            mask_spec,
            time_rule,
        )
        if agg_type in ("min", "max"):
            result = keep_source_zone(result, data, source_col, feature_name)
        return result

    @classmethod
    def _frame(
        cls,
        data: DuckdbRelation,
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
    ) -> DuckdbRelation:
        agg_func = _DUCKDB_AGG_FUNCS.get(agg_type)
        if agg_func is None:
            raise unsupported_agg_type_error(
                agg_type,
                _DUCKDB_AGG_FUNCS.keys(),
                framework="DuckDB",
                operation="frame aggregate",
            )

        quoted_source = quote_ident(source_col)
        source_sql = quoted_source
        if mask_spec is not None:
            source_sql = build_sql_case_when(DuckDBFramework.mask_engine(), data, mask_spec, quoted_source)
        quoted_order = quote_ident(order_by)

        if frame_type == "time":
            # Correlated subquery aliases the source table as "s"; build the wrapped
            # inner source SQL here, where source_col (needed for the type lookup) is
            # in scope, so the callee only ever sees the final SQL string.
            inner_source = f"s.{quoted_source}"
            if mask_spec is not None:
                inner_source = build_sql_case_when(DuckDBFramework.mask_engine(), data, mask_spec, inner_source)
            agg_sql = nan_policy_agg_sql(data, source_col, inner_source, agg_type, agg_func)
            return cls._compute_time_frame(
                data=data,
                feature_name=feature_name,
                agg_sql=agg_sql,
                partition_by=partition_by,
                order_by=order_by,
                quoted_order=quoted_order,
                frame_size=frame_size,
                frame_unit=frame_unit,
                time_rule=time_rule,
            )

        # NULLS LAST is equivalent to the old CASE WHEN order IS NULL THEN 1 ELSE 0 END
        # tiebreaker that sorted nulls after non-nulls within an ascending order.
        order_spec: list[OrderBy] = [OrderBy(order_by, nulls="last")]

        if frame_type in ("cumulative", "expanding"):
            frame = WindowFrame("rows", Unbounded(), CurrentRow())
        elif frame_type == "rolling":
            window_size = int(frame_size) if frame_size is not None else 1
            frame = WindowFrame("rows", Preceding(window_size - 1), CurrentRow())
        else:
            raise unsupported_frame_type_error(
                frame_type,
                FrameAggregateFeatureGroup.SUPPORTED_FRAME_TYPES,
                framework="DuckDB",
            )

        # rn breaks order_by ties by input position.
        return with_input_position(
            data,
            feature_name,
            lambda rel, rn: nan_policy_window(
                rel,
                source_col,
                source_sql,
                agg_type,
                agg_func,
                feature_name,
                partition_by=partition_by,
                order_by=[*order_spec, rn],
                frame=frame,
            ),
        )

    @staticmethod
    def _wall_sql(zone_name: str | None, ts: str) -> str:
        """``ts`` as a naive wall time on the order column's zone."""
        return ts if zone_name is None else wall_clock_sql(ts, zone_name)

    @staticmethod
    def _candidates(zone_name: str, wall: str) -> tuple[str, str, str, str, str, str]:
        """Core's ``localize`` candidates for a wall time: (before, after, before_valid, after_valid, before_off, after_off).

        Each candidate is the wall time minus the offset in effect a day before or after it, read as UTC;
        it is valid when the zone maps it back to the wall time.
        """
        z = _quote_zone(zone_name)
        guess = f"timezone('UTC', {wall})"
        day = "INTERVAL '86400' SECOND"
        before_off = f"(timezone({z}, {guess} - {day}) - timezone('UTC', {guess} - {day}))"
        after_off = f"(timezone({z}, {guess} + {day}) - timezone('UTC', {guess} + {day}))"
        before = f"timezone('UTC', {wall} - {before_off})"
        after = f"timezone('UTC', {wall} - {after_off})"
        return (
            before,
            after,
            f"(timezone({z}, {before}) = {wall})",
            f"(timezone({z}, {after}) = {wall})",
            before_off,
            after_off,
        )

    @classmethod
    def _assert_no_raise_hit(
        cls,
        data: DuckdbRelation,
        zone_name: str | None,
        quoted_order: str,
        size: int,
        unit: str,
        time_rule: TimeRule,
        order_by: str,
    ) -> None:
        """Raise the reference's error when a raise knob fires on a non-null order value; one aggregate query."""
        unit = unit.lower()
        if time_rule.clock(unit) != "calendar":
            return
        zone = None if zone_name is None else time_rule_zone(zone_name)
        named = zone is not None and zone.utcoffset(None) is None
        interval = f"INTERVAL '{size}' {unit.upper()}"
        checks: dict[str, str] = {}
        if named and zone_name is not None and (time_rule.gap == "raise" or time_rule.repeated == "raise"):
            wall = f"(timezone({_quote_zone(zone_name)}, {quoted_order}) - {interval})"
            _, _, before_valid, after_valid, before_off, after_off = cls._candidates(zone_name, wall)
            if time_rule.gap == "raise":
                checks["gap"] = f"(NOT {before_valid} AND NOT {after_valid})"
            if time_rule.repeated == "raise":
                checks["repeated"] = f"({before_valid} AND {after_valid} AND {before_off} <> {after_off})"
        if unit in ("month", "year") and time_rule.month_end == "raise":
            wall = cls._wall_sql(zone_name, quoted_order)
            checks["month_end"] = f"(day({wall} - {interval}) <> day({wall}))"
        if not checks:
            return
        columns = ", ".join(f"bool_or({cond}) AS {quote_ident(knob)}" for knob, cond in checks.items())
        # Safety: identifiers via quote_ident(); conditions built from the validated zone name and an int/whitelisted unit.
        sql = f"SELECT {columns} FROM tagged WHERE {quoted_order} IS NOT NULL"  # nosec
        hits = data.query("tagged", sql).to_arrow_table().to_pylist()[0]
        for knob in checks:
            if hits[knob]:
                raise raised_time_rule_error("DuckDB", order_by, zone, unit, knob, getattr(time_rule, knob))

    @classmethod
    def _lower_bound_sql(
        cls, zone_name: str | None, quoted_order: str, size: int, unit: str, time_rule: TimeRule
    ) -> str:
        """The window's exclusive lower bound for row ``t`` under the time rule."""
        zone = None if zone_name is None or time_rule.clock(unit.lower()) != "calendar" else time_rule_zone(zone_name)
        interval = f"INTERVAL '{size}' {unit}"
        elapsed = f"t.{quoted_order} - {interval}"
        fixed_us = time_rule.fixed_count(size, unit.lower(), None, TimeUnit.MICROSECOND)
        if time_rule.clock(unit.lower()) == "elapsed" and fixed_us is not None:
            return f"t.{quoted_order} - INTERVAL '{fixed_us}' MICROSECOND"
        if zone_name is None:
            return elapsed
        if time_rule.fixed_ns(size, unit.lower(), zone) is not None:
            return elapsed
        ts = f"t.{quoted_order}"
        if time_rule.repeated in ("earlier", "later") and (zone is None or zone.utcoffset(None) is None):
            # A repeated wall time resolves per the repeated knob (earlier/later: core's candidates);
            # a gap has no such instant, so timezone(z, wall) moves it forward.
            z = _quote_zone(zone_name)
            wall = f"(timezone({z}, {ts}) - {interval})"
            before, after, before_valid, after_valid, _, _ = cls._candidates(zone_name, wall)
            pick = "LEAST" if time_rule.repeated == "earlier" else "GREATEST"
            valid = f"{pick}(CASE WHEN {before_valid} THEN {before} END, CASE WHEN {after_valid} THEN {after} END)"
            return f"COALESCE({valid}, timezone({z}, {wall}))"
        # Shift on the zone's wall clock; a repeated wall time resolves to the row's own offset, as core does.
        return instant_sql(f"({wall_clock_sql(ts, zone_name)} - {interval})", ts, zone_name)

    @classmethod
    def _compute_time_frame(
        cls,
        data: DuckdbRelation,
        feature_name: str,
        agg_sql: str,
        partition_by: list[str],
        order_by: str,
        quoted_order: str,
        frame_size: int | None,
        frame_unit: str | None,
        time_rule: TimeRule,
    ) -> DuckdbRelation:
        """Compute a time-based window aggregate via a correlated subquery.

        DuckDB ``RANGE BETWEEN INTERVAL '{N}' {unit} PRECEDING AND CURRENT ROW``
        is a clean one-liner but uses peer-set semantics: it includes every row
        whose ``order_by`` equals the current row's ``order_by``, even peers
        that come later in physical position. The reference uses
        ``rows[:pos+1]`` after a stable sort, excluding later peers. To match
        the reference, the input-order tag from ``preserve_row_order`` is the
        tiebreaker in a correlated subquery.

        When the outer row's ``order_by`` is NULL, the reference returns just
        the row's own source value (see ``_time_window`` in the reference). The NULL branch
        below matches only the self-row for that case.
        """
        size = int(frame_size) if frame_size is not None else 1
        unit = str(frame_unit or "day").upper()
        cls._assert_no_raise_hit(data, data.time_zone(order_by), quoted_order, size, unit, time_rule, order_by)
        lower_bound = cls._lower_bound_sql(data.time_zone(order_by), quoted_order, size, unit, time_rule)

        if partition_by:
            partition_eq = " AND ".join(
                f"(s.{quote_ident(col)} = t.{quote_ident(col)} "
                f"OR (s.{quote_ident(col)} IS NULL AND t.{quote_ident(col)} IS NULL))"
                for col in partition_by
            )
        else:
            partition_eq = "1=1"

        quoted_feature = quote_ident(feature_name)

        def compute(tagged: DuckdbRelation, rn: str) -> DuckdbRelation:
            qrn = quote_ident(rn)
            keep = ", ".join(quote_ident(c) for c in tagged.columns)

            # Safety: identifiers via quote_ident(); agg_sql built from a whitelisted
            # SQL function name; size/unit are sanitized integer/whitelisted-string values.
            sql = " ".join(  # nosec
                [
                    f"SELECT {keep},",
                    f"(SELECT {agg_sql}",
                    "FROM tagged s",
                    f"WHERE {partition_eq}",
                    "AND (",
                    f"(t.{quoted_order} IS NOT NULL AND s.{quoted_order} IS NOT NULL",
                    f"AND s.{quoted_order} > {lower_bound}",
                    f"AND (s.{quoted_order} < t.{quoted_order}",
                    f"OR (s.{quoted_order} = t.{quoted_order} AND s.{qrn} <= t.{qrn})))",
                    f"OR (t.{quoted_order} IS NULL AND s.{qrn} = t.{qrn})",
                    ")",
                    f") AS {quoted_feature}",
                    "FROM tagged t",
                ]
            )
            return tagged.query("tagged", sql)

        return preserve_row_order(data, feature_name, compute)
