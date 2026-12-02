"""Answers over `tender_lots`: what a supplier can still do, and what the open lots are stated to be worth.

`open_lots` keeps the lots a supplier can still act on at one exact instant: submit a tender or request to
participate, until a deadline inside the window. Superseded and conflicting versions never answer.
`stated_total` sums the values the open lots state, never counts a missing value as 0, and says how many
lots state none. Both return other rows than they read, so both declare `replaces_rows()`.
"""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from decimal import Decimal, localcontext
from typing import Any

import pyarrow as pa
from mloda.provider import FeatureGroup, FeatureSet, property_spec
from mloda.user import Feature, Options
from mloda.user.pyarrow import PyArrowTable

from mloda.community.feature_groups.experimental.eforms.notices import (
    COLUMNS,
    CONFLICT,
    SUPERSEDED,
    located_in,
)
from mloda.community.feature_groups.experimental.eforms.reader import SCHEMA, TENDER_LOTS, VALUE_TYPE

OPEN_LOTS = "open_lots"
STATED_TOTAL = "stated_total"

AT, WITHIN_DAYS, CPV_PREFIX, NUTS_PREFIX, ACTION = "at", "within_days", "cpv_prefix", "nuts_prefix", "action"
QUERY_KEYS = (AT, WITHIN_DAYS, CPV_PREFIX, NUTS_PREFIX, ACTION)
TENDER, REQUEST = "submit tender", "request to participate"
EXACT, DATE_ONLY = "exact", "date only"

ACTION_COLUMNS = ["action", "until", "until_precision"]
TOTAL_COLUMNS = ["amount", "currency", "lots", "stated", "not_stated", "citations", "statement"]


class QueryRefused(ValueError):
    """The question cannot be answered as asked (an instant without a time zone, a bad window or action)."""


class StatedTotalRefused(ValueError):
    """The stated values cannot be added up honestly (mixed currencies, a value without a currency)."""


def _deadline(day: str | None, time_: str | None, at: datetime) -> tuple[datetime | None, str]:
    """The exact instant when the notice gives a time; otherwise only the calendar day is known."""
    if not day:
        return None, "none"
    if not time_:
        return None, DATE_ONLY
    when = datetime.fromisoformat(f"{day}T{time_}")
    return (when if when.tzinfo else when.replace(tzinfo=at.tzinfo)), EXACT


def next_action(lot: dict[str, Any], at: datetime, days: int, action: str | None = None) -> tuple[str, str, str] | None:
    """The earliest step a supplier can still take within `days` of `at`: (action, until, precision)."""
    end = at + timedelta(days=days)
    options = []
    for name, day, time_ in (
        (TENDER, lot["deadline"], lot["deadline_time"]),
        (REQUEST, lot["request_deadline"], lot["request_deadline_time"]),
    ):
        if action and name != action:
            continue
        when, precision = _deadline(day, time_, at)
        if when is not None and at < when <= end:
            options.append((when.astimezone(UTC).isoformat(), name, when.isoformat(), precision))
        elif precision == DATE_ONLY and day and at.date().isoformat() <= day <= end.date().isoformat():
            # only the day is known: it counts until the end of that day, and says so
            options.append((f"{day}T23:59:59+00:00", name, f"{day} (date only, no time given)", precision))
    return min(options)[1:] if options else None


def _instant(value: Any) -> datetime:
    when = value if isinstance(value, datetime) else None
    if isinstance(value, str):
        try:
            when = datetime.fromisoformat(value)
        except ValueError as exc:
            raise QueryRefused(f"refused: {AT}={value!r} is not an ISO 8601 instant") from exc
    if when is None:
        raise QueryRefused(f"refused: {OPEN_LOTS} needs the option {AT!r}, an exact instant with a time zone")
    if when.tzinfo is None:
        raise QueryRefused(f"refused: {AT}={value!r} has no time zone; a deadline is an instant, not a wall-clock time")
    return when


def _query_options(*, forward: bool) -> dict[str, Any]:
    """The open_lots question. Context options do not flow to inputs, so `stated_total` declares the same keys
    and its open_lots input pulls them (`inherit_context_keys`)."""
    return {
        AT: property_spec(
            "The instant to answer at: ISO 8601 with a time zone", default=None, forward_to_inputs=forward
        ),
        WITHIN_DAYS: property_spec("Window length in days after `at`", default=30, forward_to_inputs=forward),
        CPV_PREFIX: property_spec(
            "Keep lots with a CPV code starting with this", default="", forward_to_inputs=forward
        ),
        NUTS_PREFIX: property_spec(
            "Keep lots with an address in this NUTS region", default="", forward_to_inputs=forward
        ),
        ACTION: property_spec("Only this action", default=None, forward_to_inputs=forward),
    }


class OpenLotsFeatureGroup(FeatureGroup):
    """`open_lots`: the lots a supplier can still act on at the instant `at`, within `within_days`.

    Options: `at` (required, ISO 8601 with a time zone), `within_days` (default 30), `cpv_prefix` (e.g. "45",
    construction), `nuts_prefix` (e.g. "DE2", Bavaria: an address whose country contradicts its region never
    qualifies), `action` ("submit tender" or "request to participate"). Columns: every `tender_lots` column as
    `open_lots~<column>`, plus `~action`, `~until` (the deadline in the notice's own offset) and `~until_precision`.
    """

    PROPERTY_MAPPING = _query_options(forward=False)

    @classmethod
    def feature_names_supported(cls) -> set[str]:
        return {OPEN_LOTS}

    @classmethod
    def compute_framework_rule(cls) -> Any:
        return {PyArrowTable}

    @classmethod
    def replaces_rows(cls) -> bool:
        return True

    def input_features(self, options: Options, feature_name: Any) -> set[Feature] | None:
        return {Feature(TENDER_LOTS)}

    @classmethod
    def calculate_feature(cls, data: Any, features: FeatureSet) -> Any:
        [feature] = list(features.features)
        options = feature.options
        at = _instant(cls.read_option(AT, options))
        days = cls.read_option(WITHIN_DAYS, options)
        if not isinstance(days, int) or isinstance(days, bool) or days < 0:
            raise QueryRefused(f"refused: {WITHIN_DAYS}={days!r} must be a whole number of days, 0 or more")
        action = cls.read_option(ACTION, options)
        if action not in (None, TENDER, REQUEST):
            raise QueryRefused(f"refused: {ACTION}={action!r}; use {TENDER!r} or {REQUEST!r}")
        cpv = str(cls.read_option(CPV_PREFIX, options) or "")
        nuts = str(cls.read_option(NUTS_PREFIX, options) or "")

        prefix = f"{TENDER_LOTS}~"
        out: list[dict[str, Any]] = []
        for row in data.select([prefix + c for c in COLUMNS]).to_pylist():
            lot = {k.removeprefix(prefix): v for k, v in row.items()}
            if lot["version_status"] in (SUPERSEDED, CONFLICT):
                continue
            if cpv and not any(code.startswith(cpv) for code in (lot["cpv"] or "").split(";")):
                continue
            if nuts and not located_in(lot["locations"], nuts):
                continue
            step = next_action(lot, at, days, action)
            if step:
                out.append({**lot, "action": step[0], "until": step[1], "until_precision": step[2]})
        schema = pa.schema([*SCHEMA, *[pa.field(c, pa.string()) for c in ACTION_COLUMNS]])
        table = pa.Table.from_pylist(out, schema=schema)
        return pa.table({f"{OPEN_LOTS}~{c}": table.column(c) for c in table.column_names})


class StatedTotalFeatureGroup(FeatureGroup):
    """`stated_total`: one row summing the values the `open_lots` state, with what is missing named.

    Takes the same options as `open_lots`. Columns: `~amount` (null when no lot states a value), `~currency`,
    `~lots`, `~stated`, `~not_stated`, `~citations` (the value citation of every lot counted) and `~statement`.
    Mixed currencies and a value without a currency are refused, not converted or dropped.
    """

    PROPERTY_MAPPING = _query_options(forward=False)

    @classmethod
    def feature_names_supported(cls) -> set[str]:
        return {STATED_TOTAL}

    @classmethod
    def compute_framework_rule(cls) -> Any:
        return {PyArrowTable}

    @classmethod
    def replaces_rows(cls) -> bool:
        return True

    def input_features(self, options: Options, feature_name: Any) -> set[Feature] | None:
        return {Feature(OPEN_LOTS, inherit_context_keys=set(QUERY_KEYS))}

    @classmethod
    def calculate_feature(cls, data: Any, features: FeatureSet) -> Any:
        prefix = f"{OPEN_LOTS}~"
        values = data.column(prefix + "value").to_pylist()
        currencies = data.column(prefix + "currency").to_pylist()
        citations = data.column(prefix + "cite_value").to_pylist()
        stated = [(v, c, cite) for v, c, cite in zip(values, currencies, citations) if v is not None]
        if any(not c for _, c, _ in stated):
            raise StatedTotalRefused("refused: a stated value has no currency")
        found = sorted({c for _, c, _ in stated})
        if len(found) > 1:
            raise StatedTotalRefused(f"refused: mixed currencies {found}; no conversion is assumed")
        lots, counted = len(values), len(stated)
        amount: Decimal | None = None
        if stated:
            # Decimal's default context keeps 28 digits, fewer than decimal128(38, 2): sum with room, then let
            # Arrow refuse a total that does not fit, instead of returning a rounded one.
            with localcontext() as ctx:
                ctx.prec = 40
                amount = sum((v for v, _, _ in stated), start=Decimal(0))
        currency = found[0] if found else None
        if lots == 0:
            statement = "no total: no open lots"
        elif amount is None:
            statement = f"no total: none of the {lots} lots states a value"
        else:
            statement = (
                f"{amount:,.2f} {currency} over {counted} of {lots} lots "
                f"(the other {lots - counted} state no value and are not counted as 0)"
            )
        return pa.table(
            {
                f"{STATED_TOTAL}~amount": pa.array([amount], VALUE_TYPE),
                f"{STATED_TOTAL}~currency": pa.array([currency], pa.string()),
                f"{STATED_TOTAL}~lots": pa.array([lots], pa.int64()),
                f"{STATED_TOTAL}~stated": pa.array([counted], pa.int64()),
                f"{STATED_TOTAL}~not_stated": pa.array([lots - counted], pa.int64()),
                f"{STATED_TOTAL}~citations": pa.array([[str(cite) for _, _, cite in stated]], pa.list_(pa.string())),
                f"{STATED_TOTAL}~statement": pa.array([statement], pa.string()),
            }
        )
