"""Pinning rows of the aggregation, window, frame and scalar aggregate references."""

from __future__ import annotations

from collections.abc import Callable, Iterator, Mapping
from datetime import date, datetime, timezone
from types import MappingProxyType
from typing import Any, Literal
from zoneinfo import ZoneInfo

from mloda.user import DataType

from mloda.testing.feature_groups.data_operations.aggregation_helpers import aggregate, declared_data_type
from mloda.testing.feature_groups.data_operations.pinning import PinningRow, PinningTable, TypedColumns
from mloda.testing.feature_groups.data_operations.row_preserving.arithmetic.pinning_rows import OverflowRow

NAN = float("nan")

AGGREGATION_RULES: Mapping[str, str] = MappingProxyType(
    {
        "nan": "NaN is a value: nunique counts it once, min and max skip it, first keeps a leading NaN.",
        "mean": "mean is avg.",
        "signed_zero": "0.0 and -0.0 are one partition key and one nunique value; the key keeps its first-seen sign.",
        "partition_keys": "NaN partition keys form one group, a None key its own group; groups come in first-occurrence order.",
        "all_nan": "min and max of an all-NaN group are NaN.",
        "mask": "A row failing the mask is skipped; a group with no row left aggregates to None.",
        "none": "A None source value is skipped by the aggregate.",
        "order": "order_by sorts real values ascending, then NaN, then None.",
        "ties": "Rows tied on order_by keep their input order.",
        "time_window": "A time frame holds the rows up to the current one whose stamp is after the window start.",
        "dtype": "sum widens a signed integer column to INT64 and an unsigned or bool column to UINT64.",
        "sweep": "Every accepted aggregation over every source type keeps its declared output type (generated rows).",
        "date": "min and max of a date column pick the earliest and latest day, skip None and keep the date type.",
        "precision": "An integer sum stays exact above 2**53.",
        "instant": "Aware timestamps compare, sort, group and count by instant: the repeated hour of a fall-back is two values.",
    }
)

_I = DataType.INT64
_D = DataType.DOUBLE
_S = DataType.STRING
_TS = DataType.TIMESTAMP_MICROS_TZ
_I32 = DataType.INT32
_B = DataType.BOOLEAN
_U = DataType.UINT64

_BY_G = {"partition_by": ["g"]}
_STR_NONE_INPUTS = {"g": (_S, ("a",) * 5 + ("b",)), "v": (_S, ("b", "a", None, "c", "b", None))}
_MASKED_FLOAT_INPUTS = {
    "g": (_S, ("a", "a", "a", "b")),
    "c": (_S, ("X", "X", "Y", "Y")),
    "v": (DataType.FLOAT, (1.5, 2.0, 3.0, 4.0)),
}
_BY_G_ORDER_O = {"partition_by": ["g"], "order_by": "o"}
_BY_REGION_ORDER_TS = {"partition_by": ["region"], "order_by": "ts"}


def _utc(year: int, month: int, day: int, hour: int = 0) -> datetime:
    return datetime(year, month, day, hour, tzinfo=timezone.utc)


def ny_instant(hour_utc: int, minute: int) -> datetime:
    """The instant 2024-11-03 hour_utc:minute UTC in New York, where 01:00 to 02:00 local occurs twice."""
    return datetime(2024, 11, 3, hour_utc, minute, tzinfo=timezone.utc).astimezone(ZoneInfo("America/New_York"))


_EDT_150 = ny_instant(5, 50)  # 01:50 EDT, 05:50Z
_EDT_120 = ny_instant(5, 20)  # 01:20 EDT, 05:20Z
_EST_120 = ny_instant(6, 20)  # 01:20 EST, 06:20Z, the same wall clock as _EDT_120
_EST_110 = ny_instant(6, 10)  # 01:10 EST, 06:10Z, later than _EDT_150 though its wall clock is earlier
_EST_200 = ny_instant(7, 0)  # 02:00 EST, 07:00Z
_INSTANT_MINMAX = (_EST_200, _EDT_150, _EST_110)  # earliest instant _EDT_150, latest _EST_200
_INSTANT_MAX = (_EDT_150, _EST_110, _EDT_120)  # latest instant _EST_110, though _EDT_150 is the latest wall clock
_FOLD_PAIR = (_EDT_120, _EST_120, _EDT_120)  # two distinct instants
_FLIP_PAIR = (_EST_110, _EDT_150)  # wall-clock order is the reverse of instant order

_TIED_SMALL = {
    "g": (_S, ("a",) * 3),
    "o": (_TS, (_utc(2023, 1, 2), _utc(2023, 1, 2), _utc(2023, 1, 1))),
    "v": (_I, (1, 2, 3)),
}
_TIED_LONG = {"g": (_S, ("a",) * 25), "o": (_TS, (_utc(2023, 1, 1),) * 25), "v": (_I, tuple(range(25)))}


def _calendar_row(stamps: tuple[datetime, ...], unit: str) -> PinningRow:
    """A 1-unit calendar frame over rows holding 10**i, so each sum names its members: the 2nd row is in, the 1st out."""
    feature = f"value__sum_1_{unit}_window"
    return PinningRow(
        case="time_window",
        feature=feature,
        inputs={"region": (_S, ("A",) * 3), "ts": (_TS, stamps), "value": (_I, (1, 10, 100))},
        expected={feature: (_I, (1, 11, 110))},
        context=_BY_REGION_ORDER_TS,
    )


_FRAME_I32 = {
    "g": (_S, ("a", "a")),
    "o": (_TS, (_utc(2023, 1, 1), _utc(2023, 1, 2))),
    "v": (_I32, (2**31 - 1, 1)),
}
_FRAME_BOOL = {
    "g": (_S, ("a",) * 3),
    "o": (_TS, (_utc(2023, 1, 1), _utc(2023, 1, 2), _utc(2023, 1, 3))),
    "v": (_B, (True, False, True)),
}
_FRAME_F32 = {
    "g": (_S, ("a", "a")),
    "o": (_TS, (_utc(2023, 1, 1), _utc(2023, 1, 2))),
    "v": (DataType.FLOAT, (1.5, 2.0)),
}


def _frame_dtype_row(feature: str, source: TypedColumns, expected: tuple[DataType, tuple[Any, ...]]) -> PinningRow:
    """A sum-dtype row over the shared Int32 or Boolean frame inputs, ordered by o within g."""
    return PinningRow(
        case="dtype",
        feature=feature,
        inputs=source,
        expected={feature: expected},
        context=_BY_G_ORDER_O,
    )


_INTS = (1, 3, 3)
_FLOATS = (1.5, 3.0, 3.0)
_BOOLS = (True, False, True)
# Each source column is named after its variant, so a failing row id names the combination.
SWEEP_SOURCES: tuple[tuple[str, DataType, tuple[Any, ...]], ...] = tuple(
    variant
    for name, data_type, values in (
        ("int8", DataType.INT8, _INTS),
        ("int32", DataType.INT32, _INTS),
        ("int64", DataType.INT64, _INTS),
        ("uint8", DataType.UINT8, _INTS),
        ("uint64", DataType.UINT64, _INTS),
        ("float", DataType.FLOAT, _FLOATS),
        ("double", DataType.DOUBLE, _FLOATS),
        ("bool", DataType.BOOLEAN, _BOOLS),
    )
    for variant in (
        (name, data_type, values),
        (f"{name}_null", data_type, (values[0], None, *values[1:])),
    )
)

# Hardcoded, as mloda.testing must not import mloda.community; test_reference_pinning guards them.
AGGREGATION_SWEEP_AGGS = (
    "sum",
    "avg",
    "mean",
    "count",
    "min",
    "max",
    "std",
    "std_pop",
    "std_samp",
    "var",
    "var_pop",
    "var_samp",
    "median",
    "mode",
    "nunique",
    "first",
    "last",
)
SCALAR_SWEEP_AGGS = (
    "sum",
    "avg",
    "mean",
    "count",
    "min",
    "max",
    "std",
    "std_pop",
    "std_samp",
    "var",
    "var_pop",
    "var_samp",
    "median",
)
FRAME_SWEEP_AGGS = ("sum", "avg", "count", "min", "max", "std", "var", "median")
RESAMPLE_SWEEP_AGGS = ("mean", "sum", "count", "min", "max")


def sweep_cases(aggs: tuple[str, ...]) -> Iterator[tuple[str, DataType, tuple[Any, ...], str, DataType]]:
    """(source name, source type, values, agg, declared output type) for each combination the reference accepts."""
    for source, data_type, values in SWEEP_SOURCES:
        for agg in aggs:
            try:
                out_type = declared_data_type(agg, data_type)
            except ValueError:
                continue
            yield source, data_type, values, agg, out_type


def _aggregation_sweep() -> Iterator[PinningRow]:
    for source, data_type, values, agg, out_type in sweep_cases(AGGREGATION_SWEEP_AGGS):
        feature = f"{source}__{agg}_agg"
        yield PinningRow(
            case="sweep",
            feature=feature,
            inputs={"g": (_S, ("a",) * len(values)), source: (data_type, values)},
            expected={"g": (_S, ("a",)), feature: (out_type, (aggregate(list(values), agg),))},
            context=_BY_G,
        )


def _window_sweep() -> Iterator[PinningRow]:
    for source, data_type, values, agg, out_type in sweep_cases(AGGREGATION_SWEEP_AGGS):
        feature = f"{source}__{agg}_window"
        ordered = agg in ("first", "last")
        inputs: TypedColumns = {"g": (_S, ("a",) * len(values)), source: (data_type, values)}
        if ordered:
            inputs = {**inputs, "o": (_I, tuple(range(len(values))))}
        yield PinningRow(
            case="sweep",
            feature=feature,
            inputs=inputs,
            expected={feature: (out_type, (aggregate(list(values), agg),) * len(values))},
            context=_BY_G_ORDER_O if ordered else _BY_G,
        )


def _frame_sweep() -> Iterator[PinningRow]:
    for source, data_type, values, agg, out_type in sweep_cases(FRAME_SWEEP_AGGS):
        frames: tuple[tuple[str, Callable[[int], tuple[Any, ...]], bool], ...] = (
            (f"{source}__expanding_{agg}", lambda i: values[: i + 1], False),
            (f"{source}__{agg}_rolling_2", lambda i: values[max(0, i - 1) : i + 1], False),
            (f"{source}__{agg}_2_day_window", lambda i: values[max(0, i - 1) : i + 1], True),
        )
        for feature, frame, timed in frames:
            order: tuple[DataType, tuple[Any, ...]] = (
                (_TS, tuple(_utc(2023, 1, i + 1) for i in range(len(values))))
                if timed
                else (_I, tuple(range(len(values))))
            )
            yield PinningRow(
                case="sweep",
                feature=feature,
                inputs={"region": (_S, ("a",) * len(values)), "ts": order, source: (data_type, values)},
                expected={feature: (out_type, tuple(aggregate(list(frame(i)), agg) for i in range(len(values))))},
                context=_BY_REGION_ORDER_TS,
            )


def _scalar_sweep() -> Iterator[PinningRow]:
    for source, data_type, values, agg, out_type in sweep_cases(SCALAR_SWEEP_AGGS):
        feature = f"{source}__{agg}_scalar"
        yield PinningRow(
            case="sweep",
            feature=feature,
            inputs={source: (data_type, values)},
            expected={feature: (out_type, (aggregate(list(values), agg),) * len(values))},
        )


_SUM_OVERFLOWS = (
    ("int64-overflow", _I, (2**62,) * 3),
    ("int64-underflow", _I, (-(2**62),) * 3),
    ("uint64-overflow", DataType.UINT64, (2**63 - 1,) * 3),
)


def sum_overflow_rows(
    feature: str,
    extra_inputs: Mapping[str, tuple[DataType, tuple[object, ...]]] | None = None,
    context: Mapping[str, object] | None = None,
    result_rows: int | None = None,
) -> tuple[OverflowRow, ...]:
    """The three integer sums that leave int64 or uint64, each over three rows of one group."""
    return tuple(
        OverflowRow(
            case=case,
            feature=feature,
            inputs={**(extra_inputs or {}), "v": (data_type, values)},
            context=context or {},
            result_rows=result_rows,
        )
        for case, data_type, values in _SUM_OVERFLOWS
    )


_K_A3 = {"k": (_S, ("a",) * 3)}
_BY_K = {"partition_by": ["k"]}

AGGREGATION_OVERFLOW = sum_overflow_rows("v__sum_agg", _K_A3, _BY_K, result_rows=1)
SCALAR_AGGREGATE_OVERFLOW = sum_overflow_rows("v__sum_scalar")
WINDOW_AGGREGATION_OVERFLOW = sum_overflow_rows("v__sum_window", _K_A3, _BY_K)

_G_A3_ORDER_O3 = {
    "g": (_S, ("a",) * 3),
    "o": (_TS, (_utc(2023, 1, 1), _utc(2023, 1, 1, 1), _utc(2023, 1, 1, 2))),
}
FRAME_AGGREGATE_OVERFLOW = (
    *sum_overflow_rows("v__cumsum", _G_A3_ORDER_O3, _BY_G_ORDER_O),
    *(
        OverflowRow(
            case=f"int64-overflow-{kind}",
            feature=feature,
            inputs={**_G_A3_ORDER_O3, "v": (_I, (2**62,) * 3)},
            context=_BY_G_ORDER_O,
        )
        for kind, feature in (("rolling", "v__sum_rolling_3"), ("time", "v__sum_2_day_window"))
    ),
)

_ABOVE_2_53 = 2**53 + 1
_ABOVE_2_53_B = 2**53 + 3
_MASK_X = {"mask": ("c", "equal", "X")}
_MASKED_G = ("a", "a", "a", "a", "b")
_MASKED_C = ("Y", "X", "X", "X", "Y")
_MASKED_O = (1.0, 2.0, 3.0, 4.0, 5.0)


def _masked_kept_type_rows(
    suffix: str,
    aggs: Mapping[str, Any],
    data_type: DataType,
    values: tuple[Any, ...],
    row_preserving: bool,
) -> tuple[PinningRow, ...]:
    """Masked aggregations keep the source type: group a skips its masked first row, group b is fully masked."""
    rows = []
    for agg, value in aggs.items():
        feature = f"v__{agg}_{suffix}"
        inputs: TypedColumns = {"g": (_S, _MASKED_G), "c": (_S, _MASKED_C), "v": (data_type, values)}
        context: dict[str, Any] = {"partition_by": ["g"], **_MASK_X}
        if row_preserving:
            inputs = {**inputs, "o": (_D, _MASKED_O)}
            context["order_by"] = "o"
            expected: TypedColumns = {feature: (data_type, (value,) * 4 + (None,))}
        else:
            expected = {"g": (_S, ("a", "b")), feature: (data_type, (value, None))}
        rows.append(PinningRow(case="mask", feature=feature, inputs=inputs, expected=expected, context=context))
    return tuple(rows)


_ABOVE_2_53_VALUES = (5, _ABOVE_2_53_B, _ABOVE_2_53, _ABOVE_2_53, 7)
_INT_KEPT = {"min": _ABOVE_2_53, "max": _ABOVE_2_53_B, "first": _ABOVE_2_53_B, "last": _ABOVE_2_53, "mode": _ABOVE_2_53}
_BOOL_VALUES = (True, False, True, True, True)

AGGREGATION_MASKED_TYPE_ROWS = (
    *_masked_kept_type_rows("agg", _INT_KEPT, _I, _ABOVE_2_53_VALUES, False),
    *_masked_kept_type_rows("agg", {"max": _ABOVE_2_53_B}, _U, _ABOVE_2_53_VALUES, False),
    *_masked_kept_type_rows("agg", {"min": False, "max": True, "first": False}, _B, _BOOL_VALUES, False),
)
WINDOW_MASKED_TYPE_ROWS = (
    *_masked_kept_type_rows("window", _INT_KEPT, _I, _ABOVE_2_53_VALUES, True),
    *_masked_kept_type_rows("window", {"min": False, "max": True}, _B, _BOOL_VALUES, True),
)
SCALAR_MASKED_TYPE_ROWS = (
    PinningRow(
        case="mask",
        feature=f"v__{agg}_scalar",
        inputs={
            "c": (_S, ("Y", "X", "X", "Y")),
            "v": (_I, (5, _ABOVE_2_53_B, _ABOVE_2_53, 7)),
        },
        expected={f"v__{agg}_scalar": (_I, (value,) * 4)},
        context=_MASK_X,
    )
    for agg, value in (("min", _ABOVE_2_53), ("max", _ABOVE_2_53_B))
)
SCALAR_FULLY_MASKED_ROW = PinningRow(
    case="mask",
    feature="v__min_scalar",
    inputs={"c": (_S, ("Y", "Y")), "v": (_I, (5, 7))},
    expected={"v__min_scalar": (_I, (None, None))},
    context=_MASK_X,
)

_ZONED_G3 = {"g": (_S, ("a",) * 3)}


def _instant_rows(kind: str) -> tuple[PinningRow, ...]:
    """Instant rows of the aggregation (``agg``) or window (``window``) group."""
    row_preserving = kind == "window"

    def expected(feature: str, group_out: tuple[Any, ...], out: tuple[DataType, tuple[Any, ...]], n: int) -> Any:
        if row_preserving:
            return {feature: (out[0], out[1] * n)}
        return {"g": (_S, group_out), feature: out}

    def row(feature: str, inputs: TypedColumns, out: tuple[DataType, tuple[Any, ...]], n: int) -> PinningRow:
        return PinningRow(
            case="instant",
            feature=feature,
            inputs=inputs,
            expected=expected(feature, ("a",), out, n),
            context=_BY_G,
        )

    def f(agg: str) -> str:
        return f"v__{agg}_{kind}"

    rows = [
        row(f("min"), {**_ZONED_G3, "v": (_TS, _INSTANT_MINMAX)}, (_TS, (_EDT_150,)), 3),
        row(f("max"), {**_ZONED_G3, "v": (_TS, _INSTANT_MAX)}, (_TS, (_EST_110,)), 3),
        row(f("nunique"), {**_ZONED_G3, "v": (_TS, _FOLD_PAIR)}, (_I, (2,)), 3),
        row(
            f("mode"),
            {"g": (_S, ("a",) * 4), "v": (_TS, (_EDT_120, _EST_120, _EDT_150, _EDT_150))},
            (_TS, (_EDT_150,)),
            4,
        ),
    ]
    if kind == "agg":
        rows.append(
            PinningRow(
                case="instant",
                feature="v__sum_agg",
                inputs={"k": (_TS, _FOLD_PAIR), "v": (_I, (1, 2, 4))},
                expected={"k": (_TS, (_EDT_120, _EST_120)), "v__sum_agg": (_I, (5, 2))},
                context={"partition_by": ["k"]},
            )
        )
    else:
        rows.append(
            PinningRow(
                case="instant",
                feature="v__sum_window",
                inputs={"k": (_TS, _FOLD_PAIR), "v": (_I, (1, 2, 4))},
                expected={"v__sum_window": (_I, (5, 2, 5))},
                context={"partition_by": ["k"]},
            )
        )
        for agg, value in (("first", 20), ("last", 10)):
            rows.append(
                PinningRow(
                    case="instant",
                    feature=f(agg),
                    inputs={"g": (_S, ("a", "a")), "o": (_TS, _FLIP_PAIR), "v": (_I, (10, 20))},
                    expected={f(agg): (_I, (value, value))},
                    context=_BY_G_ORDER_O,
                )
            )
        # the named zone of the source value is kept: by o the rows run _EDT_150 then _EST_110
        for agg, zoned_value in (("first", _EDT_150), ("last", _EST_110)):
            rows.append(
                PinningRow(
                    case="instant",
                    feature=f"v__{agg}_window",
                    inputs={"g": (_S, ("a", "a")), "o": (_I, (2, 1)), "v": (_TS, (_EST_110, _EDT_150))},
                    expected={f"v__{agg}_window": (_TS, (zoned_value, zoned_value))},
                    context=_BY_G_ORDER_O,
                )
            )
    return tuple(rows)


AGGREGATION_INSTANT_ROWS = _instant_rows("agg")
WINDOW_INSTANT_ROWS = _instant_rows("window")
SCALAR_INSTANT_ROWS = tuple(
    PinningRow(
        case="instant",
        feature=f"v__{agg}_scalar",
        inputs={"v": (_TS, values)},
        expected={f"v__{agg}_scalar": (_TS, (value,) * 3)},
    )
    for agg, values, value in (("min", _INSTANT_MINMAX, _EDT_150), ("max", _INSTANT_MAX, _EST_110))
)
_FRAME_V3 = {"region": (_S, ("A",) * 3), "ts": (_I, (1, 2, 3)), "value": (_TS, _INSTANT_MINMAX)}
FRAME_INSTANT_ROWS = (
    PinningRow(
        case="instant",
        feature="value__min_rolling_2",
        inputs=_FRAME_V3,
        expected={"value__min_rolling_2": (_TS, (_EST_200, _EDT_150, _EDT_150))},
        context=_BY_REGION_ORDER_TS,
    ),
    PinningRow(
        case="instant",
        feature="value__max_rolling_2",
        inputs=_FRAME_V3,
        expected={"value__max_rolling_2": (_TS, (_EST_200, _EST_200, _EST_110))},
        context=_BY_REGION_ORDER_TS,
    ),
    # ordered by instant the rows run _EDT_150 then _EST_110, so the cumulative sums are 11 and 10
    PinningRow(
        case="instant",
        feature="v__cumsum",
        inputs={"g": (_S, ("a", "a")), "o": (_TS, _FLIP_PAIR), "v": (_I, (1, 10))},
        expected={"v__cumsum": (_I, (11, 10))},
        context=_BY_G_ORDER_O,
    ),
)


_D3, _D0, _D4 = date(2024, 11, 3), date(1969, 12, 31), date(2024, 11, 4)
_DATE_V = (DataType.DATE, (_D3, None, _D0, _D4))
_DATE_FRAMES = (
    ("v__expanding_min", False, (_D3, _D3, _D0, _D0)),
    ("v__expanding_max", False, (_D3, _D3, _D3, _D4)),
    ("v__min_rolling_2", False, (_D3, _D3, _D0, _D0)),
    ("v__max_rolling_2", False, (_D3, _D3, _D0, _D4)),
    ("v__min_2_day_window", True, (_D3, _D3, _D0, _D0)),
    ("v__max_2_day_window", True, (_D3, _D3, _D0, _D4)),
)


def _date_rows(kind: Literal["agg", "window", "scalar", "frame"]) -> Iterator[PinningRow]:
    """Date min and max rows of one table kind: agg, window or scalar (per agg), or frame (per frame feature)."""
    group = (_S, ("a",) * 4)
    if kind == "frame":
        for feature, timed, days in _DATE_FRAMES:
            stamps = (_TS, tuple(_utc(2023, 1, i) for i in range(1, 5))) if timed else (_I, (0, 1, 2, 3))
            yield PinningRow(
                case="date",
                feature=feature,
                inputs={"g": group, "o": stamps, "v": _DATE_V},
                expected={feature: (DataType.DATE, days)},
                context=_BY_G_ORDER_O,
            )
        return
    for agg, day in (("min", _D0), ("max", _D4)):
        feature = f"v__{agg}_{kind}"
        grouped = kind != "scalar"
        yield PinningRow(
            case="date",
            feature=feature,
            inputs={"g": group, "v": _DATE_V} if grouped else {"v": _DATE_V},
            expected={
                **({"g": (_S, ("a",))} if kind == "agg" else {}),
                feature: (DataType.DATE, (day,) if kind == "agg" else (day,) * 4),
            },
            context=_BY_G if grouped else {},
        )


AGGREGATION_PINNING = PinningTable(
    operation="aggregation",
    rules=AGGREGATION_RULES,
    row_preserving=False,
    rows=(
        PinningRow(
            case="nan",
            feature="v__nunique_agg",
            inputs={"g": (_S, ("a",) * 4), "v": (_D, (NAN, NAN, 1.0, None))},
            expected={"g": (_S, ("a",)), "v__nunique_agg": (_I, (2,))},
            context=_BY_G,
        ),
        PinningRow(
            case="nan",
            feature="val__first_agg",
            inputs={"grp": (_S, ("a", "a")), "val": (_D, (NAN, 1.0))},
            expected={"grp": (_S, ("a",)), "val__first_agg": (_D, (NAN,))},
            context={"partition_by": ["grp"]},
        ),
        PinningRow(
            case="nan",
            feature="val__min_agg",
            inputs={"grp": (_S, ("A",) * 3), "val": (_D, (NAN, 1.0, 3.0))},
            expected={"grp": (_S, ("A",)), "val__min_agg": (_D, (1.0,))},
            context={"partition_by": ["grp"]},
        ),
        PinningRow(
            case="nan",
            feature="val__max_agg",
            inputs={"grp": (_S, ("A",) * 3), "val": (_D, (NAN, 1.0, 3.0))},
            expected={"grp": (_S, ("A",)), "val__max_agg": (_D, (3.0,))},
            context={"partition_by": ["grp"]},
        ),
        PinningRow(
            case="mean",
            feature="v__mean_agg",
            inputs={"g": (_S, ("a",) * 4), "v": (_D, (1.0, 2.0, None, 6.0))},
            expected={"g": (_S, ("a",)), "v__mean_agg": (_D, (3.0,))},
            context=_BY_G,
        ),
        PinningRow(
            case="mean",
            feature="v__avg_agg",
            inputs={"g": (_S, ("a",) * 4), "v": (_D, (1.0, 2.0, None, 6.0))},
            expected={"g": (_S, ("a",)), "v__avg_agg": (_D, (3.0,))},
            context=_BY_G,
        ),
        PinningRow(
            case="signed_zero",
            feature="v__count_agg",
            inputs={"k": (_D, (-0.0, 0.0, 0.0)), "v": (_I, (1, 2, 3))},
            expected={"k": (_D, (-0.0,)), "v__count_agg": (_I, (3,))},
            context={"partition_by": ["k"]},
        ),
        PinningRow(
            case="signed_zero",
            feature="v__nunique_agg",
            inputs={"k": (_S, ("a",) * 3), "v": (_D, (0.0, -0.0, -0.0))},
            expected={"k": (_S, ("a",)), "v__nunique_agg": (_I, (1,))},
            context={"partition_by": ["k"]},
        ),
        # Keys unsorted with the NaN group between them, so first-occurrence, null-last and null-first orders all differ.
        PinningRow(
            case="partition_keys",
            feature="val__sum_agg",
            inputs={"grp": (_D, (2.0, NAN, 1.0, NAN)), "val": (_D, (200.0, 10.0, 100.0, 20.0))},
            expected={"grp": (_D, (2.0, NAN, 1.0)), "val__sum_agg": (_D, (200.0, 30.0, 100.0))},
            context={"partition_by": ["grp"]},
        ),
        PinningRow(
            case="mask",
            feature="value__sum_agg",
            inputs={
                "g": (_S, ("a", "a", "b", "b", "c")),
                "c": (_S, ("X", "Y", "X", "X", "Y")),
                "value": (_I, (1, 10, 2, 3, 100)),
            },
            expected={"g": (_S, ("a", "b", "c")), "value__sum_agg": (_I, (1, 5, None))},
            context={"partition_by": ["g"], "mask": ("c", "equal", "X")},
        ),
        PinningRow(
            case="dtype",
            feature="v__sum_agg",
            inputs={"g": (_S, ("a", "a")), "v": (DataType.UINT8, (200, 100))},
            expected={"g": (_S, ("a",)), "v__sum_agg": (DataType.UINT64, (300,))},
            context=_BY_G,
        ),
        PinningRow(
            case="partition_keys",
            feature="v__sum_agg",
            inputs={"k": (_D, (None, NAN, None)), "v": (_I, (1, 2, 4))},
            expected={"k": (_D, (None, NAN)), "v__sum_agg": (_I, (5, 2))},
            context={"partition_by": ["k"]},
        ),
        PinningRow(
            case="all_nan",
            feature="val__min_agg",
            inputs={"grp": (_S, ("A",) * 2), "val": (_D, (NAN, NAN))},
            expected={"grp": (_S, ("A",)), "val__min_agg": (_D, (NAN,))},
            context={"partition_by": ["grp"]},
        ),
        PinningRow(
            case="all_nan",
            feature="val__max_agg",
            inputs={"grp": (_S, ("A",) * 2), "val": (_D, (NAN, NAN))},
            expected={"grp": (_S, ("A",)), "val__max_agg": (_D, (NAN,))},
            context={"partition_by": ["grp"]},
        ),
        PinningRow(
            case="dtype",
            feature="v__sum_agg",
            inputs={"g": (_S, ("a", "a")), "v": (_I32, (2**31 - 1, 1))},
            expected={"g": (_S, ("a",)), "v__sum_agg": (_I, (2**31,))},
            context=_BY_G,
        ),
        PinningRow(
            case="dtype",
            feature="v__sum_agg",
            inputs={"g": (_S, ("a",) * 3), "v": (_B, (True, False, True))},
            expected={"g": (_S, ("a",)), "v__sum_agg": (_U, (2,))},
            context=_BY_G,
        ),
        PinningRow(
            case="mask",
            feature="v__sum_agg",
            inputs={
                "g": (_S, ("a", "a", "a", "b")),
                "c": (_S, ("X", "Y", "X", "Y")),
                "v": (_B, (True, True, True, True)),
            },
            expected={"g": (_S, ("a", "b")), "v__sum_agg": (_U, (2, None))},
            context={"partition_by": ["g"], "mask": ("c", "equal", "X")},
        ),
        PinningRow(
            case="none",
            feature="v__min_agg",
            inputs=_STR_NONE_INPUTS,
            expected={"g": (_S, ("a", "b")), "v__min_agg": (_S, ("a", None))},
            context=_BY_G,
        ),
        PinningRow(
            case="none",
            feature="v__max_agg",
            inputs=_STR_NONE_INPUTS,
            expected={"g": (_S, ("a", "b")), "v__max_agg": (_S, ("c", None))},
            context=_BY_G,
        ),
        PinningRow(
            case="mask",
            feature="v__max_agg",
            inputs={"g": (_S, ("a", "a", "b", "b")), "c": (_S, ("X", "Y", "Y", "Y")), "v": (_S, ("b", "c", None, "d"))},
            expected={"g": (_S, ("a", "b")), "v__max_agg": (_S, ("b", None))},
            context={"partition_by": ["g"], "mask": ("c", "equal", "X")},
        ),
        PinningRow(
            case="mask",
            feature="v__avg_agg",
            inputs=_MASKED_FLOAT_INPUTS,
            expected={"g": (_S, ("a", "b")), "v__avg_agg": (_D, (1.75, None))},
            context={"partition_by": ["g"], "mask": ("c", "equal", "X")},
        ),
        PinningRow(
            case="mask",
            feature="v__std_agg",
            inputs=_MASKED_FLOAT_INPUTS,
            expected={"g": (_S, ("a", "b")), "v__std_agg": (_D, (0.25, None))},
            context={"partition_by": ["g"], "mask": ("c", "equal", "X")},
        ),
        *AGGREGATION_MASKED_TYPE_ROWS,
        *_date_rows("agg"),
        *_aggregation_sweep(),
        *AGGREGATION_INSTANT_ROWS,
    ),
)

WINDOW_AGGREGATION_PINNING = PinningTable(
    operation="window_aggregation",
    rules=AGGREGATION_RULES,
    rows=(
        PinningRow(
            case="partition_keys",
            feature="val__sum_window",
            inputs={"grp": (_D, (NAN, NAN, 1.0, 2.0)), "val": (_D, (10.0, 20.0, 100.0, 200.0))},
            expected={"val__sum_window": (_D, (30.0, 30.0, 100.0, 200.0))},
            context={"partition_by": ["grp"]},
        ),
        PinningRow(
            case="nan",
            feature="val__min_window",
            inputs={"grp": (_S, ("A",) * 3), "val": (_D, (NAN, 1.0, 3.0))},
            expected={"val__min_window": (_D, (1.0, 1.0, 1.0))},
            context={"partition_by": ["grp"]},
        ),
        PinningRow(
            case="nan",
            feature="val__max_window",
            inputs={"grp": (_S, ("A",) * 3), "val": (_D, (NAN, 1.0, 3.0))},
            expected={"val__max_window": (_D, (3.0, 3.0, 3.0))},
            context={"partition_by": ["grp"]},
        ),
        PinningRow(
            case="nan",
            feature="v__first_window",
            inputs={"g": (_S, ("a", "a")), "o": (_D, (1.0, 2.0)), "v": (_D, (NAN, 1.0))},
            expected={"v__first_window": (_D, (NAN, NAN))},
            context=_BY_G_ORDER_O,
        ),
        PinningRow(
            case="signed_zero",
            feature="v__count_window",
            inputs={"k": (_D, (0.0, -0.0, -0.0)), "v": (_I, (1, 2, 3))},
            expected={"v__count_window": (_I, (3, 3, 3))},
            context={"partition_by": ["k"]},
        ),
        PinningRow(
            case="signed_zero",
            feature="v__nunique_window",
            inputs={"k": (_S, ("a",) * 3), "v": (_D, (0.0, -0.0, -0.0))},
            expected={"v__nunique_window": (_I, (1, 1, 1))},
            context={"partition_by": ["k"]},
        ),
        PinningRow(
            case="order",
            feature="v__last_window",
            inputs={"g": (_S, ("a",) * 3), "o": (_D, (None, NAN, 1.0)), "v": (_I, (10, 20, 30))},
            expected={"v__last_window": (_I, (10, 10, 10))},
            context=_BY_G_ORDER_O,
        ),
        PinningRow(
            case="order",
            feature="v__first_window",
            inputs={"g": (_S, ("a",) * 2), "o": (_D, (None, NAN)), "v": (_I, (10, 20))},
            expected={"v__first_window": (_I, (20, 20))},
            context=_BY_G_ORDER_O,
        ),
        PinningRow(
            case="partition_keys",
            feature="v__max_window",
            inputs={"k": (_D, (None, NAN, None)), "v": (_I, (1, 2, 4))},
            expected={"v__max_window": (_I, (4, 2, 4))},
            context={"partition_by": ["k"]},
        ),
        PinningRow(
            case="all_nan",
            feature="val__min_window",
            inputs={"grp": (_S, ("A",) * 2), "val": (_D, (NAN, NAN))},
            expected={"val__min_window": (_D, (NAN, NAN))},
            context={"partition_by": ["grp"]},
        ),
        PinningRow(
            case="all_nan",
            feature="val__max_window",
            inputs={"grp": (_S, ("A",) * 2), "val": (_D, (NAN, NAN))},
            expected={"val__max_window": (_D, (NAN, NAN))},
            context={"partition_by": ["grp"]},
        ),
        PinningRow(
            case="dtype",
            feature="v__sum_window",
            inputs={"g": (_S, ("a", "a")), "v": (_I32, (2**31 - 1, 1))},
            expected={"v__sum_window": (_I, (2**31, 2**31))},
            context=_BY_G,
        ),
        PinningRow(
            case="dtype",
            feature="v__sum_window",
            inputs={"g": (_S, ("a",) * 3), "v": (_B, (True, False, True))},
            expected={"v__sum_window": (_U, (2, 2, 2))},
            context=_BY_G,
        ),
        PinningRow(
            case="mask",
            feature="v__sum_window",
            inputs={
                "g": (_S, ("a", "a", "a", "b")),
                "c": (_S, ("X", "Y", "X", "Y")),
                "v": (_B, (True, True, True, True)),
            },
            expected={"v__sum_window": (_U, (2, 2, 2, None))},
            context={"partition_by": ["g"], "mask": ("c", "equal", "X")},
        ),
        PinningRow(
            case="none",
            feature="v__min_window",
            inputs=_STR_NONE_INPUTS,
            expected={"v__min_window": (_S, ("a", "a", "a", "a", "a", None))},
            context=_BY_G,
        ),
        PinningRow(
            case="none",
            feature="v__max_window",
            inputs=_STR_NONE_INPUTS,
            expected={"v__max_window": (_S, ("c", "c", "c", "c", "c", None))},
            context=_BY_G,
        ),
        *WINDOW_MASKED_TYPE_ROWS,
        *_date_rows("window"),
        *_window_sweep(),
        *WINDOW_INSTANT_ROWS,
    ),
)

FRAME_AGGREGATE_PINNING = PinningTable(
    operation="frame_aggregate",
    rules=AGGREGATION_RULES,
    rows=(
        PinningRow(
            case="time_window",
            feature="my_time_sum",
            inputs={
                "region": (_S, ("A",) * 4),
                "ts": (_TS, (_utc(2023, 1, 1), _utc(2023, 1, 2), _utc(2023, 1, 4), _utc(2023, 1, 5))),
                "value": (_I, (10, 20, 30, 40)),
            },
            expected={"my_time_sum": (_I, (10, 30, 30, 70))},
            context={
                "aggregation_type": "sum",
                "frame_type": "time",
                "frame_size": 2,
                "frame_unit": "day",
                "in_features": "value",
                **_BY_REGION_ORDER_TS,
            },
        ),
        PinningRow(
            case="time_window",
            feature="value__sum_3_day_window",
            inputs={
                "region": (_S, ("A",) * 3),
                "ts": (_TS, (_utc(2023, 1, 1), _utc(2023, 1, 1), _utc(2023, 1, 6))),
                "value": (_I, (10, 20, 30)),
            },
            expected={"value__sum_3_day_window": (_I, (10, 30, 30))},
            context=_BY_REGION_ORDER_TS,
        ),
        _calendar_row((_utc(2023, 2, 27), _utc(2023, 2, 28, 1), _utc(2023, 3, 31)), "month"),
        _calendar_row((_utc(2024, 2, 28), _utc(2024, 2, 29, 1), _utc(2024, 3, 31)), "month"),
        _calendar_row((_utc(2023, 2, 27), _utc(2023, 2, 28, 1), _utc(2024, 2, 29)), "year"),
        _calendar_row((_utc(2023, 2, 28, 11), _utc(2023, 2, 28, 13), _utc(2023, 3, 31, 12)), "month"),
        PinningRow(
            case="none",
            feature="value__sum_rolling_3",
            inputs={"region": (_S, ("A",) * 4), "ts": (_I, (1, 2, 3, 4)), "value": (_I, (10, None, 30, 40))},
            expected={"value__sum_rolling_3": (_I, (10, 10, 40, 70))},
            context=_BY_REGION_ORDER_TS,
        ),
        PinningRow(
            case="order",
            feature="value__cumsum",
            inputs={"region": (_S, ("A",) * 3), "ts": (_I, (None, 1, 2)), "value": (_I, (100, 10, 20))},
            expected={"value__cumsum": (_I, (130, 10, 30))},
            context=_BY_REGION_ORDER_TS,
        ),
        PinningRow(
            case="order",
            feature="v__cumsum",
            inputs={"g": (_S, ("a",) * 3), "o": (_D, (None, NAN, 1.0)), "v": (_I, (10, 20, 30))},
            expected={"v__cumsum": (_I, (60, 50, 30))},
            context=_BY_G_ORDER_O,
        ),
        PinningRow(
            case="ties",
            feature="v__cumsum",
            inputs=_TIED_SMALL,
            expected={"v__cumsum": (_I, (4, 6, 3))},
            context=_BY_G_ORDER_O,
        ),
        PinningRow(
            case="ties",
            feature="v__sum_rolling_2",
            inputs=_TIED_SMALL,
            expected={"v__sum_rolling_2": (_I, (4, 3, 3))},
            context=_BY_G_ORDER_O,
        ),
        PinningRow(
            case="ties",
            feature="v__sum_2_day_window",
            inputs=_TIED_SMALL,
            expected={"v__sum_2_day_window": (_I, (4, 6, 3))},
            context=_BY_G_ORDER_O,
        ),
        # Peers at the window start (Jan 1, out) and at the current row (Jan 3, only the earlier one is in).
        PinningRow(
            case="ties",
            feature="v__sum_2_day_window",
            inputs={
                "g": (_S, ("a",) * 4),
                "o": (_TS, (_utc(2023, 1, 1), _utc(2023, 1, 1), _utc(2023, 1, 3), _utc(2023, 1, 3))),
                "v": (_I, (1, 10, 100, 1000)),
            },
            expected={"v__sum_2_day_window": (_I, (1, 11, 100, 1100))},
            context=_BY_G_ORDER_O,
        ),
        PinningRow(
            case="ties",
            feature="v__cumsum",
            inputs=_TIED_LONG,
            expected={"v__cumsum": (_I, tuple(i * (i + 1) // 2 for i in range(25)))},
            context=_BY_G_ORDER_O,
        ),
        PinningRow(
            case="ties",
            feature="v__expanding_sum",
            inputs=_TIED_LONG,
            expected={"v__expanding_sum": (_I, tuple(i * (i + 1) // 2 for i in range(25)))},
            context=_BY_G_ORDER_O,
        ),
        PinningRow(
            case="ties",
            feature="v__sum_rolling_3",
            inputs=_TIED_LONG,
            expected={"v__sum_rolling_3": (_I, tuple(sum(range(max(0, i - 2), i + 1)) for i in range(25)))},
            context=_BY_G_ORDER_O,
        ),
        PinningRow(
            case="partition_keys",
            feature="v__cumsum",
            inputs={"g": (_D, (None, NAN, None)), "o": (_I, (1, 2, 3)), "v": (_I, (1, 2, 4))},
            expected={"v__cumsum": (_I, (1, 2, 5))},
            context=_BY_G_ORDER_O,
        ),
        _frame_dtype_row("v__cumsum", _FRAME_I32, (_I, (2**31 - 1, 2**31))),
        _frame_dtype_row("v__sum_rolling_2", _FRAME_I32, (_I, (2**31 - 1, 2**31))),
        _frame_dtype_row("v__sum_2_day_window", _FRAME_I32, (_I, (2**31 - 1, 2**31))),
        _frame_dtype_row("v__cumsum", _FRAME_BOOL, (_U, (1, 1, 2))),
        _frame_dtype_row("v__sum_rolling_2", _FRAME_BOOL, (_U, (1, 1, 1))),
        _frame_dtype_row("v__sum_2_day_window", _FRAME_BOOL, (_U, (1, 1, 1))),
        _frame_dtype_row("v__cumavg", _FRAME_I32, (_D, (2147483647.0, 1073741824.0))),
        _frame_dtype_row("v__avg_2_day_window", _FRAME_F32, (_D, (1.5, 1.75))),
        PinningRow(
            case="precision",
            feature="v__cumsum",
            inputs={"g": (_S, ("a", "a")), "o": (_I, (1, 2)), "v": (_I, (2**53, 1))},
            expected={"v__cumsum": (_I, (2**53, 2**53 + 1))},
            context=_BY_G_ORDER_O,
        ),
        *_date_rows("frame"),
        *_frame_sweep(),
        *FRAME_INSTANT_ROWS,
    ),
)

SCALAR_AGGREGATE_PINNING = PinningTable(
    operation="scalar_aggregate",
    rules=AGGREGATION_RULES,
    rows=(
        PinningRow(
            case="dtype",
            feature="v__sum_scalar",
            inputs={"v": (DataType.BOOLEAN, (True, False, True))},
            expected={"v__sum_scalar": (DataType.UINT64, (2, 2, 2))},
        ),
        PinningRow(
            case="all_nan",
            feature="v__min_scalar",
            inputs={"v": (_D, (NAN, NAN))},
            expected={"v__min_scalar": (_D, (NAN, NAN))},
        ),
        PinningRow(
            case="all_nan",
            feature="v__max_scalar",
            inputs={"v": (_D, (NAN, NAN))},
            expected={"v__max_scalar": (_D, (NAN, NAN))},
        ),
        PinningRow(
            case="dtype",
            feature="v__sum_scalar",
            inputs={"v": (_I32, (2**31 - 1, 1))},
            expected={"v__sum_scalar": (_I, (2**31, 2**31))},
        ),
        PinningRow(
            case="mask",
            feature="v__sum_scalar",
            inputs={
                "c": (_S, ("X", "Y", "X", "Y")),
                "v": (_B, (True, True, True, True)),
            },
            expected={"v__sum_scalar": (_U, (2, 2, 2, 2))},
            context={"mask": ("c", "equal", "X")},
        ),
        PinningRow(
            case="none",
            feature="v__min_scalar",
            inputs={"v": (_S, ("b", "a", None, "c", "b"))},
            expected={"v__min_scalar": (_S, ("a",) * 5)},
        ),
        PinningRow(
            case="none",
            feature="v__max_scalar",
            inputs={"v": (_S, ("b", "a", None, "c", "b"))},
            expected={"v__max_scalar": (_S, ("c",) * 5)},
        ),
        PinningRow(
            case="none",
            feature="v__min_scalar",
            inputs={"v": (_S, (None, None))},
            expected={"v__min_scalar": (_S, (None, None))},
        ),
        PinningRow(
            case="none",
            feature="v__max_scalar",
            inputs={"v": (_S, (None, None))},
            expected={"v__max_scalar": (_S, (None, None))},
        ),
        *SCALAR_MASKED_TYPE_ROWS,
        SCALAR_FULLY_MASKED_ROW,
        *_date_rows("scalar"),
        *_scalar_sweep(),
        *SCALAR_INSTANT_ROWS,
    ),
)
