"""Pure Python kernel shared by the aggregation, window, frame, ordered, scalar and resample references.

Aggregates run over plain Python lists, independent of PyArrow compute and of the
production PythonDict helpers. The contract is in docs/guides/data-operation-patterns/03-reference-implementation.md.
"""

from __future__ import annotations

import math
from collections import Counter
from collections.abc import Iterable, Sequence
from datetime import datetime, timezone
from enum import Enum
from typing import TYPE_CHECKING, Any, Protocol

from mloda.provider import elapsed, epoch_days, instant_micros, wall_micros
from mloda.user import DataType

from mloda.testing.feature_groups.data_operations.helpers import masked_column

if TYPE_CHECKING:
    import pyarrow as pa


class AggregationSpec(Protocol):
    """One aggregation as the group's loop hands it to the compute."""

    @property
    def feature_name(self) -> str: ...

    @property
    def source_col(self) -> str: ...

    @property
    def agg_type(self) -> str: ...

    @property
    def mask_spec(self) -> list[tuple[str, str, Any]] | None: ...


# Sentinel key for NaN in mode, nunique and group keys: values come from to_pylist(), so every NaN
# is a distinct float object and equality cannot merge them.
_NAN_KEY = object()


def unsupported_agg_type_error(agg_type: str, supported: Iterable[str], *, framework: str | None = None) -> ValueError:
    """A ``ValueError`` naming the rejected aggregation type and the sorted supported types."""
    prefix = "Unsupported aggregation type" + (f" for {framework}" if framework is not None else "")
    return ValueError(f"{prefix}: {agg_type!r}. Supported types: {', '.join(sorted(set(supported)))}.")


def _is_nan(v: Any) -> bool:
    return isinstance(v, float) and math.isnan(v)


def gap(cur: Any, prev: Any) -> Any:
    """``cur - prev``, by instant when both are aware datetimes, plain subtraction otherwise."""
    if (
        isinstance(cur, datetime)
        and isinstance(prev, datetime)
        and cur.utcoffset() is not None
        and prev.utcoffset() is not None
    ):
        return elapsed(cur, prev)
    return cur - prev


def instant_key(v: Any) -> Any:
    """An aware datetime as its UTC datetime (nanoseconds kept); else unchanged."""
    # Deliberately duplicated: the reference must not import the code it judges.
    if isinstance(v, datetime) and v == v and v.utcoffset() is not None:
        return v.astimezone(timezone.utc)
    return v


def order_ns(value: Any) -> int | None:
    """An order value in epoch ns (UTC if aware, else wall clock; a date at midnight); None for null or NaN."""
    # Deliberately duplicated: the reference must not import the code it judges.
    if value is None or _is_nan(value):
        return None
    nanos = 0
    if isinstance(value, datetime):
        nanos = getattr(value, "nanosecond", 0)
        if nanos:
            value = value.replace(nanosecond=0)  # type: ignore[call-arg]
        micros = wall_micros(value) if value.utcoffset() is None else instant_micros(value)
    else:
        micros = epoch_days(value) * 86_400 * 1_000_000
    return micros * 1000 + nanos


SUPPORTED_AGG_TYPES = {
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
}


def aggregate(values: list[Any], agg_type: str) -> Any:
    """Compute a single aggregate over a list of values (may contain None)."""
    non_null = [v for v in values if v is not None]

    if not non_null:
        if agg_type in ("count", "nunique"):
            return 0
        return None

    if agg_type == "sum":
        return sum(non_null)
    if agg_type in ("avg", "mean"):
        return sum(non_null) / len(non_null)
    if agg_type == "count":
        return len(non_null)
    if agg_type in ("min", "max"):
        non_nan = [v for v in non_null if not _is_nan(v)]
        if not non_nan:
            # non_null was non-empty and entirely NaN: pc.min/pc.max skip NaN but an
            # all-NaN group still returns NaN (unlike median/quantile, which return null).
            return float("nan")
        return min(non_nan, key=instant_key) if agg_type == "min" else max(non_nan, key=instant_key)
    if agg_type in ("std", "std_pop"):
        return std(non_null, ddof=0)
    if agg_type in ("var", "var_pop"):
        return var(non_null, ddof=0)
    if agg_type == "std_samp":
        return std(non_null, ddof=1)
    if agg_type == "var_samp":
        return var(non_null, ddof=1)
    if agg_type == "median":
        return median(non_null)
    if agg_type == "mode":
        return mode(non_null)
    if agg_type == "nunique":
        return len({_NAN_KEY if _is_nan(v) else instant_key(v) for v in non_null})
    if agg_type == "first":
        return non_null[0]
    if agg_type == "last":
        return non_null[-1]

    raise unsupported_agg_type_error(agg_type, SUPPORTED_AGG_TYPES)


def std(values: list[Any], ddof: int = 0) -> Any:
    if len(values) < ddof + 1:
        return None
    return var(values, ddof=ddof) ** 0.5


def var(values: list[Any], ddof: int = 0) -> Any:
    if len(values) < ddof + 1:
        return None
    mean = sum(values) / len(values)
    return sum((x - mean) * (x - mean) for x in values) / (len(values) - ddof)


def median(values: list[Any]) -> Any:
    """Median, skipping NaN like pc.quantile (all-NaN, like all-null, returns None)."""
    non_nan = [v for v in values if not _is_nan(v)]
    if not non_nan:
        return None
    s = sorted(non_nan)
    n = len(s)
    mid = n // 2
    if n % 2 == 0:
        return (s[mid - 1] + s[mid]) / 2.0
    return float(s[mid])


def quantile(values: list[Any], q: float) -> Any:
    """Linear-interpolation quantile over non-None, non-NaN values; None when there are none."""
    s = sorted(v for v in values if v is not None and not _is_nan(v))
    if not s:
        return None
    pos = (len(s) - 1) * q
    lo = int(pos)
    if pos == lo:
        return float(s[lo])
    if s[lo] == s[lo + 1]:
        return float(s[lo])
    if math.isinf(s[lo]) or math.isinf(s[lo + 1]):
        return float((1 - (pos - lo)) * s[lo] + (pos - lo) * s[lo + 1])
    return float(s[lo] + (s[lo + 1] - s[lo]) * (pos - lo))


def mode(values: list[Any]) -> Any:
    """Mode, counting NaN as one value like pc.mode; ties keep first occurrence."""
    if not values:
        return None
    keys = [_NAN_KEY if _is_nan(v) else instant_key(v) for v in values]
    winner = Counter(keys).most_common(1)[0][0]
    if winner is _NAN_KEY:
        return float("nan")
    return values[keys.index(winner)]


def group_rows(key_columns: list[list[Any]], num_rows: int) -> dict[tuple[Any, ...], list[int]]:
    """Row indices per key tuple in first-occurrence order; NaN keys merge, None stays distinct, no keys gives ()."""
    groups: dict[tuple[Any, ...], list[int]] = {}
    for i in range(num_rows):
        key = tuple(_NAN_KEY if _is_nan(col[i]) else instant_key(col[i]) for col in key_columns)
        groups.setdefault(key, []).append(i)
    if not key_columns:
        groups.setdefault((), [])
    return groups


def order_key(value: Any) -> tuple[int, Any]:
    """Sort key: real values ascending, then NaN, then None."""
    if value is None:
        return (2, 0)
    if _is_nan(value):
        return (1, 0)
    return (0, instant_key(value))


def ordered_groups(key_columns: list[list[Any]], order_values: list[Any], num_rows: int) -> list[list[int]]:
    """Row indices per group (first-occurrence order), each stable-sorted by ``order_key``."""
    return [
        sorted(rows, key=lambda i: order_key(order_values[i])) for rows in group_rows(key_columns, num_rows).values()
    ]


class SourceKind(Enum):
    """The source column classes the declared-type rules tell apart."""

    SIGNED = "signed"
    UNSIGNED = "unsigned"
    BOOL = "bool"
    FLOAT = "float"
    NULL = "null"
    OTHER = "other"


class OutKind(Enum):
    """The declared output of an aggregate: a fixed type, or the source type kept."""

    INT64 = "int64"
    UINT64 = "uint64"
    FLOAT64 = "float64"
    KEEP = "keep"


def declared_out_kind(agg_type: str, kind: SourceKind, source_label: str) -> OutKind:
    """The pyarrow-free rule core behind ``declared_type`` and ``declared_data_type``."""
    if agg_type in ("count", "nunique"):
        return OutKind.INT64
    if agg_type == "sum":
        if kind is SourceKind.SIGNED:
            return OutKind.INT64
        if kind in (SourceKind.UNSIGNED, SourceKind.BOOL):
            return OutKind.UINT64
        if kind in (SourceKind.FLOAT, SourceKind.NULL):
            return OutKind.FLOAT64
        raise ValueError(f"Aggregation 'sum' is not defined for source type {source_label}")
    if agg_type in ("min", "max", "first", "last", "mode"):
        return OutKind.KEEP
    if agg_type in SUPPORTED_AGG_TYPES:
        if kind in (SourceKind.BOOL, SourceKind.OTHER):
            raise ValueError(f"Aggregation '{agg_type}' is not defined for source type {source_label}")
        return OutKind.FLOAT64
    raise unsupported_agg_type_error(agg_type, SUPPORTED_AGG_TYPES)


def declared_type(agg_type: str, source_type: pa.DataType) -> pa.DataType:
    """Output type of an aggregate column."""
    import pyarrow as pa

    if pa.types.is_signed_integer(source_type):
        kind = SourceKind.SIGNED
    elif pa.types.is_unsigned_integer(source_type):
        kind = SourceKind.UNSIGNED
    elif pa.types.is_boolean(source_type):
        kind = SourceKind.BOOL
    elif pa.types.is_floating(source_type):
        kind = SourceKind.FLOAT
    elif pa.types.is_null(source_type):
        kind = SourceKind.NULL
    else:
        kind = SourceKind.OTHER
    out = declared_out_kind(agg_type, kind, str(source_type))
    return {OutKind.INT64: pa.int64(), OutKind.UINT64: pa.uint64(), OutKind.FLOAT64: pa.float64()}.get(out, source_type)


_SIGNED = (DataType.INT8, DataType.INT32, DataType.INT64)
_UNSIGNED = (DataType.UINT8, DataType.UINT64)
_FLOATS = (DataType.FLOAT, DataType.DOUBLE)


def declared_data_type(agg_type: str, source_type: DataType) -> DataType:
    """``declared_type`` over a ``DataType``, without importing pyarrow."""
    if source_type in _SIGNED:
        kind = SourceKind.SIGNED
    elif source_type in _UNSIGNED:
        kind = SourceKind.UNSIGNED
    elif source_type is DataType.BOOLEAN:
        kind = SourceKind.BOOL
    elif source_type in _FLOATS:
        kind = SourceKind.FLOAT
    else:
        kind = SourceKind.OTHER
    out = declared_out_kind(agg_type, kind, source_type.name)
    return {OutKind.INT64: DataType.INT64, OutKind.UINT64: DataType.UINT64, OutKind.FLOAT64: DataType.DOUBLE}.get(
        out, source_type
    )


def compute_groups(table: pa.Table, specs: Sequence[AggregationSpec], keys: list[str]) -> pa.Table:
    """One row per ``keys`` group (first-occurrence order): the key columns, then one column per spec.

    Key columns keep the source type and the first row's value of each group. A spec carries
    ``feature_name``, ``source_col``, ``agg_type`` and ``mask_spec`` (``None`` for no mask).
    """
    import pyarrow as pa

    for spec in specs:
        if spec.agg_type not in SUPPORTED_AGG_TYPES:
            raise unsupported_agg_type_error(spec.agg_type, SUPPORTED_AGG_TYPES, framework="Reference")

    key_columns = [table.column(c).to_pylist() for c in keys]
    groups = group_rows(key_columns, table.num_rows)
    arrays = [
        pa.array([key_columns[j][rows[0]] for rows in groups.values()], type=table.schema.field(c).type)
        for j, c in enumerate(keys)
    ]
    for spec in specs:
        out_type = declared_type(spec.agg_type, table.schema.field(spec.source_col).type)
        source = (
            masked_column(table, spec.source_col, spec.mask_spec)
            if spec.mask_spec is not None
            else table.column(spec.source_col)
        )
        values = source.to_pylist()
        results = [aggregate([values[i] for i in rows], spec.agg_type) for rows in groups.values()]
        arrays.append(pa.array(results, type=out_type))
    return pa.table(arrays, names=[*keys, *(spec.feature_name for spec in specs)])
