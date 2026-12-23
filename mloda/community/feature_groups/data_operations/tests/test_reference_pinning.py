"""Runs every pinned row of a reference against it, strictly, and guards the tables."""

from __future__ import annotations

import importlib
from collections.abc import Callable
from datetime import date, datetime, timedelta, timezone
from decimal import Decimal
from typing import Any

import pyarrow as pa
import pytest
from mloda.user import DataType, Options

from mloda.community.feature_groups.data_operations.aggregation.base import AggregationFeatureGroup
from mloda.community.feature_groups.data_operations.catalog import DataOperationsCatalog
from mloda.community.feature_groups.data_operations.row_changing.resample.base import ResampleFeatureGroup
from mloda.community.feature_groups.data_operations.row_preserving.binning.base import BinningFeatureGroup
from mloda.community.feature_groups.data_operations.row_preserving.datetime.base import DateTimeFeatureGroup
from mloda.community.feature_groups.data_operations.row_preserving.ema.base import EmaFeatureGroup
from mloda.community.feature_groups.data_operations.row_preserving.ffill.base import FfillFeatureGroup
from mloda.community.feature_groups.data_operations.row_preserving.frame_aggregate.base import (
    FrameAggregateFeatureGroup,
)
from mloda.community.feature_groups.data_operations.row_preserving.lookup.base import (
    LookupFeatureGroup,
    LookupUnmatchedError,
    build_unmatched_error,
)
from mloda.community.feature_groups.data_operations.row_preserving.offset.base import OffsetFeatureGroup
from mloda.community.feature_groups.data_operations.row_preserving.percentile.base import PercentileFeatureGroup
from mloda.community.feature_groups.data_operations.row_preserving.point_arithmetic.base import (
    PointArithmeticFeatureGroup,
)
from mloda.community.feature_groups.data_operations.row_preserving.rank.base import RankFeatureGroup
from mloda.community.feature_groups.data_operations.row_preserving.scalar_aggregate.base import (
    ScalarAggregateFeatureGroup,
)
from mloda.community.feature_groups.data_operations.row_preserving.scalar_arithmetic.base import (
    ScalarArithmeticFeatureGroup,
)
from mloda.community.feature_groups.data_operations.row_preserving.sessionization.base import (
    SessionizationFeatureGroup,
)
from mloda.community.feature_groups.data_operations.row_preserving.time_bucketization.base import (
    TimeBucketizationFeatureGroup,
)
from mloda.community.feature_groups.data_operations.row_preserving.window_aggregation.base import (
    WindowAggregationFeatureGroup,
)
from mloda.community.feature_groups.data_operations.string.base import StringFeatureGroup
from mloda.community.feature_groups.data_operations.tests.test_framework_support_matrix import OPERATIONS
from mloda.community.feature_groups.data_operations.tests.test_twin_catalog_consistency import TWIN_SPECS
from mloda.testing.feature_groups.data_operations.aggregation.reference import reference_aggregation
from mloda.testing.feature_groups.data_operations.aggregation_pinning_rows import (
    AGGREGATION_OVERFLOW,
    AGGREGATION_PINNING,
    AGGREGATION_SWEEP_AGGS,
    FRAME_AGGREGATE_OVERFLOW,
    FRAME_AGGREGATE_PINNING,
    FRAME_SWEEP_AGGS,
    RESAMPLE_SWEEP_AGGS,
    SCALAR_AGGREGATE_OVERFLOW,
    SCALAR_AGGREGATE_PINNING,
    SCALAR_SWEEP_AGGS,
    WINDOW_AGGREGATION_OVERFLOW,
    WINDOW_AGGREGATION_PINNING,
)
from mloda.testing.feature_groups.data_operations.helpers import (
    arrow_table_of,
    assert_values_with_nulls,
    make_feature_set,
    make_multi_feature_set,
)
from mloda.testing.feature_groups.data_operations.mixins.pinned_rows import PinnedRowTestMixin, instant_and_offset
from mloda.testing.feature_groups.data_operations.pinning import (
    PinningRow,
    PinningTable,
)
from mloda.testing.feature_groups.data_operations.row_changing.resample.pinning_rows import (
    RESAMPLE_OVERFLOW,
    RESAMPLE_PINNING,
)
from mloda.testing.feature_groups.data_operations.row_changing.resample.reference import reference_resample
from mloda.testing.feature_groups.data_operations.row_preserving.arithmetic.pinning_rows import (
    POINT_ARITHMETIC_OVERFLOW,
    POINT_ARITHMETIC_PINNING,
    SCALAR_ARITHMETIC_OVERFLOW,
    SCALAR_ARITHMETIC_PINNING,
    OverflowRow,
)
from mloda.testing.feature_groups.data_operations.row_preserving.arithmetic.reference import (
    reference_point_arithmetic,
    reference_scalar_arithmetic,
)
from mloda.testing.feature_groups.data_operations.row_preserving.binning.pinning_rows import BINNING_PINNING
from mloda.testing.feature_groups.data_operations.row_preserving.binning.reference import reference_binning
from mloda.testing.feature_groups.data_operations.row_preserving.datetime.pinning_rows import DATETIME_PINNING
from mloda.testing.feature_groups.data_operations.row_preserving.datetime.reference import reference_datetime
from mloda.testing.feature_groups.data_operations.row_preserving.ema.pinning_rows import EMA_PINNING
from mloda.testing.feature_groups.data_operations.row_preserving.ema.reference import reference_ema
from mloda.testing.feature_groups.data_operations.row_preserving.ffill.pinning_rows import FFILL_PINNING
from mloda.testing.feature_groups.data_operations.row_preserving.ffill.reference import reference_ffill
from mloda.testing.feature_groups.data_operations.row_preserving.frame_aggregate.reference import (
    reference_frame_aggregate,
)
from mloda.testing.feature_groups.data_operations.row_preserving.lookup.lookup import HOOK_REASONS, NutsMappingHook
from mloda.testing.feature_groups.data_operations.row_preserving.lookup.pinning_rows import LOOKUP_PINNING
from mloda.testing.feature_groups.data_operations.row_preserving.lookup.reference import reference_lookup
from mloda.testing.feature_groups.data_operations.row_preserving.offset.pinning_rows import (
    OFFSET_OVERFLOW,
    OFFSET_PINNING,
)
from mloda.testing.feature_groups.data_operations.row_preserving.offset.reference import reference_offset
from mloda.testing.feature_groups.data_operations.row_preserving.percentile.pinning_rows import PERCENTILE_PINNING
from mloda.testing.feature_groups.data_operations.row_preserving.percentile.reference import reference_percentile
from mloda.testing.feature_groups.data_operations.row_preserving.rank.pinning_rows import RANK_PINNING
from mloda.testing.feature_groups.data_operations.row_preserving.rank.reference import reference_rank
from mloda.testing.feature_groups.data_operations.row_preserving.scalar_aggregate.reference import (
    reference_scalar_aggregate,
)
from mloda.testing.feature_groups.data_operations.row_preserving.sessionization.pinning_rows import (
    SESSIONIZATION_PINNING,
)
from mloda.testing.feature_groups.data_operations.row_preserving.sessionization.reference import (
    reference_sessionization,
)
from mloda.testing.feature_groups.data_operations.row_preserving.time_bucketization.pinning_rows import (
    TIME_BUCKETIZATION_PINNING,
)
from mloda.testing.feature_groups.data_operations.row_preserving.time_bucketization.reference import (
    reference_time_bucketization,
)
from mloda.testing.feature_groups.data_operations.row_preserving.window_aggregation.reference import (
    reference_window_aggregation,
)
from mloda.testing.feature_groups.data_operations.string.pinning_rows import STRING_PINNING
from mloda.testing.feature_groups.data_operations.string.reference import reference_string
from mloda.testing.typed_data import TypedTestData

#: Every reference that ships pinning rows: its group, its reference function and its table.
PINNED: list[tuple[type, Callable[..., Any], PinningTable]] = [
    (PointArithmeticFeatureGroup, reference_point_arithmetic, POINT_ARITHMETIC_PINNING),
    (ScalarArithmeticFeatureGroup, reference_scalar_arithmetic, SCALAR_ARITHMETIC_PINNING),
    (LookupFeatureGroup, reference_lookup, LOOKUP_PINNING),
    (StringFeatureGroup, reference_string, STRING_PINNING),
    (DateTimeFeatureGroup, reference_datetime, DATETIME_PINNING),
    (BinningFeatureGroup, reference_binning, BINNING_PINNING),
    (TimeBucketizationFeatureGroup, reference_time_bucketization, TIME_BUCKETIZATION_PINNING),
    (AggregationFeatureGroup, reference_aggregation, AGGREGATION_PINNING),
    (WindowAggregationFeatureGroup, reference_window_aggregation, WINDOW_AGGREGATION_PINNING),
    (FrameAggregateFeatureGroup, reference_frame_aggregate, FRAME_AGGREGATE_PINNING),
    (ScalarAggregateFeatureGroup, reference_scalar_aggregate, SCALAR_AGGREGATE_PINNING),
    (RankFeatureGroup, reference_rank, RANK_PINNING),
    (OffsetFeatureGroup, reference_offset, OFFSET_PINNING),
    (PercentileFeatureGroup, reference_percentile, PERCENTILE_PINNING),
    (FfillFeatureGroup, reference_ffill, FFILL_PINNING),
    (SessionizationFeatureGroup, reference_sessionization, SESSIONIZATION_PINNING),
    (EmaFeatureGroup, reference_ema, EMA_PINNING),
    (ResampleFeatureGroup, reference_resample, RESAMPLE_PINNING),
]

ROW_PARAMS = [
    pytest.param(group, reference, table, row, id=f"{table.operation}-{index}-{row.case}")
    for group, reference, table in PINNED
    for index, row in enumerate(table.rows)
]
TABLE_PARAMS = [pytest.param(group, table, id=table.operation) for group, _, table in PINNED]


def _expected_arrow_type(data_type: DataType, values: tuple[Any, ...]) -> pa.DataType:
    if data_type == DataType.TIMESTAMP_MICROS_TZ:
        # No single Arrow type: the zone comes from the first non-null expected value, so every TZ expected column needs one.
        return pa.array(list(values)).type
    return DataType.to_arrow_type(data_type)


@pytest.mark.parametrize(("group", "reference", "table", "row"), ROW_PARAMS)
def test_reference_matches_pinned_row(
    group: type, reference: Callable[..., Any], table: PinningTable, row: PinningRow
) -> None:
    result = reference(group, arrow_table_of(TypedTestData(row.inputs)), make_feature_set(row.feature, **row.context))
    for name, (data_type, values) in row.expected.items():
        actual = result.column(name).to_pylist()
        if data_type.name.startswith("TIMESTAMP"):
            # same-zone datetimes compare by wall time, so compare instant and offset
            assert_values_with_nulls(
                actual, [instant_and_offset(v) for v in values], strict=True, cast=instant_and_offset
            )
        else:
            assert_values_with_nulls(actual, list(values), strict=True)
        assert result.schema.field(name).type == _expected_arrow_type(data_type, values), f"column {name} type"
    expected_columns = set(row.inputs) | set(row.expected) if table.row_preserving else set(row.expected)
    assert set(result.column_names) == expected_columns


@pytest.mark.parametrize(("group", "table"), TABLE_PARAMS)
class TestTableGuards:
    def test_table_has_rows(self, group: type, table: PinningTable) -> None:
        assert table.rows

    def test_every_case_is_a_rule(self, group: type, table: PinningTable) -> None:
        assert [row.case for row in table.rows if row.case not in table.rules] == []

    def test_every_rule_is_used_by_a_table_sharing_it(self, group: type, table: PinningTable) -> None:
        used = {row.case for _, _, other in PINNED if dict(other.rules) == dict(table.rules) for row in other.rows}
        assert sorted(set(table.rules) - used) == []

    def test_every_feature_is_requestable(self, group: Any, table: PinningTable) -> None:
        bad = [
            row.feature
            for row in table.rows
            if not group.match_feature_group_criteria(row.feature, Options(context=dict(row.context)))
        ]
        assert bad == []

    def test_feature_is_an_expected_column(self, group: type, table: PinningTable) -> None:
        assert [row.feature for row in table.rows if row.feature not in row.expected] == []

    def test_expected_columns_are_valid_typed_data(self, group: type, table: PinningTable) -> None:
        for row in table.rows:
            TypedTestData(row.expected)

    def test_input_values_fit_their_declared_type(self, group: type, table: PinningTable) -> None:
        bad = [
            (row.feature, name, value)
            for row in table.rows
            for name, (data_type, values) in row.inputs.items()
            for value in values
            if not _fits(data_type, value)
        ]
        assert bad == []

    def test_partitioning_table_pins_none_and_nan_partition_keys(self, group: type, table: PinningTable) -> None:
        """A table with a partitioned row holds a row whose partition column mixes None and NaN."""

        def key_columns(row: PinningRow) -> list[str]:
            keys = row.context.get("partition_by") or []
            return [keys] if isinstance(keys, str) else list(keys)

        def mixes_none_and_nan(row: PinningRow) -> bool:
            values = [row.inputs[name][1] for name in key_columns(row) if name in row.inputs]
            return any(
                any(v is None for v in column) and any(isinstance(v, float) and v != v for v in column)
                for column in values
            )

        if not any(key_columns(row) for row in table.rows):
            pytest.skip("the operation does not partition")
        assert any(mixes_none_and_nan(row) for row in table.rows)

    def test_operation_is_known_and_matches_the_group(self, group: Any, table: PinningTable) -> None:
        assert table.operation in OPERATIONS
        assert DataOperationsCatalog.get(table.operation).prefix_pattern == group.PREFIX_PATTERN

    def test_twin_base_runs_the_table_through_the_mixin(self, group: Any, table: PinningTable) -> None:
        spec = TWIN_SPECS.get(table.operation)
        assert spec is not None, f"{table.operation} has no TWIN_SPECS entry"
        base = getattr(importlib.import_module(spec.base_module), spec.base_class)
        assert issubclass(base, PinnedRowTestMixin)
        assert base.pinning_table() is table


_FLOAT_TYPES = (DataType.FLOAT, DataType.DOUBLE)


def _fits(data_type: DataType, value: Any) -> bool:
    if value is None:
        return True
    if data_type in _FLOAT_TYPES:
        return isinstance(value, float)
    if data_type == DataType.STRING:
        return isinstance(value, str)
    if data_type == DataType.BOOLEAN:
        return isinstance(value, bool)
    if data_type == DataType.DATE:
        return isinstance(value, date) and not isinstance(value, datetime)
    if data_type in (DataType.TIMESTAMP_MICROS, DataType.TIMESTAMP_MILLIS):
        return isinstance(value, datetime) and value.tzinfo is None
    if data_type == DataType.TIMESTAMP_MICROS_TZ:
        return isinstance(value, datetime) and value.tzinfo is not None
    return isinstance(value, int) and not isinstance(value, bool)


def _typed_table(**columns: tuple[pa.DataType, list[Any]]) -> pa.Table:
    return pa.table({name: pa.array(values, type=arrow_type) for name, (arrow_type, values) in columns.items()})


class _NutsUnmatchedError(LookupUnmatchedError):
    pass


class _HookLookup(NutsMappingHook, LookupFeatureGroup):
    UNMATCHED_ERROR = _NutsUnmatchedError


_POINT = (reference_point_arithmetic, PointArithmeticFeatureGroup)
_SCALAR = (reference_scalar_arithmetic, ScalarArithmeticFeatureGroup)
_SESSION = (reference_sessionization, SessionizationFeatureGroup)
_OFFSET = (reference_offset, OffsetFeatureGroup)
_OFFSET_CTX: dict[str, Any] = {"partition_by": ["p"], "order_by": "o"}
_LOOKUP = (reference_lookup, LookupFeatureGroup)
_STR_MAP = {"a": "A"}
_INT_MAP = {1: 10}


def _overflow_params(
    reference: Callable[..., Any], group: type, prefix: str, rows: tuple[OverflowRow, ...]
) -> list[Any]:
    return [
        pytest.param(
            reference,
            group,
            row.feature,
            dict(row.context),
            {
                name: (DataType.to_arrow_type(data_type), list(values))
                for name, (data_type, values) in row.inputs.items()
            },
            "outside",
            id=f"{prefix}-{row.case}",
        )
        for row in rows
    ]


_OVERFLOW_PARAMS = [
    *_overflow_params(*_POINT, "point", POINT_ARITHMETIC_OVERFLOW),
    *_overflow_params(*_SCALAR, "scalar", SCALAR_ARITHMETIC_OVERFLOW),
    *_overflow_params(*_OFFSET, "offset", OFFSET_OVERFLOW),
]
_STRING = (reference_string, StringFeatureGroup)
_DATETIME = (reference_datetime, DateTimeFeatureGroup)
_BINNING = (reference_binning, BinningFeatureGroup)
_BUCKET = (reference_time_bucketization, TimeBucketizationFeatureGroup)
_RESAMPLE = (reference_resample, ResampleFeatureGroup)
_RESAMPLE_CTX: dict[str, Any] = {"time_column": "ts"}
_RESAMPLE_MEAN = "v__resample_1_hour_mean"
_RESAMPLE_TS = datetime(2024, 1, 1, 8, 5, tzinfo=timezone.utc)

_REJECTION_PARAMS = [
    pytest.param(
        *_POINT,
        "x&y__bogus_point",
        {},
        {"x": (pa.int64(), [1]), "y": (pa.int64(), [2])},
        "bogus",
        id="point-unknown-op",
    ),
    pytest.param(
        *_SCALAR, "x__bogus_constant", {"constant": 1}, {"x": (pa.int64(), [1])}, "bogus", id="scalar-unknown-op"
    ),
    pytest.param(
        *_POINT,
        "x&y__add_point",
        {},
        {"x": (pa.bool_(), [True]), "y": (pa.int64(), [1])},
        "must be numeric",
        id="point-bool-source",
    ),
    pytest.param(
        *_POINT,
        "x&y__add_point",
        {},
        {"x": (pa.string(), ["1"]), "y": (pa.int64(), [1])},
        "must be numeric",
        id="point-string-source",
    ),
    pytest.param(
        *_SCALAR,
        "x__add_constant",
        {"constant": 1},
        {"x": (pa.bool_(), [True])},
        "must be numeric",
        id="scalar-bool-source",
    ),
    pytest.param(
        *_SCALAR,
        "x__add_constant",
        {"constant": 1},
        {"x": (pa.string(), ["1"])},
        "must be numeric",
        id="scalar-string-source",
    ),
    *_OVERFLOW_PARAMS,
    pytest.param(
        *_POINT,
        "x&y__bogus_point",
        {},
        {"x": (pa.int64(), []), "y": (pa.int64(), [])},
        "bogus",
        id="point-unknown-op-empty",
    ),
    pytest.param(
        *_SCALAR,
        "x__bogus_constant",
        {"constant": 1},
        {"x": (pa.int64(), [])},
        "bogus",
        id="scalar-unknown-op-empty",
    ),
    pytest.param(
        *_POINT,
        "x&y__add_point",
        {},
        {"x": (pa.decimal128(10, 2), [Decimal("1.00")]), "y": (pa.int64(), [1])},
        "must be numeric",
        id="point-decimal-source",
    ),
    pytest.param(
        *_POINT,
        "x&y__add_point",
        {},
        {"x": (pa.null(), [None]), "y": (pa.int64(), [1])},
        "must be numeric",
        id="point-null-source",
    ),
    pytest.param(
        *_SCALAR,
        "x__add_constant",
        {"constant": 1},
        {"x": (pa.decimal128(10, 2), [Decimal("1.00")])},
        "must be numeric",
        id="scalar-decimal-source",
    ),
    pytest.param(
        *_SCALAR,
        "x__add_constant",
        {"constant": 1},
        {"x": (pa.null(), [None])},
        "must be numeric",
        id="scalar-null-source",
    ),
    pytest.param(
        *_SCALAR,
        "x__divide_constant",
        {"constant": 0},
        {"x": (pa.int64(), [1])},
        "divide by zero",
        id="scalar-divide-by-zero-int",
    ),
    pytest.param(
        *_SCALAR,
        "x__divide_constant",
        {"constant": -0.0},
        {"x": (pa.float64(), [1.0])},
        "divide by zero",
        id="scalar-divide-by-negative-zero",
    ),
    pytest.param(
        *_LOOKUP,
        "x__lookup",
        {"lookup_mapping": _INT_MAP, "on_unmatched": "null"},
        {"x": (pa.float64(), [1.0, float("nan")])},
        "source column 'x' has type",
        id="lookup-float-source-nan",
    ),
    pytest.param(
        *_LOOKUP,
        "x__lookup",
        {"lookup_mapping": _INT_MAP, "on_unmatched": "null"},
        {"x": (pa.float64(), [1.0, 2.0])},
        "source column 'x' has type",
        id="lookup-float-source",
    ),
    pytest.param(
        *_LOOKUP,
        "x__lookup",
        {"lookup_mapping": _INT_MAP, "on_unmatched": "null"},
        {"x": (pa.bool_(), [True, False])},
        "source column 'x' has type",
        id="lookup-bool-source",
    ),
    pytest.param(
        *_LOOKUP,
        "x__lookup",
        {"lookup_mapping": _STR_MAP, "on_unmatched": "null"},
        {"x": (pa.date32(), [date(2020, 1, 1)])},
        "source column 'x' has type",
        id="lookup-date-source",
    ),
    pytest.param(
        *_LOOKUP,
        "x__lookup",
        {"lookup_mapping": _INT_MAP, "on_unmatched": "null"},
        {"x": (pa.uint64(), [1, 2])},
        "source column 'x' has type",
        id="lookup-uint64-source",
    ),
    pytest.param(
        *_LOOKUP,
        "x__lookup",
        {"lookup_mapping": _STR_MAP, "on_unmatched": "null"},
        {"x": (pa.int64(), [1, 2])},
        "source column 'x' has type",
        id="lookup-str-keys-on-int-column",
    ),
    pytest.param(
        *_LOOKUP,
        "x__lookup",
        {"lookup_mapping": _INT_MAP, "on_unmatched": "null"},
        {"x": (pa.string(), ["a"])},
        "source column 'x' has type",
        id="lookup-int-keys-on-str-column",
    ),
    pytest.param(
        *_LOOKUP,
        "x__lookup",
        {"lookup_mapping": _STR_MAP, "on_unmatched": "null"},
        {"x": (pa.int64(), [None, None])},
        "source column 'x' has type",
        id="lookup-str-keys-on-typed-all-null-int-column",
    ),
    pytest.param(
        *_LOOKUP,
        "x__lookup",
        {"lookup_mapping": _INT_MAP, "on_unmatched": "null"},
        {"x": (pa.string(), [None, None])},
        "source column 'x' has type",
        id="lookup-int-keys-on-typed-all-null-str-column",
    ),
    pytest.param(
        *_STRING,
        "bogus_feature",
        {"string_op": "bogus", "in_features": "x"},
        {"x": (pa.string(), ["a"])},
        "bogus",
        id="string-unknown-op",
    ),
    pytest.param(
        *_STRING,
        "bogus_feature",
        {"string_op": "bogus", "in_features": "x"},
        {"x": (pa.string(), [])},
        "bogus",
        id="string-unknown-op-empty",
    ),
    pytest.param(*_STRING, "x__upper", {}, {"x": (pa.int64(), [1])}, None, id="string-int-source"),
    pytest.param(*_STRING, "x__length", {}, {"x": (pa.binary(), [b"a"])}, None, id="string-binary-source"),
    pytest.param(
        *_STRING,
        "x__upper",
        {},
        {"x": (pa.string_view(), ["a"])},
        None,
        id="string-string-view-source",
        marks=pytest.mark.skipif(not hasattr(pa, "string_view"), reason="pyarrow without string_view"),
    ),
    pytest.param(*_STRING, "x__upper", {}, {"x": (pa.null(), [None])}, None, id="string-null-source"),
    pytest.param(
        *_DATETIME,
        "bogus_feature",
        {"datetime_op": "bogus", "in_features": "x"},
        {"x": (pa.timestamp("us"), [None])},
        "bogus",
        id="datetime-unknown-op",
    ),
    pytest.param(
        *_DATETIME,
        "bogus_feature",
        {"datetime_op": "bogus", "in_features": "x"},
        {"x": (pa.timestamp("us"), [])},
        "bogus",
        id="datetime-unknown-op-empty",
    ),
    pytest.param(
        *_DATETIME, "x__hour", {}, {"x": (pa.date32(), [date(2024, 1, 1)])}, None, id="datetime-date-source-hour"
    ),
    pytest.param(
        *_DATETIME, "x__minute", {}, {"x": (pa.date32(), [date(2024, 1, 1)])}, None, id="datetime-date-source-minute"
    ),
    pytest.param(
        *_DATETIME, "x__second", {}, {"x": (pa.date32(), [date(2024, 1, 1)])}, None, id="datetime-date-source-second"
    ),
    pytest.param(*_DATETIME, "x__year", {}, {"x": (pa.string(), ["2024-01-01"])}, None, id="datetime-string-source"),
    pytest.param(*_DATETIME, "x__year", {}, {"x": (pa.int64(), [1])}, None, id="datetime-int-source"),
    pytest.param(
        *_DATETIME, "x__year", {}, {"x": (pa.timestamp("ns"), [datetime(2024, 1, 1)])}, None, id="datetime-ns-source"
    ),
    pytest.param(
        *_BINNING,
        "bogus_feature",
        {"binning_op": "bogus", "n_bins": 3, "in_features": "x"},
        {"x": (pa.int64(), [1])},
        "bogus",
        id="binning-unknown-op",
    ),
    pytest.param(*_BINNING, "x__bin_3", {}, {"x": (pa.bool_(), [True])}, None, id="binning-bool-source"),
    pytest.param(*_BINNING, "x__bin_3", {}, {"x": (pa.string(), ["1"])}, None, id="binning-string-source"),
    pytest.param(
        *_BINNING, "x__bin_3", {}, {"x": (pa.decimal128(10, 2), [Decimal("1.00")])}, None, id="binning-decimal-source"
    ),
    pytest.param(*_BINNING, "x__bin_3", {}, {"x": (pa.null(), [None])}, None, id="binning-null-source"),
    pytest.param(*_BINNING, "x__qbin_3", {}, {"x": (pa.string(), ["1"])}, None, id="qbinning-string-source"),
    pytest.param(
        *_BINNING, "x__bin_3", {}, {"x": (pa.float64(), [1.0, float("inf")])}, None, id="binning-bin-infinity"
    ),
    pytest.param(
        *_BINNING, "x__bin_3", {}, {"x": (pa.int64(), [1, 2**53 + 1])}, None, id="binning-bin-integer-beyond-2-53"
    ),
    pytest.param(
        *_BUCKET,
        "x__floor_1_day",
        {},
        {"x": (pa.timestamp("ns"), [datetime(2024, 1, 1)])},
        None,
        id="bucket-ns-source",
    ),
    pytest.param(
        *_BUCKET,
        "x__floor_1_day",
        {},
        {"x": (pa.timestamp("us", tz="Mars/Olympus"), [datetime(2024, 1, 1, tzinfo=timezone.utc)])},
        "timezone",
        id="bucket-unknown-zone-source",
    ),
    pytest.param(*_BUCKET, "x__floor_1_day", {}, {"x": (pa.int64(), [1])}, None, id="bucket-int-source"),
    pytest.param(*_BUCKET, "x__floor_1_day", {}, {"x": (pa.string(), ["2024-01-01"])}, None, id="bucket-string-source"),
    pytest.param(
        *_BUCKET, "x__floor_1_day", {}, {"x": (pa.date32(), [date(2024, 1, 1)])}, None, id="bucket-date-source"
    ),
    pytest.param(
        *_SESSION,
        "ts__sessionize_30_minute",
        {"order_by": "ts"},
        {"ts": (pa.int64(), [1, 2])},
        "must be a timestamp",
        id="sessionization-non-timestamp-order",
    ),
    pytest.param(
        *_OFFSET,
        "v__diff_1_offset",
        _OFFSET_CTX,
        {
            "p": (pa.string(), ["a", "a"]),
            "o": (pa.int64(), [1, 2]),
            # epoch ns of 1700-01-01 and 2200-01-01
            "v": (pa.timestamp("ns"), [-8_520_336_000_000_000_000, 7_258_118_400_000_000_000]),
        },
        "outside the int64 range",
        id="offset-diff-ns-beyond-int64-naive",
    ),
    pytest.param(
        *_OFFSET,
        "v__diff_1_offset",
        _OFFSET_CTX,
        {
            "p": (pa.string(), ["a", "a"]),
            "o": (pa.int64(), [1, 2]),
            # epoch ns of 1700-01-01 and 2200-01-01
            "v": (pa.timestamp("ns", tz="UTC"), [-8_520_336_000_000_000_000, 7_258_118_400_000_000_000]),
        },
        "outside the int64 range",
        id="offset-diff-ns-beyond-int64-utc",
    ),
    pytest.param(
        *_OFFSET,
        "v__diff_1_offset",
        _OFFSET_CTX,
        {"p": (pa.string(), ["a", "a"]), "o": (pa.int64(), [1, 2]), "v": (pa.string(), ["x", "y"])},
        "string",
        id="offset-diff-string-source",
    ),
    pytest.param(
        *_RESAMPLE,
        _RESAMPLE_MEAN,
        _RESAMPLE_CTX,
        {"ts": (pa.int64(), [1]), "v": (pa.int64(), [1])},
        "timestamp",
        id="resample-int-time-column",
    ),
    pytest.param(
        *_RESAMPLE,
        _RESAMPLE_MEAN,
        _RESAMPLE_CTX,
        {"ts": (pa.string(), ["2024-01-01"]), "v": (pa.int64(), [1])},
        "timestamp",
        id="resample-string-time-column",
    ),
    pytest.param(
        *_RESAMPLE,
        _RESAMPLE_MEAN,
        _RESAMPLE_CTX,
        {"ts": (pa.date32(), [date(2024, 1, 1)]), "v": (pa.int64(), [1])},
        "timestamp",
        id="resample-date-time-column",
    ),
    pytest.param(
        *_RESAMPLE,
        _RESAMPLE_MEAN,
        _RESAMPLE_CTX,
        {"ts": (pa.timestamp("ns", tz="UTC"), [_RESAMPLE_TS]), "v": (pa.int64(), [1])},
        "unit",
        id="resample-ns-time-column",
    ),
    pytest.param(
        *_RESAMPLE,
        _RESAMPLE_MEAN,
        _RESAMPLE_CTX,
        {"ts": (pa.null(), [None]), "v": (pa.int64(), [1])},
        "timestamp",
        id="resample-null-time-column",
    ),
    pytest.param(
        *_RESAMPLE,
        _RESAMPLE_MEAN,
        _RESAMPLE_CTX,
        {"ts": (pa.timestamp("us", tz="Europe/Berlin"), [_RESAMPLE_TS]), "v": (pa.int64(), [1])},
        "timezone",
        id="resample-named-zone-time-column",
    ),
    pytest.param(
        *_RESAMPLE,
        _RESAMPLE_MEAN,
        _RESAMPLE_CTX,
        {"ts": (pa.timestamp("us", tz="UTC"), [_RESAMPLE_TS]), "v": (pa.string(), ["x"])},
        "not defined",
        id="resample-mean-string-source",
    ),
    pytest.param(
        *_RESAMPLE,
        "v__resample_1_hour_sum",
        _RESAMPLE_CTX,
        {"ts": (pa.timestamp("us", tz="UTC"), [_RESAMPLE_TS]), "v": (pa.string(), ["x"])},
        "not defined",
        id="resample-sum-string-source",
    ),
    pytest.param(
        *_RESAMPLE,
        _RESAMPLE_MEAN,
        _RESAMPLE_CTX,
        {"ts": (pa.timestamp("us", tz="UTC"), [_RESAMPLE_TS]), "v": (pa.timestamp("us", tz="UTC"), [_RESAMPLE_TS])},
        "temporal source column",
        id="resample-mean-timestamp-source",
    ),
]


class TestReferenceRejections:
    """The reference rejects what it cannot compute instead of guessing."""

    @pytest.mark.parametrize(("reference", "group", "feature", "context", "columns", "message"), _REJECTION_PARAMS)
    def test_unsupported_input_is_rejected(
        self,
        reference: Callable[..., Any],
        group: type,
        feature: str,
        context: dict[str, Any],
        columns: dict[str, tuple[pa.DataType, list[Any]]],
        message: str | None,
    ) -> None:
        table = _typed_table(**columns)
        with pytest.raises(ValueError, match=message):
            reference(group, table, make_feature_set(feature, **context))


_SUM_OVERFLOW_PARAMS = [
    pytest.param(reference, group, row, id=f"{prefix}-{row.case}")
    for reference, group, prefix, rows in (
        (reference_aggregation, AggregationFeatureGroup, "aggregation", AGGREGATION_OVERFLOW),
        (reference_scalar_aggregate, ScalarAggregateFeatureGroup, "scalar_aggregate", SCALAR_AGGREGATE_OVERFLOW),
        (
            reference_window_aggregation,
            WindowAggregationFeatureGroup,
            "window_aggregation",
            WINDOW_AGGREGATION_OVERFLOW,
        ),
        (reference_frame_aggregate, FrameAggregateFeatureGroup, "frame_aggregate", FRAME_AGGREGATE_OVERFLOW),
        (reference_resample, ResampleFeatureGroup, "resample", RESAMPLE_OVERFLOW),
    )
    for row in rows
]


class TestReferenceSumOverflow:
    @pytest.mark.parametrize(("reference", "group", "row"), _SUM_OVERFLOW_PARAMS)
    def test_integer_sum_outside_its_range_raises(
        self, reference: Callable[..., Any], group: type, row: OverflowRow
    ) -> None:
        table = arrow_table_of(TypedTestData(row.inputs))
        with pytest.raises(OverflowError, match=r"int too (big|large)"):
            reference(group, table, make_feature_set(row.feature, **row.context))


class TestLookupReference:
    def test_unmatched_raise_uses_the_group_error(self) -> None:
        table = _typed_table(x=(pa.int64(), [1, 2, 3, 2, None]))
        features = make_feature_set("x__lookup", lookup_mapping=_INT_MAP, on_unmatched="raise")
        with pytest.raises(LookupFeatureGroup.UNMATCHED_ERROR) as excinfo:
            reference_lookup(LookupFeatureGroup, table, features)
        err = excinfo.value
        assert isinstance(err, LookupFeatureGroup.UNMATCHED_ERROR)
        assert (err.unmatched_rows, err.distinct_keys, err.sample) == (3, 2, (2, 3))

    def test_unmatched_error_matches_the_group_builder_with_hook_reasons(self) -> None:
        table = _typed_table(x=(pa.string(), ["C300", "D400", "C300", "A100", None]))
        features = make_feature_set("x__nuts2024", on_unmatched="raise")
        with pytest.raises(_HookLookup.UNMATCHED_ERROR) as excinfo:
            reference_lookup(_HookLookup, table, features)
        err = excinfo.value
        assert type(err) is _HookLookup.UNMATCHED_ERROR
        assert dict(err.reasons) == HOOK_REASONS
        expected = build_unmatched_error(
            "x__nuts2024", 3, ["C300", "D400"], HOOK_REASONS, error_class=_HookLookup.UNMATCHED_ERROR
        )
        assert str(err) == str(expected)

    def test_unmatched_sample_is_the_first_ten_sorted_keys(self) -> None:
        keys = list(range(100, 88, -1))
        table = _typed_table(x=(pa.int64(), [*keys, 1]))
        features = make_feature_set("x__lookup", lookup_mapping=_INT_MAP, on_unmatched="raise")
        with pytest.raises(LookupFeatureGroup.UNMATCHED_ERROR) as excinfo:
            reference_lookup(LookupFeatureGroup, table, features)
        err = excinfo.value
        assert err.distinct_keys == 12
        assert err.unmatched_rows == 12
        assert err.sample == tuple(sorted(keys)[:10])
        assert str(err) == str(
            build_unmatched_error("x__lookup", 12, sorted(keys), {}, error_class=LookupUnmatchedError)
        )

    @pytest.mark.parametrize(
        ("policy", "mapping", "value_type"),
        [
            pytest.param(policy, mapping, value_type, id=f"{policy}-{name}")
            for policy in ("raise", "null", "keep")
            for name, mapping, value_type in (
                ("str", _STR_MAP, pa.string()),
                ("int", _INT_MAP, pa.int64()),
                *((("float", {1: 1.5}, pa.float64()), ("bool", {1: True}, pa.bool_())) if policy != "keep" else ()),
            )
        ],
    )
    def test_null_typed_source_gives_all_null_of_the_value_type(
        self, policy: str, mapping: dict[Any, Any], value_type: pa.DataType
    ) -> None:
        table = _typed_table(x=(pa.null(), [None, None]))
        features = make_feature_set("x__lookup", lookup_mapping=mapping, on_unmatched=policy)
        result = reference_lookup(LookupFeatureGroup, table, features)
        assert result.column("x__lookup").to_pylist() == [None, None]
        assert result.schema.field("x__lookup").type == value_type


class TestArithmeticReferenceTypes:
    def test_uint64_result_above_int64_max_is_kept(self) -> None:
        table = _typed_table(a=(pa.uint64(), [2**63]), b=(pa.uint64(), [2**62]))
        result = reference_point_arithmetic(PointArithmeticFeatureGroup, table, make_feature_set("a&b__add_point"))
        assert result.column("a&b__add_point").to_pylist() == [2**63 + 2**62]
        assert result.schema.field("a&b__add_point").type == pa.uint64()

    @pytest.mark.parametrize(
        ("constant", "expected"),
        [(-2, [1]), (300, [303])],
        ids=["below-low", "above-high"],
    )
    def test_constant_outside_the_source_type_declares_int64(self, constant: int, expected: list[int]) -> None:
        table = _typed_table(a=(pa.uint8(), [3]))
        features = make_feature_set("a__add_constant", constant=constant)
        result = reference_scalar_arithmetic(ScalarArithmeticFeatureGroup, table, features)
        assert result.column("a__add_constant").to_pylist() == expected
        assert result.schema.field("a__add_constant").type == pa.int64()


class TestOffsetDiffTimestamp:
    """diff of a timestamp source is a duration in the source's unit (no DataType expresses a duration)."""

    @pytest.mark.parametrize("unit", ["s", "ms", "us"])
    def test_diff_is_duration_in_source_unit(self, unit: str) -> None:
        t0 = datetime(2024, 1, 1, 0, 0, 0)
        t1 = datetime(2024, 1, 1, 0, 1, 30)
        table = _typed_table(
            p=(pa.string(), ["a", "a"]),
            o=(pa.int64(), [1, 2]),
            v=(pa.timestamp(unit, tz="UTC"), [t0, t1]),
        )
        result = reference_offset(OffsetFeatureGroup, table, make_feature_set("v__diff_1_offset", **_OFFSET_CTX))
        column = result.column("v__diff_1_offset")
        assert column.type == pa.duration(unit)
        # 00:01:30 - 00:00:00 is 90 seconds
        assert column.to_pylist() == [None, timedelta(seconds=90)]

    @pytest.mark.parametrize("tz", [None, "UTC"], ids=["naive", "utc"])
    @pytest.mark.parametrize(
        "base",
        # epoch ns of 2023-01-01 10:00:00, and the first ns value (int64 min is NaT)
        [1_672_567_200_000_000_000, -(2**63) + 1],
        ids=["2023", "range_start"],
    )
    def test_nanosecond_diff_keeps_sub_microsecond_digits(self, tz: str | None, base: int) -> None:
        """A nanosecond diff is exact to the last digit, negative and null included."""
        # Arrow needs pandas to read sub-microsecond values into Python.
        pytest.importorskip("pandas")
        table = _typed_table(
            p=(pa.string(), ["a"] * 5),
            o=(pa.int64(), [1, 2, 3, 4, 5]),
            v=(pa.timestamp("ns", tz=tz), [base, base + 1_001, base + 2_003, base + 1_000, None]),
        )
        result = reference_offset(OffsetFeatureGroup, table, make_feature_set("v__diff_1_offset", **_OFFSET_CTX))
        column = result.column("v__diff_1_offset")
        assert column.type == pa.duration("ns")
        assert column.cast(pa.int64()).to_pylist() == [None, 1_001, 1_002, -1_003, None]


class TestResampleReference:
    def test_two_features_on_one_grid_give_one_row_per_bucket(self) -> None:
        def at(hour: int, minute: int) -> datetime:
            return datetime(2024, 1, 1, hour, minute, tzinfo=timezone.utc)

        table = _typed_table(
            ts=(pa.timestamp("us", tz="UTC"), [at(8, 5), at(8, 50), at(9, 10)]),
            v=(pa.int64(), [1, 4, 6]),
        )
        features = make_multi_feature_set(
            [("v__resample_1_hour_mean", _RESAMPLE_CTX), ("v__resample_1_hour_count", _RESAMPLE_CTX)]
        )
        result = reference_resample(ResampleFeatureGroup, table, features)
        assert result.column_names == ["ts", "v__resample_1_hour_count", "v__resample_1_hour_mean"]
        assert result.column("ts").to_pylist() == [at(8, 0), at(9, 0)]
        # 08:00 holds 1 and 4, 09:00 holds 6
        assert result.column("v__resample_1_hour_mean").to_pylist() == [2.5, 6.0]
        assert result.column("v__resample_1_hour_count").to_pylist() == [2, 1]


class TestAggregationSweep:
    @pytest.mark.parametrize(
        ("group", "swept"),
        [
            (AggregationFeatureGroup, AGGREGATION_SWEEP_AGGS),
            (WindowAggregationFeatureGroup, AGGREGATION_SWEEP_AGGS),
            (ScalarAggregateFeatureGroup, SCALAR_SWEEP_AGGS),
            (FrameAggregateFeatureGroup, FRAME_SWEEP_AGGS),
            (ResampleFeatureGroup, RESAMPLE_SWEEP_AGGS),
        ],
        ids=lambda value: getattr(value, "__name__", None),
    )
    def test_sweep_agg_list_equals_the_accepted_agg_types(self, group: Any, swept: tuple[str, ...]) -> None:
        """A new agg type cannot go unswept."""
        accepted = group.SUBTYPES.universe if group.SUBTYPES.key is None else group.AGGREGATION_TYPES
        assert sorted(swept) == sorted(accepted)
