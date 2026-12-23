"""Shared test base class, data, and helpers for frame aggregate tests.

Expected values are computed from the canonical 12-row dataset in
DataOperationsTestDataCreator, partitioned by the 'region' column
(A=rows 0-3, B=rows 4-7, C=rows 8-10, None=row 11) and ordered by
'value_int'.

The ``FrameAggregateTestBase`` class provides concrete test methods that
any framework implementation inherits by subclassing and implementing a
small set of abstract methods. This follows the same pattern as
``WindowAggregationTestBase``.
"""

from __future__ import annotations

from collections.abc import Mapping
from datetime import date, datetime, timedelta, timezone, tzinfo
from typing import TYPE_CHECKING, Any
from zoneinfo import ZoneInfo

import pytest
from mloda.provider import DEFAULT_TIME_RULE, FeatureSet, Implementation, TimeRule
from mloda.user import DataType, Feature, Options

from mloda.testing.data_creator.base import DataOperationsTestDataCreator
from mloda.testing.feature_groups.data_operations.aggregation_pinning_rows import (
    FRAME_AGGREGATE_OVERFLOW,
    FRAME_AGGREGATE_PINNING,
)
from mloda.testing.feature_groups.data_operations.base import DataOpsTestBase
from mloda.testing.feature_groups.data_operations.helpers import (
    arrow_table_of,
    assert_values_with_nulls,
    calculate_with,
    feature_set_for,
    is_null,
    make_feature_set,
    typed_data_without,
)
from mloda.testing.feature_groups.data_operations.helpers import (
    extract_column as _extract_column,
)
from mloda.testing.feature_groups.data_operations.mixins.input_validation import (
    InputValidationCase,
    InputValidationTestMixin,
)
from mloda.testing.feature_groups.data_operations.mixins.integer_overflow import IntegerOverflowTestMixin
from mloda.testing.feature_groups.data_operations.mixins.mask import MaskTestMixin
from mloda.testing.feature_groups.data_operations.mixins.nan_policy import NanPolicyTestMixin
from mloda.testing.feature_groups.data_operations.mixins.output_contract import OutputContractTestMixin
from mloda.testing.feature_groups.data_operations.mixins.pinned_rows import PinnedRowTestMixin
from mloda.testing.feature_groups.data_operations.mixins.reserved_columns import ReservedColumnsTestMixin
from mloda.testing.feature_groups.data_operations.mixins.result_type import ResultTypeTestMixin
from mloda.testing.feature_groups.data_operations.mixins.single_value_std_var import (
    SINGLE_VALUE_STD,
    SINGLE_VALUE_VAR,
    SingleValueStdVarTestMixin,
)
from mloda.testing.feature_groups.data_operations.pinning import PinningTable
from mloda.testing.feature_groups.data_operations.row_preserving.arithmetic.pinning_rows import OverflowRow
from mloda.testing.import_isolation import require_pyarrow
from mloda.testing.time_rule import EDGE_WINDOW_CASES, WINDOW_CASES, WindowCase
from mloda.testing.typed_data import TypedTestData

if TYPE_CHECKING:
    import pyarrow as pa

# ---------------------------------------------------------------------------
# Expected values (module-level constants)
# ---------------------------------------------------------------------------

# Rolling sum (window 3) on value_int, partitioned by region, ordered by value_int.
# Group A sorted by value_int: (-5, 0, 10, 20)
#   row1(-5): window=[-5] -> -5
#   row2(0):  window=[-5, 0] -> -5
#   row0(10): window=[-5, 0, 10] -> 5
#   row3(20): window=[0, 10, 20] -> 30
# Group B sorted by value_int: (30, 50, 60, None)
#   row6(30): window=[30] -> 30
#   row5(50): window=[30, 50] -> 80
#   row7(60): window=[30, 50, 60] -> 140
#   row4(None): window=[50, 60, None] -> 110 (null skipped)
# Group C sorted by value_int: (15, 15, 40)
#   row8(15): window=[15] -> 15
#   row9(15): window=[15, 15] -> 30
#   row10(40): window=[15, 15, 40] -> 70
# Group None: (-10)
#   row11(-10): window=[-10] -> -10
#
# Output ordered by original row index: [row0, row1, row2, ..., row11]
EXPECTED_ROLLING_SUM_3: list[int] = [5, -5, -5, 30, 110, 80, 30, 140, 15, 30, 70, -10]

# Cumulative sum on value_int, partitioned by region, ordered by value_int.
# Group A: (-5) -> (-5+0) -> (-5+0+10) -> (-5+0+10+20)
#   = -5, -5, 5, 25
# Group B: (30) -> (30+50) -> (30+50+60) -> (30+50+60+None)
#   = 30, 80, 140, 140
# Group C: (15) -> (15+15) -> (15+15+40) = 15, 30, 70
# Group None: -10
#
# Output ordered by original row index:
EXPECTED_CUMSUM: list[int] = [5, -5, -5, 25, 140, 80, 30, 140, 15, 30, 70, -10]

# Rolling avg (window 2) on value_int, partitioned by region, ordered by value_int.
# Group A sorted: (-5, 0, 10, 20)
#   row1: [-5] -> -5.0
#   row2: [-5, 0] -> -2.5
#   row0: [0, 10] -> 5.0
#   row3: [10, 20] -> 15.0
# Group B sorted: (30, 50, 60, None)
#   row6: [30] -> 30.0
#   row5: [30, 50] -> 40.0
#   row7: [50, 60] -> 55.0
#   row4: [60, None] -> 60.0
# Group C sorted: (15, 15, 40)
#   row8: [15] -> 15.0
#   row9: [15, 15] -> 15.0
#   row10: [15, 40] -> 27.5
# Group None: -10.0
EXPECTED_ROLLING_AVG_2: list[float] = [5.0, -5.0, -2.5, 15.0, 60.0, 40.0, 30.0, 55.0, 15.0, 15.0, 27.5, -10.0]

# Expanding avg on value_int, partitioned by region, ordered by value_int.
# Group A sorted: (-5, 0, 10, 20)
#   row1: [-5] -> -5.0
#   row2: [-5, 0] -> -2.5
#   row0: [-5, 0, 10] -> 1.6667
#   row3: [-5, 0, 10, 20] -> 6.25
# Group B sorted: (30, 50, 60, None)
#   row6: [30] -> 30.0
#   row5: [30, 50] -> 40.0
#   row7: [30, 50, 60] -> 46.6667
#   row4: [30, 50, 60, None] -> 46.6667
# Group C sorted: (15, 15, 40)
#   row8: [15] -> 15.0
#   row9: [15, 15] -> 15.0
#   row10: [15, 15, 40] -> 23.3333
# Group None: -10.0
EXPECTED_EXPANDING_AVG: list[float] = [
    5.0 / 3.0,
    -5.0,
    -2.5,
    6.25,
    140.0 / 3.0,
    40.0,
    30.0,
    140.0 / 3.0,
    15.0,
    15.0,
    70.0 / 3.0,
    -10.0,
]

# NaN policy (docs/guides/data-operation-patterns/03-reference-implementation.md), evaluated
# on DataOpsTestBase.nan_policy_table() (grp/ts/val), rolling_3 ordered by ts.
NAN_POLICY_ROLLING_3: dict[str, list[float]] = {
    "median": [2.0, 2.0, 1.5, 1.0, 1.0, 2.0, 3.0],
    "min": [2.0, 2.0, 1.0, 1.0, 1.0, 1.0, 3.0],
    "max": [2.0, 2.0, 2.0, 1.0, 1.0, 3.0, 3.0],
    "sum": [2.0, float("nan"), float("nan"), 1.0, float("nan"), float("nan"), float("nan")],
    "avg": [2.0, float("nan"), float("nan"), 1.0, float("nan"), float("nan"), float("nan")],
    "count": [1, 2, 3, 1, 2, 3, 3],
    "std": [0.0, float("nan"), float("nan"), 0.0, float("nan"), float("nan"), float("nan")],
    "var": [0.0, float("nan"), float("nan"), 0.0, float("nan"), float("nan"), float("nan")],
}

# Cumulative and expanding aggregate to the running median/min/max/sum/avg/count/std/var
# over the same grp/ts/val fixture as NAN_POLICY_ROLLING_3, but over the whole preceding
# run rather than a fixed-size window; both frame kinds share these values.
NAN_POLICY_CUMULATIVE_EXPANDING: dict[str, list[float]] = {
    "median": [2.0, 2.0, 1.5, 1.0, 1.0, 2.0, 2.0],
    "min": [2.0, 2.0, 1.0, 1.0, 1.0, 1.0, 1.0],
    "max": [2.0, 2.0, 2.0, 1.0, 1.0, 3.0, 3.0],
    "sum": [2.0, float("nan"), float("nan"), 1.0, float("nan"), float("nan"), float("nan")],
    "avg": [2.0, float("nan"), float("nan"), 1.0, float("nan"), float("nan"), float("nan")],
    "count": [1, 2, 3, 1, 2, 3, 4],
    "std": [0.0, float("nan"), float("nan"), 0.0, float("nan"), float("nan"), float("nan")],
    "var": [0.0, float("nan"), float("nan"), 0.0, float("nan"), float("nan"), float("nan")],
}

# Feature-name templates and expected values for each frame kind the NaN policy test
# covers. The left-open 3-day window matches rolling_3 exactly on this fixture (one row per grp
# per day), so it shares the rolling_3 policy values.
NAN_POLICY_FRAME_KINDS: dict[str, tuple[str, dict[str, list[float]]]] = {
    "rolling_3": ("val__{agg_type}_rolling_3", NAN_POLICY_ROLLING_3),
    "3_day_window": ("val__{agg_type}_3_day_window", NAN_POLICY_ROLLING_3),
    "cumulative": ("val__cum{agg_type}", NAN_POLICY_CUMULATIVE_EXPANDING),
    "expanding": ("val__expanding_{agg_type}", NAN_POLICY_CUMULATIVE_EXPANDING),
}

# Known per-backend divergences, declared by the Implementation's ``divergences``: pandas and
# SQLite can't tell NaN from null, so both skip it in sum/avg/count; pandas also
# skips it in std/var (SQLite has no frame std/var support).
NAN_DIVERGENT_ROLLING_3: dict[str, list[float]] = {
    "sum": [2.0, 2.0, 3.0, 1.0, 1.0, 4.0, 3.0],
    "avg": [2.0, 2.0, 1.5, 1.0, 1.0, 2.0, 3.0],
    "count": [1, 1, 2, 1, 1, 2, 1],
    "std": [0.0, 0.0, 0.5, 0.0, 0.0, 1.0, 0.0],
    "var": [0.0, 0.0, 0.25, 0.0, 0.0, 1.0, 0.0],
}
NAN_DIVERGENT_CUMULATIVE_EXPANDING: dict[str, list[float]] = {
    "sum": [2.0, 2.0, 3.0, 1.0, 1.0, 4.0, 4.0],
    "avg": [2.0, 2.0, 1.5, 1.0, 1.0, 2.0, 2.0],
    "count": [1, 1, 2, 1, 1, 2, 2],
    "std": [0.0, 0.0, 0.5, 0.0, 0.0, 1.0, 1.0],
    "var": [0.0, 0.0, 0.25, 0.0, 0.0, 1.0, 1.0],
}
NAN_DIVERGENT_FRAME_KINDS: dict[str, dict[str, list[float]]] = {
    "rolling_3": NAN_DIVERGENT_ROLLING_3,
    "3_day_window": NAN_DIVERGENT_ROLLING_3,
    "cumulative": NAN_DIVERGENT_CUMULATIVE_EXPANDING,
    "expanding": NAN_DIVERGENT_CUMULATIVE_EXPANDING,
}


def _frame_kind_cases(expected_by_kind: dict[str, dict[str, list[float]]]) -> dict[str, list[float]]:
    """Flatten a frame-kind -> agg_type -> expected mapping into "{frame_kind}-{agg_type}" case ids."""
    return {
        f"{frame_kind}-{agg_type}": expected
        for frame_kind, expected_by_agg_type in expected_by_kind.items()
        for agg_type, expected in expected_by_agg_type.items()
    }


# Single-value std/var (see SingleValueStdVarTestMixin): std/var over a window or
# run holding exactly one value must be 0.0 (population, ddof=0), not null, evaluated
# on the mixin's grp/ts/val fixture (grp A/A/A, ts=(Jan1, Jan10, Jan11); grp B, ts=Jan1).
SINGLE_VALUE_STD_VAR_FRAME: dict[str, list[float]] = {
    "std_3_day_window": [0.0, 0.0, 5.0, 0.0],
    "var_3_day_window": [0.0, 0.0, 25.0, 0.0],
    "std_rolling_3": [0.0, 5.0, SINGLE_VALUE_STD, 0.0],
    "var_rolling_3": [0.0, 25.0, SINGLE_VALUE_VAR, 0.0],
    "expanding_std": [0.0, 5.0, SINGLE_VALUE_STD, 0.0],
    "expanding_var": [0.0, 25.0, SINGLE_VALUE_VAR, 0.0],
    "cumstd": [0.0, 5.0, SINGLE_VALUE_STD, 0.0],
    "cumvar": [0.0, 25.0, SINGLE_VALUE_VAR, 0.0],
}


# ---------------------------------------------------------------------------
# Capability-probe option builders (shared across backend test modules)
# ---------------------------------------------------------------------------


def time_frame_options(frame_unit: str, time_rule: Mapping[str, str] | None = None) -> Options:
    """Config-based time-frame options for the given ``frame_unit`` and optional ``time_rule`` knobs.

    Used by the per-backend capability-hook tests to probe whether a backend
    accepts a time frame at the requested calendar unit (e.g. pandas/SQLite
    reject ``month`` but accept ``day``) under the given rule.
    """
    return Options(
        group={TimeRule.OPTION_KEY: dict(time_rule)} if time_rule is not None else {},
        context={
            "aggregation_type": "sum",
            "frame_type": "time",
            "frame_size": 3,
            "frame_unit": frame_unit,
            "in_features": "value",
            "partition_by": ["region"],
            "order_by": "ts",
        },
    )


def config_frame_options(agg_type: str, frame_type: str, frame_size: int = 3) -> Options:
    """Config-based frame-aggregate options carrying the aggregation and frame discriminators.

    Used by the per-backend capability-hook tests to probe whether a backend
    accepts a given ``aggregation_type``/``frame_type`` combination.
    """
    context: dict[str, Any] = {
        "aggregation_type": agg_type,
        "frame_type": frame_type,
        "in_features": "value",
        "partition_by": ["region"],
        "order_by": "ts",
    }
    # Only sized shapes carry frame_size: an own frame_size on cumulative/expanding is rejected as unused.
    if frame_type in ("rolling", "time"):
        context["frame_size"] = frame_size
    return Options(context=context)


# ---------------------------------------------------------------------------
# Core time-rule window cases
# ---------------------------------------------------------------------------

_LOCAL_WINDOW_CASES: tuple[WindowCase, ...] = (
    WindowCase(
        "month_bound_in_gap",
        "America/New_York",
        ("2023-03-12 07:15", "2023-03-12 07:45", "2023-04-12 06:30"),
        1,
        "month",
        ((1,), (1, 10), (10, 100)),
    ),
    WindowCase(
        "fixed_offset_month_start",
        "+05:30",
        ("2023-01-30 00:00", "2023-02-28 20:30"),
        1,
        "month",
        ((1,), (10,)),
    ),
    # Six wall months back from 01:30 EDT is the repeated 2023-11-05 01:30, which takes the row's own EDT offset (05:30Z).
    WindowCase(
        "months_back_into_repeated_hour_from_earlier_offset",
        "America/New_York",
        ("2023-11-05 05:20", "2023-11-05 05:40", "2024-05-05 05:30"),
        6,
        "month",
        ((1,), (1, 10), (10, 100)),
    ),
    # Mar 31 minus one month clamps to Feb 28, and the left-open lower bound drops that row.
    WindowCase(
        "month_end_clamp_left_open_bound",
        "UTC",
        ("2023-02-28 12:00", "2023-03-31 12:00"),
        1,
        "month",
        ((1,), (10,)),
    ),
    # 30 days back from Mar 3 keeps Feb 2 (a calendar month would drop it); from Mar 5 it is out.
    WindowCase(
        "fixed_length_month_is_30_days",
        "UTC",
        ("2023-02-02 12:00", "2023-03-03 12:00", "2023-03-05 12:00"),
        1,
        "month",
        ((1,), (1, 10), (10, 100)),
        TimeRule(calendar_units="fixed_length"),
    ),
    # 365 days back from 2024-03-01 drops row 0 (a calendar year keeps it).
    WindowCase(
        "fixed_length_year_is_365_days",
        None,
        ("2023-03-01 18:00", "2024-03-01 12:00", "2024-03-02 12:00"),
        1,
        "year",
        ((1,), (10,), (10, 100)),
        TimeRule(calendar_units="fixed_length"),
    ),
    # Two fixed-length weeks are 336 elapsed hours. From 2023-03-20 05:00Z (01:00 EDT) that is 2023-03-06 05:00Z, so
    # the row at 05:00Z is on the left-open bound (out) and the one at 05:30Z is in. Two wall weeks back would be
    # 2023-03-06 01:00 EST = 06:00Z (the spring-forward day is 23 h), which drops the 05:30Z row.
    WindowCase(
        "fixed_length_two_weeks_across_spring_forward",
        "America/New_York",
        ("2023-03-06 05:00", "2023-03-06 05:30", "2023-03-20 05:00"),
        2,
        "week",
        ((1,), (1, 10), (10, 100)),
        TimeRule(calendar_units="fixed_length"),
    ),
    # Kolkata has no gap, so a gap="raise" rule changes nothing.
    WindowCase(
        "named_zone_without_dst_gap_raise",
        "Asia/Kolkata",
        ("2023-01-31 06:30", "2023-02-28 12:30", "2023-03-01 06:30"),
        1,
        "day",
        ((1,), (10,), (10, 100)),
        TimeRule(gap="raise"),
    ),
    # No bound lands in a gap, so gap="raise" computes like the default.
    WindowCase(
        "dst_zone_gap_raise_without_a_hit",
        "America/New_York",
        ("2023-01-10 12:00", "2023-01-11 11:00", "2023-01-11 13:00"),
        1,
        "day",
        ((1,), (1, 10), (10, 100)),
        TimeRule(gap="raise"),
    ),
    # No bound lands in a repeated hour, so repeated="later" computes like the default.
    WindowCase(
        "dst_zone_repeated_later_without_a_hit",
        "America/New_York",
        ("2023-01-10 12:00", "2023-01-11 11:00", "2023-01-11 13:00"),
        1,
        "day",
        ((1,), (1, 10), (10, 100)),
        TimeRule(repeated="later"),
    ),
    # No bound lands in a repeated hour, so repeated="raise" computes like the default.
    WindowCase(
        "dst_zone_repeated_raise_without_a_hit",
        "America/New_York",
        ("2023-01-10 12:00", "2023-01-11 11:00", "2023-01-11 13:00"),
        1,
        "day",
        ((1,), (1, 10), (10, 100)),
        TimeRule(repeated="raise"),
    ),
    # Six wall months back from 01:30 EDT is the repeated 01:30, and repeated="later" takes the EST (06:30Z) one.
    WindowCase(
        "months_back_into_repeated_hour_later",
        "America/New_York",
        ("2023-11-05 05:20", "2023-11-05 05:40", "2024-05-05 05:30"),
        6,
        "month",
        ((1,), (1, 10), (100,)),
        TimeRule(repeated="later"),
    ),
    # The bound (2023-11-05 01:40 wall) is repeated, so repeated="raise" raises.
    WindowCase(
        "repeated_raise_bound_in_repeated_hour",
        "America/New_York",
        ("2023-11-05 05:40", "2023-11-05 06:40", "2023-11-06 06:30"),
        1,
        "day",
        None,
        TimeRule(repeated="raise"),
    ),
    # No row sits on a day missing a month earlier, so month_end="raise" computes.
    WindowCase(
        "month_end_raise_no_missing_day",
        None,
        ("2023-01-28 12:00", "2023-02-28 12:00", "2023-03-28 12:00"),
        1,
        "month",
        ((1,), (10,), (100,)),
        TimeRule(month_end="raise"),
    ),
    # The wall day is Mar 31 (UTC day Apr 1), which has no day a month earlier, so month_end="raise" raises.
    WindowCase(
        "month_end_raise_missing_wall_day",
        "America/New_York",
        ("2023-03-01 00:00", "2023-04-01 00:00"),
        1,
        "month",
        None,
        TimeRule(month_end="raise"),
    ),
    # The wall day is Jun 1 (UTC day May 31), which has a day a month earlier, so month_end="raise" computes.
    WindowCase(
        "month_end_raise_wall_day_exists",
        "Asia/Kolkata",
        ("2023-05-01 00:00", "2023-05-31 22:00"),
        1,
        "month",
        ((1,), (1, 10)),
        TimeRule(month_end="raise"),
    ),
    # At -03:00 the wall day is May 30 (UTC day May 31), which has an Apr 30 a month earlier, so month_end="raise" computes.
    WindowCase(
        "month_end_raise_on_fixed_offset",
        "-03:00",
        ("2023-04-30 12:00", "2023-05-31 02:00"),
        1,
        "month",
        ((1,), (10,)),
        TimeRule(month_end="raise"),
    ),
    # 2024-02-29 has no day a year earlier, so month_end="raise" raises.
    WindowCase(
        "month_end_raise_missing_day_in_year",
        None,
        ("2023-06-01 12:00", "2024-02-29 12:00"),
        1,
        "year",
        None,
        TimeRule(month_end="raise"),
    ),
    # The bound (2023-11-05 01:30 wall) is repeated, and repeated="later" takes the EST (06:30Z) one.
    WindowCase(
        "repeated_later_bound_in_repeated_hour",
        "America/New_York",
        ("2023-11-05 05:40", "2023-11-05 06:40", "2023-11-06 06:30"),
        1,
        "day",
        ((1,), (1, 10), (10, 100)),
        TimeRule(repeated="later"),
    ),
    # Kolkata has no repeated hour, so repeated="later" computes like the default.
    WindowCase(
        "named_zone_without_dst_repeated_later",
        "Asia/Kolkata",
        ("2023-01-31 06:30", "2023-02-28 12:30", "2023-03-01 06:30"),
        1,
        "day",
        ((1,), (10,), (10, 100)),
        TimeRule(repeated="later"),
    ),
    # Six months back from Oct 2 01:50 (+11) is Apr 2 01:50, repeated in Lord Howe's half hour: source takes +11, later +10:30.
    WindowCase(
        "repeated_later_on_a_thirty_minute_dst_shift",
        "Australia/Lord_Howe",
        ("2023-04-01 14:50", "2023-04-01 15:20", "2023-10-01 14:50"),
        6,
        "month",
        ((1,), (1, 10), (100,)),
        TimeRule(repeated="later"),
    ),
    # A bound in a gap moves forward under repeated="later" like the default.
    WindowCase(
        "repeated_later_bound_in_gap",
        "America/New_York",
        ("2023-03-12 07:15", "2023-03-12 07:45", "2023-03-13 06:30"),
        1,
        "day",
        ((1,), (1, 10), (10, 100)),
        TimeRule(repeated="later"),
    ),
    # Row 2 is 3 s after row 0: the bound sits on row 0 (out), and one microsecond inside it keeps row 1 (in).
    WindowCase(
        "second_bound_exact_to_the_microsecond",
        "UTC",
        ("2023-01-01 12:00:00", "2023-01-01 12:00:00.000001", "2023-01-01 12:00:03"),
        3,
        "second",
        ((1,), (1, 10), (10, 100)),
    ),
    # 400 years back from any row starts before 1677, the floor of int64 nanoseconds; every earlier row is inside.
    WindowCase(
        "window_start_before_the_nanosecond_range",
        None,
        ("1700-01-01 12:00", "1900-01-01 12:00", "2023-01-01 12:00"),
        400,
        "year",
        ((1,), (1, 10), (1, 10, 100)),
    ),
    # Elapsed hours have no zone range limit, even when the window start falls before year one.
    WindowCase(
        "named_zone_elapsed_window_at_year_one",
        "America/New_York",
        ("0001-01-01 12:00", "0001-01-01 13:00"),
        24,
        "hour",
        ((1,), (1, 10)),
    ),
)

TIME_RULE_WINDOW_CASES: tuple[WindowCase, ...] = (*WINDOW_CASES, *EDGE_WINDOW_CASES, *_LOCAL_WINDOW_CASES)


def _case_zone(case: WindowCase) -> tzinfo | None:
    """The case's zone: None for a naive column, ``+hh:mm`` is a fixed offset, anything else an IANA name."""
    if case.zone is None:
        return None
    if case.zone[0] in "+-":
        hours, minutes = case.zone[1:].split(":")
        offset = timedelta(hours=int(hours), minutes=int(minutes))
        return timezone(-offset if case.zone[0] == "-" else offset)
    return ZoneInfo(case.zone)


def _case_rows(case: WindowCase) -> list[datetime]:
    """The case's instants as datetimes: wall times for a naive column, else UTC instants in the case zone."""
    zone = _case_zone(case)
    if zone is None:
        return [datetime.fromisoformat(i) for i in case.instants]
    return [datetime.fromisoformat(i).replace(tzinfo=timezone.utc).astimezone(zone) for i in case.instants]


def time_rule_case_table(case: WindowCase) -> TypedTestData:
    """A case as typed data: constant region "A", the case's ts (date, or naive without a zone), and value 10**i."""
    values = [10**i for i in range(len(case.instants))]
    ts_type = DataType.TIMESTAMP_MICROS if case.zone is None else DataType.TIMESTAMP_MICROS_TZ
    rows: list[date] = [date.fromisoformat(i) for i in case.instants] if case.date else list(_case_rows(case))
    return TypedTestData(
        {
            "region": (DataType.STRING, ["A"] * len(values)),
            "ts": (DataType.DATE if case.date else ts_type, rows),
            "value": (DataType.INT64, values),
        }
    )


def calendar_zone_case_ids() -> frozenset[str]:
    """Zoned case ids whose span has no fixed length under the case's rule (core's ``fixed_ns`` is None)."""
    return frozenset(
        c.id
        for c in TIME_RULE_WINDOW_CASES
        if c.zone is not None and c.rule.fixed_ns(c.size, c.unit, _case_zone(c)) is None
    )


def offset_change_case_ids() -> frozenset[str]:
    """Wall-clock day and week cases where a row's UTC offset differs from the offset one elapsed span earlier."""
    ids: set[str] = set()
    for case in TIME_RULE_WINDOW_CASES:
        zone = _case_zone(case)
        if zone is None or case.unit not in ("day", "week") or case.rule.clock(case.unit) == "elapsed":
            continue
        # A range refusal, not an offset change; these rows overflow the shift below.
        if case.members is None and not _case_knobs_in_effect(case):
            continue
        span = timedelta(days=case.size * (7 if case.unit == "week" else 1))
        for row in _case_rows(case):
            if (row.astimezone(timezone.utc) - span).astimezone(zone).utcoffset() != row.utcoffset():
                ids.add(case.id)
                break
    return frozenset(ids)


# Mirrors time_rule_knob_in_effect on purpose (the kit cannot import community code); TestTimeRuleKnobParity pins both.
def _case_knobs_in_effect(case: WindowCase) -> list[str]:
    """Non-default knobs of the case's rule that can move its window bound, in knob order."""
    if case.rule.clock(case.unit) != "calendar":
        return []
    zone = _case_zone(case)
    named_zone = zone is not None and zone.utcoffset(None) is None
    in_effect = {"gap": named_zone, "repeated": named_zone, "month_end": case.unit in ("month", "year")}
    return [k for k, effective in in_effect.items() if effective and getattr(case.rule, k) != TimeRule.KNOBS[k][0]]


def time_rule_knob_case_ids(knobs: frozenset[str]) -> frozenset[str]:
    """Ids of cases whose rule sets a non-default knob in ``knobs`` that can move the window bound.

    ``gap`` and ``repeated`` matter in a named zone, ``month_end`` on a calendar month or year.
    """
    return frozenset(c.id for c in TIME_RULE_WINDOW_CASES if knobs & set(_case_knobs_in_effect(c)))


# ---------------------------------------------------------------------------
# Reusable test base class
# ---------------------------------------------------------------------------


_EPOCH_SECONDS = (1_700_000_000, 1_700_000_001, 1_700_100_000)


class FrameAggregateTestBase(
    PinnedRowTestMixin,
    IntegerOverflowTestMixin,
    InputValidationTestMixin,
    OutputContractTestMixin,
    NanPolicyTestMixin,
    SingleValueStdVarTestMixin,
    ReservedColumnsTestMixin,
    MaskTestMixin,
    ResultTypeTestMixin,
    DataOpsTestBase,
):
    """Abstract base class for frame aggregate framework tests."""

    @classmethod
    def contract_version(cls) -> int:
        return 2

    @classmethod
    def pinning_table(cls) -> PinningTable:
        return FRAME_AGGREGATE_PINNING

    @classmethod
    def integer_overflow_rows(cls) -> tuple[OverflowRow, ...]:
        return FRAME_AGGREGATE_OVERFLOW

    @classmethod
    def pinned_divergences(cls) -> Mapping[str, Mapping[str, list[Any]]]:
        if not cls.framework_nan_is_null():
            return {}
        # The framework holds NaN as null: NaN and None tie in order_by, changing the cumulative sums,
        # and NaN and None partition keys merge into one group.
        return cls.served_pins(
            {
                "8-order-v__cumsum": {"v__cumsum": [40, 60, 30]},
                "16-partition_keys-v__cumsum": {"v__cumsum": [1, 3, 7]},
            }
        )

    # -- OutputContractTestMixin configuration ----------------------------------

    def output_contract_feature_set(self) -> FeatureSet:
        return make_feature_set("value_int__sum_rolling_3", ["region"], "value_int")

    # -- ResultTypeTestMixin configuration --------------------------------------

    @classmethod
    def result_type_data(cls) -> TypedTestData:
        """Small typed table: ``value_int`` holds a null, ``ts`` none (time windows reject a null order column)."""
        return TypedTestData(
            {
                "region": (DataType.STRING, ["A", "A", "A", "B"]),
                "ts": (
                    DataType.TIMESTAMP_MICROS_TZ,
                    [datetime(2023, 1, day, tzinfo=timezone.utc) for day in (1, 2, 3, 4)],
                ),
                "value_int": (DataType.INT64, [10, None, 30, 40]),
            }
        )

    @classmethod
    def result_type_cases(cls) -> dict[str, FeatureSet]:
        names = {
            "rolling": "value_int__count_rolling_3",
            "time": "value_int__count_2_day_window",
            "cumulative": "value_int__cumcount",
            "expanding": "value_int__expanding_count",
        }
        cases = {
            frame: make_feature_set(name, ["region"], "ts")
            for frame, name in names.items()
            if frame in cls.supported_frame_types()
        }
        cases.update(
            {case_id: make_feature_set(name, ["region"], "ts") for case_id, name in cls._untyped_names().items()}
        )
        if "rolling" in cls.supported_frame_types():
            cases["options"] = make_feature_set(
                "framed",
                ["region"],
                "ts",
                aggregation_type="count",
                frame_type="rolling",
                frame_size=3,
                in_features="value_int",
            )
        return cases

    @classmethod
    def result_type_twin_options(cls) -> dict[str, Options]:
        """The time case reruns under a second time_rule (a group-only key), covering the in-place check since no knob moves a day window on UTC data."""
        if "time" not in cls.supported_frame_types():
            return {}
        return {"time": Options(group={TimeRule.OPTION_KEY: {"month_end": "raise"}})}

    @classmethod
    def _untyped_names(cls) -> dict[str, str]:
        """One case per untyped aggregation type; the frame kind rotates so each appears at least once."""
        templates = {
            "cumulative": "value_int__cum{}",
            "expanding": "value_int__expanding_{}",
            "rolling": "value_int__{}_rolling_3",
            "time": "value_int__{}_2_day_window",
        }
        # Some frameworks (polars lazy) support std/var/median only on the sized frames.
        sized_only = {"median", "std", "var"}
        untyped = sorted(set(cls.feature_group_class().subtype_universe()) - {"count"})
        frames = [f for f in templates if f in cls.supported_frame_types()]
        sized = [f for f in frames if f in ("rolling", "time")] or frames
        free = [a for a in untyped if a not in sized_only]
        chosen = {a: frames[i % len(frames)] for i, a in enumerate(free)}
        chosen.update({a: sized[i % len(sized)] for i, a in enumerate(a for a in untyped if a in sized_only)})
        return {f"untyped_{a}_{chosen[a]}": templates[chosen[a]].format(a) for a in untyped}

    @classmethod
    def untyped_result_type_ids(cls) -> frozenset[str]:
        return frozenset(cls._untyped_names())

    # -- InputValidationTestMixin configuration ---------------------------------

    @classmethod
    def input_validation_cases(cls) -> dict[str, Any]:
        return {
            # order_by is set because the config path checks it before the in_features count.
            "multi_column_in_features": InputValidationCase(
                "bad_multi",
                {
                    "aggregation_type": "sum",
                    "frame_type": "rolling",
                    "frame_size": 3,
                    "partition_by": ["region"],
                    "order_by": "value_int",
                    "in_features": ["value_int", "value_float"],
                },
                "at most 1",
            ),
            "missing_source_column": InputValidationCase(
                "value_int__sum_rolling_3",
                # order_by is "amount" so it stays present once the source column is dropped.
                {"partition_by": ["region"], "order_by": "amount"},
                "Source column 'value_int' is not present",
                data=typed_data_without(DataOperationsTestDataCreator.typed_data(), "value_int"),
            ),
            # partition_by=[] means one whole-table group; every backend must support it.
            "empty_partition_by": None,
            "missing_partition_by_column": InputValidationCase(
                "value_int__sum_rolling_3",
                {"partition_by": ["no_such_col"], "order_by": "amount"},
                "partition_by 'no_such_col' is not present",
            ),
            "missing_order_by_column": InputValidationCase(
                "value_int__sum_rolling_3",
                {"partition_by": ["region"], "order_by": "no_such_col"},
                "order_by 'no_such_col' is not present",
            ),
        }

    # -- ReservedColumnsTestMixin configuration --------------------------------

    @classmethod
    def reserved_columns_feature_name(cls) -> str:
        return "value_int__sum_rolling_3"

    @classmethod
    def reserved_columns_order_by(cls) -> str | None:
        return "timestamp"

    @classmethod
    def reserved_columns_helper_names(cls) -> set[str]:
        # pandas / polars use "__mloda_rn__" via unique_helper_name; the SQL backends pick
        # "__mloda_rn0__" via pick_helper_column_name. The mask helper runs on masked features only.
        # The polars "__mloda_synth_ts__" time-frame helper is covered in test_cross_framework_time_window_day
        # (the canonical timestamp has a null, which pandas / polars time windows reject).
        return {"__mloda_rn__", "__mloda_rn", "__mloda_rn0__", "__mloda_masked_src__"}

    @classmethod
    def reserved_columns_extra_feature_names(cls) -> tuple[str | tuple[str, dict[str, Any]], ...]:
        return (
            (
                cls.mask_feature_name(),
                {
                    "partition_by": cls.mask_partition_by(),
                    "order_by": cls.mask_order_by(),
                    "mask": ("category", "equal", "X"),
                },
            ),
        )

    # -- MaskTestMixin configuration -------------------------------------------

    @classmethod
    def mask_feature_name(cls) -> str:
        return "value_int__cumsum"

    @classmethod
    def mask_partition_by(cls) -> list[str] | None:
        return ["region"]

    @classmethod
    def mask_order_by(cls) -> str | None:
        return "value_int"

    @classmethod
    def mask_equal_expected(cls) -> list[Any]:
        # category='X' cumsum, partitioned by region, ordered by value_int.
        # Group A sorted: (-5[Y], 0[X], 10[X], 20[Y]) -> masked: (None, 0, 10, None) -> cumsum: None, 0, 10, 10
        # Group B sorted: (30[None], 50[Y], 60[X], None[X]) -> masked: (None, None, 60, None) -> cumsum: None, None, 60, 60
        # Group C sorted: (15[Y], 15[X], 40[Y]) -> masked: (None, 15, None) -> cumsum: None, 15, 15
        # None group: (-10[X]) -> cumsum: -10
        # Map to original row order:
        return [10, None, 0, 10, 60, None, None, 60, None, 15, 15, -10]

    @classmethod
    def mask_multiple_conditions_expected(cls) -> list[Any]:
        # category='X' AND value_int >= 10
        # Group A sorted: (-5[Y], 0[X,<10], 10[X,>=10], 20[Y]) -> masked: (None, None, 10, None) -> cumsum: None, None, 10, 10
        # Group B sorted: (30[None], 50[Y], 60[X,>=10], None[X]) -> masked: (None, None, 60, None) -> cumsum: None, None, 60, 60
        # Group C sorted: (15[Y], 15[X,>=10], 40[Y]) -> masked: (None, 15, None) -> cumsum: None, 15, 15
        # None group: (-10[X,<10]) -> masked: None -> cumsum: None
        return [10, None, None, 10, 60, None, None, 60, None, 15, 15, None]

    @classmethod
    def mask_is_in_expected(cls) -> list[Any]:
        # region is_in ['A', 'C']: within each partition, only rows with matching region pass.
        # Group A: all have region=A (matches) -> normal cumsum: -5, -5, 5, 25
        # Group B: all have region=B (no match) -> all None
        # Group C: all have region=C (matches) -> normal cumsum: 15, 30, 70
        # None group: region=None (no match) -> None
        return [5, -5, -5, 25, None, None, None, None, 15, 30, 70, None]

    @classmethod
    def mask_greater_than_expected(cls) -> list[Any]:
        # value_int > 10
        # Group A sorted: (-5, 0, 10, 20) -> only 20>10 -> masked: (None, None, None, 20) -> cumsum: None, None, None, 20
        # Group B sorted: (30, 50, 60, None) -> 30,50,60 > 10 -> masked: (30, 50, 60, None) -> cumsum: 30, 80, 140, 140
        # Group C sorted: (15, 15, 40) -> all > 10 -> cumsum: 15, 30, 70
        # None group: (-10) -> not > 10 -> None
        return [None, None, None, 20, 140, 80, 30, 140, 15, 30, 70, None]

    @classmethod
    def mask_no_mask_expected(cls) -> list[Any]:
        return list(EXPECTED_CUMSUM)

    # -- SingleValueStdVarTestMixin configuration -------------------------------

    @classmethod
    def single_value_cases(cls) -> dict[str, Any]:
        return SINGLE_VALUE_STD_VAR_FRAME

    @classmethod
    def single_value_feature_name(cls, case: str) -> str:
        return f"val__{case}"

    @classmethod
    def single_value_feature_set(cls, feature_name: str) -> FeatureSet:
        return make_feature_set(feature_name, ["grp"], "ts")

    def single_value_skip_if_unsupported(self, case: str, agg_type: str, feature_name: str) -> None:
        self._skip_if_frame_feature_unsupported(feature_name, ["grp"], "ts")

    # -- NanPolicyTestMixin configuration ---------------------------------------

    @classmethod
    def nan_policy_cases(cls) -> dict[str, Any]:
        return _frame_kind_cases(
            {
                frame_kind: expected_by_agg_type
                for frame_kind, (_, expected_by_agg_type) in NAN_POLICY_FRAME_KINDS.items()
            }
        )

    @classmethod
    def nan_policy_divergent_cases(cls) -> dict[str, Any]:
        return _frame_kind_cases(NAN_DIVERGENT_FRAME_KINDS)

    @classmethod
    def nan_policy_agg_type(cls, case: str) -> str:
        _frame_kind, agg_type = case.split("-", 1)
        return agg_type

    @classmethod
    def nan_policy_feature_name(cls, case: str) -> str:
        frame_kind, agg_type = case.split("-", 1)
        name_template, _expected_by_agg_type = NAN_POLICY_FRAME_KINDS[frame_kind]
        return name_template.format(agg_type=agg_type)

    @classmethod
    def nan_policy_feature_set(cls, feature_name: str) -> FeatureSet:
        return make_feature_set(feature_name, ["grp"], "ts")

    def nan_policy_skip_if_unsupported(self, case: str, agg_type: str, feature_name: str) -> None:
        self._skip_if_frame_feature_unsupported(feature_name, ["grp"], "ts")

    @classmethod
    def reference_calculate(cls, table: pa.Table, features: Any) -> Any:
        from mloda.testing.feature_groups.data_operations.row_preserving.frame_aggregate.reference import (
            reference_frame_aggregate,
        )

        return reference_frame_aggregate(cls.feature_group_class(), table, features)

    ALL_FRAME_TYPES = {"rolling", "time", "cumulative", "expanding"}
    ALL_TIME_UNITS = set(TimeRule.UNITS)

    @classmethod
    def supported_frame_types(cls) -> set[str]:
        """Frame types the suite exercises (all by default). Not read from the Implementation."""
        return cls.ALL_FRAME_TYPES

    @classmethod
    def supported_time_units(cls) -> set[str]:
        """Time-window units the Implementation declares, else its group's; the full set for a stub."""
        impl = cls.implementation_class()
        if isinstance(impl, type) and issubclass(impl, Implementation):
            declared = getattr(impl, "SUPPORTED_TIME_UNITS", None) or getattr(
                impl.feature_group, "SUPPORTED_TIME_UNITS"
            )
            return set(declared)
        return cls.ALL_TIME_UNITS

    @classmethod
    def supports_null_order_in_time_window(cls) -> bool:
        """Whether the framework's time-window primitive tolerates null order_by values.

        Pandas ``groupby().rolling(on=ts)`` and Polars ``rolling_*_by(ts)`` both
        reject NaT/null timestamps in their native time-aware rolling primitives.
        DuckDB and SQLite do not have this limitation. Override to ``False`` to
        skip the null-cutoff cross-framework test for affected backends.
        """
        return True

    @classmethod
    def fixed_length_time_units(cls) -> set[str]:
        """Units a fixed-length rule can run on: the supported ones, plus month and year once ``day`` is supported."""
        units = cls.supported_time_units()
        return units | {"month", "year"} if "day" in units else units

    @classmethod
    def time_rule_rejected_cases(cls) -> frozenset[str]:
        """Ids of ``TIME_RULE_WINDOW_CASES`` the framework refuses with a ValueError naming the column (and zone)."""
        return frozenset()

    @classmethod
    def supports_datetime_min_max_source(cls) -> bool:
        """Whether min/max over a datetime source column is computed; ``False`` expects a ValueError."""
        return True

    @classmethod
    def supports_duration_and_time_columns(cls) -> bool:
        """Whether the framework can hold a duration or time-of-day column."""
        return True

    @classmethod
    def computes_iso_text_time_window(cls) -> bool:
        """Whether ISO 8601 text is a time-window order_by (no timestamp type); ``False`` expects a ValueError."""
        return False

    # -- Rolling tests -------------------------------------------------------

    def test_rolling_sum_window_3(self) -> None:
        """Rolling sum with window size 3, partitioned by region, ordered by value_int."""
        fs = make_feature_set("value_int__sum_rolling_3", ["region"], "value_int")
        result = calculate_with(self.implementation_class(), self.test_data, fs)

        assert isinstance(result, self.get_expected_type())
        assert self.get_row_count(result) == 12

        result_col = self.extract_column(result, "value_int__sum_rolling_3")
        assert result_col == EXPECTED_ROLLING_SUM_3

    def test_rolling_avg_window_2(self) -> None:
        """Rolling avg with window size 2, partitioned by region, ordered by value_int."""
        fs = make_feature_set("value_int__avg_rolling_2", ["region"], "value_int")
        result = calculate_with(self.implementation_class(), self.test_data, fs)

        assert isinstance(result, self.get_expected_type())
        assert self.get_row_count(result) == 12

        result_col = self.extract_column(result, "value_int__avg_rolling_2")
        assert result_col == pytest.approx(EXPECTED_ROLLING_AVG_2, rel=1e-3)

    # -- Cumulative tests ----------------------------------------------------

    def test_cumulative_sum(self) -> None:
        """Cumulative sum, partitioned by region, ordered by value_int."""
        fs = make_feature_set("value_int__cumsum", ["region"], "value_int")
        result = calculate_with(self.implementation_class(), self.test_data, fs)

        assert isinstance(result, self.get_expected_type())
        assert self.get_row_count(result) == 12

        result_col = self.extract_column(result, "value_int__cumsum")
        assert result_col == EXPECTED_CUMSUM

    # -- Expanding tests -----------------------------------------------------

    def test_expanding_avg(self) -> None:
        """Expanding avg, partitioned by region, ordered by value_int."""
        fs = make_feature_set("value_int__expanding_avg", ["region"], "value_int")
        result = calculate_with(self.implementation_class(), self.test_data, fs)

        assert isinstance(result, self.get_expected_type())
        assert self.get_row_count(result) == 12

        result_col = self.extract_column(result, "value_int__expanding_avg")
        assert result_col == pytest.approx(EXPECTED_EXPANDING_AVG, rel=1e-3)

    def test_cumsum_and_expanding_sum_are_the_same_column(self) -> None:
        """cumulative and expanding are aliases: both names compute the same column."""
        impl = self.implementation_class()
        cumsum = calculate_with(impl, self.test_data, make_feature_set("value_int__cumsum", ["region"], "value_int"))
        expanding = calculate_with(
            impl, self.test_data, make_feature_set("value_int__expanding_sum", ["region"], "value_int")
        )

        cumsum_col = self.extract_column(cumsum, "value_int__cumsum")
        expanding_col = self.extract_column(expanding, "value_int__expanding_sum")
        assert cumsum_col == pytest.approx(expanding_col, nan_ok=True)

    # -- Time window support tests -------------------------------------------

    def test_time_frame_match_rejected_when_unsupported(self) -> None:
        """Frameworks that do not support time frames must reject them when the framework is checked."""
        if "time" in self.supported_frame_types():
            pytest.skip("This framework supports time frames")

        options = Options(context={"partition_by": ["region"], "order_by": "timestamp"})
        framework = self.compute_framework_class()
        assert not self.feature_group_class().supports_compute_framework(
            "value_int__avg_7_day_window", options, framework
        )

    def test_time_frame_config_rejected_when_unsupported(self) -> None:
        """Config-based time frame features must be rejected when unsupported."""
        if "time" in self.supported_frame_types():
            pytest.skip("This framework supports time frames")

        options = Options(
            context={
                "aggregation_type": "sum",
                "frame_type": "time",
                "frame_size": 2,
                "frame_unit": "day",
                "partition_by": ["region"],
                "order_by": "timestamp",
            }
        )
        framework = self.compute_framework_class()
        assert not self.feature_group_class().supports_compute_framework("my_time_sum", options, framework)

    @pytest.mark.parametrize(
        "data_type, values, arrow_type_name, kind",
        [
            pytest.param(DataType.INT64, [s * 10**6 for s in _EPOCH_SECONDS], None, "number", id="epoch_int"),
            pytest.param(DataType.DOUBLE, [float(s) for s in _EPOCH_SECONDS], None, "number", id="float"),
            pytest.param(DataType.BOOLEAN, [False, True, True], None, "boolean", id="bool"),
            pytest.param(DataType.INT64, [0, 10**6, 10**11], "duration", "duration", id="duration"),
            pytest.param(DataType.INT64, [0, 10**6, 10**10], "time64", "time of day", id="time_of_day"),
        ],
    )
    def test_time_window_rejects_a_non_temporal_order_by(
        self, data_type: DataType, values: list[Any], arrow_type_name: str | None, kind: str
    ) -> None:
        """A time window over an order_by that is no point in time raises a ValueError naming column and kind."""
        if "time" not in self.supported_frame_types():
            pytest.skip("This framework does not support time frames")
        if kind in ("duration", "time of day") and not self.supports_duration_and_time_columns():
            pytest.skip(f"This framework cannot hold a {kind} column")

        table = TypedTestData(
            {
                "region": (DataType.STRING, ["A"] * 3),
                "ts": (data_type, values),
                "value": (DataType.INT64, [1, 10, 100]),
            }
        )
        arrow_types = None
        if arrow_type_name is not None:
            require_pyarrow()
            import pyarrow as pa

            arrow_types = {"ts": getattr(pa, arrow_type_name)("us")}
        data = self.create_test_data(table, arrow_types)
        fs = make_feature_set("value__sum_1_day_window", ["region"], "ts")

        hint = r"\. Cast epoch numbers to a timestamp first\." if kind == "number" else r"\."
        with pytest.raises(ValueError, match=f"order_by column 'ts' must be a timestamp or a date; got {kind}{hint}$"):
            calculate_with(self.implementation_class(), data, fs)

    def test_time_window_over_a_text_order_by(self) -> None:
        """A text order_by raises a ValueError, except where ISO 8601 text is how timestamps are held."""
        if "time" not in self.supported_frame_types():
            pytest.skip("This framework does not support time frames")

        stamps = [datetime.fromtimestamp(s, tz=timezone.utc).isoformat() for s in _EPOCH_SECONDS]
        table = TypedTestData(
            {
                "region": (DataType.STRING, ["A"] * 3),
                "ts": (DataType.STRING, stamps),
                "value": (DataType.INT64, [1, 10, 100]),
            }
        )
        data = self.create_test_data(table)
        fs = make_feature_set("value__sum_1_day_window", ["region"], "ts")

        if self.computes_iso_text_time_window():
            result = calculate_with(self.implementation_class(), data, fs)
            assert self.extract_column(result, "value__sum_1_day_window") == [1, 11, 100]
            return

        with pytest.raises(ValueError, match="order_by column 'ts' must be a timestamp or a date; got text"):
            calculate_with(self.implementation_class(), data, fs)

    # -- Calendar-accurate time window tests ----------------------------------

    def test_month_window_handles_variable_length_months(self) -> None:
        """A 1-month window should use calendar months, not a fixed 30-day offset."""
        if "time" not in self.supported_frame_types():
            pytest.skip("This framework does not support time frames")
        if "month" not in self.supported_time_units():
            pytest.skip("This framework does not support month time units")

        table = TypedTestData(
            {
                "region": (DataType.STRING, ["A", "A", "A"]),
                "ts": (
                    DataType.TIMESTAMP_MICROS_TZ,
                    [
                        datetime(2023, 1, 1, tzinfo=timezone.utc),
                        datetime(2023, 1, 31, tzinfo=timezone.utc),
                        datetime(2023, 3, 1, tzinfo=timezone.utc),
                    ],
                ),
                "value": (DataType.INT64, [10, 20, 30]),
            }
        )
        data = self.create_test_data(table)
        feature = Feature(
            "monthly_sum",
            options=Options(
                context={
                    "aggregation_type": "sum",
                    "frame_type": "time",
                    "frame_size": 1,
                    "frame_unit": "month",
                    "in_features": "value",
                    "partition_by": ["region"],
                    "order_by": "ts",
                }
            ),
        )
        fs = FeatureSet()
        fs.add(feature)

        result = calculate_with(self.implementation_class(), data, fs)
        col = self.extract_column(result, "monthly_sum")

        # Row 0 (Jan 1): window [Jan 1] => 10
        # Row 1 (Jan 31): 1 month back = Dec 31. Jan 1 > Dec 31, so window [10, 20] => 30
        # Row 2 (Mar 1): 1 month back = Feb 1. Jan 31 < Feb 1, so window [30] => 30
        assert col == [10, 30, 30]

    def test_year_window_handles_leap_year(self) -> None:
        """A 1-year window should use calendar years, not a fixed 365-day offset."""
        if "time" not in self.supported_frame_types():
            pytest.skip("This framework does not support time frames")
        if "year" not in self.supported_time_units():
            pytest.skip("This framework does not support year time units")

        table = TypedTestData(
            {
                "region": (DataType.STRING, ["A", "A", "A"]),
                "ts": (
                    DataType.TIMESTAMP_MICROS_TZ,
                    [
                        datetime(2024, 1, 1, tzinfo=timezone.utc),
                        datetime(2024, 12, 31, tzinfo=timezone.utc),
                        datetime(2025, 1, 1, tzinfo=timezone.utc),
                    ],
                ),
                "value": (DataType.INT64, [10, 20, 30]),
            }
        )
        data = self.create_test_data(table)
        feature = Feature(
            "yearly_sum",
            options=Options(
                context={
                    "aggregation_type": "sum",
                    "frame_type": "time",
                    "frame_size": 1,
                    "frame_unit": "year",
                    "in_features": "value",
                    "partition_by": ["region"],
                    "order_by": "ts",
                }
            ),
        )
        fs = FeatureSet()
        fs.add(feature)

        result = calculate_with(self.implementation_class(), data, fs)
        col = self.extract_column(result, "yearly_sum")

        # Row 0 (2024-01-01): window [10] => 10
        # Row 1 (2024-12-31): 1 year back = 2023-12-31. 2024-01-01 > 2023-12-31, so [10, 20] => 30
        # Row 2 (2025-01-01): 1 year back = 2024-01-01. 2024-01-01 is not > 2024-01-01, so [20, 30] => 50
        assert col == [10, 30, 50]

    @pytest.mark.parametrize("case", TIME_RULE_WINDOW_CASES, ids=lambda c: c.id)
    def test_time_window_follows_core_time_rule(self, case: WindowCase) -> None:
        """A time window matches the reference, which follows core's time rule; declared and rule-raising cases raise."""
        if "time" not in self.supported_frame_types():
            pytest.skip("This framework does not support time frames")
        if case.unit not in self.supported_time_units() and (
            case.rule.clock(case.unit) != "elapsed" or case.unit not in self.fixed_length_time_units()
        ):
            pytest.skip(f"This framework does not support {case.unit} time units")

        table = time_rule_case_table(case)
        feature_name = f"value__sum_{case.size}_{case.unit}_window"
        group = {TimeRule.OPTION_KEY: case.rule.as_option()} if case.rule != DEFAULT_TIME_RULE else {}
        fs = feature_set_for(feature_name, Options(group=group, context={"partition_by": ["region"], "order_by": "ts"}))

        if case.id in self.time_rule_rejected_cases():
            with pytest.raises(ValueError) as exc:
                calculate_with(self.implementation_class(), self.create_test_data(table), fs)
            assert "'ts'" in str(exc.value)
            if case.zone is not None:
                assert case.zone in str(exc.value)
            # A wall-clock span with no fixed length is refused first, by the unfixed-window error, which names no knob.
            unfixed = case.id in calendar_zone_case_ids() and "wall clock" in str(exc.value)
            if case.id in time_rule_knob_case_ids(frozenset(TimeRule.KNOBS)) and not unfixed:
                assert _case_knobs_in_effect(case)[0] in str(exc.value)
            return

        if case.members is None:
            with pytest.raises(ValueError) as exc:
                calculate_with(self.implementation_class(), self.create_test_data(table), fs)
            assert "'ts'" in str(exc.value)
            knobs = _case_knobs_in_effect(case)
            if knobs:
                assert knobs[0] in str(exc.value)
            else:
                assert case.zone is not None
                assert case.zone in str(exc.value)
                assert "outside the supported range" in str(exc.value)
            return

        data = self.create_test_data(table)
        ts_before = self.extract_column(data, "ts")
        result = calculate_with(self.implementation_class(), data, fs)
        ref = self.reference_calculate(arrow_table_of(table), fs)
        assert self.extract_column(result, feature_name) == _extract_column(ref, feature_name)
        assert self.extract_column(result, "ts") == ts_before

    def test_time_rule_rejected_cases_name_known_cases(self) -> None:
        """The rejected-case hook lists only ids of ``TIME_RULE_WINDOW_CASES``."""
        assert self.time_rule_rejected_cases() <= {c.id for c in TIME_RULE_WINDOW_CASES}

    # -- Mask tests -----------------------------------------------------------

    def test_mask_cumsum_equal(self) -> None:
        """Cumulative sum of value_int where category='X', partitioned by region, ordered by value_int."""
        fs = make_feature_set("value_int__cumsum", ["region"], "value_int", mask=("category", "equal", "X"))
        result = calculate_with(self.implementation_class(), self.test_data, fs)

        assert isinstance(result, self.get_expected_type())
        assert self.get_row_count(result) == 12

        result_col = self.extract_column(result, "value_int__cumsum")
        # Group A sorted by value_int: (-5, 0, 10, 20) = rows (1, 2, 0, 3)
        #   Masked: (null[Y], 0[X], 10[X], null[Y]) -> cumsum: null, 0, 10, 10
        # Group B sorted: (30, 50, 60, None) = rows (6, 5, 7, 4)
        #   Masked: (null[None], null[Y], 60[X], null[X,val=None]) -> cumsum: null, null, 60, 60
        # Group C sorted: (15, 15, 40) = rows (8, 9, 10)
        #   Masked: (null[Y], 15[X], null[Y]) -> cumsum: null, 15, 15
        # None group: (-10) = row 11 -> cumsum: -10
        expected = [10, None, 0, 10, 60, None, None, 60, None, 15, 15, -10]
        assert_values_with_nulls(result_col, expected, nan_is_null=True, approx=True)

    def test_mask_rolling_sum_equal(self) -> None:
        """Rolling sum (window 3) where category='X', partitioned by region, ordered by value_int."""
        fs = make_feature_set("value_int__sum_rolling_3", ["region"], "value_int", mask=("category", "equal", "X"))
        result = calculate_with(self.implementation_class(), self.test_data, fs)

        assert self.get_row_count(result) == 12

        result_col = self.extract_column(result, "value_int__sum_rolling_3")
        # Group A sorted by value_int: (-5, 0, 10, 20) = rows (1, 2, 0, 3)
        #   Masked: (null, 0, 10, null) -> rolling_3 sum: null, 0, 10, 10
        # Group B sorted: (30, 50, 60, None) = rows (6, 5, 7, 4)
        #   Masked: (null, null, 60, null) -> rolling_3 sum: null, null, 60, 60
        # Group C sorted: (15, 15, 40) = rows (8, 9, 10)
        #   Masked: (null, 15, null) -> rolling_3 sum: null, 15, 15
        # None group: (-10) = row 11 -> -10
        expected = [10, None, 0, 10, 60, None, None, 60, None, 15, 15, -10]
        assert_values_with_nulls(result_col, expected, nan_is_null=True, approx=True)

    # -- Cross-framework comparison ------------------------------------------

    # -- Cross-framework parity across partition_by=["region"] and partition_by=[] ----

    @pytest.mark.parametrize("partition_by", [["region"], []], ids=["region", "global"])
    def test_cross_framework_rolling_sum(self, partition_by: list[str]) -> None:
        """Rolling sum must match reference, whole-table (partition_by=[]) included."""
        self._compare_with_reference("value_int__sum_rolling_3", partition_by=partition_by, order_by="value_int")

    @pytest.mark.parametrize("partition_by", [["region"], []], ids=["region", "global"])
    def test_cross_framework_cumsum(self, partition_by: list[str]) -> None:
        """Cumulative sum must match reference, whole-table (partition_by=[]) included."""
        self._compare_with_reference("value_int__cumsum", partition_by=partition_by, order_by="value_int")

    @pytest.mark.parametrize("feature_name", ["value_int__sum_rolling_3", "value_int__cumsum"])
    @pytest.mark.parametrize("order_by", ["value_int", "timestamp"])
    @pytest.mark.parametrize("partition_by", [["region"], []], ids=["region", "global"])
    def test_cross_framework_mask_order_by(self, partition_by: list[str], order_by: str, feature_name: str) -> None:
        """Masked frame must match reference and leave the source column untouched, whole-table included."""
        self._compare_with_reference(
            feature_name,
            partition_by=partition_by,
            order_by=order_by,
            passthrough_cols=("value_int",),
            mask=("category", "equal", "X"),
        )

    @pytest.mark.parametrize("partition_by", [["region"], []], ids=["region", "global"])
    def test_cross_framework_expanding_avg(self, partition_by: list[str]) -> None:
        """Expanding avg must match reference, whole-table (partition_by=[]) included."""
        self._compare_with_reference(
            "value_int__expanding_avg", partition_by=partition_by, order_by="value_int", use_approx=True
        )

    @pytest.mark.parametrize("partition_by", [["region"], []], ids=["region", "global"])
    def test_cross_framework_rolling_avg(self, partition_by: list[str]) -> None:
        """Rolling avg must match reference, whole-table (partition_by=[]) included."""
        self._compare_with_reference(
            "value_int__avg_rolling_2", partition_by=partition_by, order_by="value_int", use_approx=True
        )

    @pytest.mark.parametrize("agg_type", ["std", "var"])
    @pytest.mark.parametrize("partition_by", [["region"], []], ids=["region", "global"])
    def test_cross_framework_cumulative_std_var(self, partition_by: list[str], agg_type: str) -> None:
        """Cumulative std/var must match reference, whole-table (partition_by=[]) included."""
        feature_name = f"value_int__cum{agg_type}"
        self._skip_if_frame_feature_unsupported(feature_name, partition_by, "value_int")
        self._compare_with_reference(feature_name, partition_by=partition_by, order_by="value_int", use_approx=True)

    def test_match_accepts_empty_partition_by(self) -> None:
        options = Options(context={"partition_by": [], "order_by": "value_int"})
        assert self.feature_group_class().match_feature_group_criteria("value_int__cumsum", options)

    @pytest.mark.parametrize("partition_by", [["region"], []], ids=["region", "global"])
    def test_cross_framework_time_window_day(self, partition_by: list[str]) -> None:
        """A 3-day time window must match the reference on integer sums.

        Regions interleave (A/B/A/B/A) so partition_by=[] is not indistinguishable
        from partition_by=["region"]: the global window can span both regions.
        A user column named like the polars time-frame helper must come back unchanged.
        """
        table = TypedTestData(
            {
                "region": (DataType.STRING, ["A", "B", "A", "B", "A"]),
                "ts": (
                    DataType.TIMESTAMP_MICROS_TZ,
                    [
                        datetime(2023, 1, 1, tzinfo=timezone.utc),
                        datetime(2023, 1, 3, tzinfo=timezone.utc),
                        datetime(2023, 1, 5, tzinfo=timezone.utc),
                        datetime(2023, 1, 7, tzinfo=timezone.utc),
                        datetime(2023, 1, 10, tzinfo=timezone.utc),
                    ],
                ),
                "value": (DataType.INT64, [10, 20, 30, 40, 50]),
                "__mloda_synth_ts__": (DataType.INT64, [1000, 1001, 1002, 1003, 1004]),
            }
        )
        data = self.create_test_data(table)
        feature_name = "value__sum_3_day_window"
        feature = Feature(
            feature_name,
            options=Options(context={"partition_by": partition_by, "order_by": "ts"}),
        )
        fs = FeatureSet()
        fs.add(feature)

        result = calculate_with(self.implementation_class(), data, fs)

        assert self.get_row_count(result) == 5
        result_col = self.extract_column(result, feature_name)
        assert [int(v) for v in self.extract_column(result, "__mloda_synth_ts__")] == [1000, 1001, 1002, 1003, 1004]
        ref = self.reference_calculate(arrow_table_of(table), fs)
        ref_col = _extract_column(ref, feature_name)
        assert result_col == ref_col

    def test_cross_framework_time_window_week(self) -> None:
        """A 1-week time window must match the reference on integer sums."""
        table = TypedTestData(
            {
                "region": (DataType.STRING, ["A", "A", "A", "A"]),
                "ts": (
                    DataType.TIMESTAMP_MICROS_TZ,
                    [
                        datetime(2023, 1, 1, tzinfo=timezone.utc),
                        datetime(2023, 1, 8, tzinfo=timezone.utc),
                        datetime(2023, 1, 15, tzinfo=timezone.utc),
                        datetime(2023, 1, 22, tzinfo=timezone.utc),
                    ],
                ),
                "value": (DataType.INT64, [1, 2, 3, 4]),
            }
        )
        data = self.create_test_data(table)
        feature_name = "value__sum_1_week_window"
        feature = Feature(
            feature_name,
            options=Options(context={"partition_by": ["region"], "order_by": "ts"}),
        )
        fs = FeatureSet()
        fs.add(feature)

        result = calculate_with(self.implementation_class(), data, fs)
        ref = self.reference_calculate(arrow_table_of(table), fs)

        result_col = self.extract_column(result, feature_name)
        ref_col = _extract_column(ref, feature_name)
        assert result_col == ref_col

    def test_cross_framework_time_window_month(self) -> None:
        """A 1-month time window must match the reference on integer sums."""
        if "month" not in self.supported_time_units():
            pytest.skip("This framework does not support month time units")
        table = TypedTestData(
            {
                "region": (DataType.STRING, ["A", "A", "A", "A"]),
                "ts": (
                    DataType.TIMESTAMP_MICROS_TZ,
                    [
                        datetime(2023, 1, 1, tzinfo=timezone.utc),
                        datetime(2023, 1, 31, tzinfo=timezone.utc),
                        datetime(2023, 3, 1, tzinfo=timezone.utc),
                        datetime(2023, 4, 30, tzinfo=timezone.utc),
                    ],
                ),
                "value": (DataType.INT64, [10, 20, 30, 40]),
            }
        )
        data = self.create_test_data(table)
        feature_name = "value__sum_1_month_window"
        feature = Feature(
            feature_name,
            options=Options(context={"partition_by": ["region"], "order_by": "ts"}),
        )
        fs = FeatureSet()
        fs.add(feature)

        result = calculate_with(self.implementation_class(), data, fs)
        ref = self.reference_calculate(arrow_table_of(table), fs)

        result_col = self.extract_column(result, feature_name)
        ref_col = _extract_column(ref, feature_name)
        assert result_col == ref_col

    def test_cross_framework_time_window_year(self) -> None:
        """A 1-year time window must match the reference on integer sums."""
        if "year" not in self.supported_time_units():
            pytest.skip("This framework does not support year time units")
        table = TypedTestData(
            {
                "region": (DataType.STRING, ["A", "A", "A", "A"]),
                "ts": (
                    DataType.TIMESTAMP_MICROS_TZ,
                    [
                        datetime(2023, 1, 1, tzinfo=timezone.utc),
                        datetime(2023, 6, 1, tzinfo=timezone.utc),
                        datetime(2024, 1, 1, tzinfo=timezone.utc),
                        datetime(2025, 1, 1, tzinfo=timezone.utc),
                    ],
                ),
                "value": (DataType.INT64, [100, 200, 300, 400]),
            }
        )
        data = self.create_test_data(table)
        feature_name = "value__sum_1_year_window"
        feature = Feature(
            feature_name,
            options=Options(context={"partition_by": ["region"], "order_by": "ts"}),
        )
        fs = FeatureSet()
        fs.add(feature)

        result = calculate_with(self.implementation_class(), data, fs)
        ref = self.reference_calculate(arrow_table_of(table), fs)

        result_col = self.extract_column(result, feature_name)
        ref_col = _extract_column(ref, feature_name)
        assert result_col == ref_col

    def test_cross_framework_time_window_with_same_ts_peers(self) -> None:
        """Same-timestamp peers must match the reference (positional / stable-sort order).

        The reference uses ``rows[:pos+1]`` semantics: a peer at the same ts but
        later physical position is NOT in the current row's window. SQL RANGE
        windows and ``polars.rolling_*_by`` natively include all peers, which
        diverges from the reference; backends must compensate. See known-divergences.md.
        """
        table = TypedTestData(
            {
                "region": (DataType.STRING, ["A", "A", "A"]),
                "ts": (
                    DataType.TIMESTAMP_MICROS_TZ,
                    [
                        datetime(2023, 1, 1, tzinfo=timezone.utc),
                        datetime(2023, 1, 1, tzinfo=timezone.utc),
                        datetime(2023, 1, 6, tzinfo=timezone.utc),
                    ],
                ),
                "value": (DataType.INT64, [10, 20, 30]),
            }
        )
        data = self.create_test_data(table)
        feature_name = "value__sum_3_day_window"
        feature = Feature(
            feature_name,
            options=Options(context={"partition_by": ["region"], "order_by": "ts"}),
        )
        fs = FeatureSet()
        fs.add(feature)

        result = calculate_with(self.implementation_class(), data, fs)
        ref = self.reference_calculate(arrow_table_of(table), fs)

        result_col = self.extract_column(result, feature_name)
        ref_col = _extract_column(ref, feature_name)
        assert result_col == ref_col

    def test_cross_framework_time_window_with_null_cutoff(self) -> None:
        """A row whose order_by is NULL should aggregate to its own source value (reference parity)."""
        if "time" not in self.supported_frame_types():
            pytest.skip("This framework does not support time frames")
        if not self.supports_null_order_in_time_window():
            pytest.skip("Native time-window primitive rejects null order_by")

        table = TypedTestData(
            {
                "region": (DataType.STRING, ["A", "A", "A"]),
                "ts": (
                    DataType.TIMESTAMP_MICROS_TZ,
                    [
                        datetime(2023, 1, 1, tzinfo=timezone.utc),
                        None,
                        datetime(2023, 1, 10, tzinfo=timezone.utc),
                    ],
                ),
                "value": (DataType.INT64, [10, 99, 30]),
            }
        )
        data = self.create_test_data(table)
        feature_name = "value__sum_3_day_window"
        feature = Feature(
            feature_name,
            options=Options(context={"partition_by": ["region"], "order_by": "ts"}),
        )
        fs = FeatureSet()
        fs.add(feature)

        result = calculate_with(self.implementation_class(), data, fs)
        ref = self.reference_calculate(arrow_table_of(table), fs)

        result_col = self.extract_column(result, feature_name)
        ref_col = _extract_column(ref, feature_name)
        assert result_col == ref_col

    @pytest.mark.parametrize("partition_by", [["region"], []], ids=["region", "global"])
    @pytest.mark.parametrize("mask", [None, ("category", "equal", "X")], ids=["no_mask", "mask"])
    @pytest.mark.parametrize("agg_type", ["count", "min", "max"])
    def test_cross_framework_time_window_source_equals_order_with_mask(
        self, partition_by: list[str], mask: tuple[str, str, str] | None, agg_type: str
    ) -> None:
        """A time window with source column == order_by, masked or not, must match the reference."""
        if "time" not in self.supported_frame_types():
            pytest.skip("This framework does not support time frames")

        # Interleaved regions and mixed categories, so the mask changes counts both per region and globally.
        table = TypedTestData(
            {
                "region": (DataType.STRING, ["A", "B", "A", "B", "A"]),
                "ts": (
                    DataType.TIMESTAMP_MICROS_TZ,
                    [datetime(2023, 1, d, tzinfo=timezone.utc) for d in (1, 3, 5, 7, 10)],
                ),
                "category": (DataType.STRING, ["X", "Y", "X", "X", "Y"]),
            }
        )
        data = self.create_test_data(table)
        feature_name = f"ts__{agg_type}_3_day_window"
        fs = make_feature_set(feature_name, partition_by=partition_by, order_by="ts", mask=mask)

        if agg_type != "count" and not self.supports_datetime_min_max_source():
            with pytest.raises(ValueError, match=r"datetime.*ts|ts.*datetime"):
                calculate_with(self.implementation_class(), data, fs)
            return

        result = calculate_with(self.implementation_class(), data, fs)
        ref = self.reference_calculate(arrow_table_of(table), fs)

        assert self.extract_column(result, feature_name) == _extract_column(ref, feature_name)
        assert self.extract_column(result, "ts") == _extract_column(ref, "ts")

    @pytest.mark.parametrize(
        "table, mask_spec",
        [
            pytest.param(
                TypedTestData(
                    {
                        "region": (DataType.STRING, ["A"] * 5),
                        "ts": (
                            DataType.TIMESTAMP_MICROS_TZ,
                            [datetime(2023, 1, d, tzinfo=timezone.utc) for d in (1, 3, 5, 7, 10)],
                        ),
                        "category": (DataType.STRING, ["X", "Y", "X", "X", "Y"]),
                        "value": (DataType.INT64, [10, 20, 30, 40, 50]),
                    }
                ),
                ("category", "equal", "X"),
                id="category_equal",
            ),
            pytest.param(
                TypedTestData(
                    {
                        "region": (DataType.STRING, ["A"] * 5),
                        "ts": (
                            DataType.TIMESTAMP_MICROS_TZ,
                            [datetime(2023, 1, d, tzinfo=timezone.utc) for d in (1, 3, 5, 7, 10)],
                        ),
                        # Every left-open 3-day window keeps exactly one passing row (row0, row0, row2, row2, row4),
                        # so a wrongly-passing NaN (row1) or null (row3) widens the window instead
                        # of leaving it empty, which would hit an unrelated fully-masked-window case.
                        "metric": (DataType.DOUBLE, [20.0, float("nan"), 20.0, None, 20.0]),
                        "value": (DataType.INT64, [10, 20, 30, 40, 50]),
                    }
                ),
                ("metric", "greater_equal", 15.0),
                id="metric_greater_equal_with_missing",
            ),
            # Only row 2 passes the mask (category "X"); the 3-day windows of
            # rows 0, 1 and 4 hold no passing row, so those windows must aggregate to null.
            pytest.param(
                TypedTestData(
                    {
                        "region": (DataType.STRING, ["A"] * 5),
                        "ts": (
                            DataType.TIMESTAMP_MICROS_TZ,
                            [datetime(2023, 1, d, tzinfo=timezone.utc) for d in (1, 3, 5, 7, 10)],
                        ),
                        "category": (DataType.STRING, ["Y", "Y", "X", "Y", "Y"]),
                        "value": (DataType.INT64, [10, 20, 30, 40, 50]),
                    }
                ),
                ("category", "equal", "X"),
                id="fully_masked_window",
            ),
        ],
    )
    @pytest.mark.parametrize("agg_type", ["sum", "avg", "min", "max", "count"])
    @pytest.mark.parametrize("partition_by", [["region"], []], ids=["region", "global"])
    def test_cross_framework_time_window_with_mask(
        self, table: TypedTestData, mask_spec: tuple[Any, ...], agg_type: str, partition_by: list[str]
    ) -> None:
        """A masked time window must match the reference, whole-table (partition_by=[]) included."""
        if "time" not in self.supported_frame_types():
            pytest.skip("This framework does not support time frames")

        data = self.create_test_data(table)
        feature_name = f"value__{agg_type}_3_day_window"
        fs = make_feature_set(
            feature_name,
            partition_by=partition_by,
            order_by="ts",
            mask=mask_spec,
        )

        result = calculate_with(self.implementation_class(), data, fs)
        ref = self.reference_calculate(arrow_table_of(table), fs)

        result_col = self.extract_column(result, feature_name)
        ref_col = _extract_column(ref, feature_name)
        assert result_col == ref_col
        assert self.extract_column(result, "value") == _extract_column(ref, "value")

    # -- Edge case tests -----------------------------------------------------

    def test_rolling_window_size_1(self) -> None:
        """Rolling with window_size=1 should return the value itself."""
        fs = make_feature_set("value_int__sum_rolling_1", ["region"], "value_int")
        result = calculate_with(self.implementation_class(), self.test_data, fs)

        assert self.get_row_count(result) == 12

        result_col = self.extract_column(result, "value_int__sum_rolling_1")
        # Window of 1 means each value is its own window, so the sum equals the original value.
        # Original row order: [10, -5, 0, 20, None, 50, 30, 60, 15, 15, 40, -10]
        # Nulls in sum_rolling_1 should produce None (or NaN in Pandas).
        expected = [10, -5, 0, 20, None, 50, 30, 60, 15, 15, 40, -10]
        assert_values_with_nulls(result_col, expected, nan_is_null=True, approx=True)

    def test_all_null_values_returns_null(self) -> None:
        """When all values in the source column are null, results should be null."""
        require_pyarrow()
        import pyarrow as pa

        all_null_table = TypedTestData(
            {"region": (DataType.STRING, ["A", "A", "A"]), "value_int": (DataType.INT64, [None, None, None])}
        )
        data = self.create_test_data(all_null_table, {"value_int": pa.null()})  # null type, no DataType
        fs = make_feature_set("value_int__cumsum", ["region"], "value_int")
        result = calculate_with(self.implementation_class(), data, fs)

        assert self.get_row_count(result) == 3
        result_col = self.extract_column(result, "value_int__cumsum")
        for i, val in enumerate(result_col):
            assert is_null(val), f"row {i}: expected null, got {val}"

    def test_window_larger_than_partition(self) -> None:
        """Rolling window larger than partition should include all rows in the partition."""
        fs = make_feature_set("value_int__sum_rolling_100", ["region"], "value_int")
        result = calculate_with(self.implementation_class(), self.test_data, fs)

        assert self.get_row_count(result) == 12

        result_col = self.extract_column(result, "value_int__sum_rolling_100")
        # With window 100, each row sees all preceding rows in its partition.
        # This is equivalent to cumulative sum.
        assert result_col == EXPECTED_CUMSUM

    def test_multiple_null_order_by_values(self) -> None:
        """Two or more null order_by values must not crash during sorting."""
        table = TypedTestData(
            {
                "region": (DataType.STRING, ["A", "A", "A", "A"]),
                "ts": (DataType.INT64, [None, 1, None, 2]),
                "value": (DataType.INT64, [100, 10, 200, 20]),
            }
        )
        data = self.create_test_data(table)
        fs = make_feature_set("value__cumsum", ["region"], "ts")
        result = calculate_with(self.implementation_class(), data, fs)

        result_col = self.extract_column(result, "value__cumsum")

        # Sorted order: ts=1 (10), ts=2 (20), ts=None (100), ts=None (200)
        # Cumsum:        10,       30,          130,            330
        # Map back to original positions: row1->10, row3->30, nulls get 130 and 330
        assert result_col[1] == 10
        assert result_col[3] == 30
        assert set([result_col[0], result_col[2]]) == {130, 330}

    # -- Option-based config tests -------------------------------------------

    def test_option_based_rolling_sum(self) -> None:
        """Option-based configuration (not string pattern) produces the same result."""
        feature = Feature(
            "my_rolling_sum",
            options=Options(
                context={
                    "aggregation_type": "sum",
                    "frame_type": "rolling",
                    "frame_size": 3,
                    "in_features": "value_int",
                    "partition_by": ["region"],
                    "order_by": "value_int",
                }
            ),
        )
        fs = FeatureSet()
        fs.add(feature)
        result = calculate_with(self.implementation_class(), self.test_data, fs)

        result_col = self.extract_column(result, "my_rolling_sum")
        assert result_col == EXPECTED_ROLLING_SUM_3

    def test_unsupported_frame_type_raises(self) -> None:
        """Config with an invalid frame_type should be rejected at match time."""
        options = Options(
            context={
                "aggregation_type": "sum",
                "frame_type": "evil_frame",
                "frame_size": 3,
                "in_features": "value_int",
                "partition_by": ["region"],
                "order_by": "value_int",
            }
        )
        assert not self.feature_group_class().match_feature_group_criteria("bad_frame", options)

    # -- Tier 3: Partition / order_by null tests ------------------------------

    def test_null_partition_key(self) -> None:
        """Null in partition_by forms its own group. Row 11 has region=None."""
        fs = make_feature_set("value_int__cumsum", ["region"], "value_int")
        result = calculate_with(self.implementation_class(), self.test_data, fs)

        result_col = self.extract_column(result, "value_int__cumsum")
        # Row 11: region=None, value_int=-10. Only member of its group.
        # cumsum of a single value = that value.
        assert result_col[11] == -10

    def test_multi_key_partition_rolling(self) -> None:
        """Rolling sum partitioned by [region, category] produces correct sub-groups."""
        fs = make_feature_set("value_int__sum_rolling_3", ["region", "category"], "value_int")
        result = calculate_with(self.implementation_class(), self.test_data, fs)

        result_col = self.extract_column(result, "value_int__sum_rolling_3")
        # Group A/X: values [10, 0] sorted by value_int -> [0, 10]
        #   row 2 (val 0, pos 0): window=[0] -> 0
        #   row 0 (val 10, pos 1): window=[0, 10] -> 10
        assert result_col[2] == 0
        assert result_col[0] == 10

    def test_null_order_by_key(self) -> None:
        """Null in order_by column should sort last (nulls last)."""
        table = TypedTestData(
            {
                "region": (DataType.STRING, ["A", "A", "A"]),
                "ts": (DataType.INT64, [None, 1, 2]),
                "value": (DataType.INT64, [100, 10, 20]),
            }
        )
        data = self.create_test_data(table)
        fs = make_feature_set("value__cumsum", ["region"], "ts")
        result = calculate_with(self.implementation_class(), data, fs)

        result_col = self.extract_column(result, "value__cumsum")
        # Sorted by ts: 1->10, 2->20, None->100
        # cumsum: 10, 30, 130
        # Map back: row 0 (ts=None) -> 130, row 1 (ts=1) -> 10, row 2 (ts=2) -> 30
        assert result_col[1] == 10
        assert result_col[2] == 30
        assert result_col[0] == 130

    def test_nan_orders_before_none(self) -> None:
        """order_by [None, NaN, 1.0]: the reference puts NaN before None in the cumulative frame."""
        table = TypedTestData(
            {
                "g": (DataType.STRING, ["a", "a", "a"]),
                "o": (DataType.DOUBLE, [None, float("nan"), 1.0]),
                "v": (DataType.INT64, [10, 20, 30]),
            }
        )
        feature_name = "v__cumsum"
        self._skip_if_frame_feature_unsupported(feature_name, ["g"], "o")
        fs = make_feature_set(feature_name, ["g"], "o")

        self._assert_nan_case(table, fs, feature_name, [60, 50, 30], [40, 60, 30])

    # No ``supported_agg_types`` exists on this base, so a feature's support is probed
    # directly via ``match_feature_group_criteria`` / ``supports_compute_framework``.
    def _skip_if_frame_feature_unsupported(self, feature_name: str, partition_by: list[str], order_by: str) -> None:
        options = Options(context={"partition_by": partition_by, "order_by": order_by})
        backend = self.feature_group_class()
        if not backend.match_feature_group_criteria(feature_name, options):
            pytest.skip(f"{feature_name} not supported by this framework")
        framework = self.compute_framework_class()
        if not backend.supports_compute_framework(feature_name, options, framework):
            pytest.skip(f"{feature_name} not supported by this framework")

    # -- Row-order preservation ------------------------------------------------

    def test_row_order_preserved(self) -> None:
        """Original columns must remain in input row order after frame aggregate.

        PyArrow parity: DuckDB and Pandas sort by order_by for the frame
        window; the ROW_NUMBER + restore pattern must return rows in
        input order.

        Compares (value_int, category) tuples to detect tied-row swaps
        (rows 8 and 9 both have value_int=15).
        """
        fs = make_feature_set("value_int__sum_rolling_3", ["region"], "value_int")
        result = calculate_with(self.implementation_class(), self.test_data, fs)

        input_id = list(
            zip(
                self.extract_column(self.test_data, "value_int"),
                self.extract_column(self.test_data, "category"),
            )
        )
        output_id = list(
            zip(
                self.extract_column(result, "value_int"),
                self.extract_column(result, "category"),
            )
        )
        assert output_id == input_id
