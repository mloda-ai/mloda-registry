"""Shared test base, dedicated fixture, and pinned expected values for sessionization.

``sessionize`` assigns an integer SESSION ID to each row by a gap-threshold
rule over a timestamp column. The source / in-feature column IS the timestamp
being sessionized. The operation is ROW-PRESERVING: the result has the same
rows in the same original order as the input, with one new
``{ts}__sessionize_{n}_{unit}`` integer column appended.

Feature naming: ``{ts}__sessionize_{n}_{unit}`` where ``n`` is a positive
integer and ``unit`` is one of ``minute`` / ``hour`` / ``day`` / ``week``
(e.g. ``ts__sessionize_30_minute``, ``ts__sessionize_1_hour``). The threshold
is ``n`` of ``unit`` expressed in seconds (minute=60, hour=3600, day=86400,
week=604800).

Semantics (pinned and verified):

- Sort by ``[*partition_by, order_by]``. ``order_by`` DEFAULTS to the named
  timestamp source column when absent. ``partition_by`` defaults to ``[]``
  (the whole table is a single stream).
- Within the sorted frame, a row STARTS A NEW SESSION if it is the first in
  its partition OR the gap to the previous row (in time order, within the
  partition) is STRICTLY GREATER than the threshold. Equal gap (gap ==
  threshold) stays in the SAME session (gap > threshold is the strict rule).
- ``session_id = cumsum(is_new) - 1`` over the sorted frame, producing a
  GLOBALLY-UNIQUE 0-based integer per row (session ids are not reset per
  partition; they are unique across the whole sorted frame).
- Output column dtype: integer (int64).

Null timestamps (pinned): within a partition, null timestamps sort AFTER every
valid timestamp. Each null-timestamp row starts its own new session (nulls
never tie with each other) and null rows are ordered among themselves by input
position. Valid rows are never affected by nulls. Session ids are never null:
they stay 0-based and globally unique over the ``[partition, ts]``-sorted frame.
The main fixture below uses non-null UTC timestamps; null cases build their own
small tables.

NO PINNED-ONLY ORACLE. Unlike EMA, every backend computes sessionization
NATIVELY (like ffill), so the kit reference (``reference_sessionization``) is the live cross-framework reference
(``reference_calculate``). The expected session ids below are also
PINNED literals (computed offline from the algorithm above) so the spec is
fixed independent of any single backend.

Fixture row layout (9 rows, two interleaved users A / B in ROW order; ``id``
is the passthrough row-order witness). Per-user TIME order differs from ROW
order so sorting actually matters, and all 9 timestamps are GLOBALLY UNIQUE so
SQL backends get a deterministic whole-table sort::

    id | user | ts (H:M) | per-user time rank
    ---+------+----------+--------------------
    0  | A    | 11:30    | A: 10:00 < 10:20 < 10:50 < 11:30 < 11:35
    1  | B    | 09:01    | B: 09:01 < 10:02 < 10:27 < 12:03
    2  | A    | 10:00    |
    3  | B    | 12:03    |
    4  | A    | 10:50    |
    5  | B    | 10:27    |
    6  | A    | 11:35    |
    7  | B    | 10:02    |
    8  | A    | 10:20    |

    Per-user gaps (minutes), in TIME order:
      A: id2(10:00) -> id8(10:20)=20 -> id4(10:50)=30 -> id0(11:30)=40 -> id6(11:35)=5
      B: id1(09:01) -> id7(10:02)=61 -> id5(10:27)=25 -> id3(12:03)=96

    With a 30-minute threshold (strict gap > 30), per user:
      A: 10:00 new | 10:20 (+20<=30) same | 10:50 (+30<=30) same | 11:30 (+40>30) new | 11:35 (+5<=30) same
      B: 09:01 new | 10:02 (+61>30) new | 10:27 (+25<=30) same | 12:03 (+96>30) new
"""

from __future__ import annotations

from collections.abc import Mapping
from datetime import datetime, timezone
from typing import TYPE_CHECKING, Any

import pytest
from mloda.provider import FeatureSet
from mloda.user import DataType, Feature, Options

from mloda.testing.feature_groups.data_operations.base import DataOpsTestBase
from mloda.testing.feature_groups.data_operations.helpers import (
    arrow_table_of,
    assert_values_with_nulls,
    calculate_with,
    extract_column,
    make_feature_set,
)
from mloda.testing.feature_groups.data_operations.mixins.input_validation import (
    InputValidationCase,
    InputValidationTestMixin,
)
from mloda.testing.feature_groups.data_operations.mixins.output_contract import OutputContractTestMixin
from mloda.testing.feature_groups.data_operations.mixins.pinned_rows import PinnedRowTestMixin
from mloda.testing.feature_groups.data_operations.mixins.reserved_columns import ReservedColumnsTestMixin
from mloda.testing.feature_groups.data_operations.mixins.result_type import ResultTypeTestMixin
from mloda.testing.feature_groups.data_operations.pinning import PinningTable
from mloda.testing.feature_groups.data_operations.row_preserving.sessionization.pinning_rows import (
    SESSIONIZATION_PINNING,
)
from mloda.testing.import_isolation import require_pyarrow
from mloda.testing.typed_data import TypedTestData

if TYPE_CHECKING:
    import pyarrow as pa

_U = timezone.utc


# ---------------------------------------------------------------------------
# Dedicated 9-row fixture (UTC timestamps, two interleaved users)
# ---------------------------------------------------------------------------

_SESSION_IDS: list[int] = [0, 1, 2, 3, 4, 5, 6, 7, 8]

_SESSION_USERS: list[str] = ["A", "B", "A", "B", "A", "B", "A", "B", "A"]

# (hour, minute) per row; all globally unique -> deterministic SQL whole-table sort.
_SESSION_HM: list[tuple[int, int]] = [
    (11, 30),  # 0 A
    (9, 1),  # 1 B
    (10, 0),  # 2 A
    (12, 3),  # 3 B
    (10, 50),  # 4 A
    (10, 27),  # 5 B
    (11, 35),  # 6 A
    (10, 2),  # 7 B
    (10, 20),  # 8 A
]

_SESSION_TIMESTAMPS: list[datetime] = [datetime(2023, 1, 1, h, m, 0, tzinfo=_U) for (h, m) in _SESSION_HM]


def _create_sessionization_data() -> TypedTestData:
    """Create the typed data used by every sessionization test."""
    return TypedTestData(
        {
            "id": (DataType.INT64, _SESSION_IDS),
            "user": (DataType.STRING, _SESSION_USERS),
            "ts": (DataType.TIMESTAMP_MICROS_TZ, _SESSION_TIMESTAMPS),
        }
    )


# ---------------------------------------------------------------------------
# Pinned expected session ids (offline-computed per the algorithm above)
# ---------------------------------------------------------------------------
#
# session_id = cumsum(is_new) - 1 over the sorted frame, in ORIGINAL ROW order.
#
# Per-user, 30-minute threshold. New-session boundaries (sorted by user then ts):
#   A: 10:00(new s0) 10:20(+20 same s0) 10:50(+30 same s0) 11:30(+40>30 new s1) 11:35(+5 same s1)
#   B: 09:01(new s2) 10:02(+61>30 new s3) 10:27(+25 same s3) 12:03(+96>30 new s4)
# cumsum over [*partition_by="user", "ts"] sorts users alphabetically (B's "B"
# > "A"? no: "A" < "B"), so the global new-session order is A's stream then B's.
# Mapping ids back to row order [0..8]:

# Per-user 30-minute threshold (partition_by=["user"], ts__sessionize_30_minute).
EXPECTED_SESSION_30_MINUTE: list[int] = [1, 2, 0, 4, 0, 3, 1, 3, 0]

# Per-user 1-hour threshold (partition_by=["user"], ts__sessionize_1_hour).
EXPECTED_SESSION_1_HOUR: list[int] = [0, 1, 0, 3, 0, 2, 0, 2, 0]

# Whole-table 30-minute threshold (NO partition_by, order_by="ts").
EXPECTED_SESSION_30_MINUTE_WHOLE: list[int] = [2, 0, 1, 2, 1, 1, 2, 1, 1]


# ---------------------------------------------------------------------------
# Reusable test base class (all five backends compute natively)
# ---------------------------------------------------------------------------


class SessionizationTestBase(
    PinnedRowTestMixin,
    InputValidationTestMixin,
    OutputContractTestMixin,
    ReservedColumnsTestMixin,
    ResultTypeTestMixin,
    DataOpsTestBase,
):
    """Abstract base class for sessionization framework tests.

    Subclasses combine this with a framework mixin (``PandasTestMixin``,
    ``PyArrowTestMixin``, etc.) and a one-liner ``implementation_class``
    classmethod returning the framework-specific feature group.

    sessionization is a single-op operation (no op/unit support matrix), so
    there is no ``supported_ops`` machinery here. All five backends support
    sessionization natively; there are no rejections of supported inputs.
    """

    @classmethod
    def pinning_table(cls) -> PinningTable:
        return SESSIONIZATION_PINNING

    @classmethod
    def pinned_divergences(cls) -> Mapping[str, Mapping[str, list[Any]]]:
        if not cls.framework_nan_is_null():
            return {}
        # The framework holds NaN as null: NaN and None partition keys merge, changing session boundaries and IDs.
        return cls.served_pins(
            {"8-nan_none_keys-ts__sessionize_30_minute": {"ts__sessionize_30_minute": [1, 1, 0, 1, 1]}}
        )

    # -- OutputContractTestMixin configuration ----------------------------------

    def output_contract_feature_set(self) -> FeatureSet:
        return self._session_feature_set(30, "minute")

    # -- ResultTypeTestMixin configuration --------------------------------------

    @classmethod
    def result_type_cases(cls) -> dict[str, FeatureSet]:
        return {"sessionize": make_feature_set("ts__sessionize_30_minute", partition_by=["user"], order_by="ts")}

    @classmethod
    def result_type_twin_options(cls) -> dict[str, Options]:
        """Reruns the case under a second ``partition_by``."""
        return {"sessionize": Options(context={"partition_by": ["id"]})}

    # -- ReservedColumnsTestMixin configuration --------------------------------

    @classmethod
    def reserved_columns_feature_name(cls) -> str:
        return "ts__sessionize_30_minute"

    @classmethod
    def reserved_columns_partition_by(cls) -> list[str] | None:
        return ["user"]

    @classmethod
    def reserved_columns_order_by(cls) -> str | None:
        return "ts"

    @classmethod
    def reserved_columns_helper_names(cls) -> set[str]:
        return {"__mloda_rn__", "__mloda_rn", "__mloda_rn0__", "__mloda_rn1__"}

    @classmethod
    def reserved_columns_extra_feature_names(cls) -> tuple[str, ...]:
        return ("ts__sessionize_1_hour",)

    @classmethod
    def reference_calculate(cls, table: pa.Table, features: Any) -> Any:
        """Run the kit reference function on the canonical table."""
        from mloda.testing.feature_groups.data_operations.row_preserving.sessionization.reference import (
            reference_sessionization,
        )

        return reference_sessionization(cls.feature_group_class(), table, features)

    # -- Setup: use the dedicated 9-row sessionization fixture ---------------

    @classmethod
    def source_data(cls) -> TypedTestData:
        return _create_sessionization_data()

    # -- Helpers ------------------------------------------------------------

    def _session_feature_set(
        self,
        n: int,
        unit: str,
        partition_by: list[str] | None = None,
        order_by: str | None = None,
    ) -> FeatureSet:
        """Build a sessionization FeatureSet.

        ``partition_by`` defaults to ``["user"]``; pass ``[]`` for the
        whole-table stream. ``order_by`` is left unset by default to exercise
        the "default order_by to the source timestamp column" behaviour.
        """
        if partition_by is None:
            partition_by = ["user"]
        return make_feature_set(
            f"ts__sessionize_{n}_{unit}",
            partition_by=partition_by,
            order_by=order_by,
        )

    # -- Core value tests ----------------------------------------------------

    def test_per_partition_30_minute(self) -> None:
        """Per-user 30-minute sessionization (order_by DEFAULTS to source ``ts``)."""
        fs = self._session_feature_set(30, "minute")  # no order_by -> default to source column
        result = calculate_with(self.implementation_class(), self.test_data, fs)
        assert isinstance(result, self.get_expected_type())
        col = self.extract_column(result, "ts__sessionize_30_minute")
        assert_values_with_nulls(col, EXPECTED_SESSION_30_MINUTE, cast=int)

    def test_per_partition_1_hour(self) -> None:
        """Per-user 1-hour sessionization (order_by passed EXPLICITLY)."""
        fs = self._session_feature_set(1, "hour", partition_by=["user"], order_by="ts")
        result = calculate_with(self.implementation_class(), self.test_data, fs)
        col = self.extract_column(result, "ts__sessionize_1_hour")
        assert_values_with_nulls(col, EXPECTED_SESSION_1_HOUR, cast=int)

    def test_whole_table_30_minute(self) -> None:
        """With order_by only (no partition), sessionize treats the whole table as one stream."""
        fs = self._session_feature_set(30, "minute", partition_by=[], order_by="ts")
        result = calculate_with(self.implementation_class(), self.test_data, fs)
        col = self.extract_column(result, "ts__sessionize_30_minute")
        assert_values_with_nulls(col, EXPECTED_SESSION_30_MINUTE_WHOLE, cast=int)

    def test_partition_aware_differs_from_whole_table(self) -> None:
        """Partition-aware result must match per-user pins AND NOT equal the whole-table list.

        Catches partition bleed: a backend that ignores ``partition_by`` would
        produce ``EXPECTED_SESSION_30_MINUTE_WHOLE`` instead.
        """
        fs = self._session_feature_set(30, "minute", partition_by=["user"], order_by="ts")
        result = calculate_with(self.implementation_class(), self.test_data, fs)
        col = self.extract_column(result, "ts__sessionize_30_minute")
        normalized = [int(v) for v in col]
        assert normalized == EXPECTED_SESSION_30_MINUTE, f"per-partition mismatch: {normalized!r}"
        assert normalized != EXPECTED_SESSION_30_MINUTE_WHOLE, "sessionization bled across partitions"

    @pytest.mark.parametrize(
        ("unit", "tz"),
        [("s", "UTC"), ("ns", None), ("ns", "UTC")],
        ids=["s_utc", "ns_naive", "ns_utc"],
    )
    def test_non_microsecond_resolution_timestamps(self, unit: str, tz: str | None) -> None:
        """The gap is compared at the column resolution: a gap of one threshold stays, one tick more splits.

        A backend that truncates the column to microseconds, or hardcodes a microsecond gap unit, collapses
        the ids.
        """
        require_pyarrow()
        import pyarrow as pa

        per_second = {"s": 1, "ns": 1_000_000_000}[unit]
        tick = 1 if unit == "s" or self.holds_sub_microsecond_timestamps(tz) else 1000
        base = 1_672_567_200 * per_second  # 2023-01-01 10:00:00 UTC
        minute = 60 * per_second
        typed = TypedTestData(
            {
                "user": (DataType.STRING, ["A", "A", "A", "A"]),
                "ts": (DataType.INT64, [base, base + minute, base + 2 * minute + tick, base + 3 * minute]),
            }
        )
        data = self.create_test_data(typed, arrow_types={"ts": pa.timestamp(unit, tz=tz)})
        fs = make_feature_set("ts__sessionize_1_minute", partition_by=[], order_by="ts")
        result = calculate_with(self.implementation_class(), data, fs)
        col = self.extract_column(result, "ts__sessionize_1_minute")
        assert_values_with_nulls(col, [0, 0, 1, 1], cast=int)

    @pytest.mark.parametrize(
        ("partition_by", "expected"),
        [([], [1, 0, 0]), (["user"], [1, 0, 2])],
        ids=["whole_table", "partitioned"],
    )
    @pytest.mark.parametrize("tz", [None, "UTC"], ids=["naive", "utc"])
    def test_nanosecond_gap_beyond_int64(self, tz: str | None, partition_by: list[str], expected: list[int]) -> None:
        """Neighbours further apart than int64 nanoseconds can hold still split into exact session ids."""
        require_pyarrow()
        import pyarrow as pa

        year_1700 = -8_520_336_000_000_000_000  # epoch ns of 1700-01-01
        year_2200 = 7_258_118_400_000_000_000  # epoch ns of 2200-01-01
        typed = TypedTestData(
            {
                "user": (DataType.STRING, ["A", "A", "B"]),
                "ts": (DataType.INT64, [year_2200, year_1700, year_1700]),
            }
        )
        data = self.create_test_data(typed, arrow_types={"ts": pa.timestamp("ns", tz=tz)})
        fs = make_feature_set("ts__sessionize_1_hour", partition_by=partition_by, order_by="ts")
        result = calculate_with(self.implementation_class(), data, fs)
        col = self.extract_column(result, "ts__sessionize_1_hour")
        assert_values_with_nulls(col, expected, cast=int)

    def test_helper_column_name_collision(self) -> None:
        """Passthrough columns named ``is_new`` / ``sid`` must not collide with internal aliases.

        Backends that build internal SQL with literal ``AS is_new`` / ``AS sid``
        aliases produce a duplicate / ambiguous column when the input already
        carries those names. The session ids must still be correct and the
        passthrough columns must survive unchanged.
        """
        typed = TypedTestData(
            {
                "id": (DataType.INT64, _SESSION_IDS),
                "user": (DataType.STRING, _SESSION_USERS),
                "ts": (DataType.TIMESTAMP_MICROS_TZ, _SESSION_TIMESTAMPS),
                "is_new": (DataType.INT64, list(range(100, 109))),
                "sid": (DataType.INT64, list(range(200, 209))),
            }
        )
        data = self.create_test_data(typed)
        fs = self._session_feature_set(30, "minute")
        result = calculate_with(self.implementation_class(), data, fs)
        col = self.extract_column(result, "ts__sessionize_30_minute")
        assert_values_with_nulls(col, EXPECTED_SESSION_30_MINUTE, cast=int)
        is_new = [int(v) for v in self.extract_column(result, "is_new")]
        assert is_new == list(range(100, 109)), f"is_new passthrough changed: {is_new!r}"

    # -- Row-preserving semantics -------------------------------------------

    def test_original_row_order_preserved(self) -> None:
        """The passthrough ``id`` column must be unchanged in original row order."""
        fs = self._session_feature_set(30, "minute")
        result = calculate_with(self.implementation_class(), self.test_data, fs)
        ids = self.extract_column(result, "id")
        assert [int(v) for v in ids] == _SESSION_IDS, f"row order changed: {ids!r}"

    def test_source_ts_column_unchanged(self) -> None:
        """The source ``ts`` timestamp column must pass through unchanged."""
        fs = self._session_feature_set(30, "minute")
        result = calculate_with(self.implementation_class(), self.test_data, fs)
        src = self.extract_column(result, "ts")
        assert list(src) == list(_SESSION_TIMESTAMPS), f"ts column changed: {src!r}"

    # -- Option-based configuration -----------------------------------------

    def test_option_based_sessionization(self) -> None:
        """A name-based feature with an options-only partition_by defaults order_by to the source column."""
        feature = Feature(
            "ts__sessionize_30_minute",
            options=Options(
                context={
                    "partition_by": ["user"],
                }
            ),
        )
        fs = FeatureSet()
        fs.add(feature)
        result = calculate_with(self.implementation_class(), self.test_data, fs)
        col = self.extract_column(result, "ts__sessionize_30_minute")
        assert_values_with_nulls(col, EXPECTED_SESSION_30_MINUTE, cast=int)

    # -- Cross-framework comparison -----------------------------------------

    def test_cross_framework_partitioned(self) -> None:
        """Compare partition-aware sessionization against the kit reference."""
        self._compare_with_reference(
            "ts__sessionize_30_minute",
            partition_by=["user"],
            order_by="ts",
        )

    def test_tied_timestamps_share_a_session(self) -> None:
        """Rows tied on (user, ts) share a session id, including a tie at a session boundary."""
        noon = datetime(2023, 1, 1, 12, 0, 0, tzinfo=_U)
        ten = datetime(2023, 1, 1, 10, 0, 0, tzinfo=_U)
        typed = TypedTestData(
            {
                "id": (DataType.INT64, [0, 1, 2, 3, 4, 5]),
                "user": (DataType.STRING, ["A", "A", "A", "A", "B", "B"]),
                "ts": (DataType.TIMESTAMP_MICROS_TZ, [noon, ten, noon, noon, ten, ten]),
            }
        )
        data = self.create_test_data(typed)
        fs = make_feature_set("ts__sessionize_30_minute", partition_by=["user"], order_by="ts")
        result = calculate_with(self.implementation_class(), data, fs)
        col = self.extract_column(result, "ts__sessionize_30_minute")
        assert_values_with_nulls(col, [1, 0, 1, 1, 2, 2], cast=int)
        ref = self.reference_calculate(arrow_table_of(typed), fs)
        assert_values_with_nulls(col, extract_column(ref, "ts__sessionize_30_minute"), cast=int)

    # -- Null timestamps / null partition keys --------------------------------

    def _assert_null_case(
        self,
        users: list[str | None],
        stamps: list[datetime | None],
        expected: list[int],
        partition_by: list[str],
    ) -> None:
        """Run a 30-minute sessionize on a small table; pin ids, non-null, and match the reference."""
        typed = TypedTestData(
            {
                "id": (DataType.INT64, list(range(len(users)))),
                "user": (DataType.STRING, users),
                "ts": (DataType.TIMESTAMP_MICROS_TZ, stamps),
            }
        )
        data = self.create_test_data(typed)
        fs = make_feature_set("ts__sessionize_30_minute", partition_by=partition_by, order_by="ts")
        result = calculate_with(self.implementation_class(), data, fs)
        col = self.extract_column(result, "ts__sessionize_30_minute")
        assert all(v is not None for v in col), f"session ids must be non-null: {list(col)!r}"
        assert_values_with_nulls(col, expected, cast=int)
        ref = self.reference_calculate(arrow_table_of(typed), fs)
        assert_values_with_nulls(col, extract_column(ref, "ts__sessionize_30_minute"), cast=int)

    def test_null_timestamp_starts_own_session(self) -> None:
        """A null ts is its own session, in every partition: [None | T1 | None] by user a, b, b -> [0, 1, 2]."""
        t1 = datetime(2023, 1, 1, 1, 0, 0, tzinfo=_U)
        self._assert_null_case(["a", "b", "b"], [None, t1, None], [0, 1, 2], ["user"])

    def test_null_timestamps_never_tie_and_keep_input_order(self) -> None:
        """Two nulls in one partition sort after the valid row, each its own session, in input order."""
        t1 = datetime(2023, 1, 1, 1, 0, 0, tzinfo=_U)
        # sorted: T1 (s0), null row0 (s1), null row2 (s2)
        self._assert_null_case(["b", "b", "b"], [None, t1, None], [1, 0, 2], ["user"])

    def test_null_timestamp_whole_table(self) -> None:
        """Without partition_by, nulls sort after all valid rows and do not shift valid rows' ids."""
        t1 = datetime(2023, 1, 1, 1, 0, 0, tzinfo=_U)
        t2 = datetime(2023, 1, 1, 2, 0, 0, tzinfo=_U)
        # sorted: T1 (s0), T2 (s1), null row0 (s2), null row2 (s3)
        self._assert_null_case(["a", "a", "a", "a"], [None, t1, None, t2], [2, 0, 3, 1], [])

    def test_null_timestamp_between_valid_rows(self) -> None:
        """A null between two valid rows sorts last: [T1, None, T2] -> [0, 2, 1]."""
        t1 = datetime(2023, 1, 1, 1, 0, 0, tzinfo=_U)
        t2 = datetime(2023, 1, 1, 2, 0, 0, tzinfo=_U)
        self._assert_null_case(["a", "a", "a"], [t1, None, t2], [0, 2, 1], ["user"])

    def test_null_partition_key_is_its_own_partition(self) -> None:
        """Null partition keys sort last and form one partition: [None, None, b] -> [1, 1, 0]."""
        t1 = datetime(2023, 1, 1, 1, 0, 0, tzinfo=_U)
        t2 = datetime(2023, 1, 1, 1, 5, 0, tzinfo=_U)
        t3 = datetime(2023, 1, 1, 1, 10, 0, tzinfo=_U)
        # partition "b" sorts first (s0); the two null-key rows are 5 minutes apart, so one session (s1)
        self._assert_null_case([None, None, "b"], [t1, t2, t3], [1, 1, 0], ["user"])

    # -- InputValidationTestMixin configuration ---------------------------------

    @classmethod
    def input_validation_cases(cls) -> dict[str, Any]:
        missing_ts_data = TypedTestData(
            {
                "id": (DataType.INT64, _SESSION_IDS),
                "user": (DataType.STRING, _SESSION_USERS),
            }
        )
        return {
            # sessionization has no in_features option; the source comes from the name.
            "multi_column_in_features": None,
            "missing_source_column": InputValidationCase(
                "ts__sessionize_30_minute",
                {"partition_by": ["user"], "order_by": "ts"},
                "Source column 'ts' is not present",
                data=missing_ts_data,
            ),
            "empty_partition_by": None,
            "missing_partition_by_column": InputValidationCase(
                "ts__sessionize_30_minute",
                {"partition_by": ["no_such_col"], "order_by": "ts"},
                "partition_by 'no_such_col' is not present",
            ),
            "missing_order_by_column": InputValidationCase(
                "ts__sessionize_30_minute",
                {"partition_by": ["user"], "order_by": "no_such_col"},
                "order_by 'no_such_col' is not present",
            ),
        }

    # -- Error / validation --------------------------------------------------

    def test_config_only_feature_rejected_at_calculate(self) -> None:
        """calculate_feature must reject a config-only feature name (source must come from the name)."""
        feature = Feature(
            "bad_config_only",
            options=Options(
                context={
                    "in_features": "ts",
                    "partition_by": ["user"],
                }
            ),
        )
        fs = FeatureSet()
        fs.add(feature)
        with pytest.raises(ValueError, match=r"(?i)feature name"):
            calculate_with(self.implementation_class(), self.test_data, fs)
