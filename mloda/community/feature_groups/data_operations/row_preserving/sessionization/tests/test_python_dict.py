"""Tests for PythonDictSessionization compute implementation."""

from __future__ import annotations

from typing import Any

from mloda.community.feature_groups.data_operations.row_preserving.sessionization.python_dict_sessionization import (
    PythonDictSessionization,
)
from mloda.testing.feature_groups.data_operations.helpers import calculate_with
from mloda.testing.feature_groups.data_operations.mixins.frameworks import PythonDictTestMixin
from mloda.testing.feature_groups.data_operations.row_preserving.sessionization.sessionization import (
    SessionizationTestBase,
)


class TestPythonDictSessionization(PythonDictTestMixin, SessionizationTestBase):
    """All tests inherited from the base class."""

    @classmethod
    def implementation_class(cls) -> Any:
        return PythonDictSessionization


class TestPythonDictNanPartitionKeyGrouping:
    """A NaN partition-key value must group with itself, not start a new session every row.

    Comparing raw partition-key tuples with ``key != prev_key`` treats every NaN-keyed row
    after the first as starting a brand new partition (and therefore a brand new session),
    since ``nan != nan``. This test asks PyArrow's own ``Table.group_by()`` directly which
    rows it considers one partition (see
    sessionization/tests/test_pyarrow.py::TestPyArrowSessionizationNanPartitionKeyGrouping
    for the equivalent check against ``PyArrowSessionization`` itself, which merges NaN
    partition keys too).
    """

    def test_nan_partition_rows_share_one_session_matches_pyarrow_group_by(self) -> None:
        from datetime import datetime, timezone

        from mloda.testing.feature_groups.data_operations.helpers import (
            assert_pyarrow_groups_rows_together,
            extract_column,
            make_feature_set,
        )

        u = timezone.utc
        data: dict[str, list[Any]] = {
            "grp": [float("nan"), float("nan"), 1.0],
            "ts": [
                datetime(2023, 1, 1, 10, 0, 0, tzinfo=u),
                datetime(2023, 1, 1, 10, 5, 0, tzinfo=u),
                datetime(2023, 1, 1, 10, 0, 0, tzinfo=u),
            ],
        }
        fs = make_feature_set("ts__sessionize_30_minute", partition_by=["grp"], order_by="ts")
        result = calculate_with(PythonDictSessionization, data, fs)
        result_col = extract_column(result, "ts__sessionize_30_minute")

        # Rows 0 and 1 share the NaN partition PyArrow reports below, and their gap
        # (5 minutes) is within the 30-minute threshold, so they must share one session id.
        assert result_col[0] == result_col[1], (
            f"expected both NaN-partition rows to share one session id (gap 5 min <= 30 min "
            f"threshold, matching PyArrow's own group_by()), got {result_col!r} (PythonDict "
            "treated every NaN-keyed row as starting a new partition/session)"
        )
        # Row 2 is a genuinely different partition (grp=1.0) and must not share that session.
        assert result_col[2] != result_col[0], (
            f"row 2 (a different partition) must not share row 0's session: {result_col!r}"
        )

        assert_pyarrow_groups_rows_together(data["grp"])


class TestPythonDictNanOrderValueSortSurvives:
    """A NaN ``order_by`` value must not corrupt the sort of the surrounding rows.

    Each row's sort key routes through the shared ``nulls_last_sort_key``, which maps both
    ``None`` and NaN to the same last-place sentinel so a NaN ``order_by`` value never gets
    directly compared with ``<`` against a real ``(0, <datetime>)`` entry. That must not
    prevent the two genuinely time-ordered rows in the same partition from landing in the
    same session, regardless of how the NaN row's own resulting session id is disambiguated.
    """

    def test_nan_order_value_does_not_break_sort_of_surrounding_rows(self) -> None:
        from datetime import datetime, timezone

        from mloda.testing.feature_groups.data_operations.helpers import extract_column, make_feature_set

        u = timezone.utc
        data = {
            "grp": ["A", "A", "A"],
            "ts": [
                datetime(2023, 1, 1, 10, 0, 0, tzinfo=u),
                float("nan"),
                datetime(2023, 1, 1, 10, 5, 0, tzinfo=u),
            ],
        }
        fs = make_feature_set("ts__sessionize_30_minute", partition_by=["grp"], order_by="ts")

        result = calculate_with(PythonDictSessionization, data, fs)
        result_col = extract_column(result, "ts__sessionize_30_minute")

        # Rows 0 and 2 are 5 minutes apart (within the 30-minute threshold) and must
        # share one session, regardless of what happens to row 1's own NaN-order value.
        assert result_col[0] == result_col[2], (
            f"expected the two real-time rows (0, 2; 5 min apart) to share one session "
            f"despite the NaN order_by value on row 1, got {result_col!r}"
        )


class TestPythonDictSessionizationDateOrderColumn:
    """A DATE order column sessionizes by date difference, as a date minus a date gives a ``timedelta``."""

    def test_date_order_values_gap_over_the_threshold_starts_a_new_session(self) -> None:
        from datetime import date

        from mloda.testing.feature_groups.data_operations.helpers import extract_column, make_feature_set

        data: dict[str, list[Any]] = {
            "grp": ["a", "a", "a"],
            "d": [date(2024, 1, 1), date(2024, 1, 2), date(2024, 1, 10)],
        }
        fs = make_feature_set("d__sessionize_3_day", partition_by=["grp"], order_by="d")
        result = calculate_with(PythonDictSessionization, data, fs)
        sess = extract_column(result, "d__sessionize_3_day")
        assert sess[0] == sess[1]
        assert sess[2] != sess[0]
