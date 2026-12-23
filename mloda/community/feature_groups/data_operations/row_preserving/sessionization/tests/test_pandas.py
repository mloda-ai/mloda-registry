"""Tests for PandasSessionization compute implementation."""

from __future__ import annotations

from datetime import date
from typing import Any

import pytest

pd = pytest.importorskip("pandas")

from mloda.community.feature_groups.data_operations.row_preserving.sessionization.pandas_sessionization import (
    PandasSessionization,
)
from mloda.testing.feature_groups.data_operations.helpers import calculate_with, extract_column, make_feature_set
from mloda.testing.feature_groups.data_operations.mixins.frameworks import (
    PandasNullableIntTestMixin,
    PandasTestMixin,
)
from mloda.testing.feature_groups.data_operations.row_preserving.sessionization.sessionization import (
    SessionizationTestBase,
)


class TestPandasSessionization(PandasTestMixin, SessionizationTestBase):
    """All tests inherited from the base class."""

    @classmethod
    def implementation_class(cls) -> Any:
        return PandasSessionization


class TestPandasSessionizationNullableInt(PandasNullableIntTestMixin, TestPandasSessionization):
    """Runs the sessionization suite on nullable pandas int columns."""


class TestPandasSessionizationDateOrderColumn:
    """An object column of dates sessionizes by date difference, as a date minus a date gives a ``timedelta``."""

    @pytest.mark.parametrize("partition_by", [[], ["grp"]], ids=["whole_table", "partitioned"])
    def test_date_order_values_gap_over_the_threshold_starts_a_new_session(self, partition_by: list[str]) -> None:
        """A 1-day gap stays in the session, an 8-day gap starts a new one under a 3-day threshold."""
        data = pd.DataFrame(
            {
                "grp": ["a", "a", "a"],
                "d": pd.Series([date(2024, 1, 1), date(2024, 1, 2), date(2024, 1, 10)], dtype=object),
            }
        )
        fs = make_feature_set("d__sessionize_3_day", partition_by=partition_by, order_by="d")
        result = calculate_with(PandasSessionization, data, fs)
        assert extract_column(result, "d__sessionize_3_day") == [0, 0, 1]
