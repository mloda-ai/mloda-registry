"""Tests for PythonDictDateTimeExtraction compute implementation."""

from __future__ import annotations

from datetime import date, datetime
from typing import Any

import pytest
from mloda.user import DataType

from mloda.community.feature_groups.data_operations.row_preserving.datetime.python_dict_datetime import (
    PythonDictDateTimeExtraction,
)
from mloda.testing.feature_groups.data_operations.helpers import calculate_with, make_feature_set
from mloda.testing.feature_groups.data_operations.mixins.frameworks import PythonDictTestMixin
from mloda.testing.feature_groups.data_operations.row_preserving.datetime.datetime import (
    DateTimeTestBase,
)
from mloda.testing.typed_data import TypedTestData


class TestPythonDictDateTimeExtraction(PythonDictTestMixin, DateTimeTestBase):
    """All tests inherited from the base class."""

    @classmethod
    def implementation_class(cls) -> Any:
        return PythonDictDateTimeExtraction

    # -- Non-timestamp source column guard -----------------------------------
    #
    # String sources and mixed date/datetime columns raise ValueError.

    def test_non_datetime_source_year_raises_value_error(self) -> None:
        """A source column holding a genuinely wrong type (plain strings)
        must be rejected with a ``ValueError``, not an ``AttributeError``
        from accessing ``.year`` on a non-datetime object."""
        data = self.create_test_data(TypedTestData({"d": (DataType.STRING, ["not-a-date", "also-not-a-date", None])}))

        with pytest.raises(ValueError, match=r"(?i)date|datetime|timestamp"):
            self.implementation_class()._compute_datetime(data, "d__year", "d", "year")

    def test_mixed_datetime_and_date_source_hour_raises_value_error(self) -> None:
        """A column holding a datetime and a bare date is rejected as a whole for ``hour``."""
        data = {"d": [datetime(2023, 1, 1, 5, 0, 0), date(2023, 1, 2), None]}

        with pytest.raises(ValueError, match=r"(?i)date|datetime|timestamp"):
            self.implementation_class()._compute_datetime(data, "d__hour", "d", "hour")

    # -- All-null or empty source (accepted divergence) ----------------------
    #
    # Rows carry no dtype, so these pass where the reference rejects.

    @pytest.mark.parametrize("op", ["year", "hour", "minute", "second"])
    @pytest.mark.parametrize(
        "dtype, values",
        [
            pytest.param(DataType.DATE, [None, None], id="all_null_date"),
            pytest.param(DataType.DATE, [], id="empty_date"),
            pytest.param(DataType.STRING, [None, None], id="all_null_string"),
        ],
    )
    def test_all_null_or_empty_source_yields_nulls(self, op: str, dtype: DataType, values: list[Any]) -> None:
        """Accepted divergence: rows carry no dtype, so the reference's DATE or non-temporal rejection cannot apply."""
        data = self.create_test_data(TypedTestData({"d": (dtype, values)}))

        result = calculate_with(self.implementation_class(), data, make_feature_set(f"d__{op}"))

        assert self.extract_column(result, f"d__{op}") == values
