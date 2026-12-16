"""Tests for PandasResample compute implementation."""

from __future__ import annotations

from collections.abc import Mapping
from datetime import datetime, timezone
from typing import Any

import pytest

pytest.importorskip("pandas")

import pandas as pd

from mloda.community.feature_groups.data_operations.row_changing.resample.pandas_resample import (
    PandasResample,
)
from mloda.testing.feature_groups.data_operations.base import declares_nan_as_null
from mloda.testing.feature_groups.data_operations.helpers import calculate_with, make_feature_set
from mloda.testing.feature_groups.data_operations.mixins.frameworks import (
    PandasNullableIntTestMixin,
    PandasObjectStringTestMixin,
    PandasTestMixin,
)
from mloda.testing.feature_groups.data_operations.row_changing.resample.resample import (
    RESAMPLE_SORTED_BUCKET_DIVERGENCES,
    ResampleTestBase,
)


class TestPandasResample(PandasTestMixin, ResampleTestBase):
    """All tests inherited from the base class."""

    @classmethod
    def implementation_class(cls) -> Any:
        return PandasResample

    @classmethod
    def pinned_divergences(cls) -> Mapping[str, Mapping[str, list[Any]]]:
        divergences: dict[str, Mapping[str, list[Any]]] = {
            **RESAMPLE_SORTED_BUCKET_DIVERGENCES,
            **super().pinned_divergences(),
        }
        nan_as_null_pins: dict[str, tuple[str, Mapping[str, list[Any]]]] = {
            "15-nan-v__resample_1_hour_sum": ("sum", {"v__resample_1_hour_sum": [1.0]}),
            "16-nan-v__resample_1_hour_mean": ("mean", {"v__resample_1_hour_mean": [1.0]}),
            "17-nan-v__resample_1_hour_count": ("count", {"v__resample_1_hour_count": [1]}),
        }
        for row_id, (subtype, columns) in nan_as_null_pins.items():
            # Pandas skips or does not count NaN.
            if declares_nan_as_null(cls.implementation_class(), frozenset({subtype})):
                divergences[row_id] = columns
        return divergences

    def test_object_time_column_rejected(self) -> None:
        """An object time column of Python datetimes is rejected with a ValueError naming 'ts' and the dtype."""
        stamps = [datetime(2024, 1, 1, 8, minute, tzinfo=timezone.utc) for minute in (10, 20)]
        data = pd.DataFrame({"ts": pd.Series(stamps, dtype=object), "v": [1, 2]})
        fs = make_feature_set("v__resample_1_hour_count", time_column="ts")
        with pytest.raises(ValueError, match="time_column 'ts' must be a timestamp") as exc_info:
            calculate_with(PandasResample, data, fs)
        assert "object" in str(exc_info.value)


class TestPandasResampleNullableInt(PandasNullableIntTestMixin, TestPandasResample):
    """Runs the resample suite on nullable pandas int columns."""


class TestPandasResampleObjectString(PandasObjectStringTestMixin, TestPandasResample):
    """Runs the resample suite on object string storage."""

    @pytest.mark.parametrize(("agg_type", "expected"), [("min", ["a", None]), ("max", ["c", None])])
    def test_min_max_over_an_object_string_column_gives_an_object_result(
        self, agg_type: str, expected: list[str | None]
    ) -> None:
        feature_name = f"v__resample_1_hour_{agg_type}"
        stamps = [datetime(2024, 1, 1, 8, minute, tzinfo=timezone.utc) for minute in (10, 20, 30, 40, 50, 15)]
        data = pd.DataFrame(
            {
                "p": ["a", "a", "a", "a", "a", "b"],
                "ts": pd.Series(stamps),
                "v": pd.Series(["b", "a", None, "c", "b", None], dtype=object),
            }
        )
        fs = make_feature_set(feature_name, ["p"], time_column="ts")
        result = calculate_with(PandasResample, data, fs).sort_values("p").reset_index(drop=True)
        assert result[feature_name].dtype == object
        assert result[feature_name].tolist() == expected
        assert result[feature_name].iloc[1] is None
