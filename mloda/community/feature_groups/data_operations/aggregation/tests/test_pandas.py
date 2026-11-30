"""Tests for PandasAggregation compute implementation."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import pytest

pytest.importorskip("pandas")

import pandas as pd
from mloda.user import DataType, Options

from mloda.community.feature_groups.data_operations.aggregation.pandas_aggregation import (
    PandasAggregation,
)
from mloda.testing.feature_groups.data_operations.aggregation.aggregation import (
    AggregationTestBase,
)
from mloda.testing.feature_groups.data_operations.helpers import (
    calculate_with,
    make_feature_set,
    make_multi_feature_set,
)
from mloda.testing.feature_groups.data_operations.mixins.capability import CapabilityHookTestMixin
from mloda.testing.feature_groups.data_operations.mixins.frameworks import (
    PandasNullableIntTestMixin,
    PandasObjectStringTestMixin,
    PandasTestMixin,
)
from mloda.testing.typed_data import TypedTestData


class TestPandasAggregation(CapabilityHookTestMixin, PandasTestMixin, AggregationTestBase):
    """All tests inherited from the base class."""

    @classmethod
    def implementation_class(cls) -> Any:
        return PandasAggregation

    @classmethod
    def capability_supported(cls) -> tuple[tuple[str, Options], ...]:
        return (
            ("value__median_agg", Options()),
            ("value__mode_agg", Options()),
        )

    @classmethod
    def pinned_divergences(cls) -> Mapping[str, Mapping[str, list[Any]]]:
        return {
            **super().pinned_divergences(),
            # Stays a twin pin: the NaN-key-as-null result combines with this backend's own group order.
            # Groups come sorted by key, the NaN partition last as a null key, instead of in first-occurrence order.
            "8-partition_keys-val__sum_agg": {"grp": [1.0, 2.0, None], "val__sum_agg": [100.0, 200.0, 30.0]},
        }

    def test_masked_sum_over_a_source_that_is_a_key_keeps_an_integer_type(self) -> None:
        """A masked integer sum grouped by its own source stays an integer column and the key keeps its dtype."""
        feature_name = "value_int__sum_agg"
        data = self.create_test_data(
            TypedTestData(
                {
                    "value_int": (DataType.INT64, (1, 1, 2, 3)),
                    "category": (DataType.STRING, ("X", "Y", "X", "Y")),
                }
            )
        )
        fs = make_feature_set(feature_name, ["value_int"], mask=("category", "equal", "X"))
        result = calculate_with(self.implementation_class(), data, fs)
        assert pd.api.types.is_integer_dtype(result[feature_name].dtype)
        assert result["value_int"].dtype == data["value_int"].dtype
        actual = {int(k): (None if pd.isna(v) else int(v)) for k, v in zip(result["value_int"], result[feature_name])}
        assert actual == {1: 1, 2: 2, 3: None}


class TestPandasAggregationNullableInt(PandasNullableIntTestMixin, TestPandasAggregation):
    """Runs the aggregation suite on nullable pandas int columns."""


class TestPandasModeVectorized:
    """Targeted tests for the vectorized ``_compute_mode`` implementation.

    These exercise the tie-breaking and null-handling semantics that were
    previously delivered by the per-group ``Counter``/Python-loop reducer.
    """

    def test_mode_single_partition_basic(self) -> None:
        data = pd.DataFrame({"region": ["A", "A", "A"], "value": [1, 2, 2]})
        result = PandasAggregation._compute_mode(data, "value__mode_agg", "value", ["region"])
        assert result["region"].tolist() == ["A"]
        assert result["value__mode_agg"].tolist() == [2]

    def test_mode_tie_break_by_first_occurrence(self) -> None:
        data = pd.DataFrame({"region": ["A", "A", "A", "A"], "value": [3, 1, 1, 3]})
        result = PandasAggregation._compute_mode(data, "value__mode_agg", "value", ["region"])
        assert result["value__mode_agg"].tolist() == [3]

    def test_mode_three_way_tie_picks_earliest(self) -> None:
        data = pd.DataFrame({"region": ["A"] * 6, "value": [5, 7, 9, 7, 5, 9]})
        result = PandasAggregation._compute_mode(data, "value__mode_agg", "value", ["region"])
        assert result["value__mode_agg"].tolist() == [5]

    def test_mode_all_null_partition_yields_none(self) -> None:
        data = pd.DataFrame(
            {
                "region": ["A", "A", "B", "B"],
                "value": [float("nan"), float("nan"), 4.0, 4.0],
            }
        )
        result = PandasAggregation._compute_mode(data, "value__mode_agg", "value", ["region"])
        result = result.sort_values("region").reset_index(drop=True)
        assert result["region"].tolist() == ["A", "B"]
        assert pd.isna(result.loc[0, "value__mode_agg"])
        assert result.loc[1, "value__mode_agg"] == 4.0

    def test_mode_nulls_in_source_are_ignored(self) -> None:
        data = pd.DataFrame({"region": ["A", "A", "A", "A"], "value": [float("nan"), 1.0, 2.0, 2.0]})
        result = PandasAggregation._compute_mode(data, "value__mode_agg", "value", ["region"])
        assert result["value__mode_agg"].tolist() == [2.0]

    def test_mode_null_in_partition_keys_groups_together(self) -> None:
        data = pd.DataFrame({"region": ["A", None, None, "A"], "value": [1, 9, 9, 1]})
        result = PandasAggregation._compute_mode(data, "value__mode_agg", "value", ["region"])
        result_map: dict[Any, Any] = {}
        for _, row in result.iterrows():
            key: Any = None if pd.isna(row["region"]) else row["region"]
            result_map[key] = row["value__mode_agg"]
        assert result_map == {"A": 1, None: 9}

    def test_mode_multi_key_partition(self) -> None:
        data = pd.DataFrame(
            {
                "region": ["A", "A", "A", "B", "B"],
                "category": ["x", "x", "y", "x", "x"],
                "value": [1, 1, 5, 7, 9],
            }
        )
        result = PandasAggregation._compute_mode(data, "value__mode_agg", "value", ["region", "category"])
        result = result.sort_values(["region", "category"]).reset_index(drop=True)
        assert result[["region", "category"]].values.tolist() == [
            ["A", "x"],
            ["A", "y"],
            ["B", "x"],
        ]
        assert result["value__mode_agg"].tolist() == [1, 5, 7]

    def test_mode_does_not_use_python_counter(self) -> None:
        """Guard against regressing to the Python ``collections.Counter`` path.

        The vectorized implementation must not import ``Counter`` in the
        aggregation module; this test pins that invariant.
        """
        from mloda.community.feature_groups.data_operations.aggregation import (
            pandas_aggregation,
        )

        assert not hasattr(pandas_aggregation, "Counter")

    def test_mode_source_col_equals_partition_by_single_key(self) -> None:
        """Bug 1: source_col appearing in partition_by must not raise.

        Mode of X grouped by X is X itself. The current implementation
        raises ``ValueError: cannot reindex on an axis with duplicate
        labels`` because ``data[partition_by + [source_col]]`` produces
        duplicate column labels.
        """
        data = pd.DataFrame({"value": [1, 2, 2, 3]})
        result = PandasAggregation._compute_mode(data, "value__mode_agg", "value", ["value"])
        result = result.sort_values("value").reset_index(drop=True)
        assert result["value"].tolist() == [1, 2, 3]
        assert result["value__mode_agg"].tolist() == [1, 2, 3]

    def test_mode_source_col_in_multi_key_partition(self) -> None:
        """Bug 1: source_col appearing among multi-key partition_by must not raise."""
        data = pd.DataFrame(
            {
                "region": ["A", "A", "B", "B"],
                "value": [1, 1, 2, 2],
            }
        )
        result = PandasAggregation._compute_mode(data, "value__mode_agg", "value", ["region", "value"])
        result = result.sort_values(["region", "value"]).reset_index(drop=True)
        assert result[["region", "value"]].values.tolist() == [["A", 1], ["B", 2]]
        assert result["value__mode_agg"].tolist() == [1, 2]

    def test_mode_source_col_equals_partition_by_with_null(self) -> None:
        """Bug 1: when source_col == partition_by and a value is null, that row's
        partition is still emitted but the feature value is NaN (matching the
        all-null-partition convention from ``test_mode_all_null_partition_yields_none``).
        """
        data = pd.DataFrame({"value": [1.0, 2.0, float("nan")]})
        result = PandasAggregation._compute_mode(data, "value__mode_agg", "value", ["value"])
        # three unique partition keys: 1.0, 2.0, NaN
        assert len(result) == 3
        non_null = result[result["value"].notna()].sort_values("value").reset_index(drop=True)
        assert non_null["value"].tolist() == [1.0, 2.0]
        assert non_null["value__mode_agg"].tolist() == [1.0, 2.0]
        null_row = result[result["value"].isna()]
        assert len(null_row) == 1
        assert pd.isna(null_row["value__mode_agg"]).all()

    def test_mode_accepts_tuple_partition_by_single_key(self) -> None:
        """Bug 3: partition_by may arrive as a tuple (mloda core hashability fix, #228).

        Other aggregations work because they pass partition_by straight to
        ``df.groupby``. The new mode path builds ``partition_by + [source_col]``
        which raises ``TypeError`` when partition_by is a tuple.
        """
        data = pd.DataFrame({"region": ["A", "A", "A"], "value": [1, 2, 2]})
        result = PandasAggregation._compute_mode(data, "value__mode_agg", "value", ("region",))
        assert result["region"].tolist() == ["A"]
        assert result["value__mode_agg"].tolist() == [2]

    def test_mode_accepts_tuple_partition_by_multi_key(self) -> None:
        """Bug 3: multi-key tuple partition_by must not crash."""
        data = pd.DataFrame(
            {
                "region": ["A", "A", "A", "B", "B"],
                "category": ["x", "x", "y", "x", "x"],
                "value": [1, 1, 5, 7, 9],
            }
        )
        result = PandasAggregation._compute_mode(data, "value__mode_agg", "value", ("region", "category"))
        result = result.sort_values(["region", "category"]).reset_index(drop=True)
        assert result[["region", "category"]].values.tolist() == [
            ["A", "x"],
            ["A", "y"],
            ["B", "x"],
        ]
        assert result["value__mode_agg"].tolist() == [1, 5, 7]


class TestComputeModeWinnersCollisions:
    """Bug 2: internal sentinel column names must not collide with user columns.

    ``compute_mode_winners`` uses the hard-coded temp names
    ``__mloda_mode_row_idx__``, ``__mloda_mode_count__`` and
    ``__mloda_mode_first_idx__``. If a user column shares any of these
    names the helper overwrites it silently and produces wrong results.
    """

    def test_compute_mode_winners_partition_collides_with_row_idx(self) -> None:
        from mloda.community.feature_groups.data_operations.pandas_helpers import (
            compute_mode_winners,
        )

        data = pd.DataFrame(
            {
                "__mloda_mode_row_idx__": ["A", "A", "B", "B", "B"],
                "v": [1, 1, 2, 3, 3],
            }
        )
        result = compute_mode_winners(data, "v", ["__mloda_mode_row_idx__"])
        result = result.sort_values("__mloda_mode_row_idx__").reset_index(drop=True)
        assert result["__mloda_mode_row_idx__"].tolist() == ["A", "B"]
        assert result["v"].tolist() == [1, 3]

    def test_compute_mode_winners_source_col_is_count_sentinel(self) -> None:
        from mloda.community.feature_groups.data_operations.pandas_helpers import (
            compute_mode_winners,
        )

        data = pd.DataFrame(
            {
                "region": ["A", "A", "A", "B", "B"],
                "__mloda_mode_count__": [10, 10, 20, 30, 30],
            }
        )
        result = compute_mode_winners(data, "__mloda_mode_count__", ["region"])
        result = result.sort_values("region").reset_index(drop=True)
        assert result["region"].tolist() == ["A", "B"]
        assert result["__mloda_mode_count__"].tolist() == [10, 30]

    def test_aggregation_mode_partition_collides_with_row_idx(self) -> None:
        data = pd.DataFrame(
            {
                "__mloda_mode_row_idx__": ["A", "A", "B", "B", "B"],
                "v": [1, 1, 2, 3, 3],
            }
        )
        result = PandasAggregation._compute_mode(data, "v__mode_agg", "v", ["__mloda_mode_row_idx__"])
        result = result.sort_values("__mloda_mode_row_idx__").reset_index(drop=True)
        assert result["__mloda_mode_row_idx__"].tolist() == ["A", "B"]
        assert result["v__mode_agg"].tolist() == [1, 3]

    def test_aggregation_mode_source_col_is_count_sentinel(self) -> None:
        data = pd.DataFrame(
            {
                "region": ["A", "A", "A", "B", "B"],
                "__mloda_mode_count__": [10, 10, 20, 30, 30],
            }
        )
        result = PandasAggregation._compute_mode(data, "out", "__mloda_mode_count__", ["region"])
        result = result.sort_values("region").reset_index(drop=True)
        assert result["region"].tolist() == ["A", "B"]
        assert result["out"].tolist() == [10, 30]


class TestComputeModeWinnersAllNull:
    """``compute_mode_winners``' all-null/empty-input early return.

    ``test_all_null_column_per_group[mode]`` reaches it but only checks for None, true either way;
    these tests pin the dtype/row-count contract that actually distinguishes the two code paths.
    """

    def test_every_source_value_null_returns_an_empty_frame(self) -> None:
        from mloda.community.feature_groups.data_operations.pandas_helpers import (
            compute_mode_winners,
        )

        data = pd.DataFrame(
            {
                "region": ["A", "A", "B", "B"],
                "value": [float("nan")] * 4,
            }
        )

        result = compute_mode_winners(data, "value", ["region"])

        assert result.empty
        assert list(result.columns) == ["region", "value"]
        # The early return slices the *input* frame, so the source column keeps its
        # dtype. Falling through to groupby on an empty frame yields object instead.
        assert result["value"].dtype == data["value"].dtype

    def test_empty_input_returns_an_empty_frame(self) -> None:
        """Zero rows reaches the same branch, without needing any null values."""
        from mloda.community.feature_groups.data_operations.pandas_helpers import (
            compute_mode_winners,
        )

        data = pd.DataFrame({"region": [], "value": []})

        result = compute_mode_winners(data, "value", ["region"])

        assert result.empty
        assert list(result.columns) == ["region", "value"]
        assert result["value"].dtype == data["value"].dtype

    def test_all_null_source_yields_none_for_every_partition(self) -> None:
        """Through the caller: an empty winners frame must still produce one row per partition."""
        data = pd.DataFrame(
            {
                "region": ["A", "A", "B", "B"],
                "value": [float("nan")] * 4,
            }
        )

        result = PandasAggregation._compute_mode(data, "value__mode_agg", "value", ["region"])
        result = result.sort_values("region").reset_index(drop=True)

        assert result["region"].tolist() == ["A", "B"]
        assert result["value__mode_agg"].isna().all()


class TestPandasAggregationObjectString(PandasObjectStringTestMixin, TestPandasAggregation):
    """Runs the aggregation suite on object string storage."""

    @pytest.mark.parametrize("agg_type", ["min", "max"])
    def test_min_max_over_an_object_string_column_gives_an_object_result(self, agg_type: str) -> None:
        feature_name = f"v__{agg_type}_agg"
        data = pd.DataFrame(
            {
                "g": ["a", "a", "a", "a", "a", "b"],
                "v": pd.Series(["b", "a", None, "c", "b", None], dtype=object),
            }
        )
        result = calculate_with(PandasAggregation, data, make_feature_set(feature_name, ["g"]))
        result = result.sort_values("g").reset_index(drop=True)
        assert result[feature_name].dtype == object
        assert result[feature_name].tolist() == [("a" if agg_type == "min" else "c"), None]
        assert result[feature_name].iloc[1] is None

    @pytest.mark.parametrize("agg_type", ["min", "max"])
    def test_masked_min_max_over_an_object_string_column_gives_an_object_result(self, agg_type: str) -> None:
        feature_name = f"v__{agg_type}_agg"
        data = pd.DataFrame(
            {
                "g": ["a", "a", "a", "b", "b"],
                "v": pd.Series(["b", "a", None, "c", None], dtype=object),
                "c": ["X", "X", "X", "Y", "Y"],
            }
        )
        fs = make_feature_set(feature_name, ["g"], mask=("c", "equal", "X"))
        result = calculate_with(PandasAggregation, data, fs).sort_values("g").reset_index(drop=True)
        assert result[feature_name].dtype == object
        assert result[feature_name].tolist() == [("a" if agg_type == "min" else "b"), None]
        assert result[feature_name].iloc[1] is None

    def test_several_features_in_one_group_computation_keep_an_object_key(self) -> None:
        data = pd.DataFrame(
            {"g": pd.Series(["a", None, "a", "b"], dtype=object), "v": pd.Series([1, 2, 3, 4], dtype="int64")}
        )
        fs = make_multi_feature_set([("v__sum_agg", {"partition_by": ["g"]}), ("v__max_agg", {"partition_by": ["g"]})])
        result = calculate_with(PandasAggregation, data, fs)
        assert result["g"].dtype == object
        by_key = {key: (s, m) for key, s, m in zip(result["g"], result["v__sum_agg"], result["v__max_agg"])}
        assert by_key == {"a": (4, 3), None: (2, 2), "b": (4, 4)}
        assert [key for key in result["g"] if key is None] == [None]
