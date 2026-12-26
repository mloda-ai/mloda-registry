"""Chains that span data-operation families resolve and compute end to end through ``mloda.run_all``."""

from __future__ import annotations

import importlib
import sqlite3
from typing import Any

import pytest
from mloda.provider import FeatureGroup, FeatureSet
from mloda.user import DataAccessCollection, DataType, Feature, FeatureName, Options, mloda
from mloda.user.pandas import PandasDataFrame
from mloda.user.pyarrow import PyArrowTable
from mloda.user.sqlite import SqliteFramework

from mloda.community.feature_groups.data_operations.aggregation.base import AggregationFeatureGroup
from mloda.community.feature_groups.data_operations.base import available_columns
from mloda.community.feature_groups.data_operations.row_changing.resample.base import ResampleFeatureGroup
from mloda.community.feature_groups.data_operations.row_preserving.frame_aggregate.base import (
    FrameAggregateFeatureGroup,
)
from mloda.community.feature_groups.data_operations.row_preserving.offset.base import OffsetFeatureGroup
from mloda.community.feature_groups.data_operations.row_preserving.rank.base import RankFeatureGroup
from mloda.community.feature_groups.data_operations.row_preserving.scalar_aggregate.base import (
    ScalarAggregateFeatureGroup,
)
from mloda.community.feature_groups.data_operations.row_preserving.scalar_arithmetic.base import (
    ScalarArithmeticFeatureGroup,
)
from mloda.community.feature_groups.data_operations.row_preserving.window_aggregation.base import (
    WindowAggregationFeatureGroup,
)
from mloda.testing.data_creator.base import DataOperationsTestDataCreator
from mloda.testing.data_creator.pandas import PandasDataOpsTestDataCreator
from mloda.testing.data_creator.pyarrow import PyArrowDataOpsTestDataCreator
from mloda.testing.data_creator.sqlite import SqliteDataOpsTestDataCreator
from mloda.testing.feature_groups.data_operations.helpers import (
    extract_column,
    result_column_values,
    sort_none_last,
)
from mloda.testing.feature_groups.data_operations.integration import enabled_with_implementations


def _column(results: list[Any], name: str) -> list[Any]:
    """Values of ``name`` from the single result frame holding it, None for null or NaN."""
    found = result_column_values(results, name)
    assert len(found) == 1, f"expected one frame holding {name}, found {len(found)}"
    return found[0]


# Pandas and SQLite serve NaN-divergent subtypes only when a feature allows this variant.
NAN_AS_NULL = {"allow_variants": "nan_as_null"}


class TestCrossFamilyChains:
    """Chains across groups that compute today; each is one reducing or row-preserving step per name segment."""

    _CONTEXT = {"partition_by": ["region"]}

    def test_aggregation_over_resample(self) -> None:
        name = "value_float__resample_1_day_sum__sum_agg"
        context = {"time_column": "timestamp", "partition_by": ["region"]}
        options = Options(context=context, cascade_context_keys=frozenset(context))
        plugin_collector = enabled_with_implementations(
            {PyArrowDataOpsTestDataCreator, ResampleFeatureGroup, AggregationFeatureGroup}
        )
        results = mloda.run_all(
            [Feature(name, options=options)], compute_frameworks=[PyArrowTable], plugin_collector=plugin_collector
        )
        assert sort_none_last(_column(results, name)) == pytest.approx([4.0, 16.36, 100.0, None])

    def test_window_aggregation_over_aggregation(self) -> None:
        name = "value_int__sum_agg__sum_window"
        options = Options(context=self._CONTEXT, cascade_context_keys=frozenset(self._CONTEXT))
        plugin_collector = enabled_with_implementations(
            {PyArrowDataOpsTestDataCreator, AggregationFeatureGroup, WindowAggregationFeatureGroup}
        )
        results = mloda.run_all(
            [Feature(name, options=options)], compute_frameworks=[PyArrowTable], plugin_collector=plugin_collector
        )
        assert sort_none_last(_column(results, name)) == [-10, 25, 70, 140]

    @pytest.mark.parametrize("forwarding", ["cascade_context_keys", "propagate_context_keys"])
    def test_window_aggregation_over_configuration_aggregation_with_forwarded_partition_by(
        self, forwarding: str
    ) -> None:
        inner = Feature("my_sum", Options(context={"aggregation_type": "sum", "in_features": "value_int"}))
        context = {"window_aggregation_type": "max", "in_features": inner, "partition_by": ["region"]}
        forwarding_kwargs: dict[str, Any] = {forwarding: frozenset({"partition_by"})}
        options = Options(context=context, **forwarding_kwargs)
        plugin_collector = enabled_with_implementations(
            {PyArrowDataOpsTestDataCreator, AggregationFeatureGroup, WindowAggregationFeatureGroup}
        )
        results = mloda.run_all(
            [Feature("my_window", options=options)],
            compute_frameworks=[PyArrowTable],
            plugin_collector=plugin_collector,
        )
        assert sort_none_last(_column(results, "my_window")) == [-10, 25, 70, 140]

    def test_window_aggregation_over_window_aggregation_over_aggregation(self) -> None:
        name = "value_int__sum_agg__sum_window__max_window"
        options = Options(context=self._CONTEXT, cascade_context_keys=frozenset(self._CONTEXT))
        plugin_collector = enabled_with_implementations(
            {PyArrowDataOpsTestDataCreator, AggregationFeatureGroup, WindowAggregationFeatureGroup}
        )
        results = mloda.run_all(
            [Feature(name, options=options)], compute_frameworks=[PyArrowTable], plugin_collector=plugin_collector
        )
        assert sort_none_last(_column(results, name)) == [-10, 25, 70, 140]

    def test_offset_over_resample(self) -> None:
        name = "value_float__resample_1_day_sum__lag_1_offset"
        context = {"time_column": "timestamp", "partition_by": ["region"], "order_by": "timestamp"}
        options = Options(group=NAN_AS_NULL, context=context, cascade_context_keys=frozenset(context))
        plugin_collector = enabled_with_implementations(
            {PandasDataOpsTestDataCreator, ResampleFeatureGroup, OffsetFeatureGroup}
        )
        results = mloda.run_all(
            [Feature(name, options=options)], compute_frameworks=[PandasDataFrame], plugin_collector=plugin_collector
        )
        expected = [1e-15, 1.5, 2.36, 2.5, 6.5, 100.0, None, None, None, None, None]
        assert sort_none_last(_column(results, name)) == pytest.approx(expected)

    def test_offset_over_offset_over_resample(self) -> None:
        name = "value_float__resample_1_day_sum__lag_1_offset__lag_1_offset"
        context = {"time_column": "timestamp", "partition_by": ["region"], "order_by": "timestamp"}
        options = Options(group=NAN_AS_NULL, context=context, cascade_context_keys=frozenset(context))
        plugin_collector = enabled_with_implementations(
            {PandasDataOpsTestDataCreator, ResampleFeatureGroup, OffsetFeatureGroup}
        )
        results = mloda.run_all(
            [Feature(name, options=options)], compute_frameworks=[PandasDataFrame], plugin_collector=plugin_collector
        )
        expected = [1e-15, 1.5, 2.36, 2.5, None, None, None, None, None, None, None]
        assert sort_none_last(_column(results, name)) == pytest.approx(expected)


class TestSqliteComputedColumnChains:
    """A feature reads an earlier feature's output, a computed column in SQLite."""

    _CONTEXT = {"partition_by": ["region"], "order_by": "timestamp", "constant": 5}

    @staticmethod
    def _run(name: str, context: dict[str, Any]) -> list[Any]:
        conn = sqlite3.connect(":memory:")
        try:
            options = Options(context=context, cascade_context_keys=frozenset(context))
            plugin_collector = enabled_with_implementations(
                {SqliteDataOpsTestDataCreator, OffsetFeatureGroup, RankFeatureGroup, ScalarArithmeticFeatureGroup}
            )
            results = mloda.run_all(
                [Feature(name, options=options)],
                compute_frameworks=[SqliteFramework],
                plugin_collector=plugin_collector,
                data_access_collection=DataAccessCollection(connections={"db": conn}),
            )
            return _column(results, name)
        finally:
            conn.close()

    def test_add_constant_over_lag(self) -> None:
        values = self._run("value_int__lag_1_offset__add_constant", self._CONTEXT)
        expected: list[Any] = [0, 5, 15, 20, 20, 35, 55, None, None, None, None, None]
        assert sort_none_last(values) == expected

    def test_add_constant_over_all_null_lag(self) -> None:
        values = self._run("value_int__lag_100_offset__add_constant", self._CONTEXT)
        assert values == [None] * 12

    def test_add_constant_over_bool_rank_rejected(self) -> None:
        """A computed bool that keeps its type hint is rejected, naming the column."""
        with pytest.raises(ValueError, match="'value_int__top_2_ranked' must be numeric"):
            self._run("value_int__top_2_ranked__add_constant", self._CONTEXT)


class TestReducingNextToRowPreserving:
    """A reducing feature and a row-preserving feature from another family in one request both compute."""

    def test_aggregation_next_to_window_aggregation(self) -> None:
        options = Options(group=NAN_AS_NULL, context={"partition_by": ["region"]})
        features = [Feature("value_int__sum_agg", options=options), Feature("value_int__sum_window", options=options)]
        plugin_collector = enabled_with_implementations(
            {PandasDataOpsTestDataCreator, AggregationFeatureGroup, WindowAggregationFeatureGroup}
        )
        results = mloda.run_all(features, compute_frameworks=[PandasDataFrame], plugin_collector=plugin_collector)

        assert sort_none_last(_column(results, "value_int__sum_agg")) == [-10, 25, 70, 140]
        window = _column(results, "value_int__sum_window")
        assert len(window) == 12
        assert set(window) == {-10, 25, 70, 140}


@pytest.mark.parametrize(
    "group, expected",
    [
        (AggregationFeatureGroup, True),
        (ResampleFeatureGroup, True),
        (WindowAggregationFeatureGroup, False),
        (ScalarAggregateFeatureGroup, False),
    ],
)
def test_replaces_rows_only_for_reducing_groups(group: type[FeatureGroup], expected: bool) -> None:
    assert group.replaces_rows() is expected


class _TimedRowsCreator(PandasDataOpsTestDataCreator):
    """The fixture without the row that has no timestamp."""

    @classmethod
    def calculate_feature(cls, data: Any, features: FeatureSet) -> Any:
        import pandas as pd

        frame = pd.DataFrame(super().calculate_feature(data, features))
        return frame[frame["timestamp"].notna()].reset_index(drop=True)


class _RegionKeyCleaner(FeatureGroup):
    """``region__clean``: the region in lower case, a column whose name holds the chain separator."""

    @classmethod
    def feature_names_supported(cls) -> set[str]:
        return {"region__clean"}

    def input_features(self, options: Options, feature_name: FeatureName) -> set[Feature] | None:
        return {Feature("region")}

    @classmethod
    def calculate_feature(cls, data: Any, features: FeatureSet) -> Any:
        return data.assign(region__clean=data["region"].str.lower())


class _MergedRegionCleaner(FeatureGroup):
    """``region_merged``: A and B as one region, C and the missing region as another."""

    @classmethod
    def feature_names_supported(cls) -> set[str]:
        return {"region_merged"}

    def input_features(self, options: Options, feature_name: FeatureName) -> set[Feature] | None:
        return {Feature("region")}

    @classmethod
    def calculate_feature(cls, data: Any, features: FeatureSet) -> Any:
        return data.assign(region_merged=data["region"].map(lambda value: "ab" if value in ("A", "B") else "c"))


_CHAIN_GROUPS: set[type[FeatureGroup]] = {
    AggregationFeatureGroup,
    ResampleFeatureGroup,
    FrameAggregateFeatureGroup,
    OffsetFeatureGroup,
    RankFeatureGroup,
    WindowAggregationFeatureGroup,
    _RegionKeyCleaner,
    _MergedRegionCleaner,
}


def _cascaded(context: dict[str, Any], group: dict[str, Any] | None = None) -> Options:
    return Options(group={**NAN_AS_NULL, **(group or {})}, context=context, cascade_context_keys=frozenset(context))


def _run_pandas(features: list[Feature], creator: type[FeatureGroup] = PandasDataOpsTestDataCreator) -> list[Any]:
    return mloda.run_all(
        features,
        compute_frameworks=[PandasDataFrame],
        plugin_collector=enabled_with_implementations({creator, *_CHAIN_GROUPS}),
    )


_AGG_CHAIN = "value_int__sum_agg__max_agg"
_RESAMPLE_CHAIN = "value_int__resample_1_day_sum__max_agg"
_TIMED = {"time_column": "timestamp"}
_LOWER = ["a"] * 4 + ["b"] * 4


@pytest.mark.parametrize(
    ("chain", "creator", "context", "cleaned", "expected_chain", "expected_cleaned"),
    [
        (
            _AGG_CHAIN,
            PandasDataOpsTestDataCreator,
            {"partition_by": ["region"]},
            "region__clean",
            [-10, 25, 70, 140],
            [*_LOWER, "c", "c", "c", None],
        ),
        (
            _RESAMPLE_CHAIN,
            _TimedRowsCreator,
            {"partition_by": ["region"], **_TIMED},
            "region__clean",
            [-10, 15, 20, 60],
            [*_LOWER, "c", "c", None],
        ),
        (
            _AGG_CHAIN,
            PandasDataOpsTestDataCreator,
            {"partition_by": ["region_merged"]},
            "region_merged",
            [60, 165],
            ["ab"] * 8 + ["c"] * 4,
        ),
        (
            _RESAMPLE_CHAIN,
            _TimedRowsCreator,
            {"partition_by": ["region_merged"], **_TIMED},
            "region_merged",
            [15, 60],
            ["ab"] * 8 + ["c"] * 3,
        ),
    ],
    ids=["aggregation_raw_key", "resample_raw_key", "aggregation_cleaned_key", "resample_cleaned_key"],
)
def test_chain_next_to_a_key_cleaning_group(
    chain: str,
    creator: type[FeatureGroup],
    context: dict[str, Any],
    cleaned: str,
    expected_chain: list[int],
    expected_cleaned: list[str | None],
) -> None:
    results = _run_pandas([Feature(chain, options=_cascaded(context)), Feature(cleaned)], creator)
    assert sort_none_last(_column(results, chain)) == expected_chain
    assert sort_none_last(_column(results, cleaned)) == sort_none_last(expected_cleaned)


def test_chain_plan_lists_the_key_part_as_input() -> None:
    plan = mloda.explain(
        [Feature(_AGG_CHAIN, options=_cascaded({"partition_by": ["region"]}))],
        compute_frameworks=[PandasDataFrame],
        plugin_collector=enabled_with_implementations({PandasDataOpsTestDataCreator, AggregationFeatureGroup}),
    )
    (step,) = [step for step in plan if _AGG_CHAIN in step.feature_names]
    assert set(step.input_feature_names) == {"value_int__sum_agg", "value_int__sum_agg~region"}


_BY_REGION = {"partition_by": ["region"]}
_BY_REGION_ORDERED = {**_BY_REGION, "order_by": "value_int__max_agg"}
_TIME_FRAME_CHAIN = "value_int__resample_1_day_sum__sum_3_day_window__lag_1_offset"
_SUMS = [-10, 25, 70, 140]


def _plain(context: dict[str, Any], *names: str) -> list[Feature]:
    return [Feature(name, options=_cascaded(context)) for name in names]


def _typed_next_to_chain() -> list[Feature]:
    return [
        Feature("value_int__sum_agg", options=_cascaded(_BY_REGION), data_type=DataType.INT64),
        *_plain(_BY_REGION, _AGG_CHAIN),
    ]


def _typed_resample_next_to_chain() -> list[Feature]:
    options = _cascaded({**_BY_REGION, **_TIMED})
    return [
        Feature("value_int__resample_1_day_sum", options=options, data_type=DataType.INT64),
        Feature(_RESAMPLE_CHAIN, options=options),
    ]


def _masked_sibling() -> list[Feature]:
    context = {**_BY_REGION_ORDERED, "mask": ("value_int", "less_than", 20)}
    masked = Options(group=NAN_AS_NULL, context=context, cascade_context_keys=frozenset(_BY_REGION_ORDERED))
    return [
        Feature("value_int__max_agg", options=masked),
        *_plain(_BY_REGION_ORDERED, "value_int__sum_agg__row_number_ranked"),
    ]


def _time_frame_behind_resample() -> list[Feature]:
    context = {**_BY_REGION, **_TIMED, "order_by": "timestamp"}
    options = _cascaded(context, {"time_rule": {"calendar_units": "fixed_length"}})
    return [Feature(_TIME_FRAME_CHAIN, options=options)]


@pytest.mark.parametrize(
    ("features", "creator", "expected"),
    [
        (
            _plain(_BY_REGION, "value_int__count_agg__max_agg"),
            PandasDataOpsTestDataCreator,
            {"value_int__count_agg__max_agg": [1, 3, 3, 4]},
        ),
        (
            _plain(_BY_REGION, "value_int__count_agg", "value_int__count_agg__max_agg"),
            PandasDataOpsTestDataCreator,
            {"value_int__count_agg": [1, 3, 3, 4], "value_int__count_agg__max_agg": [1, 3, 3, 4]},
        ),
        (_typed_next_to_chain(), PandasDataOpsTestDataCreator, {"value_int__sum_agg": _SUMS, _AGG_CHAIN: _SUMS}),
        (
            _typed_resample_next_to_chain(),
            _TimedRowsCreator,
            {
                "value_int__resample_1_day_sum": [-10, -5, 0, 10, 15, 15, 20, 30, 50, 60],
                _RESAMPLE_CHAIN: [-10, 15, 20, 60],
            },
        ),
        (
            _plain({"partition_by": ["region__clean"]}, _AGG_CHAIN),
            PandasDataOpsTestDataCreator,
            {_AGG_CHAIN: _SUMS},
        ),
        (
            _plain({"partition_by": ["region", "category"]}, _AGG_CHAIN),
            PandasDataOpsTestDataCreator,
            {_AGG_CHAIN: [-10, 10, 15, 15, 30, 50, 55, 60]},
        ),
        (_plain({"partition_by": []}, _AGG_CHAIN), PandasDataOpsTestDataCreator, {_AGG_CHAIN: [225]}),
        (
            _plain(
                {**_BY_REGION, "order_by": "value_int__sum_agg"}, "value_int__sum_agg__sum_window__row_number_ranked"
            ),
            PandasDataOpsTestDataCreator,
            {"value_int__sum_agg__sum_window__row_number_ranked": [1, 1, 1, 1]},
        ),
        (
            _masked_sibling(),
            PandasDataOpsTestDataCreator,
            {"value_int__max_agg": [-10, 10, 15, None], "value_int__sum_agg__row_number_ranked": [1, 1, 1, 1]},
        ),
        (
            _time_frame_behind_resample(),
            _TimedRowsCreator,
            {_TIME_FRAME_CHAIN: [5, 5, 10, 15, 50, 80, None, None, None, None]},
        ),
        (
            _plain({**_BY_REGION, **_TIMED}, "value_int__resample_1_day_count__max_agg"),
            _TimedRowsCreator,
            {"value_int__resample_1_day_count__max_agg": [1, 1, 1, 1]},
        ),
    ],
    ids=[
        "over_count",
        "count_next_to_chain",
        "typed_next_to_chain",
        "typed_resample_next_to_chain",
        "key_with_chain_separator",
        "two_keys",
        "no_keys",
        "rank_ordered_by_aggregate",
        "order_by_masked_sibling",
        "time_frame_behind_resample",
        "over_resample_count",
    ],
)
def test_chained_shapes_keep_their_values(
    features: list[Feature], creator: type[FeatureGroup], expected: dict[str, list[Any]]
) -> None:
    results = _run_pandas(features, creator)
    for name, values in expected.items():
        assert sort_none_last(_column(results, name)) == values, name


@pytest.mark.parametrize(
    "framework_path",
    [
        "mloda.user.duckdb:DuckDBFramework",
        "mloda.user.sqlite:SqliteFramework",
        "mloda.user.polars:PolarsLazyDataFrame",
        "mloda.user.python_dict:PythonDictFramework",
    ],
    ids=["duckdb", "sqlite", "polars_lazy", "python_dict"],
)
def test_aggregation_chain_on_other_frameworks(framework_path: str) -> None:
    module_name, _, class_name = framework_path.partition(":")
    backend = module_name.rsplit(".", 1)[-1]
    if backend in ("duckdb", "polars"):
        pytest.importorskip(backend)
    framework = getattr(importlib.import_module(module_name), class_name)
    creator = type(f"_{class_name}ChainCreator", (DataOperationsTestDataCreator,), {"compute_framework": framework})

    connection: Any = None
    if backend == "duckdb":
        connection = importlib.import_module("duckdb").connect()
    elif backend == "sqlite":
        connection = sqlite3.connect(":memory:")

    try:
        context = {"partition_by": ["region"]}
        results = mloda.run_all(
            [Feature(_AGG_CHAIN, options=_cascaded(context))],
            compute_frameworks=[framework],
            plugin_collector=enabled_with_implementations({creator, AggregationFeatureGroup}),
            data_access_collection=(
                None if connection is None else DataAccessCollection(connections={"db": connection})
            ),
        )
        (frame,) = [frame for frame in results if _AGG_CHAIN in available_columns(frame)]
        assert sort_none_last(extract_column(frame, _AGG_CHAIN)) == _SUMS
    finally:
        if connection is not None:
            connection.close()
