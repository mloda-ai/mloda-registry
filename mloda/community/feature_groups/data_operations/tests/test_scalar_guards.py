"""Arity contract of the shared scalar match_guards.

Sibling of ``test_op_token_guard.py``: what that file pins for ``is_op_token``, this
one pins for the remaining scalar ``PROPERTY_MAPPING`` keys. Core unwraps a singleton
container when it reads a property value (``feature_chain_parser._unpack_property_value``),
so ``("timestamp",)`` is valid caller syntax for one column reference and ``(5,)`` for one
number. Every key that is read back as a SINGLE value must accept that form, dispatch it
to the bare value, and reject multi-element containers, empty containers and wrong types
at match time rather than inside ``calculate_feature``.
"""

from __future__ import annotations

import importlib
from datetime import datetime, timezone
from typing import Any, Callable, cast

import pyarrow as pa
import pytest
from mloda.provider import FeatureGroup, FeatureSet, property_spec
from mloda.user import DataType, Feature, FeatureName, Options

from mloda.community.feature_groups.data_operations import base as data_operations_base
from mloda.community.feature_groups.data_operations.aggregation.base import (
    AggregationFeatureGroup,  # noqa: F401  (import registers the row-replacing group)
)
from mloda.community.feature_groups.data_operations.base import (
    assert_key_columns_present,
    assert_source_columns_present,
    available_columns,
    column_ref_value,
    is_column_ref,
    is_positive_int,
    is_scalar_number,
    key_column_features,
    positive_int_value,
    scalar_number_value,
)
from mloda.community.feature_groups.data_operations.row_changing.resample.base import ResampleFeatureGroup
from mloda.community.feature_groups.data_operations.row_preserving.binning.base import BinningFeatureGroup
from mloda.community.feature_groups.data_operations.row_preserving.ffill.base import FfillFeatureGroup
from mloda.community.feature_groups.data_operations.row_preserving.point_arithmetic.base import (
    PointArithmeticFeatureGroup,  # noqa: F401  (import registers the group)
)
from mloda.community.feature_groups.data_operations.row_preserving.rank.base import RankFeatureGroup
from mloda.community.feature_groups.data_operations.row_preserving.scalar_aggregate.base import (
    ScalarAggregateFeatureGroup,  # noqa: F401  (import registers the group)
)
from mloda.community.feature_groups.data_operations.row_preserving.scalar_arithmetic.base import (
    ScalarArithmeticFeatureGroup,  # noqa: F401  (import registers the group)
)
from mloda.community.feature_groups.data_operations.row_preserving.window_aggregation.base import (
    WindowAggregationFeatureGroup,
)
from mloda.testing.feature_groups.data_operations.helpers import (
    calculate_with,
    extract_column,
    feature_set_for,
    load_implementation,
)

# ---------------------------------------------------------------------------
# available_columns / assert_source_columns_present: one data factory per
# framework input type, lazily importing (and skipping) its optional dep.
# ---------------------------------------------------------------------------


_DEFAULT_COLUMNS: dict[str, list[int]] = {"a": [1], "b": [2]}


def _dict_data(columns: dict[str, list[int]] | None = None) -> dict[str, list[int]]:
    return columns or _DEFAULT_COLUMNS


def _pandas_data(columns: dict[str, list[int]] | None = None) -> Any:
    pd = pytest.importorskip("pandas")
    return pd.DataFrame(columns or _DEFAULT_COLUMNS)


def _pyarrow_data(columns: dict[str, list[int]] | None = None) -> Any:
    return pa.table(columns or _DEFAULT_COLUMNS)


def _polars_lazy_data(columns: dict[str, list[int]] | None = None) -> Any:
    pl = pytest.importorskip("polars")
    return pl.from_arrow(pa.table(columns or _DEFAULT_COLUMNS)).lazy()


def _duckdb_data(columns: dict[str, list[int]] | None = None) -> Any:
    pytest.importorskip("duckdb")
    from mloda.user.duckdb import DuckdbRelation

    from mloda.testing.feature_groups.data_operations.mixins.frameworks import duckdb_test_connection

    return DuckdbRelation.from_arrow(duckdb_test_connection(), pa.table(columns or _DEFAULT_COLUMNS))


def _sqlite_data(columns: dict[str, list[int]] | None = None) -> Any:
    import sqlite3

    from mloda.user.sqlite import SqliteRelation

    return SqliteRelation.from_arrow(sqlite3.connect(":memory:"), pa.table(columns or _DEFAULT_COLUMNS))


class TestIsColumnRefAccepts:
    @pytest.mark.parametrize(
        "value",
        [
            "timestamp",
            ("timestamp",),
            ["timestamp"],
            {"timestamp"},
            frozenset({"timestamp"}),
        ],
    )
    def test_plain_and_singleton_accepted(self, value: Any) -> None:
        """A plain column name and any single-element container are valid caller syntax."""
        assert is_column_ref(value) is True


class TestIsColumnRefRejects:
    @pytest.mark.parametrize(
        "value",
        [
            ["timestamp", "region"],
            ("timestamp", "region"),
            {"timestamp", "region"},
            frozenset({"timestamp", "region"}),
        ],
    )
    def test_multi_element_container_rejected(self, value: Any) -> None:
        """More than one column is a composite value, not a single column reference."""
        assert is_column_ref(value) is False

    @pytest.mark.parametrize(
        "value",
        [
            123,
            True,
            None,
            "",
            [],
            (),
            set(),
            frozenset(),
            [123],
            (None,),
        ],
    )
    def test_non_str_and_empty_rejected(self, value: Any) -> None:
        """Non-string, empty-string and empty containers are never column references."""
        assert is_column_ref(value) is False


class TestColumnRefValue:
    @pytest.mark.parametrize(
        "value",
        [
            "timestamp",
            ("timestamp",),
            ["timestamp"],
            {"timestamp"},
            frozenset({"timestamp"}),
        ],
    )
    def test_unwraps_to_bare_column_name(self, value: Any) -> None:
        """The unwrapper must yield the column name itself, never the container's string form."""
        assert column_ref_value(value) == "timestamp"


class TestIsScalarNumberAccepts:
    @pytest.mark.parametrize(
        "value",
        [
            5,
            -5,
            0,
            0.75,
            (5,),
            [5],
            {5},
            frozenset({5}),
            (0.75,),
            [0.75],
        ],
    )
    def test_plain_and_singleton_accepted(self, value: Any) -> None:
        assert is_scalar_number(value) is True


class TestIsScalarNumberRejects:
    @pytest.mark.parametrize(
        "value",
        [
            [5, 10],
            (5, 10),
            {5, 10},
            frozenset({5, 10}),
        ],
    )
    def test_multi_element_container_rejected(self, value: Any) -> None:
        assert is_scalar_number(value) is False

    @pytest.mark.parametrize(
        "value",
        [
            "5",
            None,
            [],
            (),
            set(),
            frozenset(),
            ["5"],
            (None,),
        ],
    )
    def test_non_number_and_empty_rejected(self, value: Any) -> None:
        assert is_scalar_number(value) is False

    @pytest.mark.parametrize("value", [True, False, (True,), [False]])
    def test_bool_rejected(self, value: Any) -> None:
        """bool subclasses int but is not a number here, the same rule is_positive_int applies."""
        assert is_scalar_number(value) is False


class TestScalarNumberValue:
    @pytest.mark.parametrize("value", [5, (5,), [5], {5}, frozenset({5})])
    def test_unwraps_to_bare_int(self, value: Any) -> None:
        assert scalar_number_value(value) == 5

    @pytest.mark.parametrize("value", [0.75, (0.75,), [0.75]])
    def test_unwraps_to_bare_float(self, value: Any) -> None:
        assert scalar_number_value(value) == 0.75


class TestIsPositiveIntSingleton:
    """is_positive_int gains the same arity contract; its value space is unchanged."""

    @pytest.mark.parametrize("value", [4, (4,), [4], {4}, frozenset({4})])
    def test_plain_and_singleton_accepted(self, value: Any) -> None:
        assert is_positive_int(value) is True

    @pytest.mark.parametrize(
        "value",
        [
            0,
            (0,),
            [0],
            -1,
            (-1,),
            (4, 5),
            [4, 5],
            (),
            [],
            True,
            (True,),
            "4",
            ("4",),
            (4.0,),
        ],
    )
    def test_non_positive_multi_and_wrong_type_rejected(self, value: Any) -> None:
        assert is_positive_int(value) is False


class TestPositiveIntValue:
    @pytest.mark.parametrize("value", [4, (4,), [4], {4}, frozenset({4})])
    def test_unwraps_to_bare_int(self, value: Any) -> None:
        assert positive_int_value(value) == 4


class TestSingletonMatchesEndToEnd:
    """The guards' arity contract must hold through ``match_feature_group_criteria``."""

    def test_singleton_n_bins_matches(self) -> None:
        options = Options(context={"binning_op": "bin", "n_bins": (5,), "in_features": "value_int"})
        assert BinningFeatureGroup.match_feature_group_criteria("my_result", options, None) is True

    def test_multi_element_n_bins_still_rejected(self) -> None:
        options = Options(context={"binning_op": "bin", "n_bins": [5, 10], "in_features": "value_int"})
        assert BinningFeatureGroup.match_feature_group_criteria("my_result", options, None) is False

    def test_singleton_order_by_matches(self) -> None:
        options = Options(
            context={
                "rank_type": "row_number",
                "in_features": "value_int",
                "partition_by": ["region"],
                "order_by": ("value_int",),
            }
        )
        assert RankFeatureGroup.match_feature_group_criteria("my_result", options, None) is True

    def test_multi_element_order_by_rejected(self) -> None:
        options = Options(context={"order_by": ["timestamp", "region"], "partition_by": ["region"]})
        assert FfillFeatureGroup.match_feature_group_criteria("amount__ffill", options, None) is False

    def test_non_string_order_by_rejected(self) -> None:
        options = Options(context={"order_by": 123, "partition_by": ["region"]})
        assert FfillFeatureGroup.match_feature_group_criteria("amount__ffill", options, None) is False


class TestAvailableColumns:
    """``available_columns`` dispatches on the input type, one factory per framework."""

    @pytest.mark.parametrize(
        "make_data",
        [
            pytest.param(_dict_data, id="dict"),
            pytest.param(_pandas_data, id="pandas"),
            pytest.param(_pyarrow_data, id="pyarrow"),
            pytest.param(_polars_lazy_data, id="polars_lazy"),
            pytest.param(_duckdb_data, id="duckdb"),
            pytest.param(_sqlite_data, id="sqlite"),
        ],
    )
    def test_returns_column_names_per_framework(self, make_data: Callable[[], Any]) -> None:
        assert available_columns(make_data()) == ["a", "b"]

    def test_pandas_column_name_collision_with_dispatch_helper_names(self) -> None:
        """Dispatch is on the class, so a pandas column named ``column_names`` or
        ``collect_schema`` must not hijack the pandas branch."""
        pd = pytest.importorskip("pandas")
        df = pd.DataFrame({"column_names": [1], "collect_schema": [2]})
        assert available_columns(df) == ["column_names", "collect_schema"]


class TestAssertSourceColumnsPresent:
    """``assert_source_columns_present`` raises on the first missing column, with a fixed message shape."""

    def test_passes_when_all_columns_present(self) -> None:
        assert_source_columns_present({"a": [1], "b": [2]}, ["a", "b"])

    def test_raises_for_first_missing_column(self) -> None:
        with pytest.raises(
            ValueError,
            match=r"Source column 'c' is not present in the dict input; available: \['a', 'b'\]",
        ):
            assert_source_columns_present({"a": [1], "b": [2]}, ["a", "c"])

    def test_message_names_the_input_type(self) -> None:
        pd = pytest.importorskip("pandas")
        df = pd.DataFrame({"a": [1]})
        with pytest.raises(ValueError, match=r"is not present in the DataFrame input; available: \['a'\]"):
            assert_source_columns_present(df, ["missing"])

    # -- Case sensitivity: exact match everywhere, SQL relations included ---

    @pytest.mark.parametrize(
        "make_data",
        [
            pytest.param(lambda: _dict_data({"Val": [1]}), id="dict"),
            pytest.param(lambda: _pandas_data({"Val": [1]}), id="pandas"),
            pytest.param(lambda: _pyarrow_data({"Val": [1]}), id="pyarrow"),
            pytest.param(lambda: _polars_lazy_data({"Val": [1]}), id="polars_lazy"),
            pytest.param(lambda: _duckdb_data({"Val": [1]}), id="duckdb"),
            pytest.param(lambda: _sqlite_data({"Val": [1]}), id="sqlite"),
        ],
    )
    def test_case_mismatch_rejected_for_every_framework(self, make_data: Callable[[], Any]) -> None:
        """Only column 'Val' exists; requesting 'val' must be rejected (exact-name match, no SQL case folding)."""
        with pytest.raises(ValueError, match=r"Source column 'val' is not present"):
            assert_source_columns_present(make_data(), ["val"])

    def test_label_overrides_the_message_prefix(self) -> None:
        with pytest.raises(ValueError, match=r"time_column 'ts' is not present in the dict input"):
            assert_source_columns_present({"a": [1]}, ["ts"], label="time_column")


class TestAssertKeyColumnsPresent:
    """``assert_key_columns_present`` checks partition, order and mask columns with per-role labels."""

    def test_passes_when_nothing_to_check(self) -> None:
        assert_key_columns_present({"a": [1]})
        assert_key_columns_present({"a": [1]}, partition_by=[], order_by=None, mask_spec=[])

    def test_passes_when_all_columns_present(self) -> None:
        assert_key_columns_present(
            {"a": [1], "b": [2], "c": [3]}, partition_by=["a"], order_by="b", mask_spec=[("c", "equal", 1)]
        )

    def test_missing_partition_by_column_rejected(self) -> None:
        with pytest.raises(ValueError, match=r"partition_by 'x' is not present in the dict input"):
            assert_key_columns_present({"a": [1]}, partition_by=["a", "x"])

    def test_missing_order_by_column_rejected(self) -> None:
        with pytest.raises(ValueError, match=r"order_by 'x' is not present in the dict input"):
            assert_key_columns_present({"a": [1]}, order_by="x")

    def test_missing_mask_column_rejected(self) -> None:
        with pytest.raises(ValueError, match=r"mask column 'x' is not present in the dict input"):
            assert_key_columns_present({"a": [1]}, mask_spec=[("a", "equal", 1), ("x", "equal", 1)])

    def test_order_label_overrides_the_order_by_label(self) -> None:
        with pytest.raises(ValueError, match=r"time_column 'ts' is not present in the dict input"):
            assert_key_columns_present({"a": [1]}, order_by="ts", order_label="time_column")


_GROUPED_SOURCE = Feature("x_max", Options(group={"aggregation_type": "max", "in_features": "x"}))


class TestKeyColumnFeatures:
    """Over non-reducer sources ``key_column_features`` returns plain ``Feature(name)`` keys without source options."""

    @pytest.mark.parametrize(
        "options, expected",
        [
            ({"partition_by": ["region", "team"]}, {"region", "team"}),
            ({"partition_by": None}, set()),
            ({"partition_by": []}, set()),
            ({"order_by": ("ts",)}, {"ts"}),
            ({"mask": ("flag", "equal", 1)}, {"flag"}),
            ({"mask": [("flag", "equal", 1), ("kind", "equal", 2)]}, {"flag", "kind"}),
        ],
    )
    def test_keys_are_plain_features(self, options: dict[str, Any], expected: set[str]) -> None:
        keys = key_column_features(Options(context=options), [_GROUPED_SOURCE], consumer_group=FeatureGroup)
        assert keys == {Feature(name) for name in expected}
        assert all(not key.options.group for key in keys)

    def test_dedupes_against_source_of_same_name(self) -> None:
        source = Feature("region", Options(group={"k": "v"}))
        keys = key_column_features(
            Options(context={"partition_by": ["region", "team"]}), [source], consumer_group=FeatureGroup
        )
        assert keys == {Feature("team")}

    @pytest.mark.parametrize("key", ["order_by", "time_column"])
    @pytest.mark.parametrize("value", [["ts", "other"], ("ts", "other"), ""])
    def test_non_column_ref_is_not_declared(self, key: str, value: Any) -> None:
        assert (
            key_column_features(Options(context={key: value}), [_GROUPED_SOURCE], consumer_group=FeatureGroup) == set()
        )


def _names(keys: set[Feature]) -> set[str]:
    return {str(key.name) for key in keys}


def _assert_part(
    keys: set[Feature],
    name: str,
    context: dict[str, Any],
    group: dict[str, Any] | None = None,
    forward_group: bool | None = None,
) -> Feature:
    """The single declared key is the part ``name`` with these options (Options equality ignores context)."""
    assert _names(keys) == {name}
    (part,) = keys
    assert part.options.group == (group or {})
    assert part.options.context == context
    assert part.forward_group is forward_group
    return part


class TestKeyColumnFeaturesRowReplacingSource:
    """A source made by a row-replacing group hands its keys on as the reducer's output parts."""

    _OPTIONS = Options(context={"partition_by": ["region"]})
    _CASCADE = Options(context={"partition_by": ["region"]}, cascade_context_keys=frozenset({"partition_by"}))

    @pytest.mark.parametrize(
        "source_name", ["value_int__sum_agg", "value_int__sum_agg__sum_window"], ids=["direct", "two_steps_downstream"]
    )
    def test_name_matched_source_without_partition_by_yields_no_keys(self, source_name: str) -> None:
        assert key_column_features(self._OPTIONS, [Feature(source_name)], consumer_group=FeatureGroup) == set()

    def test_configuration_based_aggregation_source_yields_the_part(self) -> None:
        context = {"aggregation_type": "sum", "in_features": "value_int", "partition_by": ["region"]}
        source = Feature("my_sum", Options(context=context))
        keys = key_column_features(self._OPTIONS, [source], consumer_group=FeatureGroup)
        _assert_part(keys, "my_sum~region", context)

    @pytest.mark.parametrize(
        ("source_name", "forward_group", "context"),
        [
            ("value_int__sum_agg", None, {}),
            ("value_int__sum_agg__sum_window", False, {"partition_by": ["region"]}),
            ("value_int__sum_agg__sum_scalar", False, {"partition_by": ["region"]}),
            ("value_int__sum_agg__add_constant", False, {"partition_by": ["region"]}),
        ],
        ids=["direct", "two_steps_downstream", "scalar_aggregate_between", "scalar_arithmetic_between"],
    )
    def test_name_matched_source_reached_by_partition_by_yields_the_part(
        self, source_name: str, forward_group: bool | None, context: dict[str, Any]
    ) -> None:
        keys = key_column_features(self._CASCADE, [Feature(source_name)], consumer_group=FeatureGroup)
        _assert_part(keys, "value_int__sum_agg~region", context, forward_group=forward_group)

    def test_level_no_operation_group_computes_declares_nothing(self) -> None:
        source = Feature("value_int__sum_agg__per_head")
        assert key_column_features(self._CASCADE, [source], consumer_group=WindowAggregationFeatureGroup) == set()

    def test_point_arithmetic_of_two_aggregates_declares_a_part_of_one_operand(self) -> None:
        source = Feature("value_int__sum_agg&value_float__sum_agg__add_point")
        keys = key_column_features(self._CASCADE, [source], consumer_group=WindowAggregationFeatureGroup)
        assert len(keys) == 1
        assert _names(keys) <= {"value_int__sum_agg~region", "value_float__sum_agg~region"}

    def test_plain_source_still_yields_keys(self) -> None:
        assert key_column_features(self._OPTIONS, [Feature("value_int")], consumer_group=FeatureGroup) == {
            Feature("region")
        }

    def test_configuration_based_source_over_nested_aggregation_yields_the_part(self) -> None:
        inner_context = {"aggregation_type": "sum", "in_features": "value_int", "partition_by": ["region"]}
        inner = Feature("my_sum", Options(context=inner_context))
        outer_context = {"window_aggregation_type": "max", "in_features": inner, "partition_by": ["region"]}
        source = Feature("my_window_max", Options(context=outer_context))
        keys = key_column_features(self._OPTIONS, [source], consumer_group=FeatureGroup)
        _assert_part(keys, "my_sum~region", inner_context, forward_group=False)

    @staticmethod
    def _config_aggregation(**kwargs: Any) -> Feature:
        return Feature("my_sum", Options(context={"aggregation_type": "sum", "in_features": "value_int"}), **kwargs)

    @pytest.mark.parametrize(
        ("consumer", "source_kwargs"),
        [
            (
                Options(context={"partition_by": ["region"]}, propagate_context_keys=frozenset({"partition_by"})),
                {},
            ),
            (
                Options(context={"partition_by": ["region"]}, cascade_context_keys=frozenset({"partition_by"})),
                {},
            ),
            (Options(group={"partition_by": ["region"]}), {}),
            (Options(context={"partition_by": ["region"]}), {"inherit_context_keys": frozenset({"partition_by"})}),
            (
                Options(context={"partition_by": ["region"]}, cascade_context_keys=frozenset({"partition_by"})),
                {"feature_group": "AggregationFeatureGroup"},
            ),
        ],
        ids=["propagate", "cascade", "group", "pull", "scoped_by_name"],
    )
    def test_aggregation_source_with_partition_by_forwarded_by_consumer_yields_the_part(
        self, consumer: Options, source_kwargs: dict[str, Any]
    ) -> None:
        source = self._config_aggregation(**source_kwargs)
        keys = key_column_features(consumer, [source], consumer_group=FeatureGroup)
        own = {"aggregation_type": "sum", "in_features": "value_int"}
        part = _assert_part(keys, "my_sum~region", own)
        assert part.inherit_context_keys == source.inherit_context_keys
        assert part.feature_group_scope == source.feature_group_scope
        assert "partition_by" not in source.options

    @pytest.mark.parametrize(
        ("forwarding_key", "reaches"),
        [("cascade_context_keys", True), ("propagate_context_keys", False)],
        ids=["cascade_reaches_nested", "propagate_stops_at_direct_child"],
    )
    def test_nested_source_with_partition_by_forwarded_by_consumer(self, forwarding_key: str, reaches: bool) -> None:
        forwarding: dict[str, Any] = {forwarding_key: frozenset({"partition_by"})}
        consumer = Options(context={"partition_by": ["region"]}, **forwarding)
        outer_context = {"window_aggregation_type": "max", "in_features": self._config_aggregation()}
        source = Feature("my_window_max", Options(context=outer_context))
        keys = key_column_features(consumer, [source], consumer_group=FeatureGroup)
        if not reaches:
            assert keys == {Feature("region")}
            return
        context = {"aggregation_type": "sum", "in_features": "value_int", "partition_by": ["region"]}
        _assert_part(keys, "my_sum~region", context, forward_group=False)

    def test_source_blocking_forwarding_still_yields_keys(self) -> None:
        consumer = Options(context={"partition_by": ["region"]}, propagate_context_keys=frozenset({"partition_by"}))
        source = self._config_aggregation(forward_group=False)
        assert key_column_features(consumer, [source], consumer_group=FeatureGroup) == {Feature("region")}

    def test_forwarding_conflict_does_not_raise(self) -> None:
        consumer = Options(context={"partition_by": ["region"]}, propagate_context_keys=frozenset({"partition_by"}))
        context = {"aggregation_type": "sum", "in_features": "value_int", "partition_by": ["team"]}
        source = Feature("my_sum", Options(context=context))
        assert key_column_features(consumer, [source], consumer_group=FeatureGroup) == set()

    def test_subclass_inheriting_replaces_rows_is_registered(self) -> None:
        import gc

        registry = data_operations_base._ROW_REPLACING_GROUPS
        before = list(registry)

        class _LocalMyAggFeatureGroup(AggregationFeatureGroup):
            PREFIX_PATTERN = r".*__([\w]+)_myagg$"

        try:
            assert registry == [*before, _LocalMyAggFeatureGroup]
            assert (
                key_column_features(self._OPTIONS, [Feature("value_int__sum_myagg")], consumer_group=FeatureGroup)
                == set()
            )
        finally:
            # A local subclass registers itself for the rest of the worker's
            # session, so later tests that resolve *_myagg names would see it.
            if _LocalMyAggFeatureGroup in registry:
                registry.remove(_LocalMyAggFeatureGroup)
            del _LocalMyAggFeatureGroup
            gc.collect()

        assert registry == before

    def test_consumer_local_key_is_not_previewed_on_the_source(self) -> None:
        class _Mapping:
            PROPERTY_MAPPING = {"partition_by": property_spec("Columns to partition by", forward_to_inputs=False)}

        consumer = Options(group={"partition_by": ["region"]})
        source = self._config_aggregation()
        keys = key_column_features(consumer, [source], consumer_group=cast(type[FeatureGroup], _Mapping))
        assert keys == {Feature("region")}

    def test_input_features_passes_its_own_class_as_consumer_group(self) -> None:
        import gc

        class _LocalRankFeatureGroup(RankFeatureGroup):
            PREFIX_PATTERN = r".*__([\w]+)_localranked$"
            PROPERTY_MAPPING = {
                **RankFeatureGroup.PROPERTY_MAPPING,
                "partition_by": property_spec("Columns to partition by", forward_to_inputs=False),
            }

        try:
            options = Options(
                group={"partition_by": ["region"]},
                context={"rank_type": "row_number", "in_features": self._config_aggregation(), "order_by": "value_int"},
            )
            name = FeatureName("my_rank")
            local_keys = _LocalRankFeatureGroup().input_features(options, name) or set()
            parent_keys = RankFeatureGroup().input_features(options, name) or set()
            assert Feature("region") in local_keys
            assert Feature("region") not in parent_keys
            assert "my_sum~region" in _names(parent_keys)
        finally:
            del _LocalRankFeatureGroup
            gc.collect()

    @staticmethod
    def _reducer_source(partition_by: list[str], **kwargs: Any) -> Feature:
        return Feature("value_int__sum_agg", Options(context={"partition_by": partition_by}), **kwargs)

    @pytest.mark.parametrize(
        ("group", "context", "expected"),
        [
            (AggregationFeatureGroup, {"partition_by": ["region"]}, {"region"}),
            (AggregationFeatureGroup, {"partition_by": ["a__b"]}, {"a_~_b"}),
            (AggregationFeatureGroup, {"partition_by": ["a___b"]}, {"a_~_~_b"}),
            (AggregationFeatureGroup, {"partition_by": [" padded ", "a_~_b", "region"]}, {"region"}),
            (AggregationFeatureGroup, {"partition_by": ["region"], "mask": ("flag", "equal", 1)}, {"region"}),
            (AggregationFeatureGroup, {"partition_by": []}, None),
            (ResampleFeatureGroup, {"partition_by": ["region"], "time_column": "ts"}, {"region", "ts"}),
            (WindowAggregationFeatureGroup, {"partition_by": ["region"]}, None),
        ],
        ids=["plain", "escaped", "escaped_run", "unrepresentable", "mask", "no_keys", "resample", "row_preserving"],
    )
    def test_output_parts_are_the_escaped_key_columns(
        self, group: type[FeatureGroup], context: dict[str, Any], expected: set[str] | None
    ) -> None:
        parts = group.output_parts("value_int__sum_agg", Options(context=context))
        assert (None if parts is None else set(parts)) == expected

    def test_key_with_the_chain_separator_is_declared_escaped(self) -> None:
        keys = key_column_features(
            Options(context={"partition_by": ["a__b"]}),
            [self._reducer_source(["a__b"])],
            consumer_group=FeatureGroup,
        )
        _assert_part(keys, "value_int__sum_agg~a_~_b", {"partition_by": ["a__b"]})

    @pytest.mark.parametrize(
        ("source", "expected", "forward_group"),
        [
            (
                Feature("value_int__sum_agg__sum_window"),
                {"value_int__sum_agg~region", "value_int__sum_agg"},
                False,
            ),
            # The source itself is the order_by column, so only the other keys are declared.
            (
                Feature("value_int__sum_agg", Options(context={"partition_by": ["region"]})),
                {"value_int__sum_agg~region"},
                None,
            ),
        ],
        ids=["downstream_of_the_reducer", "direct_reducer_source"],
    )
    def test_key_naming_the_reducer_is_declared(
        self, source: Feature, expected: set[str], forward_group: bool | None
    ) -> None:
        context = {"partition_by": ["region"], "order_by": "value_int__sum_agg"}
        consumer = Options(context=context, cascade_context_keys=frozenset(context))
        keys = key_column_features(consumer, [source], consumer_group=FeatureGroup)
        assert _names(keys) == expected
        own = context if forward_group is False else {"partition_by": ["region"]}
        assert all(key.options.context == own and key.forward_group is forward_group for key in keys)

    @pytest.mark.parametrize(
        ("consumer_context", "partition_by", "source_kwargs"),
        [
            ({"order_by": "value_int__max_agg"}, ["region"], {}),
            ({"order_by": "no_such_column"}, ["region"], {}),
            ({"partition_by": [" padded "]}, [" padded "], {}),
            ({"partition_by": ["a_~_b"]}, ["a_~_b"], {}),
            ({"mask": ("flag", "equal", 1)}, ["region"], {}),
            ({"partition_by": ["region"]}, ["region"], {"feature_group": "WindowAggregationFeatureGroup"}),
        ],
        ids=["sibling", "unknown_key", "padded", "escape_marker", "mask_only", "scoped_elsewhere"],
    )
    def test_key_that_is_no_part_declares_nothing(
        self, consumer_context: dict[str, Any], partition_by: list[str], source_kwargs: dict[str, Any]
    ) -> None:
        source = self._reducer_source(partition_by, **source_kwargs)
        assert key_column_features(Options(context=consumer_context), [source], consumer_group=FeatureGroup) == set()

    @pytest.mark.parametrize("nested", [False, True], ids=["direct", "nested"])
    def test_part_takes_over_the_source_identity_and_directives(self, nested: bool) -> None:
        pytest.importorskip("pandas")
        importlib.import_module("mloda.user.pandas")  # registers the framework named below
        source = self._reducer_source(
            ["region"],
            domain="sales",
            compute_framework="PandasDataFrame",
            implementation="PandasAggregation",
            feature_group=AggregationFeatureGroup,
            data_type=DataType.INT64,
            forward_group_exclude=frozenset({"unit"}),
            connection=object(),
        )
        consumed = source
        if nested:
            context = {"window_aggregation_type": "max", "in_features": source, "partition_by": ["region"]}
            consumed = Feature("my_window_max", Options(context=context))
        keys = key_column_features(
            Options(context={"partition_by": ["region"]}), [consumed], consumer_group=FeatureGroup
        )
        forward_group = False if nested else None
        part = _assert_part(
            keys, "value_int__sum_agg~region", {"partition_by": ["region"]}, forward_group=forward_group
        )
        assert part.domain == source.domain
        assert part.compute_frameworks == source.compute_frameworks
        assert part.implementation_pin == source.implementation_pin
        assert part.feature_group_scope == source.feature_group_scope
        assert source.framework_pinned and part.framework_pinned
        assert part.connection is source.connection is not None
        if not nested:
            # A nested part takes the options already forwarded and forwards nothing more.
            assert part.forward_group_exclude == source.forward_group_exclude
        assert part.data_type is None
        assert part.uuid != source.uuid


# ---------------------------------------------------------------------------
# The key-column reader
# ---------------------------------------------------------------------------

_AGGREGATION_PACKAGE = "mloda.community.feature_groups.data_operations.aggregation"
_WINDOW_PACKAGE = "mloda.community.feature_groups.data_operations.row_preserving.window_aggregation"
_READERS = {
    "pandas_aggregation": (_AGGREGATION_PACKAGE, "PandasAggregation", "max_agg", _pandas_data, [5, 7]),
    "pyarrow_aggregation": (_AGGREGATION_PACKAGE, "PyArrowAggregation", "max_agg", _pyarrow_data, [5, 7]),
    "pandas_window_aggregation": (_WINDOW_PACKAGE, "PandasWindowAggregation", "sum_window", _pandas_data, [6, 6, 7]),
}


def _reader_step(operation: str, declared: tuple[str, ...], partition_by: list[str] | None = None) -> FeatureSet:
    """A planned step over ``value_int__sum_agg`` as the planner builds it, with its declared input columns."""
    name = f"value_int__sum_agg__{operation}"
    features = FeatureSet()
    features.add(Feature(name, options=Options(context={"partition_by": partition_by or ["region"]})))
    features.declared_input_columns = {name: declared}
    return features


@pytest.mark.parametrize(
    ("reader", "real_region"),
    [*((reader, None) for reader in _READERS), ("pandas_window_aggregation", ["A", "B", "B"])],
    ids=[*_READERS, "pandas_window_real_region_wins"],
)
def test_reader_computes_from_the_declared_part_alone(reader: str, real_region: list[str] | None) -> None:
    package, implementation_name, operation, make_data, expected = _READERS[reader]
    implementation = load_implementation(package, reader, implementation_name)
    # The undeclared part sorts first and would give a single group.
    columns: dict[str, list[Any]] = {
        "aaa~region": ["Z", "Z", "Z"],
        "value_int__sum_agg": [1, 5, 7],
        "value_int__sum_agg~region": ["A", "A", "B"],
    }
    if real_region is not None:
        columns["region"] = real_region
        expected = [1, 12, 12]
    data = make_data(columns)
    features = _reader_step(operation, ("value_int__sum_agg", "value_int__sum_agg~region"))

    result = calculate_with(implementation, data, features)

    name = f"value_int__sum_agg__{operation}"
    values = extract_column(result, name)
    assert (sorted(values) if operation == "max_agg" else values) == expected
    assert available_columns(data) == list(columns)
    if operation == "sum_window":
        # A row-preserving step returns no key column the reader copied in.
        assert available_columns(result) == [*columns, name]
        if real_region is not None:
            assert extract_column(result, "region") == real_region


@pytest.mark.parametrize(
    ("reader", "partition_by", "part", "declared_part", "missing"),
    [
        *((reader, ["region"], "other~region", None, "region") for reader in _READERS),
        # ``a_~_b`` is the part of ``a__b`` only, so it must not fill the column spelled ``a_~_b``.
        ("pandas_aggregation", ["a__b", "a_~_b"], "value_int__sum_agg~a_~_b", "value_int__sum_agg~a_~_b", "a_~_b"),
        ("pandas_aggregation", ["region"], "other~region", "value_int__sum_agg~region", "region"),
    ],
    ids=[*_READERS, "part_of_another_key", "declared_part_not_in_the_data"],
)
def test_reader_without_a_usable_part_keeps_the_presence_error(
    reader: str, partition_by: list[str], part: str, declared_part: str | None, missing: str
) -> None:
    package, implementation_name, operation, make_data, _ = _READERS[reader]
    implementation = load_implementation(package, reader, implementation_name)
    data = make_data({"value_int__sum_agg": [1, 5, 7], part: [1, 1, 2]})
    declared = ("value_int__sum_agg", *([declared_part] if declared_part else []))

    with pytest.raises(ValueError, match=f"partition_by '{missing}' is not present"):
        calculate_with(implementation, data, _reader_step(operation, declared, partition_by))


def test_resample_reads_its_time_column_from_the_declared_part() -> None:
    """The reader also covers ``time_column``, which no partition_by case reaches."""
    pd = pytest.importorskip("pandas")
    package = "mloda.community.feature_groups.data_operations.row_changing.resample"
    implementation = load_implementation(package, "pandas_resample", "PandasResample")
    lower = "value__resample_1_hour_sum"
    name = f"{lower}__resample_1_day_sum"
    stamps = [datetime(2024, 1, day, hour, tzinfo=timezone.utc) for day, hour in ((1, 8), (1, 9), (2, 8))]
    data = pd.DataFrame({lower: [1, 5, 7], f"{lower}~ts": stamps})
    features = feature_set_for(name, Options(context={"time_column": "ts"}))
    features.declared_input_columns = {name: (lower, f"{lower}~ts")}

    result = calculate_with(implementation, data, features)

    assert sorted(extract_column(result, name)) == [6, 7]
    assert list(data.columns) == [lower, f"{lower}~ts"]


def test_requested_part_of_an_escaped_key_returns_that_column() -> None:
    """With keys ``a__b`` and ``a_~_b``, the part ``a_~_b`` holds the values of ``a__b``."""
    implementation = load_implementation(_AGGREGATION_PACKAGE, "pandas_aggregation", "PandasAggregation")
    columns: dict[str, list[Any]] = {"value_int": [1, 5, 7], "a__b": ["A", "A", "B"], "a_~_b": ["x", "x", "y"]}
    data = _pandas_data(columns)
    features = feature_set_for("value_int__sum_agg", Options(context={"partition_by": ["a__b", "a_~_b"]}))
    next(iter(features.features)).requested_parts = frozenset({"a_~_b"})

    result = calculate_with(implementation, data, features)

    assert extract_column(result, "value_int__sum_agg~a_~_b") == extract_column(result, "a__b")
