"""Runtime catalog of built-in data operations (issue #247).

The ``data_operations`` package init must export a ``DataOperationsCatalog``
(implemented in a sibling ``catalog.py``) that describes every built-in data
operation and its per-framework capability. Capability is derived from the
mloda core match-time machinery: per operation group and Implementation, a subtype is
supported on a framework iff ``match_feature_group_criteria`` is truthy AND
``supports_compute_framework`` returns True for that framework. Frameworks
without an implementation are simply absent from ``OperationInfo.frameworks``.
"""

from __future__ import annotations

import dataclasses
import importlib.util
from collections.abc import Mapping

import pytest
from mloda.provider import Divergence, DivergenceKind

from mloda.community.feature_groups.data_operations import DataOperationsCatalog, OperationInfo

EXPECTED_OPERATION_NAMES: list[str] = [
    "aggregation",
    "binning",
    "datetime",
    "ema",
    "ffill",
    "frame_aggregate",
    "lookup",
    "offset",
    "percentile",
    "point_arithmetic",
    "rank",
    "resample",
    "scalar_aggregate",
    "scalar_arithmetic",
    "sessionization",
    "string",
    "time_bucketization",
    "window_aggregation",
]

AGGREGATION_SUBTYPES: frozenset[str] = frozenset(
    {
        "sum",
        "avg",
        "mean",
        "count",
        "min",
        "max",
        "std",
        "var",
        "std_pop",
        "std_samp",
        "var_pop",
        "var_samp",
        "median",
        "mode",
        "nunique",
        "first",
        "last",
    }
)

FRAME_AGGREGATE_SUBTYPES: frozenset[str] = frozenset(
    {
        "rolling",
        "time:second",
        "time:minute",
        "time:hour",
        "time:day",
        "time:week",
        "time:month",
        "time:year",
        "cumulative",
        "expanding",
    }
)

OFFSET_SUBTYPES: frozenset[str] = frozenset({"lag", "lead", "diff", "pct_change", "first_value", "last_value"})

RANK_SUBTYPES: frozenset[str] = frozenset(
    {"row_number", "rank", "dense_rank", "percent_rank", "ntile", "top", "bottom"}
)


# ---------------------------------------------------------------------------
# OperationInfo shape
# ---------------------------------------------------------------------------


class TestOperationInfoShape:
    def test_operation_info_is_dataclass(self) -> None:
        """OperationInfo is a dataclass type."""
        assert dataclasses.is_dataclass(OperationInfo)

    def test_operation_info_field_names(self) -> None:
        """OperationInfo exposes exactly the documented fields."""
        field_names = {f.name for f in dataclasses.fields(OperationInfo)}
        assert field_names == {"name", "prefix_pattern", "subtype_label", "subtypes", "frameworks", "divergences"}

    def test_operation_info_is_frozen(self) -> None:
        """OperationInfo instances are immutable (frozen dataclass)."""
        info = DataOperationsCatalog.get("aggregation")
        with pytest.raises(dataclasses.FrozenInstanceError):
            info.name = "renamed"  # type: ignore[misc]

    def test_field_value_types(self) -> None:
        """Fields carry the documented runtime types."""
        info = DataOperationsCatalog.get("aggregation")
        assert isinstance(info.name, str)
        assert isinstance(info.prefix_pattern, str)
        assert isinstance(info.subtype_label, str)
        assert isinstance(info.subtypes, tuple)
        assert isinstance(info.frameworks, Mapping)
        assert isinstance(info.frameworks["SqliteFramework"], frozenset)

    def test_frameworks_mapping_is_immutable(self) -> None:
        """Mutating the frameworks mapping raises TypeError (read-only proxy)."""
        info = DataOperationsCatalog.get("aggregation")
        with pytest.raises(TypeError):
            info.frameworks["SqliteFramework"] = frozenset()  # type: ignore[index]

    def test_divergences_mapping_is_immutable(self) -> None:
        """Mutating the divergences mapping raises TypeError (read-only proxy)."""
        info = DataOperationsCatalog.get("aggregation")
        with pytest.raises(TypeError):
            info.divergences["SqliteFramework"] = ()  # type: ignore[index]


# ---------------------------------------------------------------------------
# DataOperationsCatalog.list()
# ---------------------------------------------------------------------------


class TestList:
    def test_lists_all_operations_sorted_by_name(self) -> None:
        """list() returns all 17 built-in operations sorted by name."""
        names = [info.name for info in DataOperationsCatalog.list()]
        assert names == EXPECTED_OPERATION_NAMES

    def test_entries_are_operation_info(self) -> None:
        """Every list() entry is an OperationInfo."""
        assert all(isinstance(info, OperationInfo) for info in DataOperationsCatalog.list())

    def test_list_is_deterministic(self) -> None:
        """Successive list() calls and a rebuild after cache_clear return equal results."""
        from mloda.community.feature_groups.data_operations.catalog import _load_catalog

        first = DataOperationsCatalog.list()
        assert first == DataOperationsCatalog.list()
        _load_catalog.cache_clear()
        try:
            assert DataOperationsCatalog.list() == first
        finally:
            _load_catalog.cache_clear()


# ---------------------------------------------------------------------------
# DataOperationsCatalog.get()
# ---------------------------------------------------------------------------


class TestGet:
    def test_get_returns_named_operation(self) -> None:
        """get(name) returns the OperationInfo for that operation."""
        info = DataOperationsCatalog.get("aggregation")
        assert isinstance(info, OperationInfo)
        assert info.name == "aggregation"

    def test_unknown_name_raises_value_error(self) -> None:
        """Unknown operation names raise ValueError."""
        with pytest.raises(ValueError):
            DataOperationsCatalog.get("no_such_operation")

    def test_unknown_name_error_lists_valid_operations(self) -> None:
        """The ValueError message echoes the rejected name and lists all valid operations."""
        with pytest.raises(ValueError) as exc_info:
            DataOperationsCatalog.get("no_such_operation")
        message = str(exc_info.value)
        assert "no_such_operation" in message
        for name in EXPECTED_OPERATION_NAMES:
            assert name in message


# ---------------------------------------------------------------------------
# Per-operation cells
# ---------------------------------------------------------------------------


class TestAggregationCell:
    def test_prefix_pattern(self) -> None:
        """aggregation carries the production base class PREFIX_PATTERN."""
        info = DataOperationsCatalog.get("aggregation")
        assert info.prefix_pattern == r".*__([\w]+)_agg$"

    def test_subtype_label(self) -> None:
        info = DataOperationsCatalog.get("aggregation")
        assert info.subtype_label == "agg type"

    def test_subtype_universe(self) -> None:
        """aggregation defines 17 subtypes including median, mean and mode."""
        info = DataOperationsCatalog.get("aggregation")
        assert info.subtypes is not None
        assert len(info.subtypes) == 17
        assert set(info.subtypes) == set(AGGREGATION_SUBTYPES)
        assert {"median", "mean", "mode"} <= set(info.subtypes)

    def test_sqlite_supports_only_native_functions(self) -> None:
        """SQLite supports exactly the six natively computable agg types."""
        info = DataOperationsCatalog.get("aggregation")
        assert info.frameworks["SqliteFramework"] == frozenset({"sum", "avg", "mean", "count", "min", "max"})

    def test_pandas_supports_full_universe(self) -> None:
        """Pandas supports the full 17-entry aggregation-type set."""
        pytest.importorskip("pandas")
        info = DataOperationsCatalog.get("aggregation")
        assert info.frameworks["PandasDataFrame"] == AGGREGATION_SUBTYPES

    def test_pyarrow_excludes_median_and_mode(self) -> None:
        """PyArrow supports everything except median and mode (15 entries)."""
        pytest.importorskip("pyarrow")
        info = DataOperationsCatalog.get("aggregation")
        pyarrow_set = info.frameworks["PyArrowTable"]
        assert pyarrow_set == AGGREGATION_SUBTYPES - {"median", "mode"}
        assert pyarrow_set is not None
        assert len(pyarrow_set) == 15


class TestAggregationFrameworksIgnoreUserSubclasses:
    def test_user_compute_framework_subclass_is_not_a_catalog_framework(self) -> None:
        """Only the real frameworks key the catalog, not a user subclass reached through an Implementation."""
        import gc

        from mloda.user.duckdb import DuckDBFramework
        from mloda.user.pandas import PandasDataFrame
        from mloda.user.polars import PolarsLazyDataFrame
        from mloda.user.pyarrow import PyArrowTable
        from mloda.user.python_dict import PythonDictFramework
        from mloda.user.sqlite import SqliteFramework

        from mloda.community.feature_groups.data_operations.catalog import _load_catalog

        real = (
            DuckDBFramework,
            PandasDataFrame,
            PolarsLazyDataFrame,
            PyArrowTable,
            PythonDictFramework,
            SqliteFramework,
        )
        expected = {fw.__name__ for fw in real if fw.is_available()}

        _load_catalog.cache_clear()
        try:

            class _MyPandas(PandasDataFrame):
                pass

            assert set(DataOperationsCatalog.get("aggregation").frameworks) == expected
        finally:
            _load_catalog.cache_clear()
            del _MyPandas
            gc.collect()


class TestStringCell:
    def test_sqlite_supports_only_trim_and_length(self) -> None:
        """SQLite string refuses upper/lower/reverse at match time; the catalog must reflect it."""
        info = DataOperationsCatalog.get("string")
        assert info.frameworks["SqliteFramework"] == frozenset({"trim", "length"})


class TestEmaCell:
    def test_has_no_subtype_axis(self) -> None:
        """ema has no subtype axis, so subtypes is None."""
        info = DataOperationsCatalog.get("ema")
        assert info.subtypes is None

    def test_framework_keys_and_values(self) -> None:
        """ema exists on Pandas, Polars lazy, and Python dict; values are None (no subtype axis)."""
        pytest.importorskip("pandas")
        pytest.importorskip("polars")
        info = DataOperationsCatalog.get("ema")
        assert set(info.frameworks) == {"PandasDataFrame", "PolarsLazyDataFrame", "PythonDictFramework"}
        assert all(value is None for value in info.frameworks.values())


class TestLookupCell:
    def test_has_no_subtype_axis(self) -> None:
        info = DataOperationsCatalog.get("lookup")
        assert info.subtypes is None
        assert info.prefix_pattern == r".*__lookup$"

    def test_framework_keys_follow_installed_backends(self) -> None:
        """lookup exists on every installed backend; values are None (no subtype axis)."""
        info = DataOperationsCatalog.get("lookup")
        expected = {"PyArrowTable", "SqliteFramework", "PythonDictFramework"}
        for dependency, name in (
            ("pandas", "PandasDataFrame"),
            ("polars", "PolarsLazyDataFrame"),
            ("duckdb", "DuckDBFramework"),
        ):
            if importlib.util.find_spec(dependency) is not None:
                expected.add(name)
        assert set(info.frameworks) == expected
        assert all(value is None for value in info.frameworks.values())


class TestPercentileCell:
    def test_unimplemented_frameworks_are_absent(self) -> None:
        """percentile has no SQLite or PyArrow implementation, so those keys are absent."""
        info = DataOperationsCatalog.get("percentile")
        assert "SqliteFramework" not in info.frameworks
        assert "PyArrowTable" not in info.frameworks

    def test_duckdb_is_present(self) -> None:
        """percentile is implemented on DuckDB."""
        pytest.importorskip("duckdb")
        info = DataOperationsCatalog.get("percentile")
        assert "DuckDBFramework" in info.frameworks


class TestResampleCell:
    def test_sqlite_is_absent(self) -> None:
        """resample has no SQLite implementation, so the key is absent."""
        info = DataOperationsCatalog.get("resample")
        assert "SqliteFramework" not in info.frameworks


class TestRankCell:
    def test_subtype_label(self) -> None:
        info = DataOperationsCatalog.get("rank")
        assert info.subtype_label == "rank type"

    def test_subtype_universe(self) -> None:
        """rank defines the four named rank types plus the three parametric families."""
        info = DataOperationsCatalog.get("rank")
        assert info.subtypes is not None
        assert len(info.subtypes) == 7
        assert set(info.subtypes) == set(RANK_SUBTYPES)

    def test_pandas_supports_full_rank_type_set(self) -> None:
        """Pandas computes all four named rank types plus the ntile/top/bottom families."""
        pytest.importorskip("pandas")
        info = DataOperationsCatalog.get("rank")
        assert info.frameworks["PandasDataFrame"] == RANK_SUBTYPES

    def test_duckdb_includes_percent_rank(self) -> None:
        """DuckDB supports SQL percent_rank natively."""
        pytest.importorskip("duckdb")
        info = DataOperationsCatalog.get("rank")
        duckdb_set = info.frameworks["DuckDBFramework"]
        assert duckdb_set is not None
        assert "percent_rank" in duckdb_set


class TestFrameAggregateCell:
    def test_subtype_label(self) -> None:
        info = DataOperationsCatalog.get("frame_aggregate")
        assert info.subtype_label == "frame type"

    def test_subtype_universe_uses_compound_time_subtypes(self) -> None:
        """frame_aggregate flattens (frame_type, time_unit) into 10 compound subtypes."""
        info = DataOperationsCatalog.get("frame_aggregate")
        assert info.subtypes is not None
        assert len(info.subtypes) == 10
        assert set(info.subtypes) == set(FRAME_AGGREGATE_SUBTYPES)

    def test_pandas_excludes_calendar_time_units(self) -> None:
        """Pandas supports rolling and day frames but not month or year time units."""
        pytest.importorskip("pandas")
        info = DataOperationsCatalog.get("frame_aggregate")
        pandas_set = info.frameworks["PandasDataFrame"]
        assert pandas_set is not None
        assert {"rolling", "time:day"} <= pandas_set
        assert "time:month" not in pandas_set
        assert "time:year" not in pandas_set

    def test_duckdb_includes_month_time_unit(self) -> None:
        """DuckDB supports calendar time units."""
        pytest.importorskip("duckdb")
        info = DataOperationsCatalog.get("frame_aggregate")
        duckdb_set = info.frameworks["DuckDBFramework"]
        assert duckdb_set is not None
        assert "time:month" in duckdb_set

    def test_pyarrow_is_absent(self) -> None:
        """frame_aggregate has no PyArrow implementation, so the key is absent."""
        info = DataOperationsCatalog.get("frame_aggregate")
        assert "PyArrowTable" not in info.frameworks


class TestOffsetCell:
    def test_subtype_label(self) -> None:
        info = DataOperationsCatalog.get("offset")
        assert info.subtype_label == "offset type"

    def test_subtype_universe(self) -> None:
        """offset defines exactly the six offset types."""
        info = DataOperationsCatalog.get("offset")
        assert info.subtypes is not None
        assert len(info.subtypes) == 6
        assert set(info.subtypes) == set(OFFSET_SUBTYPES)

    def test_pyarrow_is_absent(self) -> None:
        """offset has no PyArrow implementation, so the key is absent."""
        info = DataOperationsCatalog.get("offset")
        assert "PyArrowTable" not in info.frameworks


# ---------------------------------------------------------------------------
# OperationInfo.divergences
# ---------------------------------------------------------------------------


class TestDivergences:
    def test_keys_match_frameworks_and_values_are_record_tuples(self) -> None:
        """Every operation carries a divergences tuple of Divergence records per framework key."""
        for info in DataOperationsCatalog.list():
            assert isinstance(info.divergences, Mapping)
            assert set(info.divergences) == set(info.frameworks)
            for records in info.divergences.values():
                assert isinstance(records, tuple)
                assert all(isinstance(record, Divergence) for record in records)

    def test_pandas_aggregation_declares_nan_as_null_variants(self) -> None:
        pytest.importorskip("pandas")
        records = DataOperationsCatalog.get("aggregation").divergences["PandasDataFrame"]
        variants = [r for r in records if r.kind is DivergenceKind.VARIANT]
        assert variants
        assert {r.variant for r in variants} == {"nan_as_null"}

    def test_polars_aggregation_declares_only_the_sum_overflow_gap(self) -> None:
        pytest.importorskip("polars")
        records = DataOperationsCatalog.get("aggregation").divergences["PolarsLazyDataFrame"]
        assert [(r.kind, r.subtypes) for r in records] == [(DivergenceKind.GAP, frozenset({"sum"}))]

    def test_pandas_and_sqlite_declare_only_operation_level_nan_as_null_records(self) -> None:
        """The framework flag covers tie, merge and null-reading; only skip, count and drop records remain."""
        pytest.importorskip("pandas")
        skip = ("avg", "first", "last", "mean", "std", "std_pop", "std_samp", "sum", "var", "var_pop", "var_samp")
        scalar_skip = tuple(name for name in skip if name not in ("first", "last"))
        sqlite_skip = [("avg", "mean", "sum"), ("count",)]
        expected: dict[tuple[str, str], list[tuple[str, ...]]] = {
            ("aggregation", "PandasDataFrame"): [skip, ("count",), ("mode", "nunique")],
            ("aggregation", "SqliteFramework"): sqlite_skip,
            ("frame_aggregate", "PandasDataFrame"): [("avg", "std", "sum", "var"), ("count",)],
            ("frame_aggregate", "SqliteFramework"): [("avg", "sum"), ("count",)],
            ("resample", "PandasDataFrame"): [("count",), ("mean", "sum")],
            ("scalar_aggregate", "PandasDataFrame"): [scalar_skip, ("count",)],
            ("scalar_aggregate", "SqliteFramework"): sqlite_skip,
            ("window_aggregation", "PandasDataFrame"): [skip, ("count",), ("mode", "nunique")],
            ("window_aggregation", "SqliteFramework"): sqlite_skip,
        }
        for info in DataOperationsCatalog.list():
            for framework in ("PandasDataFrame", "SqliteFramework"):
                if framework not in info.divergences:
                    continue
                variants = [r for r in info.divergences[framework] if r.kind is DivergenceKind.VARIANT]
                assert sorted(tuple(sorted(r.subtypes)) for r in variants) == sorted(
                    expected.get((info.name, framework), [])
                ), (info.name, framework)

    def test_python_dict_rank_keeps_its_tie_record(self) -> None:
        """PythonDict ties NaN with null by choice, so it stays an operation-level record."""
        records = DataOperationsCatalog.get("rank").divergences["PythonDictFramework"]
        variants = [r for r in records if r.kind is DivergenceKind.VARIANT]
        assert [(r.variant, r.subtypes) for r in variants] == [
            ("nan_as_null", frozenset({"rank", "dense_rank", "percent_rank"}))
        ]

    def test_python_dict_frame_aggregate_declares_only_the_sum_overflow_gap(self) -> None:
        records = DataOperationsCatalog.get("frame_aggregate").divergences["PythonDictFramework"]
        assert [(r.kind, r.subtypes) for r in records] == [(DivergenceKind.GAP, frozenset({"sum"}))]

    def test_pandas_frame_aggregate_declares_precision_as_value_and_overflow_as_gap(self) -> None:
        pytest.importorskip("pandas")
        records = DataOperationsCatalog.get("frame_aggregate").divergences["PandasDataFrame"]
        value_and_gap = [(r.kind, r.subtypes) for r in records if r.kind in (DivergenceKind.VALUE, DivergenceKind.GAP)]
        assert value_and_gap == [
            (DivergenceKind.VALUE, frozenset({"sum"})),
            (DivergenceKind.GAP, frozenset({"sum"})),
        ]

    def test_sqlite_point_arithmetic_declares_a_divide_value_record(self) -> None:
        records = DataOperationsCatalog.get("point_arithmetic").divergences["SqliteFramework"]
        value_records = [r for r in records if r.kind is DivergenceKind.VALUE]
        assert [r.subtypes for r in value_records] == [frozenset({"divide"})]

    @pytest.mark.parametrize("operation", ["point_arithmetic", "scalar_arithmetic"])
    def test_arithmetic_overflow_gap_on_non_raising_backends_only(self, operation: str) -> None:
        pytest.importorskip("pandas")
        pytest.importorskip("polars")
        pytest.importorskip("pyarrow")
        info = DataOperationsCatalog.get(operation)
        non_raising = {
            "PandasDataFrame",
            "PolarsLazyDataFrame",
            "PythonDictFramework",
            "SqliteFramework",
        }
        with_gap = {
            framework
            for framework, records in info.divergences.items()
            if any(r.kind is DivergenceKind.GAP for r in records)
        }
        assert with_gap == non_raising
        for framework in non_raising:
            gaps = [r for r in info.divergences[framework] if r.kind is DivergenceKind.GAP]
            assert [r.subtypes for r in gaps] == [frozenset({"add", "subtract", "multiply"})], framework

    @pytest.mark.parametrize(
        ("operation", "non_raising"),
        [
            ("aggregation", {"PandasDataFrame", "PolarsLazyDataFrame", "PyArrowTable", "PythonDictFramework"}),
            ("scalar_aggregate", {"PandasDataFrame", "PolarsLazyDataFrame", "PyArrowTable", "PythonDictFramework"}),
            ("window_aggregation", {"PandasDataFrame", "PolarsLazyDataFrame", "PyArrowTable", "PythonDictFramework"}),
            ("frame_aggregate", {"PandasDataFrame", "PolarsLazyDataFrame", "PythonDictFramework"}),
            ("resample", {"PandasDataFrame", "PolarsLazyDataFrame", "PyArrowTable", "PythonDictFramework"}),
        ],
    )
    def test_sum_overflow_gap_on_non_raising_backends_only(self, operation: str, non_raising: set[str]) -> None:
        pytest.importorskip("pandas")
        pytest.importorskip("polars")
        pytest.importorskip("pyarrow")
        info = DataOperationsCatalog.get(operation)
        sum_gaps = {
            framework: [r for r in records if r.kind is DivergenceKind.GAP and "sum" in r.subtypes]
            for framework, records in info.divergences.items()
        }
        assert {framework for framework, gaps in sum_gaps.items() if gaps} == non_raising
        for framework in non_raising:
            assert [r.subtypes for r in sum_gaps[framework]] == [frozenset({"sum"})], framework


# ---------------------------------------------------------------------------
# DataOperationsCatalog.is_supported()
# ---------------------------------------------------------------------------


class TestIsSupported:
    @pytest.mark.parametrize(
        ("operation", "subtype", "framework", "expected", "requires"),
        [
            pytest.param("aggregation", "median", "SqliteFramework", False, None, id="sqlite_median_false"),
            pytest.param("aggregation", "median", "DuckDBFramework", True, "duckdb", id="duckdb_median_true"),
            # SQLite supports mean via its AVG alias.
            pytest.param("aggregation", "mean", "SqliteFramework", True, None, id="sqlite_mean_true"),
            # ntile is a parametric rank family, not a fixed rank type.
            pytest.param("rank", "ntile", "DuckDBFramework", True, "duckdb", id="duckdb_rank_ntile_true"),
            # subtype=None asks whether the operation exists on the framework at all.
            pytest.param("ema", None, "PyArrowTable", False, None, id="ema_pyarrow_false"),
            pytest.param("ema", None, "PandasDataFrame", True, "pandas", id="ema_pandas_true"),
            pytest.param("percentile", None, "SqliteFramework", False, None, id="percentile_sqlite_false"),
            pytest.param("aggregation", "sum", "sqliteframework", True, None, id="case_insensitive_framework"),
            # framework=None asks whether at least one framework supports the subtype.
            pytest.param("aggregation", "median", None, True, "duckdb", id="any_framework_median_true"),
            # Unknown or absent frameworks return False (open world, no error).
            pytest.param("aggregation", "sum", "NoSuchFramework", False, None, id="unknown_framework_false"),
        ],
    )
    def test_is_supported(
        self,
        operation: str,
        subtype: str | None,
        framework: str | None,
        expected: bool,
        requires: str | None,
    ) -> None:
        if requires is not None:
            pytest.importorskip(requires)
        assert DataOperationsCatalog.is_supported(operation, subtype, framework) is expected

    def test_unknown_operation_raises_value_error_listing_operations(self) -> None:
        """Unknown operations raise ValueError listing the valid operation names."""
        with pytest.raises(ValueError) as exc_info:
            DataOperationsCatalog.is_supported("no_such_operation", "sum", "SqliteFramework")
        message = str(exc_info.value)
        assert "no_such_operation" in message
        assert "aggregation" in message
        assert "window_aggregation" in message

    def test_unknown_subtype_raises_value_error_listing_subtypes(self) -> None:
        """A subtype outside the operation's universe raises ValueError listing valid subtypes."""
        with pytest.raises(ValueError) as exc_info:
            DataOperationsCatalog.is_supported("aggregation", "bogus", "SqliteFramework")
        message = str(exc_info.value)
        assert "bogus" in message
        assert "median" in message
        assert "sum" in message
