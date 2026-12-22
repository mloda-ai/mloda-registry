"""Shared abstract base class for all data-operations framework test suites.

``DataOpsTestBase`` eliminates the boilerplate that was duplicated across all
9 operation-specific test bases (scalar_aggregate, aggregation, window_aggregation,
offset, rank, binning, datetime, frame_aggregate, string). It provides:

- 5 abstract adapter methods (implementation_class, create_test_data,
  extract_column, get_row_count, get_expected_type) that framework mixins
  or concrete test classes implement once.
- ``source_data`` / ``source_arrow_types``: overridable typed fixture setup_method builds from.
- ``contract_version``: hook plus an inherited check against the group's ``CONTRACT_VERSION``.
- Shared setup_method / teardown_method (connection lifecycle).
- A ``_skip_if_unsupported`` helper for operations not available on every framework.
- A ``_compare_with_reference`` cross-framework comparison helper.

Operation-specific test bases (e.g. ``AggregationTestBase``) inherit from this
class and add their own expected values and concrete test methods.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Mapping
from datetime import datetime, timezone
from typing import TYPE_CHECKING, Any

import pytest
from mloda.provider import DivergenceKind, Implementation
from mloda.user import DataType

from mloda.testing.feature_groups.data_operations import helpers
from mloda.testing.feature_groups.data_operations.helpers import (
    calculate_with,
    feature_group_of,
    is_null,
    result_column_names,
)
from mloda.testing.feature_groups.data_operations.helpers import extract_column as _extract_column
from mloda.testing.typed_data import TypedTestData

if TYPE_CHECKING:
    import pyarrow as pa

# Capability methods ``_skip_if_unsupported`` probes, in order. Operation families
# spell the same idea differently: aggregation has "agg_types", binning "ops",
# offset "offset_types", rank "rank_types".
_SUPPORTED_SET_ATTRS: tuple[str, ...] = (
    "supported_agg_types",
    "supported_ops",
    "supported_offset_types",
    "supported_rank_types",
)


def divergent_subtypes(implementation: Any, *, named_only: bool = False) -> frozenset[str]:
    """Subtypes the Implementation's non-GAP ``divergences`` records name; a scopeless record covers the universe.

    With ``named_only`` a record without ``subtypes`` contributes nothing.
    """
    covered: set[str] = set()
    for record in implementation.divergences:
        if record.kind is DivergenceKind.GAP:
            continue
        if record.subtypes:
            covered |= record.subtypes
        elif not record.outputs and not named_only:
            covered |= implementation.feature_group.subtype_universe()
    return frozenset(covered)


def declares_nan_as_null(implementation: Any, subtypes: frozenset[str] = frozenset()) -> bool:
    """Whether a ``nan_as_null`` VARIANT record is scopeless and outputless, or names one of ``subtypes``.

    False for anything that is not an ``Implementation`` subclass (a stub declares nothing).
    """
    if not (isinstance(implementation, type) and issubclass(implementation, Implementation)):
        return False
    return any(
        r.kind is DivergenceKind.VARIANT
        and r.variant == "nan_as_null"
        and ((subtypes & set(r.subtypes)) or (not r.subtypes and not r.outputs))
        for r in implementation.divergences
    )


class DataOpsTestBase(ABC):
    """Abstract base class shared by all data-operations test suites.

    Subclasses must implement the 5 adapter methods below (or inherit them
    from a framework mixin such as ``PandasTestMixin``).

    Operation-specific bases extend this with concrete test methods and
    expected-value constants.
    """

    # Set in setup_method / by the framework adapter mixin; read by the shared mixins.
    test_data: Any
    _source: TypedTestData
    conn: Any
    adapter: Any

    # -- Abstract adapter methods (implement once per framework) ----------------

    @classmethod
    @abstractmethod
    def implementation_class(cls) -> Any:
        """Return the feature-group implementation class under test."""

    @classmethod
    def feature_group_class(cls) -> Any:
        """Return the FeatureGroup class under test (default: the group of ``implementation_class()``)."""
        return feature_group_of(cls.implementation_class())

    def compute_framework_class(self) -> Any:
        """Return the compute framework class under test; provided by the framework adapter mixin."""
        raise NotImplementedError("Subclass must override compute_framework_class")

    @abstractmethod
    def create_test_data(self, data: TypedTestData, arrow_types: Mapping[str, pa.DataType] | None = None) -> Any:
        """Convert typed test data to the framework's native format; ``arrow_types`` overrides physical types."""

    @abstractmethod
    def extract_column(self, result: Any, column_name: str) -> list[Any]:
        """Extract a column from the framework result as a Python list."""

    @abstractmethod
    def get_row_count(self, result: Any) -> int:
        """Return the number of rows in the framework result."""

    @abstractmethod
    def get_expected_type(self) -> Any:
        """Return the expected Python type of the framework result."""

    # -- Reference implementation (for cross-framework comparison) --------------------

    @classmethod
    def reference_calculate(cls, table: pa.Table, features: Any) -> Any:
        """Run the kit reference on the canonical PyArrow table; every family overrides this."""
        raise NotImplementedError(
            "Subclass must override reference_calculate with a kit reference function, "
            "e.g. `return reference_my_op(cls.feature_group_class(), table, features)`"
        )

    @classmethod
    def merges_signed_zero_keys(cls) -> bool:
        """Whether this framework merges 0.0 and -0.0 (partition keys and nunique values) like the reference."""
        return True

    @classmethod
    def holds_sub_microsecond_timestamps(cls, tz: str | None) -> bool:
        """False when the framework cannot hold a sub-microsecond timestamp of this tz."""
        return True

    @classmethod
    def contract_version(cls) -> int:
        """Group contract version this base's expected values were written for; override when a family's tables move."""
        return 1

    def test_group_contract_version_is_the_kit_version(self) -> None:
        group = self.feature_group_class()
        actual = getattr(group, "CONTRACT_VERSION", None)
        if actual is None:
            raise AssertionError(
                f"{group.__name__} declares no CONTRACT_VERSION; declare CONTRACT_VERSION = "
                f"{self.contract_version()} on the group"
            )
        assert actual == self.contract_version(), (
            f"{group.__name__}.CONTRACT_VERSION is {actual}, but the kit expects {self.contract_version()}; "
            "override contract_version() once the expected values follow the new contract"
        )

    # -- Setup / teardown ------------------------------------------------------

    @classmethod
    def source_data(cls) -> TypedTestData:
        """Typed fixture setup_method builds ``self.test_data`` from; default: the canonical dataset."""
        from mloda.testing.data_creator.base import DataOperationsTestDataCreator

        return DataOperationsTestDataCreator.typed_data()

    @classmethod
    def source_arrow_types(cls) -> Mapping[str, pa.DataType]:
        """Arrow physical-type overrides for ``source_data()``; a non-empty mapping makes the fixture Arrow-only."""
        return {}

    @property
    def _arrow_table(self) -> pa.Table:
        """The source fixture as an Arrow table, built on first use (the reference side needs pyarrow)."""
        cached = self.__dict__.get("_arrow_table_cache")
        if cached is None:
            cached = helpers.arrow_table_of(self._source, self.source_arrow_types())
            self.__dict__["_arrow_table_cache"] = cached
        return cached

    def setup_method(self) -> None:
        """Create test data from ``source_data()``.

        Adapter mixins (``AdapterTestMixin``) open ``self.adapter`` first, then call ``super().setup_method()``.
        """
        self._source = self.source_data()
        self.test_data = self.create_test_data(self._source, self.source_arrow_types())

    def teardown_method(self) -> None:
        """Close ``self.conn`` only when no adapter owns it."""
        if getattr(self, "adapter", None) is None:
            conn = getattr(self, "conn", None)
            if conn is not None:
                conn.close()

    # -- Helpers ---------------------------------------------------------------

    def _skip_if_unsupported(self, op: str) -> None:
        """Skip a test if *op* is not in the framework's supported set.

        Works with any subclass that defines ``supported_agg_types``,
        ``supported_ops``, ``supported_offset_types``, or ``supported_rank_types``.
        A subclass defining none of them is a defect, not an unsupported op, so
        this raises rather than skipping: skipping would make the shared test
        pass on every framework without ever running.
        """
        for attr in _SUPPORTED_SET_ATTRS:
            method = getattr(self, attr, None)
            if method is not None:
                if op not in method():
                    pytest.skip(f"{op} not supported by this framework")
                return
        raise TypeError(
            f"{type(self).__name__} declares none of {', '.join(_SUPPORTED_SET_ATTRS)}, "
            f"so {op!r} cannot be checked for support. Declare the supported set on the test base, "
            "or keep the shared test on a base that declares one."
        )

    def _snapshot(self, data: Any) -> dict[str, list[Any]]:
        """Deep copy of ``data`` as column name -> list of values, via ``extract_column``."""
        return {name: list(self.extract_column(data, name)) for name in result_column_names(data)}

    def _assert_snapshot_unchanged(self, before: dict[str, list[Any]], data: Any) -> None:
        """Assert ``data`` still holds the ``before`` snapshot (NaN equal to NaN, None equal to None)."""
        after = self._snapshot(data)
        assert list(after) == list(before), f"input columns changed: {list(before)} -> {list(after)}"
        for name, expected in before.items():
            actual = after[name]
            assert len(actual) == len(expected), f"input column {name} row count changed"
            for i, (a, e) in enumerate(zip(actual, expected)):
                same = (is_null(a) and is_null(e) and (a is None) == (e is None)) or a == e
                assert same, f"input column {name} row {i} mutated: {e!r} -> {a!r}"

    # -- Shared NaN-policy fixture -----------------------------------------

    @classmethod
    def nan_policy_table(cls) -> TypedTestData:
        """Shared grp/ts/val fixture for sum/avg/count/median/mode/min/max/std/var/nunique/first/last NaN-policy tests.

        Consumed by ``NanPolicyTestMixin.test_mixin_nan_policy`` (see
        ``mloda/testing/feature_groups/data_operations/mixins/nan_policy.py``).
        val mixes NaN with real values; no grp or window is all-NaN, but resampling into
        1-day buckets does produce all-NaN buckets on purpose.
        """
        return TypedTestData(
            {
                "grp": (DataType.STRING, ["A", "A", "A", "B", "B", "B", "B"]),
                "ts": (
                    DataType.TIMESTAMP_MICROS_TZ,
                    [
                        datetime(2024, 1, 1, tzinfo=timezone.utc),
                        datetime(2024, 1, 2, tzinfo=timezone.utc),
                        datetime(2024, 1, 3, tzinfo=timezone.utc),
                        datetime(2024, 1, 1, tzinfo=timezone.utc),
                        datetime(2024, 1, 2, tzinfo=timezone.utc),
                        datetime(2024, 1, 3, tzinfo=timezone.utc),
                        datetime(2024, 1, 4, tzinfo=timezone.utc),
                    ],
                ),
                "val": (DataType.DOUBLE, [2.0, float("nan"), 1.0, 1.0, float("nan"), 3.0, float("nan")]),
            }
        )

    @classmethod
    def nan_divergent_agg_types(cls) -> frozenset[str]:
        """Agg types where this framework pins a known NaN divergence instead of the policy.

        Default: the subtypes its ``divergences`` name for the Implementation under test (scopeless records
        excluded), empty for any other plugin.
        Read by ``NanPolicyTestMixin.test_mixin_nan_policy``; see docs/guides/data-operation-patterns/known-divergences.md.
        """
        impl = cls.implementation_class()
        if isinstance(impl, type) and issubclass(impl, Implementation):
            return divergent_subtypes(impl, named_only=True)
        return frozenset()

    @classmethod
    def declared_supported(cls, default: set[str]) -> set[str]:
        """Subtypes the Implementation under test declares (its universe when unrestricted), else ``default``."""
        impl = cls.implementation_class()
        if isinstance(impl, type) and issubclass(impl, Implementation):
            if impl.supported is not None:
                return set(impl.supported)
            universe = set(impl.feature_group.subtype_universe())
            return universe or default
        return default

    @classmethod
    def framework_nan_is_null(cls) -> bool:
        """Whether the compute framework under test cannot hold NaN apart from null (``nan_is_null()``)."""
        impl = cls.implementation_class()
        if isinstance(impl, type) and issubclass(impl, Implementation):
            return bool(impl.compute_framework.nan_is_null())
        return False

    @classmethod
    def orders_nan_before_none(cls) -> bool:
        """False when the framework holds NaN as null or the Implementation declares a scopeless ``nan_as_null``."""
        return not (cls.framework_nan_is_null() or declares_nan_as_null(cls.implementation_class()))

    def _assert_nan_case(
        self,
        table: TypedTestData,
        fs: Any,
        feature_name: str,
        reference: list[Any],
        tied: list[Any],
        approx: bool = False,
    ) -> None:
        """Backend column equals ``reference`` (``tied`` for a framework holding NaN as null), then the reference does."""
        result = calculate_with(self.implementation_class(), self.create_test_data(table), fs)
        col = self.extract_column(result, feature_name)
        expected = reference if self.orders_nan_before_none() else tied
        if approx:
            assert [None if x is None else float(x) for x in col] == pytest.approx(expected, nan_ok=True)
        else:
            assert col == expected

        ref_col = _extract_column(self.reference_calculate(helpers.arrow_table_of(table), fs), feature_name)
        if approx:
            assert ref_col == pytest.approx(reference, nan_ok=True)
        else:
            assert ref_col == reference

    # -- Cross-framework comparison --------------------------------------------

    def _compare_with_reference(
        self,
        feature_name: str,
        *,
        partition_by: list[str] | None = None,
        order_by: str | None = None,
        use_approx: bool = False,
        rel: float = 1e-6,
        passthrough_cols: tuple[str, ...] = (),
        data: Any = None,
        **extra_context: Any,
    ) -> None:
        """Run a feature through this framework and the reference, assert results match.

        ``passthrough_cols`` are input columns that must also equal the reference's.
        ``data`` replaces ``self.test_data`` for the framework run (the reference still uses ``_arrow_table``).

        ``extra_context`` is forwarded to ``make_feature_set`` as op-specific Options context.
        """
        from mloda.testing.feature_groups.data_operations.helpers import make_feature_set

        fs = make_feature_set(feature_name, partition_by=partition_by, order_by=order_by, **extra_context)
        result = calculate_with(self.implementation_class(), self.test_data if data is None else data, fs)
        ref = self.reference_calculate(self._arrow_table, fs)

        result_col = self.extract_column(result, feature_name)
        ref_col = _extract_column(ref, feature_name)

        assert len(result_col) == len(ref_col), f"row count {len(result_col)} != reference {len(ref_col)}"

        for c in passthrough_cols:
            assert self.extract_column(result, c) == _extract_column(ref, c), f"passthrough column {c} differs"

        if use_approx:
            for i, (ref_val, fw_val) in enumerate(zip(ref_col, result_col)):
                if ref_val is None:
                    assert fw_val is None, f"row {i}: expected None, got {fw_val}"
                else:
                    assert fw_val == pytest.approx(ref_val, rel=rel), f"row {i}: {fw_val} != reference {ref_val}"
        else:
            assert result_col == ref_col
