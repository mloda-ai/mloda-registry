"""Run a group's integer-overflow rows through its backend under test."""

from __future__ import annotations

from typing import Any, ClassVar

import pytest
from mloda.provider import DivergenceKind, Implementation
from mloda.user import Options

from mloda.testing.feature_groups.data_operations.base import DataOpsTestBase
from mloda.testing.feature_groups.data_operations.helpers import calculate_with, make_feature_set
from mloda.testing.feature_groups.data_operations.mixins.case_parametrization import CaseParametrizationTestMixin
from mloda.testing.feature_groups.data_operations.mixins.pinned_rows import serves_feature
from mloda.testing.feature_groups.data_operations.row_preserving.arithmetic.pinning_rows import OverflowRow
from mloda.testing.typed_data import TypedTestData

OVERFLOW_MESSAGE = r"(?i)overflow|outside|out of range|conversion from .* failed"


class IntegerOverflowTestMixin(DataOpsTestBase, CaseParametrizationTestMixin):
    """Overflow rows of a group; the host base names its rows."""

    _case_fixtures: ClassVar[dict[str, str]] = {"overflow_case": "overflow_cases"}

    @classmethod
    def integer_overflow_rows(cls) -> tuple[OverflowRow, ...]:
        """Inputs whose integer result leaves its range."""
        raise NotImplementedError("Subclass must override integer_overflow_rows")

    @classmethod
    def _overflow_subtype(cls, row: OverflowRow) -> str | None:
        """The row's subtype when the backend is an Implementation, else None."""
        impl = cls.implementation_class()
        if isinstance(impl, type) and issubclass(impl, Implementation):
            return str(impl.canonical_subtype(impl.feature_group, row.feature, Options(context=dict(row.context))))
        return None

    @classmethod
    def overflow_cases(cls) -> dict[str, Any]:
        """Rows keyed by case; an Implementation's unsupported rows are dropped."""
        impl = cls.implementation_class()
        cases: dict[str, Any] = {}
        for row in cls.integer_overflow_rows():
            if serves_feature(impl, row.feature, row.context):
                assert row.case not in cases, f"duplicate overflow case {row.case!r}"
                cases[row.case] = row
        return cases

    @classmethod
    def _overflow_is_a_gap(cls, subtype: str | None) -> bool:
        """Whether a GAP record names ``subtype``."""
        return subtype is not None and any(
            record.kind is DivergenceKind.GAP and not record.outputs and subtype in record.subtypes
            for record in getattr(cls.implementation_class(), "divergences", ())
        )

    def overflow_match(self, row: OverflowRow) -> str | None:
        """Regex the overflow error must match; None when a GAP record names the subtype and every row returns."""
        if self._overflow_is_a_gap(self._overflow_subtype(row)):
            return None
        return OVERFLOW_MESSAGE

    def test_mixin_integer_overflow(self, overflow_case: str) -> None:
        """An integer result outside its range raises, unless a GAP record names the subtype."""
        row = self.overflow_cases()[overflow_case]
        length = len(next(iter(row.inputs.values()))[1])
        pattern = self.overflow_match(row)

        def run() -> list[Any]:
            result = calculate_with(
                self.implementation_class(),
                self.create_test_data(TypedTestData(row.inputs)),
                make_feature_set(row.feature, **row.context),
            )
            return self.extract_column(result, row.feature)

        if pattern is None:
            assert len(run()) == (length if row.result_rows is None else row.result_rows)
            return
        with pytest.raises(Exception, match=pattern):
            run()
