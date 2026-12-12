"""Pinned-row hooks for temporal groups that read a tz-aware source column."""

from __future__ import annotations

from mloda.testing.feature_groups.data_operations.base import DataOpsTestBase
from mloda.testing.feature_groups.data_operations.helpers import has_numeric_fixed_offset
from mloda.testing.feature_groups.data_operations.mixins.pinned_rows import PinnedRowTestMixin
from mloda.testing.feature_groups.data_operations.pinning import PinningRow

# Matches the up-front PyArrow < 22 rejection message.
FIXED_OFFSET_MATCH = r"(?i)fixed.offset"


class TzAwarePinningTestMixin(PinnedRowTestMixin, DataOpsTestBase):
    """Pinned rows for a table whose rows have tz-aware input columns."""

    @classmethod
    def rejects_numeric_offset_source(cls) -> bool:
        """True when a source with a numeric fixed-offset timezone is rejected with a ValueError."""
        return False

    def rejection_match(self, row: PinningRow) -> str | None:
        """A row with a numeric fixed-offset column on a rejecting backend must raise up front instead of computing."""
        if self.rejects_numeric_offset_source() and any(
            has_numeric_fixed_offset(values) for _, values in row.inputs.values()
        ):
            return FIXED_OFFSET_MATCH
        return super().rejection_match(row)
